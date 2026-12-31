"""Phase 3b Step 2: fine-tune LiLT (`SCUT-DLVCLab/lilt-roberta-en-base`, MIT) on OCR output.

Strict rules enforced:
- Trains ONLY on `sroie_train_split.csv` (501 receipts) using `ppocrv6_small_1600_cls0` OCR output.
- Evaluates ONLY on `sroie_dev_split.csv` (125 receipts) using cached OCR output (no ground-truth
  text at prediction time!). ZERO `sroie_test` access.
- Compares apples-to-apples against unchanged `sroie-tesseract-rules-v1` on the SAME winning OCR.
- Enforces ALL locked bars from `configs/phase3b.yaml`:
  - `all-4-norm` (all 125 dev) >= rules + 15.0 pts
  - max single-field normalized drop <= 2.0 pts
  - saved model size <= 600.0 MB
  - end-to-end CPU p95 <= 3,000.0 ms
  - fine-tuning cap <= 45 min, <= 30 epochs, early stopping patience=5
- Never prints, logs, or commits receipt text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from seqeval.metrics import f1_score as seqeval_f1
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, LiltForTokenClassification, get_linear_schedule_with_warmup

from docuflow.ocr.lilt_bio import (
    ID2LABEL,
    LABEL2ID,
    LABEL_LIST,
    align_entities_to_bio,
    decode_bio_to_entities,
    lines_to_reading_order_words,
)
from docuflow.ocr.ocr_engines import get_rapidocr_engine, run_rapidocr_engine
from docuflow.ocr.receipt_rules import REQUIRED_FIELDS, extract_receipt_fields, fields_match

MODEL_REPO = "SCUT-DLVCLab/lilt-roberta-en-base"
MODEL_REVISION = "96328faae824978e47bd0e8ea09f66b85efda5f5"


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _encode_example(
    tokenizer,
    words: list[str],
    boxes: list[list[int]],
    word_tags: list[str] | None,
    max_length: int = 512,
) -> tuple[dict[str, torch.Tensor], list[int | None], bool]:
    # Guard empty OCR output.
    if not words:
        words = ["."]
        boxes = [[0, 0, 0, 0]]
        word_tags = ["O"] if word_tags is not None else None

    enc = tokenizer(
        words,
        boxes=boxes,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_offsets_mapping=False,
    )
    word_ids: list[int | None] = enc.word_ids()
    non_null_max = max((w for w in word_ids if w is not None), default=-1)
    was_truncated = non_null_max < (len(words) - 1)

    token_boxes: list[list[int]] = []
    labels: list[int] = []
    prev_word_idx: int | None = None
    for wid in word_ids:
        if wid is None:
            token_boxes.append([0, 0, 0, 0])
            labels.append(-100)
        else:
            token_boxes.append(boxes[wid])
            if word_tags is None:
                labels.append(-100)
            elif wid != prev_word_idx:
                labels.append(LABEL2ID[word_tags[wid]])
            else:
                # Only supervise the first subword of each word (standard LayoutLM/LiLT protocol).
                labels.append(-100)
        prev_word_idx = wid

    tensors = {
        "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
        "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
        "bbox": torch.tensor(token_boxes, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
    return tensors, word_ids, was_truncated


class _SroieLiltDataset(Dataset):
    def __init__(self, samples: list[dict[str, torch.Tensor]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


def _predict_receipt(
    model: LiltForTokenClassification,
    tokenizer,
    words: list[str],
    boxes: list[list[int]],
    device: torch.device,
    *,
    max_length: int = 512,
) -> tuple[list[int], list[float], dict[str, dict[str, object]]]:
    tensors, word_ids, _ = _encode_example(tokenizer, words, boxes, None, max_length=max_length)
    inp = {
        "input_ids": tensors["input_ids"].unsqueeze(0).to(device),
        "attention_mask": tensors["attention_mask"].unsqueeze(0).to(device),
        "bbox": tensors["bbox"].unsqueeze(0).to(device),
    }
    with torch.no_grad():
        logits = model(**inp).logits[0].float()
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

    word_pred_ids = [LABEL2ID["O"]] * len(words)
    word_confs = [1.0] * len(words)
    seen_words: set[int] = set()
    for tok_idx, wid in enumerate(word_ids):
        if wid is None or wid in seen_words:
            continue
        seen_words.add(wid)
        pid = int(np.argmax(probs[tok_idx]))
        word_pred_ids[wid] = pid
        word_confs[wid] = float(probs[tok_idx, pid])

    fields = decode_bio_to_entities(words, word_pred_ids, word_confs)
    return word_pred_ids, word_confs, fields


def _evaluate_dev_model(
    model: LiltForTokenClassification,
    tokenizer,
    dev_items: list[dict[str, object]],
    device: torch.device,
) -> tuple[dict[str, object], list[float]]:
    model.eval()
    seq_true: list[list[str]] = []
    seq_pred: list[list[str]] = []
    counts = {f: {"support": 0, "found": 0, "exact": 0, "norm": 0} for f in REQUIRED_FIELDS}
    all4_found = 0
    all4_exact = 0
    all4_norm = 0
    all4_norm_of_found = 0
    latencies_ms: list[float] = []

    for item in dev_items:
        words: list[str] = item["words"]  # type: ignore[assignment]
        boxes: list[list[int]] = item["boxes"]  # type: ignore[assignment]
        gold_tags: list[str] = item["bio_tags"]  # type: ignore[assignment]
        truth: dict[str, str] = item["truth"]  # type: ignore[assignment]

        t0 = time.perf_counter()
        pred_ids, _, pred_fields = _predict_receipt(model, tokenizer, words, boxes, device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if words:
            seq_true.append(gold_tags)
            seq_pred.append([ID2LABEL[pid] for pid in pred_ids])

        ok_found = True
        ok_exact = True
        ok_norm = True
        for f in REQUIRED_FIELDS:
            tv = truth[f]
            pf = pred_fields[f]
            if not bool(pf["found"]):
                ok_found = False
            if not tv.strip():
                ok_exact = False
                ok_norm = False
                continue
            counts[f]["support"] += 1
            if bool(pf["found"]):
                counts[f]["found"] += 1
            ex, nm = fields_match(f, str(pf["value"]) if pf["value"] is not None else None, tv)
            counts[f]["exact"] += int(ex)
            counts[f]["norm"] += int(nm)
            if not ex:
                ok_exact = False
            if not nm:
                ok_norm = False

        if ok_found:
            all4_found += 1
            if ok_norm:
                all4_norm_of_found += 1
        if ok_exact:
            all4_exact += 1
        if ok_norm:
            all4_norm += 1

    total = len(dev_items)
    per_field = {
        f: {
            "support": counts[f]["support"],
            "found_count": counts[f]["found"],
            "found_rate": round(counts[f]["found"] / counts[f]["support"], 4),
            "exact_count": counts[f]["exact"],
            "exact_rate": round(counts[f]["exact"] / counts[f]["support"], 4),
            "norm_count": counts[f]["norm"],
            "norm_rate": round(counts[f]["norm"] / counts[f]["support"], 4),
        }
        for f in REQUIRED_FIELDS
    }
    ent_f1 = float(seqeval_f1(seq_true, seq_pred)) if seq_true else 0.0
    metrics = {
        "total_receipts": total,
        "seqeval_entity_f1": round(ent_f1, 4),
        "per_field": per_field,
        "all_4_found_count": all4_found,
        "all_4_found_rate": round(all4_found / total, 4),
        "all_4_exact_count": all4_exact,
        "all_4_exact_rate": round(all4_exact / total, 4),
        "all_4_norm_count": all4_norm,
        "all_4_norm_rate": round(all4_norm / total, 4),
        "all_4_norm_of_found_count": all4_norm_of_found,
        "all_4_norm_of_found_rate": round(all4_norm_of_found / all4_found, 4)
        if all4_found
        else 0.0,
    }
    return metrics, latencies_ms


def _evaluate_rules_baseline(dev_items: list[dict[str, object]]) -> dict[str, object]:
    counts = {f: {"support": 0, "found": 0, "norm": 0} for f in REQUIRED_FIELDS}
    all4_found = 0
    all4_norm = 0
    all4_norm_of_found = 0
    for item in dev_items:
        lines: list[str] = item["raw_lines"]  # type: ignore[assignment]
        truth: dict[str, str] = item["truth"]  # type: ignore[assignment]
        res = extract_receipt_fields(lines)
        fmap = {str(f["name"]): f for f in res["fields"]}  # type: ignore[union-attr]
        ok_found = res["decision"] == "auto"
        ok_norm = True
        for f in REQUIRED_FIELDS:
            tv = truth[f]
            if not tv.strip():
                ok_norm = False
                continue
            counts[f]["support"] += 1
            if bool(fmap[f]["found"]):
                counts[f]["found"] += 1
            _, nm = fields_match(
                f, str(fmap[f]["value"]) if fmap[f]["value"] is not None else None, tv
            )
            counts[f]["norm"] += int(nm)
            if not nm:
                ok_norm = False
        if ok_found:
            all4_found += 1
            if ok_norm:
                all4_norm_of_found += 1
        if ok_norm:
            all4_norm += 1

    total = len(dev_items)
    return {
        "total_receipts": total,
        "per_field": {
            f: {
                "support": counts[f]["support"],
                "found_count": counts[f]["found"],
                "found_rate": round(counts[f]["found"] / counts[f]["support"], 4),
                "norm_count": counts[f]["norm"],
                "norm_rate": round(counts[f]["norm"] / counts[f]["support"], 4),
            }
            for f in REQUIRED_FIELDS
        },
        "all_4_found_count": all4_found,
        "all_4_found_rate": round(all4_found / total, 4),
        "all_4_norm_count": all4_norm,
        "all_4_norm_rate": round(all4_norm / total, 4),
        "all_4_norm_of_found_count": all4_norm_of_found,
        "all_4_norm_of_found_rate": round(all4_norm_of_found / all4_found, 4)
        if all4_found
        else 0.0,
    }


def _folder_size_mb(path: Path) -> float:
    return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6, 2)


def _write_markdown(report: dict[str, object], out_path: Path) -> None:
    rules = report["rules_baseline_dev"]  # type: ignore[assignment]
    lilt = report["lilt_dev"]  # type: ignore[assignment]
    gates = report["bar_checks"]  # type: ignore[assignment]
    lat = report["latency_cpu_ms"]  # type: ignore[assignment]
    align = report["bio_alignment_stats"]  # type: ignore[assignment]

    lines = [
        "# Phase 3b Step 2 — LiLT Fine-Tuning Result on `dev` (`125` Receipts)",
        "",
        f"- **Model:** `{report['model_repo']}` @ `{report['model_revision']}` (MIT)",
        f"- **OCR input (same for rules & LiLT):** `{report['ocr_config']}` "
        "(zero SROIE ground-truth text at prediction time; zero `sroie_test` access).",
        f"- **Overall verdict vs ALL locked bars:** **`{report['overall_verdict']}`** "
        f"(fallback policy if failed: **`keep_rules`**).",
        f"- **Honesty note:** {report['old_rules_dev_bias']}",
        "- **Privacy:** Metrics only. Zero receipt images and zero receipt text.",
        "",
        "## Per-Field & All-4 Normalized Accuracy (`dev`, `125` Receipts)",
        "",
        "| Field | Rules Norm (`ppocrv6_small_1600_cls0`) | LiLT Norm | "
        "Δ (pts) | Bar (`>= -2.0 pts`) |",
        "|---|---:|---:|---:|---|",
    ]
    for f in REQUIRED_FIELDS:
        r_rate = rules["per_field"][f]["norm_rate"]
        l_rate = lilt["per_field"][f]["norm_rate"]
        delta = (l_rate - r_rate) * 100.0
        ok = "PASS" if delta >= -2.0 else "FAIL"
        lines.append(f"| `{f}` | {r_rate:.2%} | **{l_rate:.2%}** | {delta:+.2f} pts | {ok} |")

    all4_delta = (lilt["all_4_norm_rate"] - rules["all_4_norm_rate"]) * 100.0
    lines.extend(
        [
            f"| **All-4 norm (all 125 `dev`)** | {rules['all_4_norm_rate']:.2%} "
            f"({rules['all_4_norm_count']}/125) | **{lilt['all_4_norm_rate']:.2%}** "
            f"({lilt['all_4_norm_count']}/125) | **{all4_delta:+.2f} pts** | "
            f"{'PASS' if gates['all_4_gain_pass'] else 'FAIL'} (`>= +15.0 pts`) |",
            f"| *All-4 norm (of all-4-found)* | {rules['all_4_norm_of_found_rate']:.2%} "
            f"({rules['all_4_norm_of_found_count']}/{rules['all_4_found_count']}) | "
            f"{lilt['all_4_norm_of_found_rate']:.2%} "
            f"({lilt['all_4_norm_of_found_count']}/{lilt['all_4_found_count']}) | "
            f"{(lilt['all_4_norm_of_found_rate'] - rules['all_4_norm_of_found_rate']) * 100:+.2f}"
            " pts | info |",
            "",
            "## Locked Bar Checks",
            "",
            "| Bar | Limit | Measured | Status |",
            "|---|---|---|---|",
            f"| All-4 norm gain over rules | `>= +15.0 pts` | `{all4_delta:+.2f} pts` | "
            f"{'PASS' if gates['all_4_gain_pass'] else 'FAIL'} |",
            f"| Worst single-field norm drop | `>= -2.0 pts` | "
            f"`{gates['worst_field_delta_pts']:+.2f} pts` (`{gates['worst_field']}`) | "
            f"{'PASS' if gates['single_field_pass'] else 'FAIL'} |",
            f"| Saved model size | `<= 600.0 MB` | `{report['model_size_mb']:.2f} MB` | "
            f"{'PASS' if gates['model_size_pass'] else 'FAIL'} |",
            f"| End-to-end CPU `p95` (OCR + LiLT) | `<= 3000.0 ms` | "
            f"`{lat['paired_sum_e2e_125']['p95']:.1f} ms` (125 paired) / "
            f"`{lat['live_e2e_30']['p95']:.1f} ms` (30 live) | "
            f"{'PASS' if gates['cpu_p95_pass'] else 'FAIL'} |",
            f"| Fine-tuning time cap | `<= 45.0 min` | `{report['train_minutes']:.2f} min` "
            f"(`best_epoch={report['best_epoch']}`, stopped at ep `{report['epochs_run']}`) | "
            f"{'PASS' if gates['train_time_pass'] else 'FAIL'} |",
            "",
            "## Training & CPU Latency Details",
            "",
            f"- **BIO training label coverage (`train`, 501 receipts):** "
            f"`company={align['train_matched_rates']['company']:.2%}`, "
            f"`date={align['train_matched_rates']['date']:.2%}`, "
            f"`address={align['train_matched_rates']['address']:.2%}`, "
            f"`total={align['train_matched_rates']['total']:.2%}`; "
            f"truncated `>512` tokens: `train={align['train_truncated']}/501`, "
            f"`dev={align['dev_truncated']}/125`.",
            f"- **Peak GPU VRAM:** `{report['peak_gpu_vram_mb']:.1f} MiB` | "
            f"`seqeval` entity F1 on `dev`: `{lilt['seqeval_entity_f1']:.4f}`.",
            f"- **LiLT-only CPU (125 `dev`):** `p50={lat['lilt_only_125']['p50']:.1f} ms`, "
            f"`p95={lat['lilt_only_125']['p95']:.1f} ms`.",
            f"- **OCR-only CPU (cached 125 `dev`):** `p50={lat['ocr_cached_125']['p50']:.1f} ms`, "
            f"`p95={lat['ocr_cached_125']['p95']:.1f} ms`.",
            "- **Paired OCR + LiLT sum (125 `dev`):** "
            f"`p50={lat['paired_sum_e2e_125']['p50']:.1f} ms`, "
            f"`p95={lat['paired_sum_e2e_125']['p95']:.1f} ms`.",
            "- **Live end-to-end OCR + LiLT (30 `dev`):** "
            f"`p50={lat['live_e2e_30']['p50']:.1f} ms`, "
            f"`p95={lat['live_e2e_30']['p95']:.1f} ms`.",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_split_items(
    manifest_df: pd.DataFrame,
    entities_by_file: dict[str, dict[str, str]],
    ocr_cache: dict[str, object],
) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    lines_map = ocr_cache["lines_by_file"]  # type: ignore[index]
    boxes_map = ocr_cache["boxes_by_file"]  # type: ignore[index]
    for _, row in manifest_df.iterrows():
        fname = str(row["image_file"])
        w, h = int(row["width"]), int(row["height"])
        raw_lines = list(lines_map[fname])
        raw_boxes = list(boxes_map[fname])
        words, word_boxes = lines_to_reading_order_words(raw_lines, raw_boxes, w, h)
        truth = entities_by_file[fname]
        bio_tags, matched = align_entities_to_bio(words, word_boxes, truth)
        items.append(
            {
                "image_file": fname,
                "raw_lines": raw_lines,
                "words": words,
                "boxes": word_boxes,
                "bio_tags": bio_tags,
                "matched": matched,
                "truth": truth,
            }
        )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune LiLT on SROIE train split (Step 2).")
    parser.add_argument("--config", type=Path, default=Path("configs/phase3b.yaml"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    split_cfg = cfg["sroie_split"]
    s2_cfg = cfg["step2_layout_model"]
    bars = s2_cfg["bars_vs_unchanged_rules_on_dev"]
    win = s2_cfg["selected_step1b_ocr"]

    train_dir = Path(str(split_cfg["train_dir"]))
    if "sroie_test" in str(train_dir):
        raise ValueError("Refusing to touch sroie_test!")
    train_manifest = Path(str(split_cfg["train_manifest"]))
    dev_manifest = Path(str(split_cfg["dev_manifest"]))
    assert _sha256(train_manifest) == split_cfg["train_manifest_sha256"]
    assert _sha256(dev_manifest) == split_cfg["dev_manifest_sha256"]

    train_df = (
        pd.read_csv(train_manifest, dtype=str).sort_values("image_file").reset_index(drop=True)
    )
    dev_df = pd.read_csv(dev_manifest, dtype=str).sort_values("image_file").reset_index(drop=True)
    all_entities = json.loads((train_dir / "entities.json").read_text(encoding="utf-8"))
    entities_by_file = {r["image_file"]: r for r in all_entities}

    train_ocr = json.loads(
        Path("data/processed/phase3b/train_ocr_ppocrv6_small_1600_cls0.json").read_text(
            encoding="utf-8"
        )
    )
    dev_ocr = json.loads(Path(str(win["cache_path"])).read_text(encoding="utf-8"))

    train_items = _build_split_items(train_df, entities_by_file, train_ocr)
    dev_items = _build_split_items(dev_df, entities_by_file, dev_ocr)
    train_matched_rates = {
        f: round(sum(1 for it in train_items if it["matched"][f]) / len(train_items), 4)  # type: ignore[index]
        for f in REQUIRED_FIELDS
    }
    print(f"BIO alignment train matched rates: {train_matched_rates}", flush=True)

    _seed_everything(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_REPO, revision=MODEL_REVISION, use_fast=True, add_prefix_space=True
    )

    train_tensors = []
    train_truncated = 0
    for it in train_items:
        t, _, trunc = _encode_example(tokenizer, it["words"], it["boxes"], it["bio_tags"])  # type: ignore[arg-type]
        train_tensors.append(t)
        train_truncated += int(trunc)

    dev_truncated = 0
    for it in dev_items:
        _, _, trunc = _encode_example(tokenizer, it["words"], it["boxes"], None)  # type: ignore[arg-type]
        dev_truncated += int(trunc)
    print(
        f"Truncated >512 tokens: train={train_truncated}/501, dev={dev_truncated}/125", flush=True
    )

    rules_dev = _evaluate_rules_baseline(dev_items)
    print(f"Unchanged rules dev all_4_norm: {rules_dev['all_4_norm_rate']:.4f}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Training LiLT on device={device} (batch={args.batch_size}, accum={args.grad_accum})",
        flush=True,
    )

    model = LiltForTokenClassification.from_pretrained(
        MODEL_REPO,
        revision=MODEL_REVISION,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.gradient_checkpointing_enable()
    model.to(device)

    loader = DataLoader(
        _SroieLiltDataset(train_tensors),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    max_epochs = int(bars["max_epochs"])
    patience = int(bars["early_stopping_patience"])
    max_train_s = float(bars["max_finetune_minutes"]) * 60.0

    steps_per_epoch = max(1, (len(loader) + args.grad_accum - 1) // args.grad_accum)
    total_steps = steps_per_epoch * max_epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    save_dir = Path("data/processed/phase3b/lilt_sroie_best")
    save_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, object]] = []
    peak_vram_mb = 0.0
    t_start = time.perf_counter()

    if use_amp:
        torch.cuda.reset_peak_memory_stats()

    epochs_run = 0
    for epoch in range(1, max_epochs + 1):
        elapsed = time.perf_counter() - t_start
        if elapsed >= max_train_s:
            print(f"Reached {bars['max_finetune_minutes']} min cap; stopping.", flush=True)
            break
        epochs_run = epoch
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(**batch)
                loss = out.loss / args.grad_accum
            scaler.scale(loss).backward()
            running_loss += float(out.loss.detach().cpu())
            if step % args.grad_accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        if use_amp:
            peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated() / (1024**2))

        dev_metrics, _ = _evaluate_dev_model(model, tokenizer, dev_items, device)
        ent_f1 = float(dev_metrics["seqeval_entity_f1"])  # type: ignore[arg-type]
        avg_loss = running_loss / max(1, len(loader))
        ep_row = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "dev_seqeval_f1": ent_f1,
            "dev_all_4_norm_rate": dev_metrics["all_4_norm_rate"],
            "elapsed_s": round(time.perf_counter() - t_start, 1),
        }
        history.append(ep_row)
        print(json.dumps(ep_row), flush=True)

        if ent_f1 > best_f1 + 1e-6:
            best_f1 = ent_f1
            best_epoch = epoch
            epochs_no_improve = 0
            model.save_pretrained(save_dir, safe_serialization=True)
            tokenizer.save_pretrained(save_dir)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best_epoch={best_epoch}).", flush=True)
                break

    train_minutes = (time.perf_counter() - t_start) / 60.0
    model_size_mb = _folder_size_mb(save_dir)
    lilt_plus_ocr_mb = round(model_size_mb + 31.16, 2)

    # Free GPU memory, reload BEST checkpoint strictly on CPU for real end-to-end latency & scoring.
    del model, optimizer, scheduler, scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cpu_device = torch.device("cpu")
    cpu_model = LiltForTokenClassification.from_pretrained(save_dir)
    cpu_model.to(cpu_device)
    cpu_model.eval()
    # One warmup call on CPU
    _predict_receipt(cpu_model, tokenizer, dev_items[0]["words"], dev_items[0]["boxes"], cpu_device)  # type: ignore[arg-type]

    final_dev_metrics, lilt_cpu_lats = _evaluate_dev_model(
        cpu_model, tokenizer, dev_items, cpu_device
    )
    ocr_lats = [float(x) for x in dev_ocr["latencies_ms"]]
    paired_sum_lats = [o_ms + l_ms for o_ms, l_ms in zip(ocr_lats, lilt_cpu_lats, strict=True)]

    # Live paired end-to-end CPU benchmark on first 30 dev receipts (RapidOCR + LiLT back-to-back).
    get_rapidocr_engine(
        model_type=str(win["model_type"]),
        max_side=int(win["max_side"]),
        use_cls=bool(win["use_cls"]),
        warmup=True,
    )
    live_e2e_lats: list[float] = []
    for it in dev_items[:30]:
        fname = str(it["image_file"])
        with Image.open(train_dir / fname) as im:
            im.load()
            w, h = im.size
            t0 = time.perf_counter()
            lines, boxes, _, _ = run_rapidocr_engine(
                im,
                model_type=str(win["model_type"]),
                max_side=int(win["max_side"]),
                use_cls=bool(win["use_cls"]),
            )
            words, wboxes = lines_to_reading_order_words(lines, boxes or [], w, h)
            _predict_receipt(cpu_model, tokenizer, words, wboxes, cpu_device)
            live_e2e_lats.append((time.perf_counter() - t0) * 1000.0)

    def _lat_stats(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 1),
            "p50": round(float(np.percentile(arr, 50)), 1),
            "p95": round(float(np.percentile(arr, 95)), 1),
        }

    lat_summary = {
        "lilt_only_125": _lat_stats(lilt_cpu_lats),
        "ocr_cached_125": _lat_stats(ocr_lats),
        "paired_sum_e2e_125": _lat_stats(paired_sum_lats),
        "live_e2e_30": _lat_stats(live_e2e_lats),
    }

    # Check ALL locked bars (strict; NO loosening!).
    all4_gain_pts = (
        float(final_dev_metrics["all_4_norm_rate"]) - float(rules_dev["all_4_norm_rate"])
    ) * 100.0  # type: ignore[arg-type]
    field_deltas = {
        f: round(
            (
                float(final_dev_metrics["per_field"][f]["norm_rate"])
                - float(rules_dev["per_field"][f]["norm_rate"])
            )
            * 100.0,  # type: ignore[index]
            2,
        )
        for f in REQUIRED_FIELDS
    }
    worst_field = min(field_deltas, key=lambda f: field_deltas[f])
    worst_field_delta = field_deltas[worst_field]

    all_4_gain_pass = all4_gain_pts >= float(bars["min_all_4_normalized_correct_gain_pts"])
    single_field_pass = worst_field_delta >= -float(bars["max_single_field_normalized_drop_pts"])
    model_size_pass = model_size_mb <= float(bars["max_model_size_mb"])
    cpu_p95_pass = lat_summary["paired_sum_e2e_125"]["p95"] <= float(
        bars["max_end_to_end_cpu_p95_ms"]
    )
    train_time_pass = train_minutes <= float(bars["max_finetune_minutes"])
    all_pass = all(
        [all_4_gain_pass, single_field_pass, model_size_pass, cpu_p95_pass, train_time_pass]
    )

    report: dict[str, object] = {
        "phase": "3b_step2_lilt_dev",
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REVISION,
        "model_license": "MIT",
        "ocr_config": str(win["config_name"]),
        "train_count": len(train_items),
        "dev_count": len(dev_items),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "train_minutes": round(train_minutes, 2),
        "peak_gpu_vram_mb": round(peak_vram_mb, 1),
        "model_size_mb": model_size_mb,
        "lilt_plus_ocr_size_mb": lilt_plus_ocr_mb,
        "bio_alignment_stats": {
            "train_matched_rates": train_matched_rates,
            "train_truncated": train_truncated,
            "dev_truncated": dev_truncated,
        },
        "rules_baseline_dev": rules_dev,
        "lilt_dev": final_dev_metrics,
        "field_deltas_pts": field_deltas,
        "all_4_norm_gain_pts": round(all4_gain_pts, 2),
        "latency_cpu_ms": lat_summary,
        "bar_checks": {
            "all_4_gain_pass": all_4_gain_pass,
            "single_field_pass": single_field_pass,
            "worst_field": worst_field,
            "worst_field_delta_pts": worst_field_delta,
            "model_size_pass": model_size_pass,
            "cpu_p95_pass": cpu_p95_pass,
            "train_time_pass": train_time_pass,
        },
        "overall_verdict": "PASS" if all_pass else "FAIL_KEEP_RULES",
        "old_rules_dev_bias": str(cfg["honesty_notes"]["old_rules_dev_bias"]),
        "history": history,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }

    out_json = Path("reports/phase3b_lilt_dev.json")
    out_md = Path("reports/phase3b_lilt_dev.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_markdown(report, out_md)
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
