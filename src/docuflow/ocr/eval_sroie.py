"""Evaluate Tesseract OCR + rule-based receipt extraction on SROIE train or once on test.

Rules:
- Tune rules on `--split train` (626 receipts) ONLY.
- Run `--split test` (347 receipts) ONCE for the final field accuracy table.
- Never print, log, or commit ground-truth or extracted receipt text (metrics only!).
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from docuflow.data.quality import compute_extended_quality_stats, evaluate_quality_gate
from docuflow.ocr.receipt_rules import REQUIRED_FIELDS, extract_receipt_fields, fields_match
from docuflow.ocr.tesseract_ocr import run_ocr
from docuflow.utils.config import load_yaml


def _load_or_run_ocr(
    images_dir: Path,
    records: list[dict[str, str]],
    cache_path: Path | None,
    reuse_cache: bool,
    psm: int,
    max_side: int,
) -> tuple[dict[str, list[str]], list[float]]:
    if reuse_cache and cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached["lines_by_file"], [float(x) for x in cached["latencies_ms"]]

    lines_by_file: dict[str, list[str]] = {}
    latencies_ms: list[float] = []
    for idx, rec in enumerate(records, start=1):
        fname = rec["image_file"]
        with Image.open(images_dir / fname) as im:
            im.load()
            lines, lat = run_ocr(im, psm=psm, max_side=max_side)
        lines_by_file[fname] = lines
        latencies_ms.append(lat)
        if idx % 100 == 0 or idx == len(records):
            print(f"  OCR progress: {idx}/{len(records)}")

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "psm": psm,
                    "max_side": max_side,
                    "lines_by_file": lines_by_file,
                    "latencies_ms": latencies_ms,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return lines_by_file, latencies_ms


def _write_markdown(report: dict[str, object], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lat: dict[str, float] = report["ocr_latency_ms"]  # type: ignore[assignment]
    auto: dict[str, object] = report["auto_decision_summary"]  # type: ignore[assignment]
    qg: dict[str, object] = report["quality_gate_info"]  # type: ignore[assignment]
    lines = [
        f"# Phase 3 SROIE Receipt Extraction Report "
        f"(`{report['split']}` — `{report['ocr_rules_version']}`)",
        "",
        f"- **Dataset:** `{report['source_repo']}` @ `{report['revision']}` "
        f"(`{report['split']}` split, `{report['total_receipts']}` receipts)",
        f"- **OCR engine:** `tesseract` (`psm={report['psm']}`, `max_side={report['max_side']}`)",
        f"- **OCR latency (CPU):** p50 = `{lat['p50']:.1f} ms`, p95 = `{lat['p95']:.1f} ms`",
        f"- **Quality gate info (locked `conservative_p0.5_p99.5_blur75`):** "
        f"`{qg['flagged_count']}/{report['total_receipts']}` (`{qg['flagged_rate']:.2%}`) "
        f"flagged (`{qg['flag_counts']}`)",
        "- **Privacy:** Metrics only. Zero receipt images and zero receipt text are included.",
        "",
        "## Per-Field Extraction Accuracy",
        "",
        "| Field | Support | Found | Found Rate | Exact Match (All) | "
        "Norm Match (All) | Exact (When Found) | Norm (When Found) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for field in REQUIRED_FIELDS:
        fm = report["per_field"][field]  # type: ignore[index]
        lines.append(
            f"| `{field}` | {fm['support']} | {fm['found_count']} | {fm['found_rate']:.2%} | "
            f"{fm['exact_match_count']} ({fm['exact_match_rate']:.2%}) | "
            f"{fm['normalized_match_count']} ({fm['normalized_match_rate']:.2%}) | "
            f"{fm['exact_when_found_rate']:.2%} | {fm['normalized_when_found_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## `/extract` Auto-Decision Honesty Check (`found` != `correct`)",
            "",
            f"- **Auto-processed (all 4 fields `found=True`):** "
            f"`{auto['auto_count']}/{report['total_receipts']}` (`{auto['auto_rate']:.2%}`)",
            f"- **Auto results fully exact-correct (all 4 exact):** "
            f"`{auto['auto_all_4_exact_count']}/{auto['auto_count']}` "
            f"(`{auto['auto_all_4_exact_rate']:.2%}`)",
            f"- **Auto results fully normalized-correct (all 4 norm):** "
            f"`{auto['auto_all_4_normalized_count']}/{auto['auto_count']}` "
            f"(`{auto['auto_all_4_normalized_rate']:.2%}`)",
            f"- **End-to-end auto (passes quality gate AND all 4 found):** "
            f"`{auto['auto_with_gate_count']}/{report['total_receipts']}` "
            f"(`{auto['auto_with_gate_rate']:.2%}`), fully normalized-correct: "
            f"`{auto['auto_with_gate_all_4_norm_count']}/{auto['auto_with_gate_count']}` "
            f"(`{auto['auto_with_gate_all_4_norm_rate']:.2%}`)",
            "",
            "*`/extract` is for receipt images only (separate from `/classify`). "
            "Rules were tuned strictly on `sroie_train`.*",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_eval(
    phase3_config: str | Path,
    split: str,
    *,
    reuse_ocr: bool = False,
    psm: int = 6,
    max_side: int = 2400,
) -> dict[str, object]:
    cfg3 = load_yaml(phase3_config)
    s_cfg = cfg3["sroie_extraction"]
    qg_cfg = cfg3["quality_gate"]

    if split == "train":
        images_dir = Path(str(s_cfg["train_dir"]))
        entities_path = images_dir / "entities.json"
        cache_path = Path("data/processed/phase3/sroie_train_ocr.json")
        out_json = Path(str(cfg3["paths"]["reports_dir"])) / "phase3_sroie_train_metrics.json"
        out_md = None
    elif split == "test":
        images_dir = Path(str(s_cfg["test_images_dir"]))
        entities_path = Path(str(s_cfg["test_labels_dir"])) / "entities.json"
        cache_path = Path("data/processed/phase3/sroie_test_ocr.json")
        out_json = Path(str(cfg3["paths"]["reports_dir"])) / "phase3_sroie_extraction.json"
        out_md = Path(str(cfg3["paths"]["reports_dir"])) / "phase3_sroie_extraction.md"
    else:
        raise ValueError(f"Unsupported split: {split!r}")

    records: list[dict[str, str]] = json.loads(entities_path.read_text(encoding="utf-8"))
    print(
        f"Evaluating SROIE split={split} ({len(records)} receipts, "
        f"psm={psm}, max_side={max_side})..."
    )
    lines_by_file, latencies_ms = _load_or_run_ocr(
        images_dir, records, cache_path, reuse_cache=reuse_ocr, psm=psm, max_side=max_side
    )

    per_field_counts = {
        f: {"support": 0, "found": 0, "exact": 0, "norm": 0} for f in REQUIRED_FIELDS
    }
    auto_count = 0
    auto_all_exact = 0
    auto_all_norm = 0
    gate_flagged_count = 0
    gate_flag_counts: dict[str, int] = {}
    auto_with_gate_count = 0
    auto_with_gate_all_norm = 0

    for rec in records:
        fname = rec["image_file"]
        with Image.open(images_dir / fname) as im:
            im.load()
            flags = evaluate_quality_gate(compute_extended_quality_stats(im), qg_cfg)
        gate_ok = len(flags) == 0
        if not gate_ok:
            gate_flagged_count += 1
            for fl in flags:
                gate_flag_counts[fl] = gate_flag_counts.get(fl, 0) + 1

        res = extract_receipt_fields(lines_by_file[fname])
        field_map = {str(f["name"]): f for f in res["fields"]}  # type: ignore[union-attr]
        all_exact_ok = True
        all_norm_ok = True
        for f in REQUIRED_FIELDS:
            truth = rec[f]
            if not truth.strip():
                all_exact_ok = False
                all_norm_ok = False
                continue
            per_field_counts[f]["support"] += 1
            pred = field_map[f]["value"]
            found = bool(field_map[f]["found"])
            if found:
                per_field_counts[f]["found"] += 1
            ex, nm = fields_match(f, str(pred) if pred is not None else None, truth)
            if ex:
                per_field_counts[f]["exact"] += 1
            if nm:
                per_field_counts[f]["norm"] += 1
            if not ex:
                all_exact_ok = False
            if not nm:
                all_norm_ok = False

        if res["decision"] == "auto":
            auto_count += 1
            if all_exact_ok:
                auto_all_exact += 1
            if all_norm_ok:
                auto_all_norm += 1
            if gate_ok:
                auto_with_gate_count += 1
                if all_norm_ok:
                    auto_with_gate_all_norm += 1

    total = len(records)
    per_field: dict[str, dict[str, float | int]] = {}
    for f in REQUIRED_FIELDS:
        c = per_field_counts[f]
        sup = c["support"]
        fnd = c["found"]
        per_field[f] = {
            "support": sup,
            "found_count": fnd,
            "found_rate": round(fnd / sup, 4) if sup else 0.0,
            "exact_match_count": c["exact"],
            "exact_match_rate": round(c["exact"] / sup, 4) if sup else 0.0,
            "normalized_match_count": c["norm"],
            "normalized_match_rate": round(c["norm"] / sup, 4) if sup else 0.0,
            "exact_when_found_rate": round(c["exact"] / fnd, 4) if fnd else 0.0,
            "normalized_when_found_rate": round(c["norm"] / fnd, 4) if fnd else 0.0,
        }

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    report: dict[str, object] = {
        "split": split,
        "source_repo": str(s_cfg["source_repo"]),
        "revision": str(s_cfg["revision"]),
        "ocr_rules_version": str(cfg3["serving"]["ocr_rules_version"]),
        "psm": psm,
        "max_side": max_side,
        "total_receipts": total,
        "per_field": per_field,
        "auto_decision_summary": {
            "auto_count": auto_count,
            "auto_rate": round(auto_count / total, 4) if total else 0.0,
            "auto_all_4_exact_count": auto_all_exact,
            "auto_all_4_exact_rate": round(auto_all_exact / auto_count, 4) if auto_count else 0.0,
            "auto_all_4_normalized_count": auto_all_norm,
            "auto_all_4_normalized_rate": round(auto_all_norm / auto_count, 4)
            if auto_count
            else 0.0,
            "auto_with_gate_count": auto_with_gate_count,
            "auto_with_gate_rate": round(auto_with_gate_count / total, 4) if total else 0.0,
            "auto_with_gate_all_4_norm_count": auto_with_gate_all_norm,
            "auto_with_gate_all_4_norm_rate": round(
                auto_with_gate_all_norm / auto_with_gate_count, 4
            )
            if auto_with_gate_count
            else 0.0,
        },
        "quality_gate_info": {
            "flagged_count": gate_flagged_count,
            "flagged_rate": round(gate_flagged_count / total, 4) if total else 0.0,
            "flag_counts": gate_flag_counts,
        },
        "ocr_latency_ms": {
            "mean": round(float(np.mean(lat_arr)), 1),
            "p50": round(float(np.percentile(lat_arr, 50)), 1),
            "p95": round(float(np.percentile(lat_arr, 95)), 1),
        },
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if out_md is not None:
        _write_markdown(report, out_md)
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SROIE receipt extraction.")
    parser.add_argument("--config", default="configs/phase3.yaml")
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--reuse-ocr", action="store_true")
    parser.add_argument("--psm", type=int, default=6)
    parser.add_argument("--max-side", type=int, default=2400)
    args = parser.parse_args()
    run_eval(
        args.config,
        split=args.split,
        reuse_ocr=args.reuse_ocr,
        psm=args.psm,
        max_side=args.max_side,
    )


if __name__ == "__main__":
    main()
