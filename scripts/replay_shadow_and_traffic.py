"""Replay all 2,288 `val` images (+ 40 `sroie_train` receipts) against live kind champion
(populating Prometheus/Grafana metrics) and merge with candidate v3 shadow predictions.

Disclosure: NO real live traffic exists. `val` was used to choose champion v1, T=1.163965,
threshold=0.84, and always-review classes. Logs IDs/labels/scores/latency only (no images/OCR).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd

from docuflow.monitoring.shadow import summarize_shadow_replay
from docuflow.utils.config import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--extract-count", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    cfg5 = load_yaml(REPO_ROOT / "configs/phase5.yaml")
    cfg2 = load_yaml(REPO_ROOT / str(cfg5["phase2_config"]))
    data_cfg = load_yaml(REPO_ROOT / str(cfg2["data"]["data_config"]))
    data_root = REPO_ROOT / str(data_cfg["paths"]["raw_dir"])

    val_df = pd.read_csv(REPO_ROOT / "data/manifests/val.csv")
    assert len(val_df) == int(cfg5["shadow"]["expected_rows"])
    cand_df = pd.read_csv(REPO_ROOT / "data/processed/phase5/candidate_val_predictions.csv")

    headers = {"Connection": "close"}

    def _send_classify(row: tuple[str, str, str]) -> dict[str, object]:
        sid, label, rel_path = row
        img_bytes = (data_root / rel_path).read_bytes()
        t0 = time.perf_counter()
        with httpx.Client(timeout=args.timeout, headers=headers) as client:
            r = client.post(
                f"{args.base_url}/classify",
                files={"image": ("doc.png", img_bytes, "image/png")},
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        r.raise_for_status()
        body = r.json()
        return {
            "sample_id": sid,
            "label": label,
            "top_class": str(body["label"]),
            "top_score": float(body["confidence"]),
            "decision": str(body["decision"]),
            "review_reason": body.get("review_reason") or "auto",
            "quality_gate_rejected": int(bool(body.get("quality_flags"))),
            "model_version": str(body["model_version"]),
            "latency_ms": round(elapsed_ms, 2),
        }

    print(f"Replaying all {len(val_df)} val images to {args.base_url}/classify ...")
    t_start = time.perf_counter()
    items = [
        (str(r.sample_id), str(r.label), str(r.rel_path)) for r in val_df.itertuples(index=False)
    ]
    rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, res in enumerate(pool.map(_send_classify, items)):
            rows.append(res)
            if (i + 1) % 400 == 0:
                print(
                    f"  /classify progress: {i + 1}/{len(items)} "
                    f"({time.perf_counter() - t_start:.1f}s)"
                )
    total_cls_s = time.perf_counter() - t_start
    print(f"Completed {len(rows)} /classify requests in {total_cls_s:.1f}s.")

    champ_live_df = pd.DataFrame(rows)
    out_dir = REPO_ROOT / "data/processed/phase5"
    out_dir.mkdir(parents=True, exist_ok=True)
    champ_live_df.to_csv(out_dir / "champion_live_kind_val.csv", index=False)

    # Also replay a fixed batch of sroie_train receipts to populate /extract & OCR panels.
    sroie_imgs = sorted((REPO_ROOT / "data/raw/sroie_train").glob("*.jpg"))[: args.extract_count]
    if not sroie_imgs:
        sroie_imgs = sorted((REPO_ROOT / "data/raw/sroie_train").glob("*.png"))[
            : args.extract_count
        ]
    ext_ok = 0
    ext_qg_rej = 0
    print(f"Replaying {len(sroie_imgs)} sroie_train receipts to {args.base_url}/extract ...")
    with httpx.Client(timeout=args.timeout, headers=headers) as client:
        for p in sroie_imgs:
            mime = "image/jpeg" if p.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
            r = client.post(
                f"{args.base_url}/extract",
                files={"image": (p.name, p.read_bytes(), mime)},
            )
            r.raise_for_status()
            ext_ok += 1
            if r.json().get("quality_flags"):
                ext_qg_rej += 1
    print(f"Completed {ext_ok} /extract requests (quality_gate_rejected={ext_qg_rej}).")

    summary = summarize_shadow_replay(
        champ_live_df,
        cand_df,
        champion_version=str(champ_live_df["model_version"].iloc[0]),
        candidate_version=str(cfg5["candidate"]["version_label"]),
    )
    summary["replay_wall_time_seconds"] = round(total_cls_s, 2)
    summary["champion_live_quality_gate_rejected_count"] = int(
        champ_live_df["quality_gate_rejected"].sum()
    )
    summary["champion_live_review_counts"] = champ_live_df["review_reason"].value_counts().to_dict()
    summary["extract_replay_count"] = ext_ok
    summary["extract_replay_quality_gate_rejected_count"] = ext_qg_rej
    summary["disclosure"] = str(cfg5["shadow"]["disclosure_note"])
    summary["shadow_execution_note"] = (
        "Champion v1 ran live in kind (serving returned responses and populating Prometheus/"
        "Grafana). Candidate v3 (`effnetb0_stage_b_40ep`, 224px) was scored separately offline "
        "on the identical 2,288 `val` images to stay within the 7.6 GiB WSL memory budget; "
        "candidate latency is therefore batch CPU/GPU scoring, NOT single-request pod latency."
    )

    json_path = REPO_ROOT / "reports/phase5_shadow_replay.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    clat = summary["champion_latency_ms"]
    agree_pct = float(summary["top_class_agreement_rate"]) * 100.0
    flip_pct = float(summary["top_class_flip_rate"]) * 100.0
    md_lines = [
        "# Phase 5 Shadow Replay Report (All `val` — Top-Class Flips Only)",
        "",
        f"> **Disclosure:** {summary['disclosure']}",
        "",
        f"> **Execution note:** {summary['shadow_execution_note']}",
        "",
        "## Summary",
        "",
        f"- **Champion:** `{summary['champion_version']}` "
        "(`docuflow-api:m1`, `320px`, calibrated `T=1.163965`)",
        f"- **Candidate:** `{summary['candidate_version']}` "
        "(`docuflow-api:m3`, `224px`, uncalibrated `T=1.0`)",
        f"- **Rows compared:** `{summary['rows_compared']}` "
        f"(`val` replay wall time: `{total_cls_s:.1f} s`)",
        f"- **Top-class agreement rate:** **`{agree_pct:.2f}%`**",
        f"- **Top-class flip count:** **`{summary['top_class_flip_count']}`** (`{flip_pct:.2f}%`)",
        f"- **Champion `val` accuracy:** `{summary['champion_val_accuracy']:.4f}` | "
        f"**Candidate `val` accuracy:** `{summary['candidate_val_accuracy']:.4f}`",
        "- **Champion live quality-gate rejections:** "
        f"`{summary['champion_live_quality_gate_rejected_count']}`",
        "- **Champion live decision breakdown:** "
        f"`{json.dumps(summary['champion_live_review_counts'])}`",
        f"- **Champion live latency (`ms`):** "
        f"`p50={clat['p50']}`, `p95={clat['p95']}`, `max={clat['max']}`",
        f"- **`/extract` replay (`sroie_train`):** `{ext_ok}` requests "
        f"(`quality_gate_rejected={ext_qg_rej}`)",
        "",
        "## Top 10 Flip Pairs (`champion → candidate`)",
        "",
        "| Champion Class | Candidate Class | Count |",
        "|---|---|---:|",
    ]
    for p in summary["top_10_flip_pairs"]:
        md_lines.append(f"| `{p['top_class_champ']}` | `{p['top_class_cand']}` | {p['count']} |")
    md_lines.extend(
        [
            "",
            "Machine-readable output: [phase5_shadow_replay.json](phase5_shadow_replay.json)",
        ]
    )
    md_path = REPO_ROOT / "reports/phase5_shadow_replay.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved {json_path} and {md_path}")


if __name__ == "__main__":
    main()
