"""Phase 3b Step 1b: bounded RapidOCR PP-OCRv6 speed/accuracy sweep on `dev` ONLY.

Grid (8 configs, no other tuning):
- model_type: `small`, `tiny`
- max_side: `2400`, `1600`
- use_cls: `True`, `False`

Pre-registered selection rule:
- Weighted mean exact-alnum substring presence must beat `tesseract_raw` by >= +5.0 pts
  (no "or 3 of 4 fields" route).
- CPU p95 latency must be strictly < 2,500 ms (leaving headroom for LiLT).
- Pick the most accurate config (highest weighted exact-alnum; tie-break lowest p95) meeting both.
- If none meet both, report that clearly and stop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

from docuflow.ocr.compare_ocr_dev import _evaluate_lines_on_dev
from docuflow.ocr.ocr_engines import get_rapidocr_engine, run_rapidocr_engine


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_speed_accuracy_winner(
    configs: dict[str, dict[str, object]],
    *,
    baseline_rate: float,
    min_gain_pts: float = 5.0,
    max_p95_ms: float = 2500.0,
) -> dict[str, object]:
    """Select highest-accuracy config with gain >= min_gain_pts and p95 < max_p95_ms."""
    evaluated: dict[str, dict[str, object]] = {}
    qualifying: list[tuple[float, float, str]] = []

    for cfg_name, summary in configs.items():
        rate = float(summary["weighted_exact_alnum_rate"])  # type: ignore[arg-type]
        lat = summary["latency_ms"]  # type: ignore[assignment]
        p95 = float(lat["p95"])  # type: ignore[index]
        gain_pts = round((rate - baseline_rate) * 100.0, 2)
        passes_acc = gain_pts >= min_gain_pts
        passes_lat = p95 < max_p95_ms
        passes_both = passes_acc and passes_lat
        evaluated[cfg_name] = {
            "weighted_exact_alnum_rate": round(rate, 4),
            "gain_vs_tesseract_raw_pts": gain_pts,
            "p95_ms": p95,
            "passes_accuracy_bar": passes_acc,
            "passes_latency_limit": passes_lat,
            "passes_both": passes_both,
        }
        if passes_both:
            qualifying.append((rate, -p95, cfg_name))

    if qualifying:
        qualifying.sort(reverse=True)
        winner = qualifying[0][2]
        return {
            "baseline_weighted_exact_alnum_rate": round(baseline_rate, 4),
            "min_gain_pts": min_gain_pts,
            "max_p95_ms_exclusive": max_p95_ms,
            "allow_three_of_four_route": False,
            "any_config_meets_both": True,
            "selected_config": winner,
            "candidates": evaluated,
        }

    return {
        "baseline_weighted_exact_alnum_rate": round(baseline_rate, 4),
        "min_gain_pts": min_gain_pts,
        "max_p95_ms_exclusive": max_p95_ms,
        "allow_three_of_four_route": False,
        "any_config_meets_both": False,
        "selected_config": None,
        "candidates": evaluated,
    }


def _model_file_sizes_mb() -> dict[str, float]:
    import rapidocr

    models_dir = Path(rapidocr.__file__).parent / "models"
    return {p.name: round(p.stat().st_size / 1e6, 2) for p in sorted(models_dir.glob("*.onnx"))}


def _run_or_load_config(
    cfg_name: str,
    model_type: str,
    max_side: int,
    use_cls: bool,
    images_dir: Path,
    dev_records: list[dict[str, str]],
    cache_path: Path,
    *,
    reuse_existing: bool,
) -> tuple[dict[str, list[str]], list[float], float, str]:
    if reuse_existing and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return (
            cached["lines_by_file"],
            [float(x) for x in cached["latencies_ms"]],
            float(cached.get("warmup_init_ms", cached.get("engine_init_ms", 0.0))),
            "reused_cache",
        )

    print(
        f"Running `{cfg_name}` (model={model_type}, max_side={max_side}, use_cls={use_cls})...",
        flush=True,
    )
    _, warmup_init_ms = get_rapidocr_engine(
        model_type=model_type,
        max_side=max_side,
        use_cls=use_cls,
        warmup=True,
    )
    lines_by_file: dict[str, list[str]] = {}
    boxes_by_file: dict[str, list[list[list[float]]]] = {}
    scores_by_file: dict[str, list[float]] = {}
    latencies_ms: list[float] = []

    for idx, rec in enumerate(dev_records, start=1):
        fname = rec["image_file"]
        with Image.open(images_dir / fname) as im:
            im.load()
            lines, boxes, scores, lat = run_rapidocr_engine(
                im,
                model_type=model_type,
                max_side=max_side,
                use_cls=use_cls,
            )
        lines_by_file[fname] = lines
        if boxes is not None:
            boxes_by_file[fname] = boxes
        if scores is not None:
            scores_by_file[fname] = scores
        latencies_ms.append(lat)
        if idx % 25 == 0 or idx == len(dev_records):
            print(f"  [{cfg_name}] {idx}/{len(dev_records)}", flush=True)

    payload = {
        "config": cfg_name,
        "model_type": model_type,
        "max_side": max_side,
        "use_cls": use_cls,
        "warmup_init_ms": round(warmup_init_ms, 1),
        "lines_by_file": lines_by_file,
        "boxes_by_file": boxes_by_file,
        "scores_by_file": scores_by_file,
        "latencies_ms": [round(x, 2) for x in latencies_ms],
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return lines_by_file, latencies_ms, warmup_init_ms, "fresh_run"


def _write_markdown(report: dict[str, object], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dec: dict[str, object] = report["winner_decision"]  # type: ignore[assignment]
    base: dict[str, object] = report["tesseract_raw_baseline"]  # type: ignore[assignment]
    configs: dict[str, dict[str, object]] = report["configs"]  # type: ignore[assignment]
    sizes: dict[str, float] = report["onnx_model_sizes_mb"]  # type: ignore[assignment]

    base_pf = base["per_field"]  # type: ignore[index]
    base_lat = base["latency_ms"]  # type: ignore[index]
    base_rc = base["unchanged_rules_context"]  # type: ignore[index]

    lines = [
        "# Phase 3b Step 1b — RapidOCR PP-OCRv6 Speed/Accuracy Sweep on `dev` (`125` Receipts)",
        "",
        f"- **Split:** `data/manifests/sroie_dev_split.csv` (`{report['dev_count']}` receipts; "
        f"SHA-256 `{report['dev_manifest_sha256']}`)",
        "- **Grid (no other tuning):** `PP-OCRv6` `small`/`tiny` × `max_side` `2400`/`1600` × "
        "`use_cls` `True`/`False` (ONNX Runtime CPU).",
        f"- **Selection rule:** `>= +{dec['min_gain_pts']:.1f} pts` over `tesseract_raw` on "
        "weighted exact-alnum substring presence (no 3-of-4 route) **AND** CPU "
        f"`p95 < {dec['max_p95_ms_exclusive']:.0f} ms`; pick highest weighted exact-alnum.",
        f"- **Result:** `any_config_meets_both = {dec['any_config_meets_both']}` | "
        f"selected = **`{dec['selected_config']}`**",
        f"- **Honesty note:** {report['old_rules_dev_bias']}",
        "- **Privacy:** Metrics only. Zero receipt images, zero receipt text, "
        "and zero `sroie_test` access.",
        "",
        "## Exact-Alnum Substring Presence & CPU Latency",
        "",
        "| Config | Source | `company` | `date` | `address` | `total` | Weighted Mean | "
        "Δ vs Raw | Norm Pres. | CPU p50 (ms) | CPU p95 (ms) | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| `tesseract_raw` (baseline) | `step1_cache` | "
        f"{base_pf['company']['exact_alnum_rate']:.2%} | "
        f"{base_pf['date']['exact_alnum_rate']:.2%} | "
        f"{base_pf['address']['exact_alnum_rate']:.2%} | "
        f"{base_pf['total']['exact_alnum_rate']:.2%} | "
        f"**{base['weighted_exact_alnum_rate']:.2%}** | +0.00 pts | "
        f"{base['weighted_normalized_presence_rate']:.2%} | "
        f"{base_lat['p50']:.1f} | {base_lat['p95']:.1f} | baseline |",
    ]
    for cfg_name in report["config_order"]:  # type: ignore[attr-defined]
        s = configs[cfg_name]
        pf = s["per_field"]  # type: ignore[index]
        lat = s["latency_ms"]  # type: ignore[index]
        ci = dec["candidates"][cfg_name]  # type: ignore[index]
        if cfg_name == dec["selected_config"]:
            status = "**WINNER**"
        elif ci["passes_both"]:
            status = "PASS (both)"
        elif not ci["passes_accuracy_bar"]:
            status = "FAIL (acc)"
        else:
            status = "FAIL (p95)"
        lines.append(
            f"| `{cfg_name}` | `{s['source']}` | "
            f"{pf['company']['exact_alnum_rate']:.2%} | "
            f"{pf['date']['exact_alnum_rate']:.2%} | "
            f"{pf['address']['exact_alnum_rate']:.2%} | "
            f"{pf['total']['exact_alnum_rate']:.2%} | "
            f"**{s['weighted_exact_alnum_rate']:.2%}** | "
            f"{ci['gain_vs_tesseract_raw_pts']:+.2f} pts | "
            f"{s['weighted_normalized_presence_rate']:.2%} | "
            f"{lat['p50']:.1f} | {lat['p95']:.1f} | {status} |"
        )

    lines.extend(
        [
            "",
            "## Unchanged `sroie-tesseract-rules-v1` Baseline on `dev` (Step 2 Context)",
            "",
            f"> {report['old_rules_dev_bias']}",
            "",
            "| Config | `company` (norm) | `date` (norm) | `address` (norm) | "
            "`total` (norm) | All-4 Found | All-4 Norm (of Found) | All-4 Norm (of All `dev`) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| `tesseract_raw` | "
            f"{base_pf['company']['unchanged_rules_norm_rate']:.2%} | "
            f"{base_pf['date']['unchanged_rules_norm_rate']:.2%} | "
            f"{base_pf['address']['unchanged_rules_norm_rate']:.2%} | "
            f"{base_pf['total']['unchanged_rules_norm_rate']:.2%} | "
            f"{base_rc['all_4_found_count']}/{base['total_receipts']} "
            f"({base_rc['all_4_found_rate']:.2%}) | "
            f"{base_rc['all_4_norm_of_found_count']}/{base_rc['all_4_found_count']} "
            f"({base_rc['all_4_norm_of_found_rate']:.2%}) | "
            f"{base_rc['all_4_norm_of_all_dev_rate']:.2%} |",
        ]
    )
    for cfg_name in report["config_order"]:  # type: ignore[attr-defined]
        s = configs[cfg_name]
        pf = s["per_field"]  # type: ignore[index]
        rc = s["unchanged_rules_context"]  # type: ignore[index]
        lines.append(
            f"| `{cfg_name}` | "
            f"{pf['company']['unchanged_rules_norm_rate']:.2%} | "
            f"{pf['date']['unchanged_rules_norm_rate']:.2%} | "
            f"{pf['address']['unchanged_rules_norm_rate']:.2%} | "
            f"{pf['total']['unchanged_rules_norm_rate']:.2%} | "
            f"{rc['all_4_found_count']}/{s['total_receipts']} ({rc['all_4_found_rate']:.2%}) | "
            f"{rc['all_4_norm_of_found_count']}/{rc['all_4_found_count']} "
            f"({rc['all_4_norm_of_found_rate']:.2%}) | "
            f"{rc['all_4_norm_of_all_dev_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## ONNX Model File Sizes (Apache-2.0)",
            "",
            *[f"- `{k}`: `{v:.2f} MB`" for k, v in sizes.items()],
            "",
            "*Step 1's `rapidocr_ppocr` (`small_2400_cls1`) cache was reused unchanged; "
            "the 7 other configs ran fresh with one synthetic warmup call before timing.*",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_sweep(config_path: Path) -> dict[str, object]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    split_cfg = cfg["sroie_split"]
    ocr_cfg = cfg["step1_ocr"]
    winner_cfg = ocr_cfg["winner_bar"]

    train_dir = Path(str(split_cfg["train_dir"]))
    if "sroie_test" in str(train_dir):
        raise ValueError("Refusing to run Step 1b sweep on sroie_test!")
    dev_manifest = Path(str(split_cfg["dev_manifest"]))
    dev_sha = _file_sha256(dev_manifest)
    if dev_sha != split_cfg["dev_manifest_sha256"]:
        raise ValueError("dev_manifest SHA-256 mismatch!")

    dev_files = set(pd.read_csv(dev_manifest, dtype=str)["image_file"].tolist())
    all_records: list[dict[str, str]] = json.loads(
        (train_dir / "entities.json").read_text(encoding="utf-8")
    )
    dev_records = sorted(
        [r for r in all_records if r["image_file"] in dev_files],
        key=lambda r: r["image_file"],
    )

    cache_dir = Path(str(ocr_cfg["cache_dir"]))
    raw_cache = json.loads((cache_dir / "dev_ocr_tesseract_raw.json").read_text(encoding="utf-8"))
    base_summary = _evaluate_lines_on_dev(
        dev_records,
        raw_cache["lines_by_file"],
        [float(x) for x in raw_cache["latencies_ms"]],
    )
    base_rate = float(base_summary["weighted_exact_alnum_rate"])  # type: ignore[arg-type]

    grid: list[tuple[str, str, int, bool, Path]] = []
    for model_type in ("small", "tiny"):
        for max_side in (2400, 1600):
            for use_cls in (True, False):
                cfg_name = f"ppocrv6_{model_type}_{max_side}_cls{int(use_cls)}"
                if model_type == "small" and max_side == 2400 and use_cls:
                    cpath = cache_dir / "dev_ocr_rapidocr_ppocr.json"
                else:
                    cpath = cache_dir / f"dev_ocr_{cfg_name}.json"
                grid.append((cfg_name, model_type, max_side, use_cls, cpath))

    summaries: dict[str, dict[str, object]] = {}
    config_order: list[str] = []
    for cfg_name, model_type, max_side, use_cls, cpath in grid:
        config_order.append(cfg_name)
        lines_by_file, latencies_ms, init_ms, source = _run_or_load_config(
            cfg_name,
            model_type,
            max_side,
            use_cls,
            train_dir,
            dev_records,
            cpath,
            reuse_existing=(cfg_name == "ppocrv6_small_2400_cls1"),
        )
        summary = _evaluate_lines_on_dev(dev_records, lines_by_file, latencies_ms)
        summary["model_type"] = model_type
        summary["max_side"] = max_side
        summary["use_cls"] = use_cls
        summary["warmup_init_ms"] = round(init_ms, 1)
        summary["source"] = "step1_cache" if source == "reused_cache" else source
        summaries[cfg_name] = summary
        lat = summary["latency_ms"]  # type: ignore[assignment]
        print(
            f"  => {cfg_name}: exact_alnum={summary['weighted_exact_alnum_rate']:.4f} "
            f"(Δ={((float(summary['weighted_exact_alnum_rate']) - base_rate) * 100):+.2f} pts), "
            f"p50={lat['p50']:.1f} ms, p95={lat['p95']:.1f} ms",
            flush=True,
        )

    winner_decision = select_speed_accuracy_winner(
        summaries,
        baseline_rate=base_rate,
        min_gain_pts=float(winner_cfg["min_gain_over_tesseract_raw_pts"]),
        max_p95_ms=float(winner_cfg["preferred_cpu_p95_ms"]),
    )
    sizes_mb = _model_file_sizes_mb()

    report: dict[str, object] = {
        "phase": "3b_step1b_rapidocr_speed_sweep",
        "split": "dev",
        "dev_count": len(dev_records),
        "dev_manifest_sha256": dev_sha,
        "config_order": config_order,
        "tesseract_raw_baseline": base_summary,
        "configs": summaries,
        "winner_decision": winner_decision,
        "onnx_model_sizes_mb": sizes_mb,
        "old_rules_dev_bias": str(cfg["honesty_notes"]["old_rules_dev_bias"]),
        "created_at_utc": datetime.now(UTC).isoformat(),
    }

    out_json = Path("reports/phase3b_ocr_speed_sweep_dev.json")
    out_md = Path("reports/phase3b_ocr_speed_sweep_dev.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_markdown(report, out_md)
    print(json.dumps(winner_decision, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3b Step 1b RapidOCR sweep on dev.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase3b.yaml"))
    args = parser.parse_args()
    run_sweep(args.config)


if __name__ == "__main__":
    main()
