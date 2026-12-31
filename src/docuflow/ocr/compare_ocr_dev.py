"""Phase 3b Step 1: compare OCR engines strictly on `sroie_dev_split.csv`.

Rules:
- Evaluates `dev` ONLY (verifies manifest SHA-256 and refuses `sroie_test` paths).
- Winner MUST beat `tesseract_raw` by >= +5.0 percentage points on support-weighted mean
  of exact-alnum substring presence across the 4 fields. No "or 3 of 4 fields" route.
- Never prints, logs, or commits extracted or ground-truth receipt text (metrics only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from docuflow.ocr.ocr_engines import get_rapidocr_engine, run_ocr_engine
from docuflow.ocr.receipt_rules import (
    _AMOUNT_RE,
    _DATE_PATTERNS,
    REQUIRED_FIELDS,
    _parse_date_candidate,
    extract_receipt_fields,
    fields_match,
    normalize_address,
    normalize_company,
    normalize_date,
    normalize_total,
)

_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]+")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _alnum(text: str) -> str:
    return _NON_ALNUM_RE.sub("", text.upper())


def exact_alnum_present(truth: str, lines: list[str]) -> bool:
    """True if alphanumeric-only uppercase `truth` appears inside concatenated OCR text."""
    needle = _alnum(truth)
    if not needle:
        return False
    haystack = _alnum(" ".join(lines))
    return needle in haystack


def _extract_all_iso_dates(lines: list[str]) -> set[str]:
    found: set[str] = set()
    for line in lines:
        for pat in _DATE_PATTERNS:
            for m in pat.finditer(line):
                iso = _parse_date_candidate(m.group(0))
                if iso is not None:
                    found.add(iso)
    return found


def _extract_all_amounts(lines: list[str]) -> set[str]:
    found: set[str] = set()
    blob = " ".join(lines)
    # Match both normal text and spaces around decimal points (consistent with receipt_rules).
    for candidate_blob in (blob, re.sub(r"\s*\.\s*", ".", blob)):
        for m in _AMOUNT_RE.finditer(candidate_blob):
            raw = m.group(1).replace(",", "").replace(" ", "")
            try:
                found.add(f"{float(raw):.2f}")
            except ValueError:
                continue
    return found


def normalized_field_present(
    field_name: str,
    truth: str,
    lines: list[str],
    *,
    iso_dates: set[str] | None = None,
    amounts: set[str] | None = None,
) -> bool:
    """Format-normalized presence check for secondary diagnostics."""
    if not truth.strip():
        return False
    full_text = " ".join(lines)
    if field_name == "company":
        needle = normalize_company(truth)
        return bool(needle) and needle in normalize_company(full_text)
    if field_name == "address":
        needle = normalize_address(truth)
        return bool(needle) and needle in normalize_address(full_text)
    if field_name == "date":
        target = normalize_date(truth)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", target):
            parsed = iso_dates if iso_dates is not None else _extract_all_iso_dates(lines)
            return target in parsed
        return exact_alnum_present(truth, lines)
    if field_name == "total":
        target = normalize_total(truth)
        parsed = amounts if amounts is not None else _extract_all_amounts(lines)
        return target in parsed
    raise ValueError(f"Unknown field name: {field_name!r}")


def select_ocr_winner(
    engine_summaries: dict[str, dict[str, object]],
    *,
    baseline_engine: str = "tesseract_raw",
    min_gain_pts: float = 5.0,
) -> dict[str, object]:
    """Apply the strict weighted-mean exact-alnum winner bar (no 3-of-4 route)."""
    base_rate = float(engine_summaries[baseline_engine]["weighted_exact_alnum_rate"])  # type: ignore[arg-type]
    best_alt_name: str | None = None
    best_alt_gain = -1e9
    candidates: dict[str, dict[str, object]] = {}

    for name, summary in engine_summaries.items():
        rate = float(summary["weighted_exact_alnum_rate"])  # type: ignore[arg-type]
        gain_pts = round((rate - base_rate) * 100.0, 2)
        passes = name != baseline_engine and gain_pts >= min_gain_pts
        candidates[name] = {
            "weighted_exact_alnum_rate": round(rate, 4),
            "gain_vs_tesseract_raw_pts": gain_pts,
            "passes_bar": passes,
        }
        if name != baseline_engine and gain_pts > best_alt_gain:
            best_alt_gain = gain_pts
            best_alt_name = name

    passing = [
        (name, float(info["gain_vs_tesseract_raw_pts"]))  # type: ignore[arg-type]
        for name, info in candidates.items()
        if info["passes_bar"]
    ]
    if passing:
        passing.sort(key=lambda x: x[1], reverse=True)
        winner = passing[0][0]
        bar_passed = True
    else:
        winner = baseline_engine
        bar_passed = False

    return {
        "baseline_engine": baseline_engine,
        "min_gain_pts": min_gain_pts,
        "allow_three_of_four_route": False,
        "best_alternative": best_alt_name,
        "best_alternative_gain_pts": round(best_alt_gain, 2) if best_alt_name else 0.0,
        "bar_passed": bar_passed,
        "selected_engine": winner,
        "candidates": candidates,
    }


def _evaluate_lines_on_dev(
    dev_records: list[dict[str, str]],
    lines_by_file: dict[str, list[str]],
    latencies_ms: list[float],
) -> dict[str, object]:
    counts = {
        f: {"support": 0, "exact_alnum": 0, "norm_pres": 0, "rule_norm": 0} for f in REQUIRED_FIELDS
    }
    rules_all4_found = 0
    rules_all4_norm = 0

    for rec in dev_records:
        fname = rec["image_file"]
        lines = lines_by_file[fname]
        iso_dates = _extract_all_iso_dates(lines)
        amounts = _extract_all_amounts(lines)

        rule_res = extract_receipt_fields(lines)
        field_map = {str(f["name"]): f for f in rule_res["fields"]}  # type: ignore[union-attr]
        all_rule_norm = True
        for f in REQUIRED_FIELDS:
            truth = rec[f]
            if not truth.strip():
                all_rule_norm = False
                continue
            counts[f]["support"] += 1
            if exact_alnum_present(truth, lines):
                counts[f]["exact_alnum"] += 1
            if normalized_field_present(f, truth, lines, iso_dates=iso_dates, amounts=amounts):
                counts[f]["norm_pres"] += 1
            pred = field_map[f]["value"]
            _, nm = fields_match(f, str(pred) if pred is not None else None, truth)
            if nm:
                counts[f]["rule_norm"] += 1
            else:
                all_rule_norm = False
        if rule_res["decision"] == "auto":
            rules_all4_found += 1
            if all_rule_norm:
                rules_all4_norm += 1

    per_field: dict[str, dict[str, float | int]] = {}
    tot_sup = 0
    tot_exact = 0
    tot_norm = 0
    for f in REQUIRED_FIELDS:
        c = counts[f]
        sup = c["support"]
        tot_sup += sup
        tot_exact += c["exact_alnum"]
        tot_norm += c["norm_pres"]
        per_field[f] = {
            "support": sup,
            "exact_alnum_hits": c["exact_alnum"],
            "exact_alnum_rate": round(c["exact_alnum"] / sup, 4) if sup else 0.0,
            "normalized_presence_hits": c["norm_pres"],
            "normalized_presence_rate": round(c["norm_pres"] / sup, 4) if sup else 0.0,
            "unchanged_rules_norm_hits": c["rule_norm"],
            "unchanged_rules_norm_rate": round(c["rule_norm"] / sup, 4) if sup else 0.0,
        }

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "total_receipts": len(dev_records),
        "total_field_support": tot_sup,
        "weighted_exact_alnum_hits": tot_exact,
        "weighted_exact_alnum_rate": round(tot_exact / tot_sup, 4) if tot_sup else 0.0,
        "weighted_normalized_presence_hits": tot_norm,
        "weighted_normalized_presence_rate": round(tot_norm / tot_sup, 4) if tot_sup else 0.0,
        "per_field": per_field,
        "unchanged_rules_context": {
            "all_4_found_count": rules_all4_found,
            "all_4_found_rate": round(rules_all4_found / len(dev_records), 4),
            "all_4_norm_of_found_count": rules_all4_norm,
            "all_4_norm_of_found_rate": round(rules_all4_norm / rules_all4_found, 4)
            if rules_all4_found
            else 0.0,
            "all_4_norm_of_all_dev_rate": round(rules_all4_norm / len(dev_records), 4),
        },
        "latency_ms": {
            "mean": round(float(np.mean(lat_arr)), 1),
            "p50": round(float(np.percentile(lat_arr, 50)), 1),
            "p95": round(float(np.percentile(lat_arr, 95)), 1),
        },
    }


def _load_or_run_engine(
    engine_name: str,
    images_dir: Path,
    dev_records: list[dict[str, str]],
    cache_path: Path,
    *,
    reuse_cache: bool,
    psm: int,
    max_side: int,
    lang: str,
) -> tuple[dict[str, list[str]], list[float], float]:
    if reuse_cache and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return (
            cached["lines_by_file"],
            [float(x) for x in cached["latencies_ms"]],
            float(cached.get("engine_init_ms", 0.0)),
        )

    engine_init_ms = 0.0
    if engine_name == "rapidocr_ppocr":
        _, engine_init_ms = get_rapidocr_engine(max_side=max_side)

    lines_by_file: dict[str, list[str]] = {}
    boxes_by_file: dict[str, list[list[list[float]]]] = {}
    scores_by_file: dict[str, list[float]] = {}
    latencies_ms: list[float] = []

    for idx, rec in enumerate(dev_records, start=1):
        fname = rec["image_file"]
        with Image.open(images_dir / fname) as im:
            im.load()
            lines, boxes, scores, lat = run_ocr_engine(
                engine_name,
                im,
                psm=psm,
                max_side=max_side,
                lang=lang,
            )
        lines_by_file[fname] = lines
        if boxes is not None:
            boxes_by_file[fname] = boxes
        if scores is not None:
            scores_by_file[fname] = scores
        latencies_ms.append(lat)
        if idx % 25 == 0 or idx == len(dev_records):
            print(f"  [{engine_name}] progress: {idx}/{len(dev_records)}")

    payload: dict[str, object] = {
        "engine": engine_name,
        "psm": psm if "tesseract" in engine_name else None,
        "max_side": max_side,
        "engine_init_ms": round(engine_init_ms, 1),
        "lines_by_file": lines_by_file,
        "latencies_ms": [round(x, 2) for x in latencies_ms],
    }
    if boxes_by_file:
        payload["boxes_by_file"] = boxes_by_file
    if scores_by_file:
        payload["scores_by_file"] = scores_by_file

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return lines_by_file, latencies_ms, engine_init_ms


def _write_markdown(report: dict[str, object], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    decision: dict[str, object] = report["winner_decision"]  # type: ignore[assignment]
    engines: dict[str, dict[str, object]] = report["engines"]  # type: ignore[assignment]
    pkgs: dict[str, dict[str, object]] = report["package_info"]  # type: ignore[assignment]

    lines = [
        "# Phase 3b Step 1 — OCR Comparison on `dev` (`125` Receipts)",
        "",
        f"- **Split:** `data/manifests/sroie_dev_split.csv` (`{report['dev_count']}` receipts; "
        f"SHA-256 `{report['dev_manifest_sha256']}`)",
        f"- **Pre-registered bar (strict, no 3-of-4 route):** "
        f"`>= +{decision['min_gain_pts']:.1f}` percentage points over `tesseract_raw` on "
        "support-weighted mean of **exact-alnum substring presence** across the 4 fields.",
        f"- **Result:** `bar_passed = {decision['bar_passed']}` | "
        f"best alternative = `{decision['best_alternative']}` "
        f"(`{decision['best_alternative_gain_pts']:+.2f} pts`) | "
        f"selected = **`{decision['selected_engine']}`**",
        f"- **Honesty note:** {report['old_rules_dev_bias']}",
        "- **Privacy:** Metrics only. Zero receipt images, zero receipt text, "
        "and zero `sroie_test` access.",
        "",
        "## Primary Metric — Exact-Alnum Substring Presence (Winner Bar)",
        "",
        "| Engine | `company` | `date` | `address` | `total` | Weighted Mean | "
        "Δ vs Raw | Bar (`>= +5.0 pts`) | CPU p50 (ms) | CPU p95 (ms) | Cold Init (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in report["engine_order"]:  # type: ignore[attr-defined]
        e = engines[name]
        pf = e["per_field"]  # type: ignore[index]
        c_info = decision["candidates"][name]  # type: ignore[index]
        lat = e["latency_ms"]  # type: ignore[index]
        bar_txt = (
            "baseline" if name == "tesseract_raw" else ("PASS" if c_info["passes_bar"] else "FAIL")
        )
        lines.append(
            f"| `{name}` | "
            f"{pf['company']['exact_alnum_rate']:.2%} | "
            f"{pf['date']['exact_alnum_rate']:.2%} | "
            f"{pf['address']['exact_alnum_rate']:.2%} | "
            f"{pf['total']['exact_alnum_rate']:.2%} | "
            f"**{e['weighted_exact_alnum_rate']:.2%}** | "
            f"{c_info['gain_vs_tesseract_raw_pts']:+.2f} pts | "
            f"{bar_txt} | "
            f"{lat['p50']:.1f} | {lat['p95']:.1f} | {e['engine_init_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Secondary Diagnostic — Normalized Presence",
            "",
            "*Definitions: `company`/`address` use case+whitespace(+comma/dot) normalized "
            "substring; `date` matches any ISO date parsed from OCR lines; `total` matches "
            "any 2-decimal amount parsed from OCR text.*",
            "",
            "| Engine | `company` | `date` | `address` | `total` | Weighted Mean |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name in report["engine_order"]:  # type: ignore[attr-defined]
        e = engines[name]
        pf = e["per_field"]  # type: ignore[index]
        lines.append(
            f"| `{name}` | "
            f"{pf['company']['normalized_presence_rate']:.2%} | "
            f"{pf['date']['normalized_presence_rate']:.2%} | "
            f"{pf['address']['normalized_presence_rate']:.2%} | "
            f"{pf['total']['normalized_presence_rate']:.2%} | "
            f"{e['weighted_normalized_presence_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## Informational Context — Unchanged `sroie-tesseract-rules-v1` on `dev`",
            "",
            f"> {report['old_rules_dev_bias']}",
            "",
            "| Engine | `company` (norm) | `date` (norm) | `address` (norm) | "
            "`total` (norm) | All-4 Found | All-4 Norm (of Found) | All-4 Norm (of All `dev`) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in report["engine_order"]:  # type: ignore[attr-defined]
        e = engines[name]
        pf = e["per_field"]  # type: ignore[index]
        rc = e["unchanged_rules_context"]  # type: ignore[index]
        lines.append(
            f"| `{name}` | "
            f"{pf['company']['unchanged_rules_norm_rate']:.2%} | "
            f"{pf['date']['unchanged_rules_norm_rate']:.2%} | "
            f"{pf['address']['unchanged_rules_norm_rate']:.2%} | "
            f"{pf['total']['unchanged_rules_norm_rate']:.2%} | "
            f"{rc['all_4_found_count']}/{e['total_receipts']} ({rc['all_4_found_rate']:.2%}) | "
            f"{rc['all_4_norm_of_found_count']}/{rc['all_4_found_count']} "
            f"({rc['all_4_norm_of_found_rate']:.2%}) | "
            f"{rc['all_4_norm_of_all_dev_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## Maintained Package & Licence Check (Verified on PyPI `"
            f"{report['packages_verified_utc']}`)",
            "",
            "| Package | Version | Uploaded | Licence | Notes |",
            "|---|---|---|---|---|",
            f"| `rapidocr` | `{pkgs['rapidocr']['version']}` | `{pkgs['rapidocr']['uploaded']}` | "
            f"{pkgs['rapidocr']['license']} | Bundled PP-OCRv6 small ONNX (`31.75 MB`, "
            "Apache-2.0); replaces superseded `rapidocr-onnxruntime==1.4.4` (`2025-01-17`). |",
            f"| `onnxruntime` | `{pkgs['onnxruntime']['version']}` | "
            f"`{pkgs['onnxruntime']['uploaded']}` | {pkgs['onnxruntime']['license']} | "
            "CPU execution provider. |",
            f"| `opencv-python-headless` | `{pkgs['opencv_python_headless']['version']}` | "
            f"`{pkgs['opencv_python_headless']['uploaded']}` | "
            f"{pkgs['opencv_python_headless']['license']} | "
            "Used for illumination normalization + Otsu cleanup. |",
            f"| `pytesseract` | `{pkgs['pytesseract']['version']}` | "
            f"`{pkgs['pytesseract']['uploaded']}` | {pkgs['pytesseract']['license']} | "
            f"Wraps system `{pkgs['pytesseract']['system_binary']}`. |",
            "",
            "*Latency preference: CPU `p95 <= 2,500 ms`. Isolated `.venv-3b` size is recorded "
            "separately and `requirements.txt` / `.venv` / CI remain unchanged.*",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_comparison(config_path: Path, *, reuse_cache: bool = False) -> dict[str, object]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    split_cfg = cfg["sroie_split"]
    ocr_cfg = cfg["step1_ocr"]
    winner_cfg = ocr_cfg["winner_bar"]

    train_dir = Path(str(split_cfg["train_dir"]))
    if "sroie_test" in str(train_dir):
        raise ValueError("Refusing to run Step 1 OCR comparison on sroie_test!")

    train_manifest = Path(str(split_cfg["train_manifest"]))
    dev_manifest = Path(str(split_cfg["dev_manifest"]))
    actual_train_sha = _file_sha256(train_manifest)
    actual_dev_sha = _file_sha256(dev_manifest)
    if actual_train_sha != split_cfg["train_manifest_sha256"]:
        raise ValueError("train_manifest SHA-256 mismatch against configs/phase3b.yaml")
    if actual_dev_sha != split_cfg["dev_manifest_sha256"]:
        raise ValueError("dev_manifest SHA-256 mismatch against configs/phase3b.yaml")

    dev_df = pd.read_csv(dev_manifest, dtype=str)
    dev_files = set(dev_df["image_file"].tolist())
    all_records: list[dict[str, str]] = json.loads(
        (train_dir / "entities.json").read_text(encoding="utf-8")
    )
    dev_records = sorted(
        [r for r in all_records if r["image_file"] in dev_files],
        key=lambda r: r["image_file"],
    )
    if len(dev_records) != int(split_cfg["dev_count"]):
        raise ValueError(f"Expected {split_cfg['dev_count']} dev records, got {len(dev_records)}")

    cache_dir = Path(str(ocr_cfg["cache_dir"]))
    psm = int(ocr_cfg["tesseract_psm"])
    max_side = int(ocr_cfg["max_side"])
    lang = str(ocr_cfg["tesseract_lang"])
    engine_order = [str(x) for x in ocr_cfg["engines"]]

    summaries: dict[str, dict[str, object]] = {}
    for engine_name in engine_order:
        print(f"Running OCR engine `{engine_name}` on dev ({len(dev_records)} receipts)...")
        cache_path = cache_dir / f"dev_ocr_{engine_name}.json"
        lines_by_file, latencies_ms, init_ms = _load_or_run_engine(
            engine_name,
            train_dir,
            dev_records,
            cache_path,
            reuse_cache=reuse_cache,
            psm=psm,
            max_side=max_side,
            lang=lang,
        )
        summary = _evaluate_lines_on_dev(dev_records, lines_by_file, latencies_ms)
        summary["engine_init_ms"] = round(init_ms, 1)
        summaries[engine_name] = summary

    winner_decision = select_ocr_winner(
        summaries,
        baseline_engine="tesseract_raw",
        min_gain_pts=float(winner_cfg["min_gain_over_tesseract_raw_pts"]),
    )

    report: dict[str, object] = {
        "phase": "3b_step1_ocr_comparison",
        "split": "dev",
        "dev_count": len(dev_records),
        "dev_manifest_sha256": actual_dev_sha,
        "engine_order": engine_order,
        "max_side": max_side,
        "tesseract_psm": psm,
        "preferred_cpu_p95_ms": float(winner_cfg["preferred_cpu_p95_ms"]),
        "winner_decision": winner_decision,
        "engines": summaries,
        "old_rules_dev_bias": str(cfg["honesty_notes"]["old_rules_dev_bias"]),
        "packages_verified_utc": str(ocr_cfg["packages_verified_utc"]),
        "package_info": ocr_cfg["packages"],
        "created_at_utc": datetime.now(UTC).isoformat(),
    }

    out_json = Path(str(cfg["paths"]["report_json"]))
    out_md = Path(str(cfg["paths"]["report_md"]))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_markdown(report, out_md)
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Phase 3b Step 1 OCR engines on dev.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase3b.yaml"))
    parser.add_argument("--reuse-cache", action="store_true")
    args = parser.parse_args()
    run_comparison(args.config, reuse_cache=args.reuse_cache)


if __name__ == "__main__":
    main()
