"""Golden-set release gate executed locally and in GitHub Actions CI.

Trust boundary (documented explicitly):
- CI does NOT have access to model weights or raw golden images.
- This script verifies `golden_csv_sha256` against `golden_lock.json` and live `golden.csv`,
  validates 800 unique sample IDs and valid labels, checks 64-char hex `model_sha256`, and
  recomputes macro-F1 and per-class F1 directly from `data/manifests/golden.csv`.
- Therefore CI trusts that the local scoring script genuinely generated the predictions using
  the claimed `model_sha256`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import f1_score

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_and_align(
    payload: dict[str, object],
    golden_df: pd.DataFrame,
    expected_golden_sha: str,
    valid_classes: set[str],
    label: str,
) -> tuple[list[str], list[str], list[str]]:
    errors: list[str] = []
    if str(payload.get("golden_csv_sha256", "")) != expected_golden_sha:
        errors.append(
            f"{label}: golden_csv_sha256 mismatch "
            f"(got {payload.get('golden_csv_sha256')}, expected {expected_golden_sha})"
        )
    model_sha = str(payload.get("model_sha256", ""))
    if not _SHA256_RE.fullmatch(model_sha):
        errors.append(f"{label}: invalid or missing model_sha256 ({model_sha!r})")

    preds = payload.get("predictions")
    if not isinstance(preds, list):
        errors.append(f"{label}: `predictions` must be a list")
        return [], [], errors

    seen: dict[str, str] = {}
    for row in preds:
        if not isinstance(row, dict) or "sample_id" not in row or "predicted_label" not in row:
            errors.append(f"{label}: malformed prediction entry")
            return [], [], errors
        sid = str(row["sample_id"])
        plabel = str(row["predicted_label"])
        if sid in seen:
            errors.append(f"{label}: duplicate sample_id {sid}")
            return [], [], errors
        if plabel not in valid_classes:
            errors.append(f"{label}: invalid predicted_label {plabel!r} for {sid}")
            return [], [], errors
        seen[sid] = plabel

    expected_ids = set(golden_df["sample_id"].astype(str).tolist())
    missing = expected_ids - set(seen.keys())
    extra = set(seen.keys()) - expected_ids
    if missing:
        errors.append(f"{label}: missing {len(missing)} golden sample_ids")
    if extra:
        errors.append(f"{label}: found {len(extra)} unexpected sample_ids")
    if errors:
        return [], [], errors

    y_true = golden_df["label"].astype(str).tolist()
    y_pred = [seen[sid] for sid in golden_df["sample_id"].astype(str).tolist()]
    return y_true, y_pred, errors


def evaluate_golden_gate(
    *,
    champion_path: Path,
    candidate_path: Path,
    golden_csv: Path,
    golden_lock: Path,
    gate_config: Path,
    data_config: Path,
) -> dict[str, object]:
    """Validate prediction hashes/IDs, recompute F1 from `golden.csv`, and apply gate rules."""
    gate_cfg = yaml.safe_load(gate_config.read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load(data_config.read_text(encoding="utf-8"))
    lock = json.loads(golden_lock.read_text(encoding="utf-8"))

    classes = list(data_cfg["dataset"]["classes"])
    valid_classes = set(classes)
    golden_df = pd.read_csv(golden_csv, dtype=str)
    actual_golden_sha = _file_sha256(golden_csv)
    failures: list[str] = []

    if actual_golden_sha != lock["golden_csv_sha256"]:
        failures.append(
            f"golden.csv SHA-256 mismatch vs golden_lock.json "
            f"({actual_golden_sha} != {lock['golden_csv_sha256']})"
        )

    min_total = int(gate_cfg["golden_set"]["min_total"])
    min_per_class = int(gate_cfg["golden_set"]["min_per_class"])
    if len(golden_df) < min_total:
        failures.append(f"golden set size {len(golden_df)} < min_total {min_total}")
    counts = golden_df["label"].value_counts().to_dict()
    for c in classes:
        if int(counts.get(c, 0)) < min_per_class:
            failures.append(f"class {c!r} count {counts.get(c, 0)} < {min_per_class}")

    champ_payload = json.loads(champion_path.read_text(encoding="utf-8"))
    cand_payload = json.loads(candidate_path.read_text(encoding="utf-8"))

    y_true_c, y_pred_champ, errs_champ = _validate_and_align(
        champ_payload, golden_df, actual_golden_sha, valid_classes, "champion"
    )
    y_true_k, y_pred_cand, errs_cand = _validate_and_align(
        cand_payload, golden_df, actual_golden_sha, valid_classes, "candidate"
    )
    failures.extend(errs_champ)
    failures.extend(errs_cand)

    if failures:
        return {
            "passed": False,
            "failures": failures,
            "trust_boundary": "CI validates hashes/IDs and recomputes F1; trusts local scoring.",
        }

    assert y_true_c == y_true_k
    champ_macro = float(f1_score(y_true_c, y_pred_champ, labels=classes, average="macro"))
    cand_macro = float(f1_score(y_true_c, y_pred_cand, labels=classes, average="macro"))
    champ_per_cls = f1_score(y_true_c, y_pred_champ, labels=classes, average=None)
    cand_per_cls = f1_score(y_true_c, y_pred_cand, labels=classes, average=None)

    min_macro_delta = float(gate_cfg["gate"]["min_macro_f1_delta"])
    max_cls_drop = float(gate_cfg["gate"]["max_per_class_drop"])
    max_lat_ms = gate_cfg["gate"].get("max_cpu_p95_latency_ms")

    macro_delta = cand_macro - champ_macro
    if macro_delta < min_macro_delta - 1e-12:
        failures.append(
            f"macro-F1 regression: candidate={cand_macro:.4f} < "
            f"champion={champ_macro:.4f} + {min_macro_delta:.4f} (delta={macro_delta:+.4f})"
        )

    per_class: dict[str, dict[str, float]] = {}
    worst_class = ""
    worst_delta = 1e9
    for cls, fc, fk in zip(classes, champ_per_cls, cand_per_cls, strict=True):
        delta = float(fk - fc)
        per_class[cls] = {
            "champion_f1": round(float(fc), 4),
            "candidate_f1": round(float(fk), 4),
            "delta": round(delta, 4),
        }
        if delta < worst_delta:
            worst_delta = delta
            worst_class = cls
        if delta < -max_cls_drop - 1e-12:
            failures.append(
                f"per-class F1 drop > {max_cls_drop:.2f} on {cls!r}: "
                f"champion={float(fc):.4f}, candidate={float(fk):.4f}, delta={delta:+.4f}"
            )

    cand_p95 = None
    lat_info = cand_payload.get("latency_ms")
    if isinstance(lat_info, dict) and lat_info.get("p95") is not None:
        cand_p95 = float(lat_info["p95"])
    if max_lat_ms is not None:
        if cand_p95 is None:
            failures.append("missing candidate latency_ms.p95 required by gate config")
        elif cand_p95 > float(max_lat_ms):
            failures.append(f"CPU p95 latency {cand_p95:.1f} ms > limit {float(max_lat_ms):.1f} ms")

    return {
        "passed": len(failures) == 0,
        "golden_csv_sha256": actual_golden_sha,
        "champion_version": champ_payload.get("model_version"),
        "champion_model_sha256": champ_payload.get("model_sha256"),
        "candidate_version": cand_payload.get("model_version"),
        "candidate_model_sha256": cand_payload.get("model_sha256"),
        "champion_macro_f1": round(champ_macro, 4),
        "candidate_macro_f1": round(cand_macro, 4),
        "macro_f1_delta": round(macro_delta, 4),
        "worst_class": worst_class,
        "worst_class_delta": round(worst_delta, 4),
        "min_macro_f1_delta_rule": min_macro_delta,
        "max_per_class_drop_rule": max_cls_drop,
        "max_cpu_p95_latency_ms_rule": max_lat_ms,
        "candidate_cpu_p95_latency_ms": cand_p95,
        "per_class": per_class,
        "failures": failures,
        "trust_boundary": (
            "CI verifies golden/model hashes and IDs and recomputes F1 from golden.csv, "
            "but trusts that the local script produced predictions from the claimed model_sha256."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Golden-set promotion gate check.")
    parser.add_argument(
        "--champion", type=Path, default=Path("reports/golden/champion_predictions.json")
    )
    parser.add_argument(
        "--candidate", type=Path, default=Path("reports/golden/candidate_predictions.json")
    )
    parser.add_argument("--golden-csv", type=Path, default=Path("data/manifests/golden.csv"))
    parser.add_argument("--golden-lock", type=Path, default=Path("data/manifests/golden_lock.json"))
    parser.add_argument("--gate-config", type=Path, default=Path("configs/gate.yaml"))
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args()

    result = evaluate_golden_gate(
        champion_path=args.champion,
        candidate_path=args.candidate,
        golden_csv=args.golden_csv,
        golden_lock=args.golden_lock,
        gate_config=args.gate_config,
        data_config=args.data_config,
    )
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
