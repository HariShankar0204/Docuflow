"""Shadow replay comparison helpers comparing top predicted class only."""

from __future__ import annotations

import numpy as np
import pandas as pd


def summarize_shadow_replay(
    champion_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
    *,
    champion_version: str,
    candidate_version: str,
) -> dict[str, object]:
    """Compare champion vs candidate on identical `sample_id`s using top-class flips only.

    Confidence thresholds and temperature scaling were tuned for the champion only, so this
    summary intentionally does NOT evaluate threshold-based auto/review flips for the candidate.
    """
    required_cols = {"sample_id", "top_class", "top_score", "latency_ms"}
    for name, df in [("champion_df", champion_df), ("candidate_df", candidate_df)]:
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"{name} missing required columns: {sorted(missing)}")

    merged = champion_df.merge(
        candidate_df,
        on="sample_id",
        suffixes=("_champ", "_cand"),
        validate="one_to_one",
    )
    if len(merged) != len(champion_df) or len(merged) != len(candidate_df):
        raise ValueError(
            f"Shadow sample_id mismatch: champ={len(champion_df)}, "
            f"cand={len(candidate_df)}, merged={len(merged)}"
        )

    flips_mask = merged["top_class_champ"].astype(str) != merged["top_class_cand"].astype(str)
    n = len(merged)
    n_flips = int(flips_mask.sum())
    champ_counts = merged["top_class_champ"].astype(str).value_counts().to_dict()
    cand_counts = merged["top_class_cand"].astype(str).value_counts().to_dict()
    all_labels = sorted(set(champ_counts) | set(cand_counts))
    class_shift = {
        lbl: int(cand_counts.get(lbl, 0)) - int(champ_counts.get(lbl, 0)) for lbl in all_labels
    }

    def _lat_stats(s: pd.Series) -> dict[str, float]:
        arr = s.to_numpy(dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 2),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "max": round(float(np.max(arr)), 2),
        }

    # Optional accuracy when true `label` is supplied (val only; never golden/test).
    champ_acc = None
    cand_acc = None
    if "label_champ" in merged.columns:
        champ_acc = round(
            float(
                (merged["top_class_champ"].astype(str) == merged["label_champ"].astype(str)).mean()
            ),
            4,
        )
        cand_acc = round(
            float(
                (merged["top_class_cand"].astype(str) == merged["label_champ"].astype(str)).mean()
            ),
            4,
        )

    top_pairs = (
        merged.loc[flips_mask, ["top_class_champ", "top_class_cand"]]
        .value_counts()
        .head(10)
        .reset_index(name="count")
        .to_dict(orient="records")
    )
    return {
        "champion_version": champion_version,
        "candidate_version": candidate_version,
        "compare_mode": "top_class_only",
        "rows_compared": n,
        "top_class_agreement_rate": round(1.0 - (n_flips / n), 4) if n else 0.0,
        "top_class_flip_count": n_flips,
        "top_class_flip_rate": round(n_flips / n, 4) if n else 0.0,
        "champion_val_accuracy": champ_acc,
        "candidate_val_accuracy": cand_acc,
        "champion_confidence_summary": {
            "mean": round(float(merged["top_score_champ"].mean()), 4),
            "p50": round(float(merged["top_score_champ"].median()), 4),
        },
        "candidate_confidence_summary_uncalibrated": {
            "mean": round(float(merged["top_score_cand"].mean()), 4),
            "p50": round(float(merged["top_score_cand"].median()), 4),
        },
        "champion_latency_ms": _lat_stats(merged["latency_ms_champ"]),
        "candidate_latency_ms": _lat_stats(merged["latency_ms_cand"]),
        "predicted_class_count_delta_cand_minus_champ": class_shift,
        "top_10_flip_pairs": top_pairs,
    }
