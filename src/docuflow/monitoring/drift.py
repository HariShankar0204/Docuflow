"""Drift-split, deterministic damage transforms, and locked alert-rule helpers.

Kept TensorFlow- and Evidently-free so unit tests run directly in lightweight CI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

FORBIDDEN_DRIFT_SPLITS: frozenset[str] = frozenset({"test", "golden"})


def split_val_deterministic(
    val_df: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `val` into two disjoint, stratified 50/50 halves using a fixed seed.

    Forbids `test` or `golden` rows so holdout sets never leak into drift reference or checks.
    """
    if "split" in val_df.columns:
        bad = set(val_df["split"].astype(str).str.lower().unique()) & FORBIDDEN_DRIFT_SPLITS
        if bad:
            raise ValueError(f"Forbidden split(s) found in drift input: {sorted(bad)}")
    if val_df.empty:
        raise ValueError("val_df must be non-empty.")

    rng = np.random.default_rng(seed)
    ref_indices: list[int] = []
    check_indices: list[int] = []
    flip_odd = False
    for label in sorted(val_df["label"].astype(str).unique()):
        idx = val_df.index[val_df["label"].astype(str) == label].to_numpy(copy=True)
        rng.shuffle(idx)
        n = len(idx)
        half = n // 2
        if n % 2 == 1:
            # Alternate odd remainder across classes so total split is exact 50/50.
            cut = half + (1 if not flip_odd else 0)
            flip_odd = not flip_odd
        else:
            cut = half
        ref_indices.extend(int(i) for i in idx[:cut])
        check_indices.extend(int(i) for i in idx[cut:])

    ref_df = val_df.loc[sorted(ref_indices)].reset_index(drop=True)
    check_df = val_df.loc[sorted(check_indices)].reset_index(drop=True)
    return ref_df, check_df


def apply_damage(
    img: Image.Image,
    damage_type: str,
    param: float,
    *,
    seed: int = 42,
    index: int = 0,
) -> Image.Image:
    """Apply a deterministic grayscale scan degradation for drift sensitivity testing."""
    gray = img if img.mode == "L" else img.convert("L")
    if damage_type == "gaussian_blur":
        return gray.filter(ImageFilter.GaussianBlur(radius=float(param)))
    if damage_type == "darken":
        arr = np.asarray(gray, dtype=np.float32) * float(param)
        return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="L")
    if damage_type == "gaussian_noise":
        rng = np.random.default_rng(seed + int(index))
        arr = np.asarray(gray, dtype=np.float32)
        noise = rng.normal(loc=0.0, scale=float(param), size=arr.shape).astype(np.float32)
        return Image.fromarray(np.clip(arr + noise, 0.0, 255.0).astype(np.uint8), mode="L")
    if damage_type == "rotation":
        angle = float(param) if (int(index) % 2 == 0) else -float(param)
        return gray.rotate(
            angle,
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=255,
        )
    raise ValueError(f"Unsupported damage_type: {damage_type!r}")


def evaluate_drift_alert(
    *,
    image_drift_share: float,
    image_drift_share_threshold: float,
    confidence_drift_score: float,
    pred_label_drift_score: float,
    column_drift_threshold: float,
    quality_gate_reject_rate: float,
    quality_gate_reject_threshold: float,
) -> dict[str, bool]:
    """Evaluate the locked Phase 5 drift alert rule (no post-hoc threshold tuning)."""
    image_alert = float(image_drift_share) >= float(image_drift_share_threshold)
    confidence_alert = float(confidence_drift_score) >= float(column_drift_threshold)
    pred_label_alert = float(pred_label_drift_score) >= float(column_drift_threshold)
    quality_gate_alert = float(quality_gate_reject_rate) > float(quality_gate_reject_threshold)
    return {
        "image_dataset_alert": image_alert,
        "confidence_drift_alert": confidence_alert,
        "pred_label_drift_alert": pred_label_alert,
        "quality_gate_reject_alert": quality_gate_alert,
        "overall_alert": (
            image_alert or confidence_alert or pred_label_alert or quality_gate_alert
        ),
    }
