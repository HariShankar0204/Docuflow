"""Dataset inventory, exact/perceptual duplicate audit, and review contact sheets.

Audit mode NEVER deletes raw images or auto-excludes perceptual matches.
Review the generated contact sheets under reports/review/ and list approved
sample_ids in data/manifests/approved_exclusions.csv before splitting.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from docuflow.data.constants import class_slug
from docuflow.data.preprocessing import (
    SUPPORTED_IMAGE_SUFFIXES,
    compute_phash_hex,
    compute_quality_stats,
    compute_sha256,
    load_grayscale_image,
)
from docuflow.utils.config import load_yaml

INVENTORY_COLUMNS = [
    "sample_id",
    "rel_path",
    "label",
    "width",
    "height",
    "brightness_mean",
    "brightness_std",
    "blur_laplacian_var",
    "sha256",
    "phash",
    "is_corrupt",
    "error_type",
]

CANDIDATE_COLUMNS = [
    "sample_a",
    "label_a",
    "sample_b",
    "label_b",
    "match_type",
    "hamming_distance",
]

EXCLUSION_COLUMNS = ["sample_id", "reason"]

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _ensure_template_csv(path: Path, columns: list[str]) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=columns).to_csv(path, index=False)


def build_raw_inventory(raw_dir: Path, classes: list[str], phash_size: int = 8) -> pd.DataFrame:
    """Scan class folders under raw_dir and build an image inventory DataFrame."""
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {raw_dir}. "
            "Run scripts/colab_download_rvl_cdip.py first and place the subset there."
        )

    rows: list[dict[str, object]] = []
    for label in classes:
        class_dir = raw_dir / label
        if not class_dir.exists():
            continue
        slug = class_slug(label)
        files = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        )
        for path in files:
            sample_id = f"{slug}__{path.stem}"
            rel_path = path.relative_to(raw_dir).as_posix()
            try:
                sha = compute_sha256(path)
                img = load_grayscale_image(path)
                stats = compute_quality_stats(img)
                phash = compute_phash_hex(img, hash_size=phash_size)
                rows.append(
                    {
                        "sample_id": sample_id,
                        "rel_path": rel_path,
                        "label": label,
                        "width": stats["width"],
                        "height": stats["height"],
                        "brightness_mean": round(float(stats["brightness_mean"]), 4),
                        "brightness_std": round(float(stats["brightness_std"]), 4),
                        "blur_laplacian_var": round(float(stats["blur_laplacian_var"]), 4),
                        "sha256": sha,
                        "phash": phash,
                        "is_corrupt": False,
                        "error_type": "",
                    }
                )
            except Exception as exc:  # noqa: BLE001 — record corrupt files without aborting scan
                rows.append(
                    {
                        "sample_id": sample_id,
                        "rel_path": rel_path,
                        "label": label,
                        "width": 0,
                        "height": 0,
                        "brightness_mean": 0.0,
                        "brightness_std": 0.0,
                        "blur_laplacian_var": 0.0,
                        "sha256": "",
                        "phash": "",
                        "is_corrupt": True,
                        "error_type": type(exc).__name__,
                    }
                )

    if not rows:
        raise ValueError(f"No supported image files found under {raw_dir}.")
    return pd.DataFrame(rows, columns=INVENTORY_COLUMNS)


def _hamming_matrix_chunk(chunk: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Compute pairwise Hamming distances between uint64 hash arrays."""
    xor = np.bitwise_xor(chunk[:, None], targets[None, :])
    xor_bytes = xor.view(np.uint8).reshape(chunk.shape[0], targets.shape[0], 8)
    return _POPCOUNT_LUT[xor_bytes].sum(axis=2, dtype=np.uint8)


def find_duplicate_candidates(
    inventory_df: pd.DataFrame,
    phash_size: int = 8,
    max_distance: int = 6,
    chunk_size: int = 512,
) -> pd.DataFrame:
    """Identify exact SHA-256 duplicates and pHash near-duplicate candidate pairs."""
    if phash_size != 8:
        raise ValueError("Vectorized uint64 Hamming search currently supports phash_size=8 only.")

    valid = inventory_df.loc[~inventory_df["is_corrupt"].astype(bool)].reset_index(drop=True)
    if len(valid) < 2:
        return pd.DataFrame(columns=CANDIDATE_COLUMNS)

    exact_pairs: set[tuple[str, str]] = set()
    rows: list[dict[str, object]] = []

    # 1. Exact byte duplicates via SHA-256
    for _, grp in valid.groupby("sha256", sort=False):
        if len(grp) < 2:
            continue
        items = grp[["sample_id", "label"]].sort_values("sample_id").to_records(index=False)
        for a, b in combinations(items, 2):
            pair = (str(a.sample_id), str(b.sample_id))
            exact_pairs.add(pair)
            rows.append(
                {
                    "sample_a": pair[0],
                    "label_a": str(a.label),
                    "sample_b": pair[1],
                    "label_b": str(b.label),
                    "match_type": "exact_sha256",
                    "hamming_distance": 0,
                }
            )

    # 2. Perceptual near-duplicates via 64-bit pHash XOR + popcount
    sample_ids = valid["sample_id"].astype(str).to_numpy()
    labels = valid["label"].astype(str).to_numpy()
    hashes = np.array([int(h, 16) for h in valid["phash"].astype(str)], dtype=np.uint64)

    n = len(valid)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dists = _hamming_matrix_chunk(hashes[start:end], hashes[start:])
        local_i, local_j = np.where(dists <= max_distance)
        for li, lj in zip(local_i.tolist(), local_j.tolist(), strict=True):
            i = start + li
            j = start + lj
            if j <= i:
                continue
            sa, sb = sample_ids[i], sample_ids[j]
            la, lb = labels[i], labels[j]
            if sb < sa:
                sa, sb = sb, sa
                la, lb = lb, la
            if (sa, sb) in exact_pairs:
                continue
            rows.append(
                {
                    "sample_a": sa,
                    "label_a": la,
                    "sample_b": sb,
                    "label_b": lb,
                    "match_type": "phash",
                    "hamming_distance": int(dists[li, lj]),
                }
            )

    if not rows:
        return pd.DataFrame(columns=CANDIDATE_COLUMNS)
    df = pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)
    return df.sort_values(
        ["hamming_distance", "match_type", "sample_a", "sample_b"], kind="stable"
    ).reset_index(drop=True)


def _bucket_name(match_type: str, distance: int) -> str:
    if match_type == "exact_sha256":
        return "exact_sha256"
    if distance == 0:
        return "phash_dist_0"
    if distance <= 2:
        return "phash_dist_1_2"
    if distance <= 4:
        return "phash_dist_3_4"
    return "phash_dist_5_plus"


def save_duplicate_contact_sheets(
    candidates_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    raw_dir: Path,
    review_dir: Path,
    samples_per_bucket: int = 20,
    thumb_size: int = 160,
) -> list[Path]:
    """Save local gitignored contact sheets of sample duplicate pairs for manual inspection."""
    review_dir.mkdir(parents=True, exist_ok=True)
    if candidates_df.empty:
        return []

    path_map = dict(
        zip(
            inventory_df["sample_id"].astype(str),
            inventory_df["rel_path"].astype(str),
            strict=True,
        )
    )

    df = candidates_df.copy()
    df["bucket"] = [
        _bucket_name(str(mt), int(d))
        for mt, d in zip(df["match_type"], df["hamming_distance"], strict=True)
    ]

    written: list[Path] = []
    for bucket, grp in df.groupby("bucket", sort=True):
        subset = grp.head(samples_per_bucket).reset_index(drop=True)
        n_rows = len(subset)
        fig, axes = plt.subplots(n_rows, 2, figsize=(6.5, 2.2 * n_rows), squeeze=False)
        fig.suptitle(f"Duplicate candidates: {bucket} (showing {n_rows} of {len(grp)})", y=0.998)
        for r, row in subset.iterrows():
            for col_idx, side in enumerate(("a", "b")):
                sid = str(row[f"sample_{side}"])
                lbl = str(row[f"label_{side}"])
                img_path = raw_dir / path_map[sid]
                img = load_grayscale_image(img_path)
                img.thumbnail((thumb_size, thumb_size), Image.Resampling.BILINEAR)
                ax = axes[r, col_idx]
                ax.imshow(np.asarray(img), cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"{sid}\n{lbl} (d={int(row['hamming_distance'])})", fontsize=8)
                ax.axis("off")
        fig.tight_layout(rect=(0, 0, 1, 0.99))
        out_path = review_dir / f"dup_{bucket}.png"
        fig.savefig(out_path, dpi=110)
        plt.close(fig)
        written.append(out_path)
    return written


def run_audit(
    config_path: str | Path, skip_sheets: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run inventory scan, duplicate candidate audit, and contact sheet generation."""
    cfg = load_yaml(config_path)
    raw_dir = Path(cfg["paths"]["raw_dir"])
    classes = list(cfg["dataset"]["classes"])
    phash_size = int(cfg["dedup"]["phash_size"])
    max_distance = int(cfg["dedup"]["phash_max_distance"])
    samples_per_bucket = int(cfg["dedup"]["samples_per_bucket"])

    inventory_path = Path(cfg["paths"]["raw_inventory"])
    candidates_path = Path(cfg["paths"]["duplicate_candidates"])
    exclusions_path = Path(cfg["paths"]["approved_exclusions"])
    review_dir = Path(cfg["paths"]["review_dir"])

    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_template_csv(exclusions_path, EXCLUSION_COLUMNS)

    inventory_df = build_raw_inventory(raw_dir, classes, phash_size=phash_size)
    inventory_df.to_csv(inventory_path, index=False)

    candidates_df = find_duplicate_candidates(
        inventory_df, phash_size=phash_size, max_distance=max_distance
    )
    candidates_df.to_csv(candidates_path, index=False)

    sheets: list[Path] = []
    if not skip_sheets and not candidates_df.empty:
        sheets = save_duplicate_contact_sheets(
            candidates_df,
            inventory_df,
            raw_dir=raw_dir,
            review_dir=review_dir,
            samples_per_bucket=samples_per_bucket,
        )

    n_corrupt = int(inventory_df["is_corrupt"].sum())
    n_exact = int((candidates_df["match_type"] == "exact_sha256").sum())
    n_phash = int((candidates_df["match_type"] == "phash").sum())
    print(
        f"Inventory saved: {len(inventory_df)} files ({n_corrupt} corrupt). "
        f"Candidates: {n_exact} exact_sha256 pairs, {n_phash} phash pairs (<= {max_distance})."
    )
    if sheets:
        print(f"Review contact sheets saved locally (gitignored): {[str(p) for p in sheets]}")
    print(
        f"No files were removed. Add approved sample_ids to {exclusions_path} before running split."
    )
    return inventory_df, candidates_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit raw images and duplicate candidates.")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data YAML config.")
    parser.add_argument(
        "--skip-sheets", action="store_true", help="Skip generating local contact sheets."
    )
    args = parser.parse_args()
    run_audit(args.config, skip_sheets=args.skip_sheets)


if __name__ == "__main__":
    main()
