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

CONFIRMED_PAIR_COLUMNS = [
    "sample_a",
    "label_a",
    "sample_b",
    "label_b",
    "hamming_distance",
    "interior_ncc",
    "confirmed",
]

GROUP_COLUMNS = ["sample_id", "group_id", "group_size"]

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


def trim_white_and_dark_border(
    gray_arr: np.ndarray,
    border_max_fraction: float = 0.15,
    inner_rim_top_lr: float = 0.08,
    inner_rim_bottom: float = 0.12,
) -> np.ndarray:
    """Two-pass trim: strip white margins, dark scanner frames/Bates bars, then thin outer rim."""
    cur = gray_arr
    for _ in range(2):
        ys, xs = np.where(cur < 230)
        if len(ys) < 20:
            return cur
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        if (y1 - y0) >= 16 and (x1 - x0) >= 16:
            cur = cur[y0:y1, x0:x1]

        h, w = cur.shape
        top, bot, left, right = 0, h, 0, w
        max_h = max(1, int(border_max_fraction * h))
        max_w = max(1, int(border_max_fraction * w))
        while top < max_h and (
            (cur[top, left:right] < 100).mean() > 0.35 or cur[top, left:right].mean() < 165
        ):
            top += 1
        while h - bot < max_h and (
            (cur[bot - 1, left:right] < 100).mean() > 0.35 or cur[bot - 1, left:right].mean() < 165
        ):
            bot -= 1
        while left < max_w and (
            (cur[top:bot, left] < 100).mean() > 0.35 or cur[top:bot, left].mean() < 165
        ):
            left += 1
        while w - right < max_w and (
            (cur[top:bot, right - 1] < 100).mean() > 0.35 or cur[top:bot, right - 1].mean() < 165
        ):
            right -= 1
        if (bot - top) >= 16 and (right - left) >= 16:
            cur = cur[top:bot, left:right]

    h, w = cur.shape
    y0 = int(inner_rim_top_lr * h)
    y1 = int((1.0 - inner_rim_bottom) * h)
    x0 = int(inner_rim_top_lr * w)
    x1 = int((1.0 - inner_rim_top_lr) * w)
    if (y1 - y0) >= 16 and (x1 - x0) >= 16:
        cur = cur[y0:y1, x0:x1]
    return cur


def compute_interior_vector(
    img: Image.Image,
    size: int = 64,
    border_max_fraction: float = 0.15,
    inner_rim_top_lr: float = 0.08,
    inner_rim_bottom: float = 0.12,
) -> np.ndarray:
    """Return unit-norm zero-mean flattened vector of the border-trimmed document interior."""
    gray = img if img.mode == "L" else img.convert("L")
    arr = np.asarray(gray, dtype=np.uint8)
    cropped = trim_white_and_dark_border(
        arr,
        border_max_fraction=border_max_fraction,
        inner_rim_top_lr=inner_rim_top_lr,
        inner_rim_bottom=inner_rim_bottom,
    )
    small = np.asarray(
        Image.fromarray(cropped, mode="L").resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ).reshape(-1)
    small -= small.mean()
    norm = float(np.linalg.norm(small))
    return small / norm if norm > 1e-6 else np.zeros_like(small)


def confirm_phash_candidates(
    candidates_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    raw_dir: Path,
    excluded_ids: set[str] | None = None,
    confirm_size: int = 64,
    ncc_threshold: float = 0.65,
    border_max_fraction: float = 0.15,
    inner_rim_top_lr: float = 0.08,
    inner_rim_bottom: float = 0.12,
) -> pd.DataFrame:
    """Score pHash candidate pairs with interior-trimmed pixel NCC and flag confirmed pairs."""
    excl = excluded_ids or set()
    sub = candidates_df.loc[
        (candidates_df["match_type"] == "phash")
        & (~candidates_df["sample_a"].astype(str).isin(excl))
        & (~candidates_df["sample_b"].astype(str).isin(excl))
    ].reset_index(drop=True)
    if sub.empty:
        return pd.DataFrame(columns=CONFIRMED_PAIR_COLUMNS)

    path_map = dict(
        zip(
            inventory_df["sample_id"].astype(str),
            inventory_df["rel_path"].astype(str),
            strict=True,
        )
    )
    unique_sids = sorted(set(sub["sample_a"].astype(str)) | set(sub["sample_b"].astype(str)))
    vec_cache: dict[str, np.ndarray] = {}
    for sid in unique_sids:
        img = load_grayscale_image(raw_dir / path_map[sid])
        vec_cache[sid] = compute_interior_vector(
            img,
            size=confirm_size,
            border_max_fraction=border_max_fraction,
            inner_rim_top_lr=inner_rim_top_lr,
            inner_rim_bottom=inner_rim_bottom,
        )

    nccs = [
        float(np.dot(vec_cache[str(row.sample_a)], vec_cache[str(row.sample_b)]))
        for row in sub.itertuples(index=False)
    ]
    out = pd.DataFrame(
        {
            "sample_a": sub["sample_a"].astype(str),
            "label_a": sub["label_a"].astype(str),
            "sample_b": sub["sample_b"].astype(str),
            "label_b": sub["label_b"].astype(str),
            "hamming_distance": sub["hamming_distance"].astype(int),
            "interior_ncc": np.round(np.asarray(nccs, dtype=np.float32), 4),
        }
    )
    out["confirmed"] = out["interior_ncc"] >= ncc_threshold
    return out[CONFIRMED_PAIR_COLUMNS]


def build_confirmed_groups(
    inventory_df: pd.DataFrame,
    confirmed_pairs_df: pd.DataFrame,
    excluded_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Assign deterministic connected-component group_id to every valid non-excluded image."""
    excl = excluded_ids or set()
    valid = inventory_df.loc[
        (~inventory_df["is_corrupt"].astype(bool))
        & (~inventory_df["sample_id"].astype(str).isin(excl))
    ]
    all_ids = sorted(valid["sample_id"].astype(str).tolist())
    parent: dict[str, str] = {sid: sid for sid in all_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    if not confirmed_pairs_df.empty:
        confirmed = confirmed_pairs_df.loc[confirmed_pairs_df["confirmed"].astype(bool)]
        for row in confirmed.itertuples(index=False):
            sa, sb = str(row.sample_a), str(row.sample_b)
            if sa in parent and sb in parent:
                union(sa, sb)

    roots = [find(sid) for sid in all_ids]
    sizes: dict[str, int] = {}
    for root in roots:
        sizes[root] = sizes.get(root, 0) + 1

    return pd.DataFrame(
        {
            "sample_id": all_ids,
            "group_id": [f"g__{root}" if sizes[root] > 1 else f"s__{root}" for root in roots],
            "group_size": [sizes[root] for root in roots],
        },
        columns=GROUP_COLUMNS,
    )


def run_audit(
    config_path: str | Path,
    skip_sheets: bool = False,
    confirm_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run inventory scan, duplicate candidate audit, interior-NCC confirmation, and grouping."""
    cfg = load_yaml(config_path)
    raw_dir = Path(cfg["paths"]["raw_dir"])
    classes = list(cfg["dataset"]["classes"])
    dedup_cfg = cfg["dedup"]
    phash_size = int(dedup_cfg["phash_size"])
    max_distance = int(dedup_cfg["phash_max_distance"])
    samples_per_bucket = int(dedup_cfg["samples_per_bucket"])

    inventory_path = Path(cfg["paths"]["raw_inventory"])
    candidates_path = Path(cfg["paths"]["duplicate_candidates"])
    confirmed_pairs_path = Path(cfg["paths"]["confirmed_pairs"])
    confirmed_groups_path = Path(cfg["paths"]["confirmed_groups"])
    exclusions_path = Path(cfg["paths"]["approved_exclusions"])
    review_dir = Path(cfg["paths"]["review_dir"])

    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_template_csv(exclusions_path, EXCLUSION_COLUMNS)

    if confirm_only:
        inventory_df = pd.read_csv(inventory_path)
        candidates_df = pd.read_csv(candidates_path)
    else:
        inventory_df = build_raw_inventory(raw_dir, classes, phash_size=phash_size)
        inventory_df.to_csv(inventory_path, index=False)
        candidates_df = find_duplicate_candidates(
            inventory_df, phash_size=phash_size, max_distance=max_distance
        )
        candidates_df.to_csv(candidates_path, index=False)

    excl_df = pd.read_csv(exclusions_path, dtype=str).fillna("")
    excluded_ids = {sid.strip() for sid in excl_df["sample_id"] if sid.strip()}

    ncc_threshold = float(dedup_cfg.get("confirm_interior_ncc", 0.65))
    confirmed_pairs_df = confirm_phash_candidates(
        candidates_df=candidates_df,
        inventory_df=inventory_df,
        raw_dir=raw_dir,
        excluded_ids=excluded_ids,
        confirm_size=int(dedup_cfg.get("confirm_size", 64)),
        ncc_threshold=ncc_threshold,
        border_max_fraction=float(dedup_cfg.get("border_max_fraction", 0.15)),
        inner_rim_top_lr=float(dedup_cfg.get("inner_rim_top_lr", 0.08)),
        inner_rim_bottom=float(dedup_cfg.get("inner_rim_bottom", 0.12)),
    )
    confirmed_pairs_df.to_csv(confirmed_pairs_path, index=False)

    groups_df = build_confirmed_groups(
        inventory_df=inventory_df,
        confirmed_pairs_df=confirmed_pairs_df,
        excluded_ids=excluded_ids,
    )
    groups_df.to_csv(confirmed_groups_path, index=False)

    sheets: list[Path] = []
    if not skip_sheets and not confirm_only and not candidates_df.empty:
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
    n_confirmed = int(confirmed_pairs_df["confirmed"].sum()) if not confirmed_pairs_df.empty else 0
    multi_groups = groups_df.loc[groups_df["group_size"] > 1].drop_duplicates("group_id")
    n_multi = len(multi_groups)
    n_in_multi = int((groups_df["group_size"] > 1).sum())
    print(
        f"Inventory saved: {len(inventory_df)} files ({n_corrupt} corrupt). "
        f"Candidates: {n_exact} exact_sha256 pairs, {n_phash} phash pairs (<= {max_distance})."
    )
    print(
        f"Confirmation (interior_ncc >= {ncc_threshold:.2f}): {n_confirmed} confirmed pairs, "
        f"{n_multi} multi-image groups ({n_in_multi} images in groups)."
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
    parser.add_argument(
        "--confirm-only",
        action="store_true",
        help="Reuse saved inventory/candidates and re-run interior-NCC confirmation and grouping.",
    )
    args = parser.parse_args()
    run_audit(args.config, skip_sheets=args.skip_sheets, confirm_only=args.confirm_only)


if __name__ == "__main__":
    main()
