"""Download a balanced 1,000-image-per-class RVL-CDIP subset on Google Colab.

Run this script directly (`python scripts/colab_download_rvl_cdip.py`) or paste the
`# %%` sections into a Colab notebook.

Why streaming?
- Full RVL-CDIP is ~38 GB on Hugging Face. Streaming downloads parquet shards on the fly
  and stops as soon as all 16 classes reach 1,000 grayscale PNGs (written straight to
  disk to avoid exhausting Colab RAM).
- Compatible with `datasets>=4.0` (does NOT use deprecated `trust_remote_code`).

What to bring back to WSL (`~/projects/docuflow/`):
- Extract `rvl_cdip_subset.tar.gz` into `data/raw/rvl_cdip/`
  (so paths look like `data/raw/rvl_cdip/<class_name>/000000.png`).
- Copy `download_meta.json` into `data/manifests/download_meta.json`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from datetime import UTC, datetime
from pathlib import Path

EXPECTED_CLASSES: tuple[str, ...] = (
    "advertisement",
    "budget",
    "email",
    "file folder",
    "form",
    "handwritten",
    "invoice",
    "letter",
    "memo",
    "news article",
    "presentation",
    "questionnaire",
    "resume",
    "scientific publication",
    "scientific report",
    "specification",
)


def _normalize_label(raw_name: str) -> str:
    """Normalize minor spelling/spacing differences in Hugging Face mirror label names."""
    name = raw_name.strip().lower().replace("_", " ")
    if name == "advertissement":
        return "advertisement"
    return name


def check_free_disk(target_dir: Path, min_free_gb: float = 10.0) -> float:
    """Check free disk space on target_dir's mount and abort if below min_free_gb."""
    probe = target_dir if target_dir.exists() else target_dir.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / (1024**3)
    total_gb = usage.total / (1024**3)
    print(f"Disk check ({probe}): {free_gb:.2f} GB free / {total_gb:.2f} GB total")
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Only {free_gb:.2f} GB free at {probe}; need at least {min_free_gb:.2f} GB."
        )
    return free_gb


# %% Main download & subset logic
def download_balanced_subset(
    output_dir: Path,
    meta_path: Path,
    archive_path: Path | None,
    source_repo: str = "chainyo/rvl-cdip",
    split: str = "train",
    images_per_class: int = 1000,
    seed: int = 42,
    shuffle_buffer_size: int = 2000,
    min_free_gb: float = 10.0,
) -> dict[str, object]:
    """Stream RVL-CDIP from Hugging Face and save a balanced grayscale PNG subset."""
    import datasets
    from datasets import load_dataset

    check_free_disk(output_dir, min_free_gb=min_free_gb)
    output_dir.mkdir(parents=True, exist_ok=True)
    for cls in EXPECTED_CLASSES:
        (output_dir / cls).mkdir(parents=True, exist_ok=True)

    print(
        f"Streaming {source_repo} split={split!r} (datasets=={datasets.__version__}, "
        f"target={images_per_class}/class, seed={seed})..."
    )
    ds = load_dataset(source_repo, split=split, streaming=True)

    # Resolve class names directly from dataset metadata to avoid silent label swaps.
    label_feature = ds.features.get("label")
    if label_feature is None or not hasattr(label_feature, "names"):
        raise RuntimeError(
            f"Dataset {source_repo!r} does not expose label names in features['label']."
        )
    id_to_name = [_normalize_label(n) for n in label_feature.names]
    if set(id_to_name) != set(EXPECTED_CLASSES):
        raise ValueError(
            f"Unexpected class set from {source_repo!r}: {sorted(id_to_name)} "
            f"(expected {sorted(EXPECTED_CLASSES)})"
        )

    ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer_size)

    counts: dict[str, int] = dict.fromkeys(EXPECTED_CLASSES, 0)
    scanned = 0
    errors = 0
    total_target = images_per_class * len(EXPECTED_CLASSES)

    for item in ds:
        scanned += 1
        label_idx = int(item["label"])
        cls = id_to_name[label_idx]
        if counts[cls] >= images_per_class:
            continue

        try:
            img = item["image"]
            gray = img.convert("L")
            out_file = output_dir / cls / f"{counts[cls]:06d}.png"
            gray.save(out_file, format="PNG")
            counts[cls] += 1
        except Exception as exc:  # noqa: BLE001 — skip unreadable streamed items cleanly
            errors += 1
            if errors <= 10:
                print(f"Warning: skipped unreadable item #{scanned} ({type(exc).__name__})")

        done = sum(counts.values())
        if done % 1000 == 0 or scanned % 5000 == 0:
            print(f"Progress: saved {done}/{total_target} (scanned={scanned}, errors={errors})")
        if done >= total_target:
            break

    missing = {cls: cnt for cls, cnt in counts.items() if cnt < images_per_class}
    if missing:
        raise RuntimeError(f"Stream ended before reaching target counts: {missing}")

    total_bytes = sum(p.stat().st_size for p in output_dir.rglob("*.png"))
    meta: dict[str, object] = {
        "source_repo": source_repo,
        "split": split,
        "datasets_version": datasets.__version__,
        "seed": seed,
        "shuffle_buffer_size": shuffle_buffer_size,
        "images_per_class": images_per_class,
        "total_images": sum(counts.values()),
        "total_png_mb": round(total_bytes / (1024**2), 2),
        "items_scanned": scanned,
        "stream_errors_skipped": errors,
        "counts_per_class": counts,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved metadata -> {meta_path}")
    print(f"Subset size: {meta['total_images']} images, {meta['total_png_mb']} MB uncompressed PNG")

    if archive_path is not None:
        needed_gb = max(2.0, meta["total_png_mb"] / 1024 * 1.5)
        check_free_disk(archive_path.parent, min_free_gb=needed_gb)
        print(f"Creating archive -> {archive_path} ...")
        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(output_dir, arcname="rvl_cdip")
        archive_mb = archive_path.stat().st_size / (1024**2)
        print(f"Archive ready: {archive_path} ({archive_mb:.2f} MB)")

    print("\n=== Bring back to WSL (~/projects/docuflow/) ===")
    if archive_path is not None:
        print(f"1. Copy {archive_path} and extract into data/raw/ (creates data/raw/rvl_cdip/)")
    else:
        print(f"1. Copy {output_dir} to data/raw/rvl_cdip/")
    print(f"2. Copy {meta_path} to data/manifests/download_meta.json")
    print("3. Do NOT commit images or archives to Git.")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Download balanced RVL-CDIP subset on Colab.")
    parser.add_argument("--output-dir", default="/content/rvl_cdip_subset/rvl_cdip")
    parser.add_argument("--meta-path", default="/content/rvl_cdip_subset/download_meta.json")
    parser.add_argument("--archive-path", default="/content/rvl_cdip_subset.tar.gz")
    parser.add_argument("--no-archive", action="store_true")
    parser.add_argument("--source-repo", default="chainyo/rvl-cdip")
    parser.add_argument("--split", default="train")
    parser.add_argument("--images-per-class", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle-buffer-size", type=int, default=2000)
    parser.add_argument("--min-free-gb", type=float, default=10.0)
    args = parser.parse_args()

    download_balanced_subset(
        output_dir=Path(args.output_dir),
        meta_path=Path(args.meta_path),
        archive_path=None if args.no_archive else Path(args.archive_path),
        source_repo=args.source_repo,
        split=args.split,
        images_per_class=args.images_per_class,
        seed=args.seed,
        shuffle_buffer_size=args.shuffle_buffer_size,
        min_free_gb=args.min_free_gb,
    )


if __name__ == "__main__":
    main()
