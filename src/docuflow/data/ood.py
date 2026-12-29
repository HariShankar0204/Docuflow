"""Prepare Phase 2 out-of-scope (OOD) test sets: pinned SROIE test + 200 synthetic images.

Neither set is ever used to tune the classification threshold or train the classifier.
All images live under data/raw/ (DVC-tracked locally, NEVER committed to Git).
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests
from PIL import Image, ImageDraw, ImageFilter

from docuflow.utils.config import file_sha256, load_yaml


def download_sroie_test(cfg: dict[str, object]) -> dict[str, object]:
    """Download pinned SROIE test Parquet shard and save grayscale PNGs + metadata."""
    s_cfg = cfg["ood"]["sroie"]  # type: ignore[index]
    repo = str(s_cfg["source_repo"])
    revision = str(s_cfg["revision"])
    parquet_file = str(s_cfg["parquet_file"])
    out_dir = Path(str(s_cfg["output_dir"]))
    meta_path = Path(str(s_cfg["meta_path"]))

    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{parquet_file}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading SROIE test shard from {repo}@{revision[:10]} ({parquet_file})...")

    bytes_downloaded = 0
    with tempfile.TemporaryDirectory(prefix="docuflow_sroie_") as tmp_dir:
        tmp_path = Path(tmp_dir) / "test.parquet"
        with requests.get(url, stream=True, timeout=180) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        bytes_downloaded += len(chunk)
        parquet_sha256 = file_sha256(tmp_path)

        table = pq.ParquetFile(tmp_path).read(columns=["image"])
        items = table["image"].to_pylist()
        saved = 0
        errors = 0
        for idx, item in enumerate(items):
            try:
                raw_bytes = item["bytes"] if isinstance(item, dict) else None
                if raw_bytes is None:
                    raise ValueError("missing image bytes")
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    img.load()
                    img.convert("L").save(out_dir / f"{idx:06d}.png", format="PNG")
                saved += 1
            except Exception as exc:  # noqa: BLE001 — record unreadable items cleanly
                errors += 1
                print(f"Warning: skipped SROIE row {idx} ({type(exc).__name__})")

    total_png_mb = round(sum(p.stat().st_size for p in out_dir.glob("*.png")) / 1024**2, 2)
    meta: dict[str, object] = {
        "source_repo": repo,
        "revision": revision,
        "split": str(s_cfg["split"]),
        "parquet_file": parquet_file,
        "parquet_sha256": parquet_sha256,
        "download_bytes": bytes_downloaded,
        "saved_images": saved,
        "errors_skipped": errors,
        "total_png_mb": total_png_mb,
        "hf_card_license": str(s_cfg["hf_card_license"]),
        "licence_note": str(s_cfg["licence_note"]),
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"SROIE test ready: {saved} PNGs ({total_png_mb} MB), errors={errors} -> {out_dir}")
    return meta


def generate_synthetic_ood(cfg: dict[str, object]) -> dict[str, object]:
    """Generate deterministic non-document synthetic grayscale images (zero PII/copyright)."""
    syn = cfg["ood"]["synthetic"]  # type: ignore[index]
    count = int(syn["count"])
    seed = int(syn["seed"])
    size = int(syn["image_size"])
    out_dir = Path(str(syn["output_dir"]))
    meta_path = Path(str(syn["meta_path"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    per_kind = count // 5
    remainder = count - per_kind * 5
    kinds = [
        ("blank_near_blank", per_kind + (1 if remainder > 0 else 0)),
        ("gradient", per_kind + (1 if remainder > 1 else 0)),
        ("noise", per_kind + (1 if remainder > 2 else 0)),
        ("geometric", per_kind + (1 if remainder > 3 else 0)),
        ("blurred_shapes", per_kind),
    ]

    idx = 0
    counts_by_kind: dict[str, int] = {}
    for kind, n_kind in kinds:
        counts_by_kind[kind] = n_kind
        for _ in range(n_kind):
            if kind == "blank_near_blank":
                val = int(rng.integers(220, 256))
                arr = np.clip(val + rng.integers(-4, 5, size=(size, size)), 0, 255).astype(np.uint8)
                img = Image.fromarray(arr, mode="L")
            elif kind == "gradient":
                axis = np.linspace(
                    float(rng.integers(0, 120)),
                    float(rng.integers(140, 255)),
                    size,
                    dtype=np.float32,
                )
                grid = (
                    np.tile(axis, (size, 1))
                    if rng.random() < 0.5
                    else np.tile(axis[:, None], (1, size))
                )
                if rng.random() < 0.5:
                    grid = grid.T
                img = Image.fromarray(np.clip(grid, 0, 255).astype(np.uint8), mode="L")
            elif kind == "noise":
                if rng.random() < 0.5:
                    arr = rng.normal(loc=128.0, scale=55.0, size=(size, size))
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
                else:
                    arr = rng.integers(0, 256, size=(size, size), dtype=np.uint8)
                img = Image.fromarray(arr, mode="L")
            elif kind == "geometric":
                img = Image.new("L", (size, size), color=int(rng.integers(180, 255)))
                draw = ImageDraw.Draw(img)
                if rng.random() < 0.5:
                    step = int(rng.choice([14, 16, 28, 32]))
                    for y in range(0, size, step):
                        for x in range(0, size, step):
                            if ((x // step) + (y // step)) % 2 == 0:
                                draw.rectangle(
                                    [x, y, x + step, y + step], fill=int(rng.integers(0, 90))
                                )
                else:
                    for _ in range(int(rng.integers(4, 10))):
                        x0, y0 = int(rng.integers(0, size - 20)), int(rng.integers(0, size - 20))
                        x1 = int(rng.integers(x0 + 10, size))
                        y1 = int(rng.integers(y0 + 10, size))
                        shade = int(rng.integers(0, 160))
                        if rng.random() < 0.5:
                            draw.ellipse([x0, y0, x1, y1], fill=shade)
                        else:
                            draw.rectangle([x0, y0, x1, y1], fill=shade)
            else:
                img = Image.new("L", (size, size), color=int(rng.integers(150, 240)))
                draw = ImageDraw.Draw(img)
                for _ in range(int(rng.integers(3, 8))):
                    x0, y0 = int(rng.integers(0, size - 30)), int(rng.integers(0, size - 30))
                    x1 = int(rng.integers(x0 + 20, size))
                    y1 = int(rng.integers(y0 + 20, size))
                    draw.ellipse([x0, y0, x1, y1], fill=int(rng.integers(0, 120)))
                img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(4.0, 10.0))))

            img.save(out_dir / f"{idx:06d}.png", format="PNG")
            idx += 1

    meta: dict[str, object] = {
        "source": "locally generated synthetic non-document images",
        "licence": "CC0 / project-generated (zero copyright or PII)",
        "seed": seed,
        "image_size": size,
        "total_images": idx,
        "counts_by_kind": counts_by_kind,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Synthetic OOD ready: {idx} PNGs -> {out_dir}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SROIE test and synthetic OOD sets.")
    parser.add_argument("--config", default="configs/phase2.yaml")
    parser.add_argument("--only", choices=["all", "sroie", "synthetic"], default="all")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    if args.only in ("all", "sroie"):
        download_sroie_test(cfg)
    if args.only in ("all", "synthetic"):
        generate_synthetic_ood(cfg)


if __name__ == "__main__":
    main()
