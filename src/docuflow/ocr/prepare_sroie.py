"""Download pinned SROIE train (images + entities) and test entity labels (for extraction eval).

Rules:
- Tune OCR & regex rules on `sroie_train` (626 receipts) ONLY.
- Score `sroie_test` (347 receipts) ONCE at the end of OCR rule development.
- Images and ground-truth receipt text live under `data/raw/` (DVC-tracked, NEVER committed
  or printed to logs). Only counts and hashes go into `data/manifests/`.
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq
import requests
from PIL import Image

from docuflow.utils.config import file_sha256, load_yaml


def _download_parquet(repo: str, revision: str, parquet_file: str, dst: Path) -> int:
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{parquet_file}"
    total_bytes = 0
    with requests.get(url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with dst.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    total_bytes += len(chunk)
    return total_bytes


def _extract_entities_record(idx: int, obj: object) -> dict[str, str]:
    entities = obj.get("entities", {}) if isinstance(obj, dict) else {}
    if not isinstance(entities, dict):
        entities = {}
    return {
        "image_file": f"{idx:06d}.png",
        "company": str(entities.get("company") or ""),
        "date": str(entities.get("date") or ""),
        "address": str(entities.get("address") or ""),
        "total": str(entities.get("total") or ""),
    }


def _count_non_empty(records: list[dict[str, str]]) -> dict[str, int]:
    return {
        field: sum(1 for r in records if r[field].strip())
        for field in ("company", "date", "address", "total")
    }


def prepare_sroie_train(cfg: dict[str, object]) -> dict[str, object]:
    """Download SROIE train parquet, save grayscale PNGs + entities.json + metadata."""
    s_cfg = cfg["sroie_extraction"]  # type: ignore[index]
    repo = str(s_cfg["source_repo"])
    revision = str(s_cfg["revision"])
    parquet_file = str(s_cfg["train_parquet_file"])
    out_dir = Path(str(s_cfg["train_dir"]))
    meta_path = Path(str(s_cfg["train_meta_path"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading SROIE train from {repo}@{revision[:10]} ({parquet_file})...")
    with tempfile.TemporaryDirectory(prefix="docuflow_sroie_train_") as tmp_dir:
        tmp_path = Path(tmp_dir) / "train.parquet"
        dl_bytes = _download_parquet(repo, revision, parquet_file, tmp_path)
        parquet_sha256 = file_sha256(tmp_path)

        table = pq.ParquetFile(tmp_path).read(columns=["image", "objects"])
        images = table["image"].to_pylist()
        objects = table["objects"].to_pylist()
        if len(images) != len(objects):
            raise RuntimeError(f"Row count mismatch: {len(images)} images vs {len(objects)} labels")

        records: list[dict[str, str]] = []
        errors = 0
        for idx, (item, obj) in enumerate(zip(images, objects, strict=True)):
            try:
                raw_bytes = item["bytes"] if isinstance(item, dict) else None
                if raw_bytes is None:
                    raise ValueError("missing image bytes")
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    img.load()
                    img.convert("L").save(out_dir / f"{idx:06d}.png", format="PNG")
                records.append(_extract_entities_record(idx, obj))
            except Exception as exc:  # noqa: BLE001 — record unreadable items cleanly
                errors += 1
                print(f"Warning: skipped SROIE train row {idx} ({type(exc).__name__})")

    (out_dir / "entities.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    total_png_mb = round(sum(p.stat().st_size for p in out_dir.glob("*.png")) / 1024**2, 2)
    meta: dict[str, object] = {
        "source_repo": repo,
        "revision": revision,
        "split": "train",
        "parquet_file": parquet_file,
        "parquet_sha256": parquet_sha256,
        "download_bytes": dl_bytes,
        "saved_images": len(records),
        "errors_skipped": errors,
        "non_empty_field_counts": _count_non_empty(records),
        "total_png_mb": total_png_mb,
        "hf_card_license": str(s_cfg["hf_card_license"]),
        "licence_note": str(s_cfg["licence_note"]),
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"SROIE train ready: {len(records)} PNGs ({total_png_mb} MB), errors={errors}")
    return meta


def prepare_sroie_test_labels(cfg: dict[str, object]) -> dict[str, object]:
    """Download SROIE test parquet ONLY to extract entities.json aligned with existing PNGs."""
    s_cfg = cfg["sroie_extraction"]  # type: ignore[index]
    repo = str(s_cfg["source_repo"])
    revision = str(s_cfg["revision"])
    parquet_file = str(s_cfg["test_parquet_file"])
    test_images_dir = Path(str(s_cfg["test_images_dir"]))
    out_dir = Path(str(s_cfg["test_labels_dir"]))
    meta_path = Path(str(s_cfg["test_labels_meta_path"]))

    prior_meta = json.loads(Path("data/manifests/sroie_test_meta.json").read_text(encoding="utf-8"))
    expected_sha = str(prior_meta["parquet_sha256"])

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading SROIE test labels from {repo}@{revision[:10]} ({parquet_file})...")
    with tempfile.TemporaryDirectory(prefix="docuflow_sroie_test_lbl_") as tmp_dir:
        tmp_path = Path(tmp_dir) / "test.parquet"
        dl_bytes = _download_parquet(repo, revision, parquet_file, tmp_path)
        parquet_sha256 = file_sha256(tmp_path)
        if parquet_sha256 != expected_sha:
            raise RuntimeError(
                f"SROIE test parquet SHA-256 mismatch: expected {expected_sha}, "
                f"got {parquet_sha256}"
            )
        objects = pq.ParquetFile(tmp_path).read(columns=["objects"])["objects"].to_pylist()

    existing_pngs = sorted(p.name for p in test_images_dir.glob("*.png"))
    if len(existing_pngs) != len(objects):
        raise RuntimeError(
            f"SROIE test count mismatch: {len(existing_pngs)} PNGs vs {len(objects)} label rows"
        )
    records = [_extract_entities_record(idx, obj) for idx, obj in enumerate(objects)]
    for name, rec in zip(existing_pngs, records, strict=True):
        if name != rec["image_file"]:
            raise RuntimeError(f"SROIE test filename mismatch: {name} vs {rec['image_file']}")

    (out_dir / "entities.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    meta: dict[str, object] = {
        "source_repo": repo,
        "revision": revision,
        "split": "test_labels_only",
        "parquet_file": parquet_file,
        "parquet_sha256": parquet_sha256,
        "matches_sroie_test_meta_sha256": True,
        "download_bytes": dl_bytes,
        "label_rows": len(records),
        "non_empty_field_counts": _count_non_empty(records),
        "hf_card_license": str(s_cfg["hf_card_license"]),
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"SROIE test labels ready: {len(records)} rows aligned with {test_images_dir}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SROIE train and test entity labels.")
    parser.add_argument("--config", default="configs/phase3.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    prepare_sroie_train(cfg)
    prepare_sroie_test_labels(cfg)


if __name__ == "__main__":
    main()
