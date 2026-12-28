"""Download a uniformly sampled RVL-CDIP subset (1,200/class, seed 42) on Google Colab.

Primary strategy (exact uniform sampling across all 119 train Parquet shards):
1. Check free disk space first (aborts if insufficient).
2. Fetch dataset revision SHA, HF licence metadata, label names (dataset_infos.json),
   and train Parquet shard list from the Hugging Face API.
3. Read ONLY the `label` column from each train shard via HTTP Range requests
   (~65 KB/shard, ~7.6 MB total for all 119 shards — NOT 34 GB).
4. Pick 1,200 random rows per class with seed 42 (`random.Random(seed).sample`).
5. Download each needed shard ONE at a time to a temp file, save ONLY the selected rows
   as grayscale PNGs, and immediately delete the temp shard (low peak disk).

Fallback strategy:
- If HTTP Range / Parquet label indexing is unavailable, automatically falls back to
  full-split Algorithm R reservoir sampling via `datasets` streaming.

What to bring back to WSL (`~/projects/docuflow/`):
- Extract `rvl_cdip_subset.tar.gz` into `data/raw/` (creates `data/raw/rvl_cdip/`).
- Copy `download_meta.json` into `data/manifests/download_meta.json`.
- Do NOT commit dataset images or archives to Git.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import shutil
import tarfile
import tempfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq
import requests
from PIL import Image

DEFAULT_SOURCE_REPO = "chainyo/rvl-cdip"
DEFAULT_LICENCE_NOTE = (
    "Subset of IIT-CDIP 1.0 / Legacy Tobacco Document Library (UCSF Industry Documents Library). "
    "No standard open-source licence; original creators may still hold copyright. "
    "Research/educational use only."
)
DEFAULT_LICENCE_URL = "https://www.industrydocuments.ucsf.edu/help/copyright/"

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
    """Normalize minor spelling/spacing quirks in mirror label names."""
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


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file backed by HTTP Range requests."""

    def __init__(self, url: str, session: requests.Session | None = None) -> None:
        self.url = url
        self.session = session or requests.Session()
        head = self.session.head(url, allow_redirects=True, timeout=30)
        head.raise_for_status()
        accept_ranges = head.headers.get("Accept-Ranges", "").lower()
        if "bytes" not in accept_ranges and "Content-Length" not in head.headers:
            raise RuntimeError(f"Server does not advertise byte-range support for {url}")
        self.resolved_url = head.url
        self.size = int(head.headers["Content-Length"])
        self.pos = 0
        self.bytes_downloaded = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            end = self.size - 1
        else:
            if size == 0:
                return b""
            end = min(self.pos + size - 1, self.size - 1)
        resp = self.session.get(
            self.resolved_url,
            headers={"Range": f"bytes={self.pos}-{end}"},
            timeout=60,
        )
        if resp.status_code != 206:
            raise RuntimeError(
                f"Expected HTTP 206 Partial Content for range read, got {resp.status_code}"
            )
        data = resp.content
        self.pos += len(data)
        self.bytes_downloaded += len(data)
        return data

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def fetch_repo_metadata(
    source_repo: str,
    split: str,
    revision: str | None = None,
) -> dict[str, object]:
    """Fetch exact commit SHA, HF licence tag, label names, and shard list from HF API."""
    api_url = f"https://huggingface.co/api/datasets/{source_repo}?blobs=true"
    resp = requests.get(api_url, timeout=30)
    resp.raise_for_status()
    info = resp.json()

    resolved_rev = revision or str(info["sha"])
    card_data = info.get("cardData") or {}
    hf_license = str(card_data.get("license", "unknown"))

    shards = sorted(
        (
            {"rfilename": str(s["rfilename"]), "size": int(s.get("size") or 0)}
            for s in info.get("siblings", [])
            if str(s["rfilename"]).startswith(f"data/{split}-")
            and str(s["rfilename"]).endswith(".parquet")
        ),
        key=lambda x: x["rfilename"],
    )
    if not shards:
        raise RuntimeError(f"No Parquet shards found for split={split!r} in {source_repo!r}")

    # Load label names from dataset_infos.json at the exact resolved revision.
    infos_url = (
        f"https://huggingface.co/datasets/{source_repo}/raw/{resolved_rev}/dataset_infos.json"
    )
    infos_resp = requests.get(infos_url, timeout=30)
    infos_resp.raise_for_status()
    ds_infos = infos_resp.json()
    first_cfg = next(iter(ds_infos.values()))
    raw_names = first_cfg["features"]["label"]["names"]
    id_to_name = [_normalize_label(n) for n in raw_names]
    if set(id_to_name) != set(EXPECTED_CLASSES):
        raise ValueError(
            f"Unexpected class set from {source_repo}@{resolved_rev}: {sorted(id_to_name)}"
        )

    return {
        "source_repo": source_repo,
        "revision": resolved_rev,
        "hf_card_license": hf_license,
        "id_to_name": id_to_name,
        "shards": shards,
    }


def select_uniform_rows(
    labels_by_class: dict[int, list[tuple[int, int]]],
    images_per_class: int,
    seed: int,
    allow_partial: bool = False,
) -> dict[int, list[tuple[int, int]]]:
    """Uniformly sample up to `images_per_class` (shard_idx, row_idx) tuples per class."""
    rng = random.Random(seed)
    selected: dict[int, list[tuple[int, int]]] = {}
    for label_idx in sorted(labels_by_class):
        candidates = labels_by_class[label_idx]
        if len(candidates) < images_per_class:
            if allow_partial:
                selected[label_idx] = list(candidates)
                continue
            raise RuntimeError(
                f"Label {label_idx} has only {len(candidates)} rows (< {images_per_class})."
            )
        selected[label_idx] = rng.sample(candidates, k=images_per_class)
    return selected


def _image_struct_to_gray_png(item: object, out_path: Path) -> None:
    """Decode Parquet image struct {'bytes': ..., 'path': ...} and save grayscale PNG."""
    raw_bytes = item["bytes"] if isinstance(item, dict) else None
    if raw_bytes is None:
        raise ValueError("Missing image bytes in Parquet row")
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img.load()
        img.convert("L").save(out_path, format="PNG")


def _download_via_label_index(
    meta: dict[str, object],
    output_dir: Path,
    split: str,
    images_per_class: int,
    seed: int,
    max_shards: int | None,
    row_limit_per_shard: int | None,
) -> dict[str, object]:
    """Primary method: read only `label` column via HTTP Range, then fetch selected rows."""
    source_repo = str(meta["source_repo"])
    revision = str(meta["revision"])
    id_to_name: list[str] = list(meta["id_to_name"])  # type: ignore[arg-type]
    shards: list[dict[str, object]] = list(meta["shards"])  # type: ignore[arg-type]
    if max_shards is not None:
        shards = shards[:max_shards]

    session = requests.Session()
    labels_by_class: dict[int, list[tuple[int, int]]] = defaultdict(list)
    label_scan_bytes = 0

    print(
        f"Phase A: scanning `label` column across {len(shards)} {split!r} shard(s) "
        f"({source_repo}@{revision[:10]})..."
    )
    for shard_idx, shard in enumerate(shards):
        rfilename = str(shard["rfilename"])
        url = f"https://huggingface.co/datasets/{source_repo}/resolve/{revision}/{rfilename}"
        with HttpRangeFile(url, session=session) as rf:
            pf = pq.ParquetFile(rf)
            col = pf.read(columns=["label"])["label"].to_pylist()
            label_scan_bytes += rf.bytes_downloaded
        if row_limit_per_shard is not None:
            col = col[:row_limit_per_shard]
        for row_idx, lbl in enumerate(col):
            labels_by_class[int(lbl)].append((shard_idx, row_idx))
        if (shard_idx + 1) % 20 == 0 or (shard_idx + 1) == len(shards):
            print(
                f"  Scanned {shard_idx + 1}/{len(shards)} shards "
                f"({label_scan_bytes / 1024**2:.2f} MB read so far)"
            )

    allow_partial = max_shards is not None or row_limit_per_shard is not None
    selected_by_class = select_uniform_rows(
        labels_by_class,
        images_per_class=images_per_class,
        seed=seed,
        allow_partial=allow_partial,
    )

    rows_by_shard: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for label_idx, pairs in selected_by_class.items():
        cls = id_to_name[label_idx]
        for shard_idx, row_idx in pairs:
            rows_by_shard[shard_idx].append((row_idx, cls))

    total_target = sum(len(v) for v in selected_by_class.values())
    needed_shard_bytes = sum(int(shards[idx]["size"]) for idx in rows_by_shard)
    print(
        f"Phase B: selected {total_target} rows across {len(rows_by_shard)}/{len(shards)} shards "
        f"(estimated network download: {needed_shard_bytes / 1024**3:.3f} GB; "
        "each shard is deleted right after extracting selected rows)."
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for cls in EXPECTED_CLASSES:
        (output_dir / cls).mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = dict.fromkeys(EXPECTED_CLASSES, 0)
    errors = 0
    shard_download_bytes = 0

    with tempfile.TemporaryDirectory(prefix="docuflow_shard_") as tmp_dir:
        tmp_path = Path(tmp_dir) / "shard.parquet"
        for pos, shard_idx in enumerate(sorted(rows_by_shard), start=1):
            shard = shards[shard_idx]
            rfilename = str(shard["rfilename"])
            targets = rows_by_shard[shard_idx]
            url = f"https://huggingface.co/datasets/{source_repo}/resolve/{revision}/{rfilename}"
            try:
                if row_limit_per_shard is not None:
                    # Tiny smoke-test mode: still reads image column from downloaded shard.
                    pass
                with session.get(url, stream=True, timeout=120) as resp:
                    resp.raise_for_status()
                    with tmp_path.open("wb") as out_f:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                out_f.write(chunk)
                                shard_download_bytes += len(chunk)

                pf = pq.ParquetFile(tmp_path)
                local_indices = [row_idx for row_idx, _ in targets]
                table = pf.read(columns=["image"]).take(local_indices)
                items = table["image"].to_pylist()
                for (_, cls), img_item in zip(targets, items, strict=True):
                    out_file = output_dir / cls / f"{counts[cls]:06d}.png"
                    try:
                        _image_struct_to_gray_png(img_item, out_file)
                        counts[cls] += 1
                    except Exception as exc:  # noqa: BLE001 — record unreadable rows cleanly
                        errors += 1
                        if errors <= 10:
                            print(f"Warning: skipped unreadable row in {rfilename} ({exc})")
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

            done = sum(counts.values())
            print(
                f"  Shard {pos}/{len(rows_by_shard)} ({rfilename}): "
                f"saved {done}/{total_target} "
                f"({shard_download_bytes / 1024**3:.3f} GB downloaded)"
            )

    return {
        "sampling_method": "exact_label_index_uniform",
        "total_shards": len(shards),
        "shards_read": len(rows_by_shard),
        "label_scan_bytes": label_scan_bytes,
        "shard_download_bytes": shard_download_bytes,
        "total_download_gb": round((label_scan_bytes + shard_download_bytes) / 1024**3, 3),
        "stream_errors_skipped": errors,
        "counts_per_class": counts,
    }


def _download_via_full_reservoir(
    source_repo: str,
    revision: str,
    split: str,
    id_to_name: list[str],
    output_dir: Path,
    images_per_class: int,
    seed: int,
) -> dict[str, object]:
    """Fallback: Algorithm R reservoir sampling over the entire streamed split."""
    from datasets import load_dataset

    print(
        f"Fallback: running full-split Algorithm R reservoir sampling on {source_repo} "
        f"split={split!r} (k={images_per_class}/class, seed={seed})..."
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for cls in EXPECTED_CLASSES:
        (output_dir / cls).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    seen: dict[str, int] = dict.fromkeys(EXPECTED_CLASSES, 0)
    errors = 0

    ds = load_dataset(source_repo, split=split, revision=revision, streaming=True)
    for item in ds:
        cls = id_to_name[int(item["label"])]
        idx = seen[cls]
        seen[cls] += 1
        if idx < images_per_class:
            slot = idx
        else:
            j = rng.randint(0, idx)
            if j >= images_per_class:
                continue
            slot = j
        try:
            item["image"].convert("L").save(output_dir / cls / f"{slot:06d}.png", format="PNG")
        except Exception:  # noqa: BLE001 — skip unreadable rows cleanly
            errors += 1

        total_seen = sum(seen.values())
        if total_seen % 10000 == 0:
            print(f"  Reservoir scanned {total_seen} rows (errors={errors})")

    counts = {cls: min(seen[cls], images_per_class) for cls in EXPECTED_CLASSES}
    return {
        "sampling_method": "full_reservoir_fallback",
        "total_shards": None,
        "shards_read": None,
        "label_scan_bytes": 0,
        "shard_download_bytes": None,
        "total_download_gb": None,
        "items_scanned": sum(seen.values()),
        "stream_errors_skipped": errors,
        "counts_per_class": counts,
    }


# %% Main entry point
def download_balanced_subset(
    output_dir: Path,
    meta_path: Path,
    archive_path: Path | None,
    source_repo: str = DEFAULT_SOURCE_REPO,
    revision: str | None = None,
    split: str = "train",
    images_per_class: int = 1200,
    seed: int = 42,
    min_free_gb: float = 10.0,
    max_shards: int | None = None,
    row_limit_per_shard: int | None = None,
    force_reservoir: bool = False,
) -> dict[str, object]:
    """Download subset using label-index sampling (with full reservoir fallback)."""
    check_free_disk(output_dir, min_free_gb=min_free_gb)
    repo_meta = fetch_repo_metadata(source_repo=source_repo, split=split, revision=revision)

    if force_reservoir:
        stats = _download_via_full_reservoir(
            source_repo=source_repo,
            revision=str(repo_meta["revision"]),
            split=split,
            id_to_name=list(repo_meta["id_to_name"]),  # type: ignore[arg-type]
            output_dir=output_dir,
            images_per_class=images_per_class,
            seed=seed,
        )
    else:
        try:
            stats = _download_via_label_index(
                meta=repo_meta,
                output_dir=output_dir,
                split=split,
                images_per_class=images_per_class,
                seed=seed,
                max_shards=max_shards,
                row_limit_per_shard=row_limit_per_shard,
            )
        except Exception as exc:  # noqa: BLE001 — explicit fallback requested by spec
            print(f"Label-index sampling failed ({type(exc).__name__}: {exc}).")
            if max_shards is not None or row_limit_per_shard is not None:
                raise
            stats = _download_via_full_reservoir(
                source_repo=source_repo,
                revision=str(repo_meta["revision"]),
                split=split,
                id_to_name=list(repo_meta["id_to_name"]),  # type: ignore[arg-type]
                output_dir=output_dir,
                images_per_class=images_per_class,
                seed=seed,
            )

    counts: dict[str, int] = stats["counts_per_class"]  # type: ignore[assignment]
    total_bytes = sum(p.stat().st_size for p in output_dir.rglob("*.png"))
    meta: dict[str, object] = {
        "source_repo": repo_meta["source_repo"],
        "revision": repo_meta["revision"],
        "hf_card_license": repo_meta["hf_card_license"],
        "licence_note": DEFAULT_LICENCE_NOTE,
        "licence_url": DEFAULT_LICENCE_URL,
        "split": split,
        "seed": seed,
        "images_per_class_target": images_per_class,
        "total_images": sum(counts.values()),
        "total_png_mb": round(total_bytes / 1024**2, 2),
        "created_at_utc": datetime.now(UTC).isoformat(),
        **stats,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved metadata -> {meta_path}")
    print(
        f"Subset ready: {meta['total_images']} images, {meta['total_png_mb']} MB PNG "
        f"(method={meta['sampling_method']}, revision={meta['revision']})"
    )

    if archive_path is not None:
        needed_gb = max(1.0, float(meta["total_png_mb"]) / 1024 * 1.5)
        check_free_disk(archive_path.parent, min_free_gb=needed_gb)
        print(f"Creating archive -> {archive_path} ...")
        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(output_dir, arcname="rvl_cdip")
        archive_mb = archive_path.stat().st_size / 1024**2
        print(f"Archive ready: {archive_path} ({archive_mb:.2f} MB)")

    print("\n=== Bring back to WSL (~/projects/docuflow/) ===")
    if archive_path is not None:
        print(f"1. Extract {archive_path} into data/raw/ (creates data/raw/rvl_cdip/)")
    else:
        print(f"1. Copy {output_dir} to data/raw/rvl_cdip/")
    print(f"2. Copy {meta_path} to data/manifests/download_meta.json")
    print("3. Do NOT commit images or archives to Git.")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Uniformly sample RVL-CDIP (1,200/class, seed 42) on Colab."
    )
    parser.add_argument("--output-dir", default="/content/rvl_cdip_subset/rvl_cdip")
    parser.add_argument("--meta-path", default="/content/rvl_cdip_subset/download_meta.json")
    parser.add_argument("--archive-path", default="/content/rvl_cdip_subset.tar.gz")
    parser.add_argument("--no-archive", action="store_true")
    parser.add_argument("--source-repo", default=DEFAULT_SOURCE_REPO)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--images-per-class", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-free-gb", type=float, default=10.0)
    parser.add_argument("--max-shards", type=int, default=None)
    parser.add_argument("--row-limit-per-shard", type=int, default=None)
    parser.add_argument("--force-reservoir", action="store_true")
    args = parser.parse_args()

    download_balanced_subset(
        output_dir=Path(args.output_dir),
        meta_path=Path(args.meta_path),
        archive_path=None if args.no_archive else Path(args.archive_path),
        source_repo=args.source_repo,
        revision=args.revision,
        split=args.split,
        images_per_class=args.images_per_class,
        seed=args.seed,
        min_free_gb=args.min_free_gb,
        max_shards=args.max_shards,
        row_limit_per_shard=args.row_limit_per_shard,
        force_reservoir=args.force_reservoir,
    )


if __name__ == "__main__":
    main()
