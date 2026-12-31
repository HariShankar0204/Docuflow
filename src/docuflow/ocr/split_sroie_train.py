"""Reproducible group-aware 80/20 split of `sroie_train` (626) into `train` and `dev`.

Grouping rules (keeps duplicate/rescan receipts together in the same split):
- Exact same image SHA-256.
- Exact same non-empty normalized `(company, date, total)` transaction tuple.
- Near-identical visual rescans: `pHash distance <= 6` AND `64x64 grayscale NCC >= 0.98`.

Privacy rule:
- Output manifests contain filenames, split, group_id, hashes, and dimensions ONLY.
- Never write, print, or log receipt text or ground-truth entity strings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from docuflow.ocr.receipt_rules import normalize_company, normalize_date, normalize_total

SPLIT_COLUMNS = ["image_file", "split", "group_id", "sha256", "phash", "width", "height"]


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalized_thumb64(img: Image.Image) -> np.ndarray:
    arr = np.asarray(
        img.convert("L").resize((64, 64), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    arr = arr - float(arr.mean())
    std = float(arr.std())
    return arr / std if std > 1e-6 else arr


def build_split(
    train_dir: Path,
    out_train_csv: Path,
    out_dev_csv: Path,
    *,
    dev_fraction: float = 0.2,
    seed: int = 42,
    phash_max_dist: int = 6,
    ncc_min: float = 0.98,
) -> dict[str, object]:
    """Audit duplicates in `sroie_train` and write group-aware train/dev manifest CSVs."""
    entities_path = train_dir / "entities.json"
    records: list[dict[str, str]] = json.loads(entities_path.read_text(encoding="utf-8"))
    records = sorted(records, key=lambda r: r["image_file"])
    n = len(records)

    meta: list[dict[str, object]] = []
    phash_objs: list[imagehash.ImageHash] = []
    thumbs: list[np.ndarray] = []

    for rec in records:
        img_path = train_dir / rec["image_file"]
        sha = _file_sha256(img_path)
        with Image.open(img_path) as im:
            im.load()
            w, h = im.size
            gray = im.convert("L")
            ph = imagehash.phash(gray)
            thumb = _normalized_thumb64(gray)
        meta.append(
            {
                "image_file": rec["image_file"],
                "sha256": sha,
                "phash": str(ph),
                "width": w,
                "height": h,
                "nc": normalize_company(rec["company"]),
                "nd": normalize_date(rec["date"]),
                "nt": normalize_total(rec["total"]),
            }
        )
        phash_objs.append(ph)
        thumbs.append(thumb)

    uf = _UnionFind(n)
    exact_sha_edges = 0
    txn_edges = 0
    ncc_edges = 0

    sha_seen: dict[str, int] = {}
    txn_seen: dict[tuple[str, str, str], int] = {}
    for i, m in enumerate(meta):
        sha = str(m["sha256"])
        if sha in sha_seen:
            uf.union(sha_seen[sha], i)
            exact_sha_edges += 1
        else:
            sha_seen[sha] = i

        nc, nd, nt = str(m["nc"]), str(m["nd"]), str(m["nt"])
        if nc and nd and nt:
            key = (nc, nd, nt)
            if key in txn_seen:
                uf.union(txn_seen[key], i)
                txn_edges += 1
            else:
                txn_seen[key] = i

    for i in range(n):
        for j in range(i + 1, n):
            if uf.find(i) == uf.find(j):
                continue
            if int(phash_objs[i] - phash_objs[j]) <= phash_max_dist:
                ncc = float(np.mean(thumbs[i] * thumbs[j]))
                if ncc >= ncc_min:
                    uf.union(i, j)
                    ncc_edges += 1

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)

    # Assign deterministic group IDs ordered by earliest image filename.
    ordered_roots = sorted(groups.keys(), key=lambda r: str(meta[groups[r][0]]["image_file"]))
    root_to_gid = {r: f"g{idx:04d}" for idx, r in enumerate(ordered_roots)}

    multi_groups = [len(groups[r]) for r in ordered_roots if len(groups[r]) > 1]

    # Deterministic group-aware split targeting `round(n * dev_fraction)` dev images.
    rng = random.Random(seed)
    shuffled_roots = list(ordered_roots)
    rng.shuffle(shuffled_roots)

    target_dev = round(n * dev_fraction)
    dev_roots: set[int] = set()
    dev_count = 0
    for r in shuffled_roots:
        size = len(groups[r])
        if dev_count + size <= target_dev or (
            dev_count < target_dev
            and abs((dev_count + size) - target_dev) < abs(dev_count - target_dev)
        ):
            dev_roots.add(r)
            dev_count += size
        if dev_count >= target_dev:
            break

    train_rows: list[dict[str, object]] = []
    dev_rows: list[dict[str, object]] = []
    for i, m in enumerate(meta):
        root = uf.find(i)
        split = "dev" if root in dev_roots else "train"
        row = {
            "image_file": m["image_file"],
            "split": split,
            "group_id": root_to_gid[root],
            "sha256": m["sha256"],
            "phash": m["phash"],
            "width": m["width"],
            "height": m["height"],
        }
        if split == "dev":
            dev_rows.append(row)
        else:
            train_rows.append(row)

    out_train_csv.parent.mkdir(parents=True, exist_ok=True)
    out_dev_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(train_rows, columns=SPLIT_COLUMNS).to_csv(out_train_csv, index=False)
    pd.DataFrame(dev_rows, columns=SPLIT_COLUMNS).to_csv(out_dev_csv, index=False)

    unique_companies = len({str(m["nc"]) for m in meta if str(m["nc"])})
    summary = {
        "total_images": n,
        "train_count": len(train_rows),
        "dev_count": len(dev_rows),
        "seed": seed,
        "dev_fraction_target": dev_fraction,
        "unique_norm_companies": unique_companies,
        "total_groups": len(ordered_roots),
        "multi_item_group_count": len(multi_groups),
        "multi_item_group_sizes": sorted(multi_groups, reverse=True),
        "exact_sha_edges": exact_sha_edges,
        "same_txn_edges": txn_edges,
        "ncc_extra_edges": ncc_edges,
        "train_manifest_sha256": _file_sha256(out_train_csv),
        "dev_manifest_sha256": _file_sha256(out_dev_csv),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create group-aware sroie_train -> train/dev split."
    )
    parser.add_argument("--train-dir", type=Path, default=Path("data/raw/sroie_train"))
    parser.add_argument(
        "--out-train", type=Path, default=Path("data/manifests/sroie_train_split.csv")
    )
    parser.add_argument("--out-dev", type=Path, default=Path("data/manifests/sroie_dev_split.csv"))
    parser.add_argument("--dev-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = build_split(
        args.train_dir,
        args.out_train,
        args.out_dev,
        dev_fraction=args.dev_fraction,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
