"""Prepare Phase 5 drift tables (train image ref, val 50/50 split, mild/med/heavy damage)
and candidate 224px reload-parity check + full `val` predictions.

Runs in `.venv` (TensorFlow GPU). Saves numeric/label CSVs only under `data/processed/phase5/`
(gitignored — zero dataset images, zero PII, zero test/golden reads).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
from PIL import Image

from docuflow.data.preprocessing import load_grayscale_image
from docuflow.data.quality import compute_extended_quality_stats, evaluate_quality_gate
from docuflow.models.calibrate import softmax
from docuflow.monitoring.drift import apply_damage, split_val_deterministic
from docuflow.utils.config import file_sha256, load_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_image_path(data_root: Path, rel_path: str) -> Path:
    return data_root / rel_path


def _preprocess_batch(imgs: list[Image.Image], image_size: int) -> np.ndarray:
    arrs = []
    for im in imgs:
        gray = im if im.mode == "L" else im.convert("L")
        resized = gray.resize((image_size, image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)
        arrs.append(np.repeat(arr[:, :, None], repeats=3, axis=-1))
    return np.stack(arrs, axis=0)


def _predict_images(
    model: keras.Model,
    imgs: list[Image.Image],
    image_size: int,
    temperature: float,
    classes: list[str],
    batch_size: int = 32,
) -> tuple[np.ndarray, list[str], np.ndarray, list[float]]:
    logits_list: list[np.ndarray] = []
    lats_ms: list[float] = []
    for start in range(0, len(imgs), batch_size):
        chunk = imgs[start : start + batch_size]
        batch = _preprocess_batch(chunk, image_size)
        t0 = time.perf_counter()
        logits = model.predict(batch, verbose=0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_item = elapsed_ms / max(len(chunk), 1)
        lats_ms.extend([round(per_item, 3)] * len(chunk))
        logits_list.append(np.asarray(logits, dtype=np.float32))
    all_logits = np.concatenate(logits_list, axis=0)
    probs = softmax(all_logits, temperature=temperature)
    top_idx = np.argmax(probs, axis=1)
    top_labels = [classes[int(i)] for i in top_idx]
    top_scores = probs[np.arange(len(probs)), top_idx]
    return all_logits, top_labels, top_scores, lats_ms


def _extract_image_stats_rows(
    df: pd.DataFrame,
    imgs: list[Image.Image],
    qg_cfg: dict[str, object],
    scenario: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for row, img in zip(df.itertuples(index=False), imgs, strict=True):
        stats = compute_extended_quality_stats(img)
        flags = evaluate_quality_gate(stats, qg_cfg)
        rows.append(
            {
                "sample_id": str(row.sample_id),
                "label": str(row.label),
                "scenario": scenario,
                "width": float(stats["width"]),
                "height": float(stats["height"]),
                "brightness_mean": round(float(stats["brightness_mean"]), 4),
                "brightness_std": round(float(stats["brightness_std"]), 4),
                "blur_laplacian_var": round(float(stats["blur_laplacian_var"]), 4),
                "near_white_ratio": round(float(stats["near_white_ratio"]), 6),
                "near_black_ratio": round(float(stats["near_black_ratio"]), 6),
                "quality_gate_rejected": int(bool(flags)),
                "quality_flags": "|".join(flags),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    cfg5 = load_yaml(REPO_ROOT / "configs/phase5.yaml")
    cfg3 = load_yaml(REPO_ROOT / str(cfg5["phase3_config"]))
    cfg2 = load_yaml(REPO_ROOT / str(cfg5["phase2_config"]))
    data_cfg = load_yaml(REPO_ROOT / str(cfg2["data"]["data_config"]))

    classes = list(data_cfg["dataset"]["classes"])
    data_root = REPO_ROOT / str(data_cfg["paths"]["raw_dir"])
    qg_cfg = dict(cfg3["quality_gate"])
    out_dir = REPO_ROOT / "data/processed/phase5"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Hard guard: only load train.csv and val.csv (never test.csv or golden.csv).
    train_df = pd.read_csv(REPO_ROOT / "data/manifests/train.csv")
    val_df = pd.read_csv(REPO_ROOT / "data/manifests/val.csv")
    assert len(train_df) == int(cfg5["drift"]["image_ref_expected_rows"]), len(train_df)
    assert len(val_df) == int(cfg5["shadow"]["expected_rows"]), len(val_df)

    # 1. Image statistics reference from ALL train (10,640 images).
    train_ref_csv = out_dir / "train_image_ref.csv"
    if not train_ref_csv.exists():
        print(f"Computing extended image stats for train ({len(train_df)} rows)...")
        train_rows: list[dict[str, object]] = []
        for i, row in enumerate(train_df.itertuples(index=False)):
            img = load_grayscale_image(_resolve_image_path(data_root, str(row.rel_path)))
            try:
                stats = compute_extended_quality_stats(img)
                flags = evaluate_quality_gate(stats, qg_cfg)
            finally:
                img.close()
            train_rows.append(
                {
                    "sample_id": str(row.sample_id),
                    "label": str(row.label),
                    "width": float(stats["width"]),
                    "height": float(stats["height"]),
                    "brightness_mean": round(float(stats["brightness_mean"]), 4),
                    "brightness_std": round(float(stats["brightness_std"]), 4),
                    "blur_laplacian_var": round(float(stats["blur_laplacian_var"]), 4),
                    "near_white_ratio": round(float(stats["near_white_ratio"]), 6),
                    "near_black_ratio": round(float(stats["near_black_ratio"]), 6),
                    "quality_gate_rejected": int(bool(flags)),
                    "quality_flags": "|".join(flags),
                }
            )
            if (i + 1) % 2000 == 0:
                print(f"  train stats: {i + 1}/{len(train_df)}")
        train_stats_df = pd.DataFrame(train_rows)
        train_stats_df.to_csv(train_ref_csv, index=False)
        print(
            f"Saved {train_ref_csv} "
            f"(quality_gate_rejected={int(train_stats_df['quality_gate_rejected'].sum())})"
        )
    else:
        print(f"Reusing existing {train_ref_csv}")

    # 2. Fixed, seeded 50/50 stratified split of val (1,144 / 1,144).
    seed = int(cfg5["drift"]["seed"])
    val_ref_df, val_check_df = split_val_deterministic(val_df, seed=seed)
    assert len(val_ref_df) == int(cfg5["drift"]["val_half_expected_rows"])
    assert len(val_check_df) == int(cfg5["drift"]["val_half_expected_rows"])
    assert set(val_ref_df["sample_id"]).isdisjoint(set(val_check_df["sample_id"]))
    val_ref_df[["sample_id", "label"]].to_csv(out_dir / "val_ref_half_ids.csv", index=False)
    val_check_df[["sample_id", "label"]].to_csv(out_dir / "val_check_half_ids.csv", index=False)

    print("Loading val images into memory once (2,288 grayscale PNGs)...")
    val_imgs_by_id: dict[str, Image.Image] = {}
    for row in val_df.itertuples(index=False):
        val_imgs_by_id[str(row.sample_id)] = load_grayscale_image(
            _resolve_image_path(data_root, str(row.rel_path))
        )

    all_val_imgs = [val_imgs_by_id[str(sid)] for sid in val_df["sample_id"]]
    check_imgs = [val_imgs_by_id[str(sid)] for sid in val_check_df["sample_id"]]

    # 3. Candidate 224px EfficientNetB0 reload parity check + full val scoring.
    cand_cfg = cfg5["candidate"]
    cand_path = REPO_ROOT / str(cand_cfg["source_model_path"])
    cand_sha = file_sha256(cand_path)
    assert cand_sha == str(cand_cfg["expected_sha256"]), (
        f"Candidate SHA mismatch: {cand_sha} != {cand_cfg['expected_sha256']}"
    )
    cand_size = int(cand_cfg["image_size"])
    print(f"Checking candidate reload parity ({cand_path.name}, {cand_size}px)...")
    cand_m1 = keras.models.load_model(cand_path, compile=False)
    sample_subset = all_val_imgs[:64]
    logits_load1, top_load1, _, _ = _predict_images(
        cand_m1, sample_subset, cand_size, 1.0, classes, batch_size=32
    )
    cand_m2 = keras.models.load_model(cand_path, compile=False)
    logits_load2, top_load2, _, _ = _predict_images(
        cand_m2, sample_subset, cand_size, 1.0, classes, batch_size=32
    )
    reload_max_abs = float(np.max(np.abs(logits_load1 - logits_load2)))
    reload_top_match = float(np.mean([a == b for a, b in zip(top_load1, top_load2, strict=True)]))

    # Also compare full val predictions against Phase 2 saved `val_logits.npy` (if same order).
    cand_all_logits, cand_top, cand_scores, cand_lats = _predict_images(
        cand_m1, all_val_imgs, cand_size, float(cand_cfg["temperature"]), classes, batch_size=32
    )
    saved_logits_path = cand_path.parent / "val_logits.npy"
    saved_val_cmp: dict[str, object] = {}
    if saved_logits_path.exists():
        saved_logits = np.load(saved_logits_path)
        if saved_logits.shape == cand_all_logits.shape:
            saved_top = [classes[int(i)] for i in np.argmax(saved_logits, axis=1)]
            saved_val_cmp = {
                "max_abs_diff_vs_saved_gpu_logits": round(
                    float(np.max(np.abs(cand_all_logits - saved_logits))), 6
                ),
                "mean_abs_diff_vs_saved_gpu_logits": round(
                    float(np.mean(np.abs(cand_all_logits - saved_logits))), 6
                ),
                "top_class_agreement_vs_saved": round(
                    float(np.mean([a == b for a, b in zip(cand_top, saved_top, strict=True)])), 6
                ),
            }
    del cand_m1, cand_m2

    parity_out = {
        "model_path": str(cand_cfg["source_model_path"]),
        "model_sha256": cand_sha,
        "image_size": cand_size,
        "reload_subset_n": len(sample_subset),
        "reload_max_abs_logit_diff": reload_max_abs,
        "reload_top_class_match_rate": reload_top_match,
        "vs_phase2_saved_val_logits": saved_val_cmp,
    }
    (REPO_ROOT / "reports/phase5_candidate_reload_parity.json").write_text(
        json.dumps(parity_out, indent=2) + "\n", encoding="utf-8"
    )
    print("Candidate reload parity:", json.dumps(parity_out, indent=2))
    assert reload_max_abs <= 1e-4 and reload_top_match == 1.0, (
        f"Candidate reload parity FAILED: {parity_out}"
    )

    cand_val_df = pd.DataFrame(
        {
            "sample_id": val_df["sample_id"].astype(str),
            "label": val_df["label"].astype(str),
            "top_class": cand_top,
            "top_score": np.round(cand_scores, 6),
            "latency_ms": cand_lats,
        }
    )
    cand_val_df.to_csv(out_dir / "candidate_val_predictions.csv", index=False)

    # 4. Champion v1 (320px, locked T=1.163965) on clean val + 12 damaged val_check_half sets.
    champ_path = REPO_ROOT / str(cfg3["serving"]["classifier_model_path"])
    champ_sha = file_sha256(champ_path)
    assert champ_sha == str(cfg3["serving"]["classifier_model_sha256"])
    champ_size = int(cfg2["preprocessing"].get("winner_image_size", 320))
    champ_temp = float(cfg2["calibration"]["temperature"])
    champ_model = keras.models.load_model(champ_path, compile=False)

    print(f"Scoring champion v1 ({champ_size}px, T={champ_temp}) on all val (2,288 rows)...")
    champ_stats_df = _extract_image_stats_rows(val_df, all_val_imgs, qg_cfg, scenario="clean_val")
    _, champ_top, champ_scores, champ_lats = _predict_images(
        champ_model, all_val_imgs, champ_size, champ_temp, classes, batch_size=32
    )
    champ_stats_df["pred_label"] = champ_top
    champ_stats_df["confidence"] = np.round(champ_scores, 6)
    champ_stats_df["latency_ms"] = champ_lats
    champ_stats_df.to_csv(out_dir / "champion_val_all.csv", index=False)

    ref_ids = set(val_ref_df["sample_id"].astype(str))
    check_ids = set(val_check_df["sample_id"].astype(str))
    champ_stats_df[champ_stats_df["sample_id"].isin(ref_ids)].to_csv(
        out_dir / "val_ref_half_pred.csv", index=False
    )
    champ_stats_df[champ_stats_df["sample_id"].isin(check_ids)].to_csv(
        out_dir / "scenario_clean_val_check_half.csv", index=False
    )

    damages_cfg = cfg5["drift"]["damages"]
    for dmg_name, dmg_spec in damages_cfg.items():
        for severity in ("mild", "medium", "heavy"):
            param = float(dmg_spec[severity])
            scenario = f"{dmg_name}_{severity}"
            print(f"Generating & scoring scenario: {scenario} (param={param})...")
            dmg_imgs = [
                apply_damage(im, dmg_name, param, seed=seed, index=i)
                for i, im in enumerate(check_imgs)
            ]
            sc_df = _extract_image_stats_rows(val_check_df, dmg_imgs, qg_cfg, scenario=scenario)
            _, d_top, d_scores, d_lats = _predict_images(
                champ_model, dmg_imgs, champ_size, champ_temp, classes, batch_size=32
            )
            sc_df["pred_label"] = d_top
            sc_df["confidence"] = np.round(d_scores, 6)
            sc_df["latency_ms"] = d_lats
            sc_df.to_csv(out_dir / f"scenario_{scenario}.csv", index=False)
            for im in dmg_imgs:
                im.close()
            print(
                f"  {scenario}: qg_rejected="
                f"{int(sc_df['quality_gate_rejected'].sum())}/{len(sc_df)} "
                f"({sc_df['quality_gate_rejected'].mean() * 100:.2f}%), "
                f"mean_conf={sc_df['confidence'].mean():.4f}"
            )

    for im in val_imgs_by_id.values():
        im.close()
    print("Done preparing Phase 5 drift tables and candidate predictions.")


if __name__ == "__main__":
    main()
