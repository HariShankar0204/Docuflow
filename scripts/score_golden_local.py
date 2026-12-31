"""Score a locally registered MLflow model version on the frozen golden set (local only).

Outputs a compact JSON containing ONLY:
- Metadata (model_name, registry_version, model_sha256, mlflow_run_id, golden_csv_sha256, latency)
- `predictions`: `{"sample_id", "predicted_label"}` entries (no images, text, or truth).

Trust boundary:
- CI cannot access model weights or raw golden images. CI checks hashes/IDs and recomputes F1 from
  `data/manifests/golden.csv`, so CI trusts that this local run actually used `model_sha256`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from docuflow.models.registry import export_model_version
from docuflow.utils.config import file_sha256, load_yaml


def _git_commit() -> str:
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def score_golden(
    *,
    config_path: Path,
    out_path: Path,
    version: int | None,
    alias: str | None,
    role_label: str,
    device: str = "cpu",
) -> dict[str, object]:
    cfg4 = load_yaml(config_path)
    cfg2 = load_yaml(str(cfg4["phase2_config"]))
    data_cfg = load_yaml(str(cfg2["data"]["data_config"]))

    classes = list(data_cfg["dataset"]["classes"])
    raw_root = Path(str(data_cfg["paths"]["raw_dir"]))
    golden_csv = Path(str(data_cfg["paths"]["manifests_dir"])) / "golden.csv"
    golden_lock_path = Path(str(data_cfg["paths"]["manifests_dir"])) / "golden_lock.json"

    lock = json.loads(golden_lock_path.read_text(encoding="utf-8"))
    actual_golden_sha = file_sha256(golden_csv)
    if actual_golden_sha != lock["golden_csv_sha256"]:
        raise RuntimeError(
            f"golden.csv SHA-256 mismatch: lock={lock['golden_csv_sha256']}, "
            f"actual={actual_golden_sha}"
        )

    # Export exact registered model version into a temp folder under .build_context/golden_tmp.
    export_tmp = Path(".build_context/golden_tmp")
    exported = export_model_version(
        config_path,
        version=version,
        alias=alias,
        out_dir=export_tmp,
    )
    meta: dict[str, object] = exported["metadata"]  # type: ignore[assignment]
    model_path = export_tmp / str(cfg4["export"]["model_filename"])
    actual_model_sha = file_sha256(model_path)
    if actual_model_sha != meta["model_sha256"]:
        raise RuntimeError("Model SHA-256 mismatch during golden scoring.")

    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras
    import tensorflow as tf

    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")

    model = keras.models.load_model(model_path)
    image_size = int(model.input_shape[1])

    df = pd.read_csv(golden_csv, dtype=str).sort_values("sample_id").reset_index(drop=True)
    # Warm up graph once on a blank array so image #1 latency isn't skewed by tracing.
    model.predict(np.zeros((1, image_size, image_size, 3), dtype=np.float32), verbose=0)

    predictions: list[dict[str, str]] = []
    latencies_ms: list[float] = []
    for idx, row in df.iterrows():
        img_path = raw_root / str(row["rel_path"])
        with Image.open(img_path) as im:
            im.load()
            gray = im if im.mode == "L" else im.convert("L")
            resized = gray.resize((image_size, image_size), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32)
            batch = np.repeat(arr[None, :, :, None], repeats=3, axis=-1)

        t0 = time.perf_counter()
        logits = model.predict(batch, verbose=0)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        pred_idx = int(np.argmax(logits))
        predictions.append(
            {
                "sample_id": str(row["sample_id"]),
                "predicted_label": str(classes[pred_idx]),
            }
        )
        if (idx + 1) % 200 == 0 or (idx + 1) == len(df):
            print(f"  golden scoring progress: {idx + 1}/{len(df)}", flush=True)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    payload: dict[str, object] = {
        "schema_version": 1,
        "role": role_label,
        "model_name": str(meta["model_name"]),
        "registry_version": int(meta["registry_version"]),  # type: ignore[arg-type]
        "model_version": str(meta["model_version"]),
        "mlflow_run_id": str(meta["mlflow_run_id"]),
        "model_sha256": actual_model_sha,
        "image_size": image_size,
        "git_commit": _git_commit(),
        "golden_csv_sha256": actual_golden_sha,
        "total_predictions": len(predictions),
        "device": device,
        "latency_ms": {
            "mean": round(float(np.mean(lat_arr)), 2),
            "p50": round(float(np.percentile(lat_arr, 50)), 2),
            "p95": round(float(np.percentile(lat_arr, 95)), 2),
        },
        "trust_boundary_note": str(cfg4["golden"]["trust_boundary_note"]),
        "scored_at_utc": datetime.now(UTC).isoformat(),
        "predictions": predictions,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a registered model on frozen golden set.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase4.yaml"))
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--version", type=int)
    g.add_argument("--alias")
    parser.add_argument("--role", choices=["champion", "candidate"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "auto"], default="cpu")
    args = parser.parse_args()
    res = score_golden(
        config_path=args.config,
        out_path=args.out,
        version=args.version,
        alias=args.alias,
        role_label=args.role,
        device=args.device,
    )
    summary = {k: v for k, v in res.items() if k != "predictions"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
