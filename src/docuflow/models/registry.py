"""Local MLflow Model Registry helpers using aliases (`champion` / `candidate`).

Design notes:
- Uses MLflow registry aliases (never deprecated stages).
- Stores plain file artifacts (`model/best.keras` + `model/model_meta.json`) so export and
  verification work cleanly without TensorFlow pickle flavors.
- One Docker image contains exactly one registered model version + SHA-256 metadata.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from docuflow.utils.config import file_sha256, load_yaml


def build_model_metadata(
    *,
    model_name: str,
    registry_version: int,
    model_version_label: str,
    mlflow_run_id: str,
    model_sha256: str,
    phase2_cfg: dict[str, object],
    phase3_cfg: dict[str, object],
    alias: str | None = None,
    image_size: int | None = None,
    temperature: float | None = None,
    chosen_threshold: float | None = None,
) -> dict[str, object]:
    """Create the immutable JSON metadata baked alongside `best.keras` in a release image."""
    prep = phase2_cfg["preprocessing"]  # type: ignore[index]
    cal = phase2_cfg["calibration"]  # type: ignore[index]
    serving = phase3_cfg["serving"]  # type: ignore[index]
    resolved_size = (
        int(image_size)
        if image_size is not None
        else int(prep.get("winner_image_size", prep["image_size"]))
    )
    resolved_temp = float(temperature) if temperature is not None else float(cal["temperature"])
    resolved_thr = (
        float(chosen_threshold) if chosen_threshold is not None else float(cal["chosen_threshold"])
    )
    return {
        "model_name": model_name,
        "registry_version": int(registry_version),
        "model_version": model_version_label,
        "alias_at_export": alias,
        "mlflow_run_id": mlflow_run_id,
        "model_sha256": model_sha256,
        "image_size": resolved_size,
        "resize_mode": str(prep["winner_resize_mode"]),
        "temperature": resolved_temp,
        "chosen_threshold": resolved_thr,
        "always_review_predicted_classes": [
            str(c) for c in (cal.get("always_review_predicted_classes") or [])
        ],
        "ocr_rules_version": str(serving["ocr_rules_version"]),
        "exported_at_utc": datetime.now(UTC).isoformat(),
    }


def _client(tracking_uri: str):
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    return mlflow.MlflowClient(tracking_uri=tracking_uri)


def register_run_model(
    *,
    config_path: str | Path,
    run_id: str,
    model_path: str | Path,
    expected_sha256: str | None = None,
    alias: str | None = None,
    version_label: str | None = None,
    description: str = "",
    image_size: int | None = None,
    temperature: float | None = None,
    chosen_threshold: float | None = None,
) -> dict[str, object]:
    """Upload `model_path` to an existing MLflow run, register a version, and optionally alias."""

    cfg4 = load_yaml(config_path)
    cfg2 = load_yaml(str(cfg4["phase2_config"]))
    cfg3 = load_yaml(str(cfg4["phase3_config"]))
    m_cfg = cfg4["mlflow"]
    tracking_uri = str(m_cfg["tracking_uri"])
    model_name = str(m_cfg["registered_model_name"])

    src_path = Path(model_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Model file not found: {src_path}")
    sha = file_sha256(src_path)
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError(f"Model SHA-256 mismatch: expected {expected_sha256}, got {sha}")

    client = _client(tracking_uri)
    run = client.get_run(run_id)
    if run.info.status != "FINISHED":
        raise ValueError(f"MLflow run {run_id} status is {run.info.status}, expected FINISHED")

    existing = [m.name for m in client.search_registered_models()]
    if model_name not in existing:
        client.create_registered_model(
            model_name,
            description="DocuFlow 16-class RVL-CDIP classifier (local registry, aliases only).",
        )

    for mv in client.search_model_versions(f"name='{model_name}'"):
        if mv.run_id == run_id and mv.tags.get("model_sha256") == sha:
            version = int(mv.version)
            if alias:
                client.set_registered_model_alias(model_name, alias, str(version))
            return {
                "model_name": model_name,
                "version": version,
                "run_id": run_id,
                "model_sha256": sha,
                "alias": alias,
                "reused_existing_version": True,
            }

    model_filename = str(cfg4["export"]["model_filename"])
    existing_model_artifacts = [a.path for a in client.list_artifacts(run_id, path="model")]
    if f"model/{model_filename}" not in existing_model_artifacts:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            tmp_model = Path(td) / model_filename
            shutil.copy2(src_path, tmp_model)
            client.log_artifact(run_id, str(tmp_model), artifact_path="model")

    source_uri = f"{run.info.artifact_uri}/model"
    mv = client.create_model_version(name=model_name, source=source_uri, run_id=run_id)
    version = int(mv.version)
    label = version_label or f"{model_name}-m{version}"

    client.set_model_version_tag(model_name, str(version), "model_sha256", sha)
    client.set_model_version_tag(model_name, str(version), "model_version_label", label)
    if image_size is not None:
        client.set_model_version_tag(model_name, str(version), "image_size", str(int(image_size)))
    if temperature is not None:
        client.set_model_version_tag(
            model_name, str(version), "temperature", str(float(temperature))
        )
    if description:
        client.update_model_version(model_name, str(version), description=description)

    meta = build_model_metadata(
        model_name=model_name,
        registry_version=version,
        model_version_label=label,
        mlflow_run_id=run_id,
        model_sha256=sha,
        phase2_cfg=cfg2,
        phase3_cfg=cfg3,
        alias=alias,
        image_size=image_size,
        temperature=temperature,
        chosen_threshold=chosen_threshold,
    )
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        meta_path = Path(td) / str(cfg4["export"]["metadata_filename"])
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        client.log_artifact(run_id, str(meta_path), artifact_path="model")

    if alias:
        client.set_registered_model_alias(model_name, alias, str(version))

    return {
        "model_name": model_name,
        "version": version,
        "model_version_label": label,
        "run_id": run_id,
        "model_sha256": sha,
        "alias": alias,
        "reused_existing_version": False,
    }


def set_model_alias(config_path: str | Path, alias: str, version: int) -> dict[str, object]:
    """Point a registered model alias (`champion` / `candidate`) to a specific version."""
    cfg4 = load_yaml(config_path)
    m_cfg = cfg4["mlflow"]
    allowed = {str(m_cfg["champion_alias"]), str(m_cfg["candidate_alias"])}
    if alias not in allowed:
        raise ValueError(f"Unsupported alias {alias!r}; expected one of {sorted(allowed)}")
    client = _client(str(m_cfg["tracking_uri"]))
    model_name = str(m_cfg["registered_model_name"])
    mv = client.get_model_version(model_name, str(int(version)))
    client.set_registered_model_alias(model_name, alias, str(int(version)))
    return {
        "model_name": model_name,
        "alias": alias,
        "version": int(mv.version),
        "run_id": mv.run_id,
        "model_sha256": mv.tags.get("model_sha256", ""),
    }


def resolve_model_version(
    config_path: str | Path,
    *,
    version: int | None = None,
    alias: str | None = None,
) -> tuple[int, str, str, str, dict[str, str]]:
    """Return `(version, run_id, model_sha256, label, tags)` by version or alias."""
    if (version is None) == (alias is None):
        raise ValueError("Specify exactly one of `version` or `alias`.")
    cfg4 = load_yaml(config_path)
    m_cfg = cfg4["mlflow"]
    client = _client(str(m_cfg["tracking_uri"]))
    model_name = str(m_cfg["registered_model_name"])
    mv = (
        client.get_model_version_by_alias(model_name, str(alias))
        if alias is not None
        else client.get_model_version(model_name, str(int(version)))
    )
    tags = dict(mv.tags or {})
    sha = tags.get("model_sha256", "")
    label = tags.get("model_version_label", f"{model_name}-m{mv.version}")
    return int(mv.version), str(mv.run_id), str(sha), str(label), tags


def export_model_version(
    config_path: str | Path,
    *,
    version: int | None = None,
    alias: str | None = None,
    out_dir: str | Path | None = None,
    image_size: int | None = None,
    temperature: float | None = None,
    chosen_threshold: float | None = None,
) -> dict[str, object]:
    """Export exactly one registered model version + `model_meta.json` for Docker build."""
    import mlflow

    cfg4 = load_yaml(config_path)
    cfg2 = load_yaml(str(cfg4["phase2_config"]))
    cfg3 = load_yaml(str(cfg4["phase3_config"]))
    m_cfg = cfg4["mlflow"]
    exp_cfg = cfg4["export"]

    ver, run_id, expected_sha, label, tags = resolve_model_version(
        config_path, version=version, alias=alias
    )
    mlflow.set_tracking_uri(str(m_cfg["tracking_uri"]))

    target_dir = (
        Path(out_dir) if out_dir is not None else Path(str(exp_cfg["build_context_model_dir"]))
    )
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    model_filename = str(exp_cfg["model_filename"])
    meta_filename = str(exp_cfg["metadata_filename"])
    downloaded = Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=f"runs:/{run_id}/model/{model_filename}",
            tracking_uri=str(m_cfg["tracking_uri"]),
            dst_path=str(target_dir),
        )
    )
    dest_model = target_dir / model_filename
    if downloaded.resolve() != dest_model.resolve():
        shutil.move(str(downloaded), str(dest_model))

    actual_sha = file_sha256(dest_model)
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(
            f"Exported model SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )

    eff_size = (
        image_size
        if image_size is not None
        else (int(tags["image_size"]) if "image_size" in tags else None)
    )
    eff_temp = (
        temperature
        if temperature is not None
        else (float(tags["temperature"]) if "temperature" in tags else None)
    )
    meta = build_model_metadata(
        model_name=str(m_cfg["registered_model_name"]),
        registry_version=ver,
        model_version_label=label,
        mlflow_run_id=run_id,
        model_sha256=actual_sha,
        phase2_cfg=cfg2,
        phase3_cfg=cfg3,
        alias=alias,
        image_size=eff_size,
        temperature=eff_temp,
        chosen_threshold=chosen_threshold,
    )
    dest_meta = target_dir / meta_filename
    dest_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"export_dir": str(target_dir), "metadata": meta}


def main() -> None:
    parser = argparse.ArgumentParser(description="Local MLflow alias-based model registry CLI.")
    parser.add_argument("--config", default="configs/phase4.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_reg = sub.add_parser("register-champion")
    p_reg.add_argument("--description", default="Locked Phase 2 EfficientNetB0 320px winner.")

    p_exp = sub.add_parser("export")
    g = p_exp.add_mutually_exclusive_group(required=True)
    g.add_argument("--version", type=int)
    g.add_argument("--alias")
    p_exp.add_argument("--out-dir", type=Path, default=None)
    p_exp.add_argument("--image-size", type=int, default=None)
    p_exp.add_argument("--temperature", type=float, default=None)

    p_al = sub.add_parser("set-alias")
    p_al.add_argument("--alias", required=True)
    p_al.add_argument("--version", type=int, required=True)

    args = parser.parse_args()
    if args.cmd == "register-champion":
        cfg4 = load_yaml(args.config)
        m_cfg = cfg4["mlflow"]
        res = register_run_model(
            config_path=args.config,
            run_id=str(m_cfg["locked_champion_run_id"]),
            model_path=str(m_cfg["locked_champion_model_path"]),
            expected_sha256=str(m_cfg["locked_champion_model_sha256"]),
            alias=str(m_cfg["champion_alias"]),
            version_label=str(m_cfg["locked_champion_version_label"]),
            description=args.description,
        )
    elif args.cmd == "export":
        res = export_model_version(
            args.config,
            version=args.version,
            alias=args.alias,
            out_dir=args.out_dir,
            image_size=args.image_size,
            temperature=args.temperature,
        )
    else:
        res = set_model_alias(args.config, args.alias, args.version)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
