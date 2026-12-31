"""Unit tests verifying the golden-set CI gate blocks worse/tampered candidates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tests" / "golden"))
from check_candidate import _file_sha256, evaluate_golden_gate  # noqa: E402


def _write_pred(
    path: Path,
    golden_df: pd.DataFrame,
    golden_sha: str,
    model_sha: str,
    overrides: dict[str, str] | None = None,
    latency_p95: float | None = 120.0,
) -> None:
    overrides = overrides or {}
    preds = [
        {
            "sample_id": str(row["sample_id"]),
            "predicted_label": overrides.get(str(row["sample_id"]), str(row["label"])),
        }
        for _, row in golden_df.iterrows()
    ]
    path.write_text(
        json.dumps(
            {
                "model_version": path.stem,
                "model_sha256": model_sha,
                "golden_csv_sha256": golden_sha,
                "latency_ms": {"p95": latency_p95},
                "predictions": preds,
            }
        ),
        encoding="utf-8",
    )


def test_golden_gate_pass_and_failure_cases(tmp_path: Path) -> None:
    golden_csv = REPO_ROOT / "data/manifests/golden.csv"
    golden_lock = REPO_ROOT / "data/manifests/golden_lock.json"
    gate_cfg = REPO_ROOT / "configs/gate.yaml"
    data_cfg = REPO_ROOT / "configs/data.yaml"
    golden_df = pd.read_csv(golden_csv, dtype=str)
    gsha = _file_sha256(golden_csv)

    champ = tmp_path / "champion.json"
    cand_ok = tmp_path / "cand_ok.json"
    cand_bad_macro = tmp_path / "cand_bad_macro.json"
    cand_bad_class = tmp_path / "cand_bad_class.json"
    cand_bad_hash = tmp_path / "cand_bad_hash.json"

    _write_pred(champ, golden_df, gsha, "1" * 64)
    _write_pred(cand_ok, golden_df, gsha, "2" * 64)
    ok_res = evaluate_golden_gate(
        champion_path=champ,
        candidate_path=cand_ok,
        golden_csv=golden_csv,
        golden_lock=golden_lock,
        gate_config=gate_cfg,
        data_config=data_cfg,
    )
    assert ok_res["passed"] is True

    # Flip 10 form labels -> drops macro-F1 AND form F1 by > 5 pts.
    form_ids = golden_df[golden_df["label"] == "form"]["sample_id"].tolist()[:10]
    _write_pred(cand_bad_macro, golden_df, gsha, "3" * 64, {i: "letter" for i in form_ids})
    bad_macro = evaluate_golden_gate(
        champion_path=champ,
        candidate_path=cand_bad_macro,
        golden_csv=golden_csv,
        golden_lock=golden_lock,
        gate_config=gate_cfg,
        data_config=data_cfg,
    )
    assert bad_macro["passed"] is False
    assert any("macro-F1 regression" in f for f in bad_macro["failures"])
    assert any("per-class F1 drop" in f for f in bad_macro["failures"])

    # Champion weak on form+memo (10 each); candidate fixes memo, breaks 6 more form.
    champ_mixed = tmp_path / "champ_mixed.json"
    memo_ids = golden_df[golden_df["label"] == "memo"]["sample_id"].tolist()[:10]
    extra_form_ids = golden_df[golden_df["label"] == "form"]["sample_id"].tolist()[10:16]
    _write_pred(
        champ_mixed,
        golden_df,
        gsha,
        "4" * 64,
        {**{i: "letter" for i in form_ids}, **{i: "email" for i in memo_ids}},
    )
    _write_pred(
        cand_bad_class,
        golden_df,
        gsha,
        "5" * 64,
        {i: "letter" for i in form_ids + extra_form_ids},
    )
    bad_cls = evaluate_golden_gate(
        champion_path=champ_mixed,
        candidate_path=cand_bad_class,
        golden_csv=golden_csv,
        golden_lock=golden_lock,
        gate_config=gate_cfg,
        data_config=data_cfg,
    )
    assert bad_cls["passed"] is False
    assert bad_cls["candidate_macro_f1"] >= bad_cls["champion_macro_f1"]
    assert any("form" in f for f in bad_cls["failures"])

    # Wrong golden SHA-256 must fail.
    _write_pred(cand_bad_hash, golden_df, "f" * 64, "6" * 64)
    bad_sha = evaluate_golden_gate(
        champion_path=champ,
        candidate_path=cand_bad_hash,
        golden_csv=golden_csv,
        golden_lock=golden_lock,
        gate_config=gate_cfg,
        data_config=data_cfg,
    )
    assert bad_sha["passed"] is False
    assert any("golden_csv_sha256 mismatch" in f for f in bad_sha["failures"])

    # Latency gate activates when max_cpu_p95_latency_ms is non-null.
    strict_gate = tmp_path / "gate_lat.yaml"
    g_obj = yaml.safe_load(gate_cfg.read_text(encoding="utf-8"))
    g_obj["gate"]["max_cpu_p95_latency_ms"] = 100.0
    strict_gate.write_text(yaml.safe_dump(g_obj), encoding="utf-8")
    bad_lat = evaluate_golden_gate(
        champion_path=champ,
        candidate_path=cand_ok,
        golden_csv=golden_csv,
        golden_lock=golden_lock,
        gate_config=strict_gate,
        data_config=data_cfg,
    )
    assert bad_lat["passed"] is False
    assert any("latency" in f for f in bad_lat["failures"])
