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


def test_golden_gate_slightly_over_and_under_five_point_single_class_drop(
    tmp_path: Path,
) -> None:
    """Verify exact boundary: 1-class drop just > 5 pts FAILS; < 5 pts PASSES (macro-F1 >=)."""
    golden_csv = REPO_ROOT / "data/manifests/golden.csv"
    golden_lock = REPO_ROOT / "data/manifests/golden_lock.json"
    gate_cfg = REPO_ROOT / "configs/gate.yaml"
    data_cfg = REPO_ROOT / "configs/data.yaml"
    golden_df = pd.read_csv(golden_csv, dtype=str)
    gsha = _file_sha256(golden_csv)

    form_ids = golden_df[golden_df["label"] == "form"]["sample_id"].tolist()
    memo_ids = golden_df[golden_df["label"] == "memo"]["sample_id"].tolist()
    letter_ids = golden_df[golden_df["label"] == "letter"]["sample_id"].tolist()
    email_ids = golden_df[golden_df["label"] == "email"]["sample_id"].tolist()

    # Champion makes 10 errors on form (predicted letter), 10 on memo (email),
    # and 10 on letter (memo). Each affected class has room for clean +/- swaps.
    # For a single class with 50 true samples:
    # - Base form: TP=40, FN=10, FP=0 -> F1 = 80/90 = 0.8889
    # - Flip 4 more form -> letter (FP on letter): TP=36, FN=14 -> F1 = 72/86 = 0.8372 (-0.0517!)
    # - Flip 3 more form -> letter (FP on letter): TP=37, FN=13 -> F1 = 74/87 = 0.8506 (-0.0383!)
    # Fix all 10 memo errors and 6 email errors so macro-F1 is STRICTLY HIGHER in both candidates.
    champ_overrides = {
        **{i: "letter" for i in form_ids[:10]},
        **{i: "email" for i in memo_ids[:10]},
        **{i: "memo" for i in letter_ids[:10]},
        **{i: "budget" for i in email_ids[:10]},
    }
    champ = tmp_path / "champ_boundary.json"
    cand_over = tmp_path / "cand_just_over_5pts.json"
    cand_under = tmp_path / "cand_under_5pts.json"

    _write_pred(champ, golden_df, gsha, "a" * 64, champ_overrides)

    # Just over 5 pts drop on `form` (delta = -0.0517), macro-F1 strictly higher.
    over_overrides = {
        **{i: "letter" for i in form_ids[:14]},
        **{i: "memo" for i in letter_ids[:10]},
    }
    _write_pred(cand_over, golden_df, gsha, "b" * 64, over_overrides)

    # Under 5 pts drop on `form` (delta = -0.0383), macro-F1 strictly higher.
    under_overrides = {
        **{i: "letter" for i in form_ids[:13]},
        **{i: "memo" for i in letter_ids[:10]},
    }
    _write_pred(cand_under, golden_df, gsha, "c" * 64, under_overrides)

    res_over = evaluate_golden_gate(
        champion_path=champ,
        candidate_path=cand_over,
        golden_csv=golden_csv,
        golden_lock=golden_lock,
        gate_config=gate_cfg,
        data_config=data_cfg,
    )
    form_delta_over = res_over["per_class"]["form"]["delta"]
    assert res_over["candidate_macro_f1"] >= res_over["champion_macro_f1"]
    assert -0.06 < form_delta_over < -0.05, f"Expected just over 5pt drop, got {form_delta_over}"
    assert res_over["passed"] is False
    assert any("form" in f for f in res_over["failures"])

    res_under = evaluate_golden_gate(
        champion_path=champ,
        candidate_path=cand_under,
        golden_csv=golden_csv,
        golden_lock=golden_lock,
        gate_config=gate_cfg,
        data_config=data_cfg,
    )
    form_delta_under = res_under["per_class"]["form"]["delta"]
    assert res_under["candidate_macro_f1"] >= res_under["champion_macro_f1"]
    assert -0.05 < form_delta_under < 0.0, f"Expected under 5pt drop, got {form_delta_under}"
    assert res_under["passed"] is True, f"Unexpected failures: {res_under['failures']}"
