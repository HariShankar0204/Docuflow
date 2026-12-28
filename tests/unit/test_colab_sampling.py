"""Unit tests for Colab uniform label-index selection helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "colab_download_rvl_cdip.py"
_SPEC = importlib.util.spec_from_file_location("colab_download_rvl_cdip", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_select_uniform_rows_is_deterministic_with_seed() -> None:
    labels_by_class = {
        0: [(0, i) for i in range(100)],
        1: [(1, i) for i in range(100)],
    }
    first = _MOD.select_uniform_rows(labels_by_class, images_per_class=10, seed=42)
    second = _MOD.select_uniform_rows(labels_by_class, images_per_class=10, seed=42)
    assert first == second
    assert len(first[0]) == 10
    assert len(first[1]) == 10
    assert len(set(first[0])) == 10


def test_normalize_label_fixes_advertissement() -> None:
    assert _MOD._normalize_label("advertissement") == "advertisement"
    assert _MOD._normalize_label("news_article") == "news article"
