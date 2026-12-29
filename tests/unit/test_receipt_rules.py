"""Unit tests for receipt field rules, normalization, and optional Tesseract smoke check."""

from __future__ import annotations

import pytest
from PIL import Image, ImageDraw

from docuflow.ocr.receipt_rules import extract_receipt_fields, fields_match, normalize_date
from docuflow.ocr.tesseract_ocr import is_tesseract_available, run_ocr


def test_extract_receipt_fields_happy_path_auto() -> None:
    lines = [
        "ACME TRADING",
        "SDN BHD",
        "(123456-A)",
        "NO. 12, JALAN CONTOH 1,",
        "47301 PETALING JAYA, SELANGOR",
        "TEL: 03-12345678",
        "DATE: 15/03/2018",
        "SUBTOTAL 10.00",
        "TOTAL QTY 2",
        "GRAND TOTAL RM 10.60",
        "CASH TENDERED 20.00",
        "CHANGE 9.40",
    ]
    res = extract_receipt_fields(lines)
    assert res["decision"] == "auto"
    assert res["review_reason"] is None
    fmap = {f["name"]: f for f in res["fields"]}  # type: ignore[union-attr]
    assert fmap["company"]["value"] == "ACME TRADING SDN BHD"
    assert fmap["company"]["found"] is True
    assert fmap["date"]["value"] == "15/03/2018"
    assert fmap["address"]["value"] == "NO. 12, JALAN CONTOH 1, 47301 PETALING JAYA, SELANGOR"
    assert fmap["total"]["value"] == "10.60"

    assert fields_match("total", "10.60", "RM 10.60") == (False, True)
    assert fields_match("date", "15/03/2018", "2018-03-15") == (False, True)
    assert fields_match("company", "ACME TRADING SDN BHD", "ACME TRADING SDN BHD") == (True, True)


def test_extract_receipt_fields_never_guesses_missing_and_routes_to_review() -> None:
    lines = [
        "TAX INVOICE",
        "SUBTOTAL 12.00",
        "CASH TENDERED 20.00",
        "CHANGE 8.00",
    ]
    res = extract_receipt_fields(lines)
    assert res["decision"] == "review"
    assert res["review_reason"] == "missing_fields"
    fmap = {f["name"]: f for f in res["fields"]}  # type: ignore[union-attr]
    assert fmap["company"]["found"] is False and fmap["company"]["value"] is None
    assert fmap["date"]["found"] is False and fmap["date"]["value"] is None
    assert fmap["address"]["found"] is False and fmap["address"]["value"] is None
    assert fmap["total"]["found"] is False and fmap["total"]["value"] is None


def test_extract_total_handles_next_line_amount_and_ignores_subtotal() -> None:
    lines = [
        "SAMPLE MART ENTERPRISE",
        "LOT 5, JALAN BARU, 50000 KUALA LUMPUR",
        "DATE 2019-07-04",
        "SUBTOTAL 50.00",
        "TOTAL (RM)",
        "53.00",
    ]
    res = extract_receipt_fields(lines)
    assert res["decision"] == "auto"
    fmap = {f["name"]: f for f in res["fields"]}  # type: ignore[union-attr]
    assert fmap["total"]["value"] == "53.00"
    assert normalize_date("04 Jul 2019") == "2019-07-04"


def test_fields_match_none_is_false() -> None:
    assert fields_match("total", None, "10.00") == (False, False)
    with pytest.raises(ValueError, match="Unknown field"):
        fields_match("vat", "5.00", "5.00")


def test_tesseract_ocr_binary_smoke() -> None:
    if not is_tesseract_available():
        pytest.skip("tesseract binary not installed")
    img = Image.new("L", (400, 120), color=255)
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "TOTAL 12.50", fill=0)
    lines, latency_ms = run_ocr(img, psm=6)
    assert latency_ms >= 0.0
    assert isinstance(lines, list)
