"""Unit tests for Phase 3b Step 2 BIO alignment, reading order, and decoding."""

from __future__ import annotations

from docuflow.ocr.lilt_bio import (
    LABEL2ID,
    align_entities_to_bio,
    decode_bio_to_entities,
    lines_to_reading_order_words,
    poly_to_norm_bbox,
)


def test_poly_to_norm_bbox_and_reading_order() -> None:
    box = poly_to_norm_bbox([[100, 200], [500, 200], [500, 240], [100, 240]], 1000, 2000)
    assert box == (100, 100, 500, 120)

    # Second item is slightly higher on the same row but to the right; first is left.
    lines = ["12.50", "TOTAL", "ACME STORE"]
    boxes = [
        [[600, 800], [800, 800], [800, 840], [600, 840]],
        [[100, 805], [300, 805], [300, 845], [100, 845]],
        [[100, 100], [500, 100], [500, 140], [100, 140]],
    ]
    words, norm_boxes = lines_to_reading_order_words(lines, boxes, 1000, 1000)
    assert words == ["ACME", "STORE", "TOTAL", "12.50"]
    assert all(0 <= c <= 1000 for b in norm_boxes for c in b)


def test_align_entities_to_bio_prefers_total_cue_and_avoids_cash() -> None:
    words = [
        "ACME",
        "MART",
        "NO",
        "12",
        "JALAN",
        "ABC",
        "12/05/2018",
        "CASH",
        "15.00",
        "TOTAL",
        "15.00",
    ]
    boxes = [[100, i * 60, 400, i * 60 + 40] for i in range(len(words))]
    truth = {
        "company": "ACME MART",
        "address": "NO 12 JALAN ABC",
        "date": "2018-05-12",
        "total": "15.00",
    }
    tags, matched = align_entities_to_bio(words, boxes, truth)
    assert all(matched.values())
    assert tags[0:2] == ["B-COMPANY", "I-COMPANY"]
    assert tags[2:6] == ["B-ADDRESS", "I-ADDRESS", "I-ADDRESS", "I-ADDRESS"]
    assert tags[6] == "B-DATE"
    # Must tag index 10 (after TOTAL), not index 8 (after CASH).
    assert tags[8] == "O"
    assert tags[10] == "B-TOTAL"

    decoded = decode_bio_to_entities(words, [LABEL2ID[t] for t in tags])
    assert decoded["company"]["value"] == "ACME MART"
    assert decoded["address"]["value"] == "NO 12 JALAN ABC"
    assert decoded["date"]["value"] == "12/05/2018"
    assert decoded["total"]["value"] == "15.00"
    assert all(decoded[f]["found"] for f in ("company", "date", "address", "total"))


def test_fuzzy_company_alignment_recovers_single_char_ocr_typo() -> None:
    words = ["ACNME", "TRADING", "SDN", "BHD"]
    boxes = [[100, 100, 500, 140]] * len(words)
    tags, matched = align_entities_to_bio(
        words, boxes, {"company": "ACME TRADING SDN BHD", "address": "", "date": "", "total": ""}
    )
    assert matched["company"] is True
    assert tags == ["B-COMPANY", "I-COMPANY", "I-COMPANY", "I-COMPANY"]
