"""Convert OCR line polygons to reading-order words, [0, 1000] boxes, BIO tags, and entities.

Rules:
- Ground truth is used ONLY by `align_entities_to_bio` during training label construction.
- Prediction/inference uses OCR words + boxes ONLY (never ground truth).
- Never print, log, or persist receipt text inside tracked files.
"""

from __future__ import annotations

import difflib
import re

from docuflow.ocr.receipt_rules import (
    REQUIRED_FIELDS,
    _parse_date_candidate,
    normalize_date,
    normalize_total,
)

ENTITY_TYPES: tuple[str, ...] = ("COMPANY", "DATE", "ADDRESS", "TOTAL")
LABEL_LIST: list[str] = [
    "O",
    "B-COMPANY",
    "I-COMPANY",
    "B-DATE",
    "I-DATE",
    "B-ADDRESS",
    "I-ADDRESS",
    "B-TOTAL",
    "I-TOTAL",
]
LABEL2ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(LABEL_LIST)}
ID2LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(LABEL_LIST)}

_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]+")
_TOTAL_CUE_RE = re.compile(r"\b(TOTAL|GRAND|AMOUNT|PAYABLE|DUE|NET|AMT)\b", re.IGNORECASE)
_TOTAL_BAD_CUE_RE = re.compile(
    r"\b(CASH|CHANGE|GST|SST|TAX|SUB[\s\-]*TOTAL|ROUNDING|BALANCE|TENDERED|DISCOUNT|QTY)\b",
    re.IGNORECASE,
)


def _alnum(text: str) -> str:
    return _NON_ALNUM_RE.sub("", text.upper())


def _clamp1000(val: float) -> int:
    return max(0, min(1000, int(round(val))))


def poly_to_norm_bbox(
    poly: list[list[float]], width: int, height: int
) -> tuple[int, int, int, int]:
    """Convert a 4-point polygon to an axis-aligned `[x0, y0, x1, y1]` box in `[0, 1000]`."""
    xs = [float(pt[0]) for pt in poly]
    ys = [float(pt[1]) for pt in poly]
    w = max(1, int(width))
    h = max(1, int(height))
    x0 = _clamp1000(min(xs) * 1000.0 / w)
    y0 = _clamp1000(min(ys) * 1000.0 / h)
    x1 = _clamp1000(max(xs) * 1000.0 / w)
    y1 = _clamp1000(max(ys) * 1000.0 / h)
    return (x0, y0, max(x0, x1), max(y0, y1))


def lines_to_reading_order_words(
    lines: list[str],
    boxes: list[list[list[float]]],
    width: int,
    height: int,
) -> tuple[list[str], list[list[int]]]:
    """Split OCR lines into reading-order words with proportional normalized `[0, 1000]` boxes."""
    if not lines or not boxes:
        return [], []
    n = min(len(lines), len(boxes))
    items: list[tuple[str, tuple[int, int, int, int], float, float]] = []
    heights: list[float] = []
    for idx in range(n):
        text = str(lines[idx]).strip()
        if not text:
            continue
        x0, y0, x1, y1 = poly_to_norm_bbox(boxes[idx], width, height)
        lh = max(1.0, float(y1 - y0))
        yc = (y0 + y1) / 2.0
        items.append((text, (x0, y0, x1, y1), yc, lh))
        heights.append(lh)

    if not items:
        return [], []

    # Sort top-to-bottom, then cluster horizontally aligned boxes into visual rows.
    items.sort(key=lambda it: (it[2], it[1][0]))
    sorted_h = sorted(heights)
    med_h = sorted_h[len(sorted_h) // 2]
    row_tol = max(6.0, 0.5 * med_h)

    rows: list[list[tuple[str, tuple[int, int, int, int], float, float]]] = []
    cur_row: list[tuple[str, tuple[int, int, int, int], float, float]] = [items[0]]
    cur_yc = items[0][2]
    for it in items[1:]:
        if abs(it[2] - cur_yc) <= row_tol:
            cur_row.append(it)
            cur_yc = sum(x[2] for x in cur_row) / len(cur_row)
        else:
            rows.append(cur_row)
            cur_row = [it]
            cur_yc = it[2]
    rows.append(cur_row)

    words: list[str] = []
    word_boxes: list[list[int]] = []
    for row in rows:
        row.sort(key=lambda it: it[1][0])
        for text, (x0, y0, x1, y1), _, _ in row:
            total_len = max(1, len(text))
            span_w = max(0, x1 - x0)
            for m in re.finditer(r"\S+", text):
                w_txt = m.group(0)
                wx0 = _clamp1000(x0 + (m.start() / total_len) * span_w)
                wx1 = _clamp1000(x0 + (m.end() / total_len) * span_w)
                words.append(w_txt)
                word_boxes.append([wx0, y0, max(wx0, wx1), y1])
    return words, word_boxes


def _span_is_free(tags: list[str], start: int, end: int) -> bool:
    return all(tags[k] == "O" for k in range(start, end))


def _apply_bio(tags: list[str], entity: str, start: int, end: int) -> None:
    tags[start] = f"B-{entity}"
    for k in range(start + 1, end):
        tags[k] = f"I-{entity}"


def _find_exact_alnum_spans(
    word_alnums: list[str],
    target_alnum: str,
    tags: list[str],
    *,
    max_words: int = 40,
) -> list[tuple[int, int]]:
    if not target_alnum:
        return []
    n = len(word_alnums)
    tlen = len(target_alnum)
    matches: list[tuple[int, int]] = []
    for i in range(n):
        if tags[i] != "O" or not word_alnums[i]:
            continue
        acc = ""
        for j in range(i, min(n, i + max_words)):
            if tags[j] != "O":
                break
            acc += word_alnums[j]
            if len(acc) == tlen:
                if acc == target_alnum:
                    matches.append((i, j + 1))
                break
            if len(acc) > tlen:
                break
    return matches


def _score_total_candidate(
    words: list[str],
    boxes: list[list[int]],
    start: int,
    end: int,
) -> tuple[int, int, int]:
    """Rank competing `total` matches: prefer TOTAL cue, avoid CASH/CHANGE/TAX, then bottom."""
    y_center = (boxes[start][1] + boxes[start][3]) // 2
    ctx_left = " ".join(words[max(0, start - 6) : start])
    same_row_left = " ".join(
        words[k]
        for k in range(max(0, start - 6), start)
        if abs(((boxes[k][1] + boxes[k][3]) // 2) - y_center) <= 18
    )
    cue_text = same_row_left if same_row_left else ctx_left
    has_bad = 1 if _TOTAL_BAD_CUE_RE.search(cue_text) else 0
    has_good = 1 if _TOTAL_CUE_RE.search(cue_text) else 0
    return (has_good - has_bad, 1 if not has_bad else 0, y_center)


def _find_fuzzy_span(
    word_alnums: list[str],
    target_alnum: str,
    tags: list[str],
    *,
    min_ratio: float = 0.85,
    max_extra_words: int = 3,
) -> tuple[int, int] | None:
    """Fuzzy training-only alignment for `company`/`address` when OCR has 1-2 char typos."""
    tlen = len(target_alnum)
    if tlen < 6:
        return None
    n = len(word_alnums)
    best_score = min_ratio
    best_span: tuple[int, int] | None = None
    lo_len = max(4, int(tlen * 0.82))
    hi_len = int(tlen * 1.18) + 2
    for i in range(n):
        if tags[i] != "O" or not word_alnums[i]:
            continue
        acc = ""
        for j in range(i, min(n, i + 35 + max_extra_words)):
            if tags[j] != "O":
                break
            acc += word_alnums[j]
            alen = len(acc)
            if alen < lo_len:
                continue
            if alen > hi_len:
                break
            # Fast length-ratio bound before SequenceMatcher.
            ratio = difflib.SequenceMatcher(None, acc, target_alnum).ratio()
            if ratio > best_score:
                best_score = ratio
                best_span = (i, j + 1)
    return best_span


def align_entities_to_bio(
    words: list[str],
    boxes: list[list[int]],
    truth_entities: dict[str, str],
) -> tuple[list[str], dict[str, bool]]:
    """Align SROIE ground-truth entities to OCR words as BIO tags (TRAINING ONLY)."""
    tags = ["O"] * len(words)
    word_alnums = [_alnum(w) for w in words]
    matched: dict[str, bool] = {f: False for f in REQUIRED_FIELDS}

    # Specificity order avoids short numeric `total` claiming tokens inside `address` or `date`.
    for field in ("address", "company", "date", "total"):
        entity = field.upper()
        truth = str(truth_entities.get(field, "")).strip()
        if not truth or not words:
            continue
        t_alnum = _alnum(truth)
        spans = _find_exact_alnum_spans(word_alnums, t_alnum, tags)

        if not spans and field == "date":
            target_iso = normalize_date(truth)
            for i in range(len(words)):
                if tags[i] != "O":
                    continue
                for j in range(i, min(len(words), i + 5)):
                    if tags[j] != "O":
                        break
                    cand = " ".join(words[i : j + 1])
                    if _parse_date_candidate(cand) == target_iso:
                        spans.append((i, j + 1))
                        break

        if not spans and field == "total":
            target_amt = normalize_total(truth)
            for i in range(len(words)):
                if tags[i] != "O":
                    continue
                for j in range(i, min(len(words), i + 3)):
                    if tags[j] != "O":
                        break
                    cand = " ".join(words[i : j + 1])
                    if any(ch.isdigit() for ch in cand) and normalize_total(cand) == target_amt:
                        spans.append((i, j + 1))
                        break

        chosen: tuple[int, int] | None = None
        if spans:
            if field == "total":
                chosen = max(
                    spans, key=lambda sp: _score_total_candidate(words, boxes, sp[0], sp[1])
                )
            else:
                chosen = spans[0]
        elif field in ("company", "address"):
            chosen = _find_fuzzy_span(word_alnums, t_alnum, tags, min_ratio=0.85)

        if chosen is not None and _span_is_free(tags, chosen[0], chosen[1]):
            _apply_bio(tags, entity, chosen[0], chosen[1])
            matched[field] = True

    return tags, matched


def decode_bio_to_entities(
    words: list[str],
    word_label_ids: list[int],
    word_confidences: list[float] | None = None,
) -> dict[str, dict[str, object]]:
    """Decode predicted word-level BIO tag IDs into `{company, date, address, total}` values."""
    n = min(len(words), len(word_label_ids))
    confs = word_confidences if word_confidences is not None else [1.0] * n

    spans_by_entity: dict[str, list[tuple[int, int, float]]] = {e: [] for e in ENTITY_TYPES}
    cur_ent: str | None = None
    cur_start = 0

    def _flush(end_idx: int) -> None:
        if cur_ent is None:
            return
        avg_conf = sum(confs[cur_start:end_idx]) / max(1, end_idx - cur_start)
        spans_by_entity[cur_ent].append((cur_start, end_idx, avg_conf))

    for i in range(n):
        lbl = ID2LABEL.get(int(word_label_ids[i]), "O")
        if lbl == "O":
            _flush(i)
            cur_ent = None
            continue
        prefix, ent = lbl.split("-", 1)
        if prefix == "B" or ent != cur_ent:
            _flush(i)
            cur_ent = ent
            cur_start = i
    _flush(n)

    fields_out: dict[str, dict[str, object]] = {}
    for field in REQUIRED_FIELDS:
        ent = field.upper()
        spans = spans_by_entity[ent]
        if not spans:
            fields_out[field] = {"name": field, "value": None, "found": False, "source": "lilt"}
            continue
        # Merge adjacent ADDRESS/COMPANY spans broken by at most 1 stray `O` token.
        if field in ("address", "company") and len(spans) > 1:
            merged: list[tuple[int, int, float]] = [spans[0]]
            for sp in spans[1:]:
                prev_s, prev_e, prev_c = merged[-1]
                if sp[0] - prev_e <= 1:
                    merged[-1] = (prev_s, sp[1], max(prev_c, sp[2]))
                else:
                    merged.append(sp)
            spans = merged
        best = max(spans, key=lambda sp: (sp[2], sp[1] - sp[0]))
        value = " ".join(words[best[0] : best[1]]).strip()
        fields_out[field] = {
            "name": field,
            "value": value if value else None,
            "found": bool(value),
            "source": "lilt",
        }
    return fields_out
