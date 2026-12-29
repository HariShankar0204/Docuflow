"""Deterministic rule-based field extractor for SROIE receipts (company, date, address, total).

Design rules:
- Always return `value=None, found=False` rather than inventing a value.
- Tune rules strictly on `sroie_train`; evaluate once on `sroie_test`.
- `/extract` returns `decision="auto"` ONLY when all 4 fields are `found=True`.
"""

from __future__ import annotations

import re
from datetime import datetime

REQUIRED_FIELDS: tuple[str, ...] = ("company", "date", "address", "total")

# --- Company heuristics ---
_COMPANY_SKIP_RE = re.compile(
    r"^(TAX\s*INVOICE|SIMPLIFIED\s+TAX|CASH\s+BILL|RECEIPT|WELCOME|THANK\s+YOU|"
    r"OFFICIAL\s+RECEIPT|GST\s*(REG|NO|ID|\d)|SST\s*(REG|NO|ID|\d)|TEL\b|FAX\b|"
    r"PHONE\b|HP\b|H/P\b|DATE\b|TIME\b|NO\.?\s*[:#]?\s*\d|INVOICE\b|BILL\b|"
    r"TABLE\b|ORDER\b|CASHIER\b|COPY\b|CUSTOMER\b|DUPLICATE\b|ORIGINAL\b|"
    r"SUB[\s\-]*TOTAL\b|TOTAL\b|CASH\b|CHANGE\b|AMOUNT\b|BALANCE\b|TENDERED\b|"
    r"ROUNDING\b|VISA\b|MASTER\b|WWW\.|HTTP|EMAIL\b|CO\.?\s*REG\b|ROC\b|ROB\b|"
    r"REG\.?\s*NO\b|BUSINESS\s+REG)",
    re.IGNORECASE,
)
_COMPANY_LEGAL_SUFFIX_RE = re.compile(
    r"\b(S[DO0]N\.?\s*B[HNM][DO0]\.?|S\s*/\s*B|B[HNM][DO0]\.?|ENTERPRISE|ENT\.?|"
    r"CORP\.?|CORPORATION|LTD\.?|INC\.?|PLT|LLP)\b",
    re.IGNORECASE,
)
_COMPANY_ONLY_SUFFIX_RE = re.compile(
    r"^(S[DO0]N\.?\s*B[HNM][DO0]\.?|S\s*/\s*B|B[HNM][DO0]\.?|ENTERPRISE|PLT|LLP|"
    r"LTD\.?|INC\.?)(\s*\([^)]*\))?$",
    re.IGNORECASE,
)
_COMPANY_TRAILING_NOISE_RE = re.compile(
    r"\s*(?:\(\s*(?:CO\.?\s*NO\.?\s*)?\d{4,}[-\s]*[A-Z0-9]{0,3}\s*\)|"
    r"CO\.?\s*REG\.?.*|REG\.?\s*NO\.?.*|GST\s*(?:REG|NO|ID).*|ROC\s*[:.]?\s*\d.*|"
    r"TEL\s*[:.]?.*|FAX\s*[:.]?.*)$",
    re.IGNORECASE,
)
_COMPANY_LEADING_NOISE_RE = re.compile(
    r"^(?:SIMPLIFIED\s+)?(?:TAX\s+INVOICE|CASH\s+BILL|OFFICIAL\s+RECEIPT)\s*[:\-]*\s*",
    re.IGNORECASE,
)
_REG_NO_RE = re.compile(
    r"^\(?\s*(?:CO\.?\s*(?:REG|NO)\.?\s*[:.]?\s*|REG\.?\s*NO\.?\s*[:.]?\s*|ROC\s*[:.]?\s*)?"
    r"\d{4,}[-\s]*[A-Z0-9]{0,3}\s*\)?$",
    re.IGNORECASE,
)

# --- Date regexes ---
_DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(\d{4})\s*[-/\.]\s*(\d{1,2})\s*[-/\.]\s*(\d{1,2})\b"),
    re.compile(r"\b(\d{1,2})\s*[-/\.]\s*(\d{1,2})\s*[-/\.]\s*(\d{4})\b"),
    re.compile(r"\b(\d{1,2})\s*[-/\.]\s*(\d{1,2})\s*[-/\.]\s*(\d{2})\b"),
    re.compile(
        r"\b(\d{1,2})[\s\-/]+(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)[A-Z]*"
        r"[\s\-/,]+(\d{2,4})\b",
        re.IGNORECASE,
    ),
)

# --- Address heuristics ---
_ADDR_LEADING_LABEL_RE = re.compile(r"^(?:ADDRESS|ADDR|ADD)\s*[:\-]\s*", re.IGNORECASE)
_ADDR_STOP_RE = re.compile(
    r"^(TEL\b|FAX\b|PHONE\b|PH\b|HP\b|H/P\b|MOB\b|MOBILE\b|GST\b|SST\b|EMAIL\b|E-MAIL\b|"
    r"WEB\b|WWW\.|HTTP|FB\b|FACEBOOK\b|INSTAGRAM\b|TAX\s+INVOICE|SIMPLIFIED|CASH\s+BILL|"
    r"OFFICIAL\s+RECEIPT|RECEIPT\b|INVOICE\b|INV\s*NO|DOC\s*NO|BILL\s*NO|RCPT\b|DATE\b|"
    r"TIME\b|CASHIER\b|STAFF\b|OPERATOR\b|SERVED\b|QTY\b|ITEM\b|ITEMS\b|DESC\b|"
    r"DESCRIPTION\b|PRICE\b|AMOUNT\b|SUB[\s\-]*TOTAL\b|TOTAL\b|CASH\b|TABLE\b|ORDER\b|"
    r"POS\b|TERMINAL\b|COUNTER\b|MEMBER\b|CUSTOMER\b|MERCHANT\b|COPY\b|DUPLICATE\b|"
    r"REPRINT\b|WELCOME\b|THANK\b|BUSINESS\s+HOURS?\b|OPENING\b|OPEN\s+DAILY\b|"
    r"REG\.?\s*NO\b|CO\.?\s*REG\b|ROC\b|ROB\b|REF\b|CHECK\b|OUTLET\b|STORE\b|BRANCH\b)",
    re.IGNORECASE,
)
_ADDR_INLINE_CUT_RE = re.compile(
    r"\s*(?:TEL|FAX|PHONE|HP|H/P|MOBILE|GST\s*(?:REG|NO|ID)|SST\s*(?:REG|NO|ID)|"
    r"EMAIL|E-MAIL|WWW\.|HTTP|CO\.?\s*REG|REG\.?\s*NO)\b.*$",
    re.IGNORECASE,
)
_ADDR_HINT_RE = re.compile(
    r"\b(NO\.?|LOT|BLK|BLOCK|UNIT|LEVEL|FLOOR|FLR|GROUND|GRD|JALAN|JLN|LORONG|LRG|"
    r"PERSIARAN|LEBUH|TAMAN|TMN|KAWASAN|KOMPLEKS|PLAZA|MALL|BANDAR|BDR|KAMPUNG|KG|"
    r"SEKSYEN|SECTION|SEC|ROAD|RD\.?|STREET|ST\.?|AVE|AVENUE|DRIVE|DR\.?|LANE|"
    r"KUALA\s+LUMPUR|SELANGOR|JOHOR|PENANG|PULAU\s+PINANG|PERAK|MELAKA|KEDAH|"
    r"PAHANG|SABAH|SARAWAK|KELANTAN|TERENGGANU|NEGERI\s+SEMBILAN|PERLIS|PUTRAJAYA|"
    r"CYBERJAYA|PETALING\s+JAYA|SHAH\s+ALAM|SUBANG|CHERAS|PUCHONG|KLANG|IPOH|"
    r"AMPANG|SERI\s+KEMBANGAN|SETAPAK|KAJANG|BANGI|DAMANSARA|RAWANG|SEPANG|"
    r"MALAYSIA|\d{5})\b",
    re.IGNORECASE,
)
_STATE_COUNTRY_RE = re.compile(
    r"\b(MALAYSIA|SELANGOR|JOHOR|JOHOR\s+BAHRU|KUALA\s+LUMPUR|W\.?P\.?|PENANG|"
    r"PULAU\s+PINANG|PERAK|MELAKA|MALACCA|KEDAH|PAHANG|SABAH|SARAWAK|KELANTAN|"
    r"TERENGGANU|NEGERI\s+SEMBILAN|PERLIS|PUTRAJAYA|DARUL\s+EHSAN|DARUL\s+TAKZIM)\b",
    re.IGNORECASE,
)
_POSTCODE_RE = re.compile(r"\b\d{5}\b")

# --- Total heuristics ---
_AMOUNT_RE = re.compile(
    r"(?:RM|MYR|\$|S\$)?\s*(\d{1,6}(?:,\d{3})*\s*\.\s*\d{2})\b",
    re.IGNORECASE,
)
_PLAIN_AMOUNT_LINE_RE = re.compile(
    r"^(?:RM|MYR|\$|S\$)?\s*(\d{1,6}(?:,\d{3})*\s*\.\s*\d{2})\s*(?:RM|SR|Z|ZR|E)?$",
    re.IGNORECASE,
)
_TOTAL_EXCLUDE_RE = re.compile(
    r"\b(SUB[\s\-]*TOTAL|SUBTTL|TOTAL\s+(?:QTY|QUANTITY|ITEM|ITEMS|UNIT|UNITS|PCS|TAX|GST|"
    r"SST|DISC|DISCOUNT|SAVING|SAVINGS|BEFORE|EXCL\.?|EX\.?\s*TAX|EX\.?\s*GST|WEIGHT|POINT|POINTS)|"
    r"EXCL\.?\s*(?:GST|SST|TAX)|BEFORE\s+(?:GST|SST|TAX)|GST\s+SUMMARY|TAX\s+SUMMARY|"
    r"CHANGE|CASH\s+TENDERED|TENDERED|PAID|SAVINGS?|ROUNDING|ROUND\s+ADJ|"
    r"BALANCE|VISA|MASTER|DEBIT|CREDIT\s+CARD|CARD\s+NO|DEPOSIT)\b",
    re.IGNORECASE,
)
_TOTAL_PRIORITY1_RE = re.compile(
    r"\b(GRAND\s+T[O0]TA[LI1]|NET\s+T[O0]TA[LI1]|ROUNDED\s+T[O0]TA[LI1]|"
    r"FINAL\s+T[O0]TA[LI1]|T[O0]TA[LI1]\s+AFTER\s+ROUND|"
    r"T[O0]TA[LI1]\s+INCL|T[O0]TA[LI1]\s*\(\s*INCL|"
    r"T[O0]TA[LI1]\s+PAYABLE|AM[O0]UNT\s+PAYABLE|AMT\s+PAYABLE|"
    r"T[O0]TA[LI1]\s+DUE|AM[O0]UNT\s+DUE|AMT\s+DUE|"
    r"T[O0]TA[LI1]\s+SALES\s*\(?INCL|T[O0]TA[LI1]\s+AMT|"
    r"T[O0]TA[LI1]\s*\(\s*RM\s*\)|T[O0]TA[LI1]\s+RM|T[O0]TA[LI1]\s+MYR|"
    r"T[O0]TA[LI1]\s+AMOUNT)\b",
    re.IGNORECASE,
)
_TOTAL_PRIORITY2_RE = re.compile(
    r"\b(T[O0]TA[LI1]|NET\s+AMT|NET\s+AMOUNT|AM[O0]UNT\s*\(?RM\)?|PAYABLE)\b",
    re.IGNORECASE,
)


def _collapse_ws(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def normalize_company(value: str | None) -> str:
    """Normalize company name conservatively (uppercase, collapse whitespace, trim edges)."""
    if not value:
        return ""
    s = _collapse_ws(value).upper()
    return s.strip(" ,.;:-_|`'\"")


def normalize_address(value: str | None) -> str:
    """Normalize address conservatively (uppercase, collapse spaces, clean comma/dot spacing)."""
    if not value:
        return ""
    s = _collapse_ws(value).upper()
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r",+", ",", s)
    s = re.sub(r"\s*\.\s*", ". ", s)
    s = _collapse_ws(s)
    return s.strip(" ,.;:-_|`'\"")


def _parse_date_candidate(raw: str) -> str | None:
    """Validate and canonicalize a date string to YYYY-MM-DD when unambiguous."""
    compact = re.sub(r"\s*([-/.])\s*", r"\1", raw.strip())
    m = re.fullmatch(r"(\d{4})[-/\.](\d{1,2})[-/\.](\d{1,2})", compact)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1990 <= y <= 2030 and 1 <= mo <= 12 and 1 <= d <= 31:
            try:
                return datetime(y, mo, d).strftime("%Y-%m-%d")
            except ValueError:
                return None
        return None
    m = re.fullmatch(r"(\d{1,2})[-/\.](\d{1,2})[-/\.](\d{2,4})", compact)
    if m:
        a, b, y_s = int(m.group(1)), int(m.group(2)), m.group(3)
        y = (2000 + int(y_s)) if len(y_s) == 2 else int(y_s)
        if not (1990 <= y <= 2030):
            return None
        for d, mo in ((a, b), (b, a)):
            if 1 <= mo <= 12 and 1 <= d <= 31:
                try:
                    return datetime(y, mo, d).strftime("%Y-%m-%d")
                except ValueError:
                    continue
        return None
    m = re.fullmatch(
        r"(\d{1,2})[\s\-/]+(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)[A-Z]*"
        r"[\s\-/,]+(\d{2,4})",
        compact,
        re.IGNORECASE,
    )
    if m:
        d, mon, y_s = int(m.group(1)), m.group(2)[:3].title(), m.group(3)
        y = (2000 + int(y_s)) if len(y_s) == 2 else int(y_s)
        if 1990 <= y <= 2030:
            try:
                return datetime.strptime(f"{d:02d}-{mon}-{y}", "%d-%b-%Y").strftime("%Y-%m-%d")
            except ValueError:
                return None
    return None


def normalize_date(value: str | None) -> str:
    """Normalize date to ISO YYYY-MM-DD when parseable, else uppercase stripped."""
    if not value:
        return ""
    s = _collapse_ws(value).upper()
    iso = _parse_date_candidate(s)
    return iso if iso is not None else s


def normalize_total(value: str | None) -> str:
    """Normalize monetary total to fixed 2-decimal string without currency symbols or commas."""
    if not value:
        return ""
    m = _AMOUNT_RE.search(value.replace(" ", ""))
    if not m:
        return _collapse_ws(value).upper()
    try:
        return f"{float(m.group(1).replace(',', '').replace(' ', '')):.2f}"
    except ValueError:
        return _collapse_ws(value).upper()


def _clean_company_line(raw: str) -> str:
    s = _collapse_ws(raw).strip(" |_=*~`'\"-:,;")
    s = _COMPANY_LEADING_NOISE_RE.sub("", s)
    s = _COMPANY_TRAILING_NOISE_RE.sub("", s)
    return _collapse_ws(s).strip(" |_=*~`'\"-:,;")


def _is_valid_company_fragment(s: str) -> bool:
    if len(s) < 3:
        return False
    if _COMPANY_SKIP_RE.match(s) or _REG_NO_RE.match(s):
        return False
    if sum(ch.isalpha() for ch in s) < 3:
        return False
    if _parse_date_candidate(s) is not None:
        return False
    return not _ADDR_HINT_RE.search(s)


def _extract_company(lines: list[str]) -> tuple[str | None, int | None]:
    """Extract company name, preferring the first legal-entity line in top 8 receipt lines."""
    top = lines[:10]
    cleaned_top = [_clean_company_line(line) for line in top]

    # Pass 1: prefer first line carrying a legal entity suffix (skips noisy logo lines).
    for idx in range(min(len(cleaned_top), 8)):
        s = cleaned_top[idx]
        if not s or not _COMPANY_LEGAL_SUFFIX_RE.search(s):
            continue
        if _COMPANY_SKIP_RE.match(s):
            continue
        if _COMPANY_ONLY_SUFFIX_RE.match(s) and idx > 0:
            prev = cleaned_top[idx - 1]
            if _is_valid_company_fragment(prev):
                return f"{prev} {s}", idx
        if not _ADDR_HINT_RE.search(s):
            return s, idx

    # Pass 2: fallback to first valid non-address, non-skip header line.
    for idx in range(min(len(cleaned_top), 6)):
        s = cleaned_top[idx]
        if not _is_valid_company_fragment(s):
            continue
        end_idx = idx
        if idx + 1 < len(cleaned_top):
            nxt = cleaned_top[idx + 1]
            if (
                nxt
                and _COMPANY_LEGAL_SUFFIX_RE.search(nxt)
                and not _ADDR_HINT_RE.search(nxt)
                and len(nxt) <= 45
                and not _COMPANY_SKIP_RE.match(nxt)
            ):
                s = f"{s} {nxt}"
                end_idx = idx + 1
        return s, end_idx
    return None, None


def _extract_address(lines: list[str], company_end_idx: int | None) -> str | None:
    """Extract address lines following company name and stop cleanly at postcode/non-address."""
    start = (company_end_idx + 1) if company_end_idx is not None else 0
    end_limit = min(len(lines), start + 12)
    collected: list[str] = []
    started = False

    for idx in range(start, end_limit):
        raw = _collapse_ws(lines[idx]).strip(" |_=*~`[]")
        raw = _ADDR_LEADING_LABEL_RE.sub("", raw)
        if not raw:
            continue
        if not started and _REG_NO_RE.match(raw):
            continue
        if _ADDR_STOP_RE.match(raw):
            if started:
                break
            continue

        line = _ADDR_INLINE_CUT_RE.sub("", raw).strip(" |_=*~`[]-")
        if not line:
            if started:
                break
            continue
        if _REG_NO_RE.match(line):
            if started:
                break
            continue

        has_hint = bool(_ADDR_HINT_RE.search(line))
        has_postcode = bool(_POSTCODE_RE.search(line))
        has_state = bool(_STATE_COUNTRY_RE.search(line))

        if not started:
            if has_hint or has_postcode:
                started = True
                collected.append(line)
                if has_postcode and has_state:
                    break
            continue

        if len(collected) >= 5:
            break
        if _ADDR_STOP_RE.match(line) or re.fullmatch(r"[\d\W]+", line):
            break

        prev_had_postcode = bool(_POSTCODE_RE.search(collected[-1]))
        if prev_had_postcode:
            # Allow one short state/country continuation line only (e.g., "SELANGOR", "MALAYSIA").
            if has_state and len(line.split()) <= 4:
                collected.append(line)
            break

        # Stop if a line has no address hints after we already collected >=2 lines and looks like
        # unrelated boilerplate (e.g., email/tagline/currency line).
        if (
            len(collected) >= 2
            and not has_hint
            and not has_state
            and not any(ch.isdigit() for ch in line)
        ):
            break

        collected.append(line)
        if has_postcode and has_state:
            break

    if not collected:
        return None
    addr = _collapse_ws(" ".join(collected)).strip(" ,;|-")
    if len(addr) < 8 or not any(ch.isalpha() for ch in addr):
        return None
    return addr


def _extract_date(lines: list[str]) -> str | None:
    """Find best valid date, preferring lines that mention `DATE`."""
    preferred: list[str] = []
    fallback: list[str] = []
    for line in lines:
        has_kw = bool(re.search(r"\bDATE\b", line, re.IGNORECASE))
        for pat in _DATE_PATTERNS:
            for m in pat.finditer(line):
                raw = m.group(0)
                if _parse_date_candidate(raw) is not None:
                    if has_kw:
                        preferred.append(raw)
                    else:
                        fallback.append(raw)
    if preferred:
        return preferred[0]
    if fallback:
        return fallback[0]
    return None


def _clean_amount_str(raw: str) -> str:
    return raw.replace(" ", "").replace(",", "")


def _extract_total(lines: list[str]) -> str | None:
    """Find final total amount using keyword priority (never subtotal/cash/change/tax)."""
    p1_hits: list[tuple[float, str]] = []
    p2_hits: list[tuple[float, str]] = []
    n = len(lines)

    for idx, line in enumerate(lines):
        if _TOTAL_EXCLUDE_RE.search(line):
            continue
        is_p1 = bool(_TOTAL_PRIORITY1_RE.search(line))
        is_p2 = bool(_TOTAL_PRIORITY2_RE.search(line))
        if not (is_p1 or is_p2):
            continue

        matches = _AMOUNT_RE.findall(line)
        cand: str | None = matches[-1] if matches else None
        if cand is None:
            for lookahead in range(1, 3):
                if idx + lookahead < n:
                    nxt = lines[idx + lookahead].strip()
                    pm = _PLAIN_AMOUNT_LINE_RE.match(nxt)
                    if pm:
                        cand = pm.group(1)
                        break
        if cand is None:
            continue
        clean = _clean_amount_str(cand)
        try:
            val = float(clean)
        except ValueError:
            continue
        if val <= 0.0:
            continue
        entry = (val, f"{val:.2f}")
        if is_p1:
            p1_hits.append(entry)
        else:
            p2_hits.append(entry)

    if p1_hits:
        return max(p1_hits, key=lambda pair: pair[0])[1]
    if p2_hits:
        return max(p2_hits, key=lambda pair: pair[0])[1]
    return None


def extract_receipt_fields(lines: list[str]) -> dict[str, object]:
    """Extract SROIE fields (`company`, `date`, `address`, `total`) and routing decision.

    Returns dict with:
    - `fields`: list of `{name, value, found, source}`
    - `decision`: `"auto"` only if ALL 4 fields have `found=True`, else `"review"`
    - `review_reason`: `None` if auto, else `"missing_fields"`
    """
    company, comp_end = _extract_company(lines)
    address = _extract_address(lines, comp_end)
    date_val = _extract_date(lines)
    total_val = _extract_total(lines)

    values = {
        "company": company,
        "date": date_val,
        "address": address,
        "total": total_val,
    }
    fields: list[dict[str, object]] = [
        {
            "name": name,
            "value": values[name],
            "found": values[name] is not None,
            "source": "rule",
        }
        for name in REQUIRED_FIELDS
    ]
    all_found = all(bool(f["found"]) for f in fields)
    return {
        "fields": fields,
        "decision": "auto" if all_found else "review",
        "review_reason": None if all_found else "missing_fields",
    }


def fields_match(field_name: str, pred: str | None, truth: str) -> tuple[bool, bool]:
    """Return `(exact_match, normalized_match)` comparing predicted field against ground truth."""
    if pred is None:
        return False, False
    exact = pred.strip() == truth.strip()
    if field_name == "company":
        norm = normalize_company(pred) == normalize_company(truth)
    elif field_name == "address":
        norm = normalize_address(pred) == normalize_address(truth)
    elif field_name == "date":
        norm = normalize_date(pred) == normalize_date(truth)
    elif field_name == "total":
        norm = normalize_total(pred) == normalize_total(truth)
    else:
        raise ValueError(f"Unknown field name: {field_name}")
    return exact, norm
