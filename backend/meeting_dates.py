"""Meeting dates: parsing them out of document titles, and the `meeting_date`
search index field that stores them.

Shared by backend/retrieval.py (recency-aware retrieval) and
scripts/backfill_meeting_date.py (which fills the index field), so the two
cannot drift. Standard library only: the backfill script imports this module
without loading the app's settings.
"""

import re
from datetime import date
from typing import Optional

# Name of the sortable / filterable Edm.DateTimeOffset index field.
MEETING_DATE_FIELD = "meeting_date"

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
MONTH = (
    r"(?P<month>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|"
    r"july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)"
)
YEAR = r"(?P<year>(?:19|20)\d{2})"

ISO_DATE_RE = re.compile(
    r"(?<!\d)" + YEAR + r"[-_./](?P<m>\d{1,2})[-_./](?P<d>\d{1,2})(?!\d)"
)
US_DATE_RE = re.compile(
    r"(?<!\d)(?P<m>\d{1,2})[-/.](?P<d>\d{1,2})[-/.]" + YEAR + r"(?!\d)"
)
MONTH_DAY_YEAR_RE = re.compile(
    r"\b" + MONTH + r"\.?[\s_-]+(?P<d>\d{1,2})(?:st|nd|rd|th)?,?[\s_-]+" + YEAR + r"(?!\d)",
    re.IGNORECASE,
)
DAY_MONTH_YEAR_RE = re.compile(
    r"(?<!\d)(?P<d>\d{1,2})(?:st|nd|rd|th)?[\s_-]+" + MONTH + r"\.?,?[\s_-]+" + YEAR + r"(?!\d)",
    re.IGNORECASE,
)
MONTH_YEAR_RE = re.compile(
    r"\b" + MONTH + r"\.?,?[\s_-]+(?:of\s+)?" + YEAR + r"(?!\d)",
    re.IGNORECASE,
)

# Patterns that identify one specific day, in the order they are tried.
FULL_DATE_PATTERNS = (ISO_DATE_RE, MONTH_DAY_YEAR_RE, DAY_MONTH_YEAR_RE, US_DATE_RE)


def safe_date(year, month, day) -> Optional[date]:
    try:
        return date(int(year), int(month), int(day))
    except (TypeError, ValueError):
        return None


def month_number(name: str) -> int:
    return _MONTHS[name[:3].lower()]


def match_date(match) -> Optional[date]:
    """The date a FULL_DATE_PATTERNS match stands for (None if not a real date)."""
    groups = match.groupdict()
    month = groups.get("m") or month_number(groups["month"])
    return safe_date(groups["year"], month, groups["d"])


def parse_document_date(text: Optional[str]) -> Optional[date]:
    """The first date found in a document title or file name, e.g.
    "2023-07-26_mbc-rg_agenda_part_007.pdf" or "Minutes July 26, 2023.pdf"."""
    if not text:
        return None

    found = []
    for pattern in FULL_DATE_PATTERNS:
        for match in pattern.finditer(text):
            parsed = match_date(match)
            if parsed:
                found.append((match.start(), parsed))
    if found:
        return min(found)[1]

    match = MONTH_YEAR_RE.search(text)
    if match:
        return safe_date(match["year"], month_number(match["month"]), 1)
    return None


def to_index_value(day: date) -> str:
    """How a meeting date is stored in (and compared against) the index field:
    midnight UTC of that calendar day."""
    return f"{day.isoformat()}T00:00:00Z"


def from_index_value(value) -> Optional[date]:
    """The calendar day of a `meeting_date` value read back from the index."""
    if not value:
        return None
    if isinstance(value, date):
        return date(value.year, value.month, value.day)
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None
