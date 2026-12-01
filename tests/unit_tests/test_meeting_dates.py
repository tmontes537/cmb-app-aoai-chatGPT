"""Tests for backend/meeting_dates.py, the date logic shared by the app's
retrieval and scripts/backfill_meeting_date.py."""

from datetime import date, datetime, timezone

import pytest

from backend.meeting_dates import (
    MEETING_DATE_FIELD,
    from_index_value,
    parse_document_date,
    to_index_value,
)


@pytest.mark.parametrize("title, expected", [
    ("2025-12-17_mbc-spc_minutes_part_new_002.pdf", date(2025, 12, 17)),
    ("2023-07-26_mbc-rg_agenda_part_007.pdf", date(2023, 7, 26)),
    ("2016-09-14_mbc-reg_minutes_part_001.pdf", date(2016, 9, 14)),
    ("2025-10-29_mbc-rg_agenda.pdf", date(2025, 10, 29)),
    ("2018-06-29_ferc_agenda_part_002.pdf", date(2018, 6, 29)),
    ("2019-10-23_psnql_agenda_part_007.pdf", date(2019, 10, 23)),
    ("2026-06-10_mbc_hpa_minutes_part_new_002.pdf", date(2026, 6, 10)),
    ("2026-06-17_ferc_agenda.pdf", date(2026, 6, 17)),
    ("City Commission Minutes - July 26, 2023.pdf", date(2023, 7, 26)),
    ("Commission Agenda Sept. 3rd, 2025", date(2025, 9, 3)),
    ("After Action 26 July 2023.pdf", date(2023, 7, 26)),
    ("agenda_07-26-2023_final.pdf", date(2023, 7, 26)),
    ("Minutes 7/26/2023", date(2023, 7, 26)),
    ("Commission_Meeting_2023_07_26.pdf", date(2023, 7, 26)),
    ("Budget Workshop July 2023.pdf", date(2023, 7, 1)),
    ("https://example.org/docs/2024-02-21_mbc-rg_agenda_part_012.pdf", date(2024, 2, 21)),
])
def test_parse_document_date(title, expected):
    assert parse_document_date(title) == expected


@pytest.mark.parametrize("title", [
    "City Charter.pdf",
    "Resolution 2023-32567.pdf",
    "2023-13-45_not_a_date.pdf",
    "",
    None,
])
def test_parse_document_date_returns_none_without_a_date(title):
    assert parse_document_date(title) is None


def test_field_name():
    assert MEETING_DATE_FIELD == "meeting_date"


def test_to_index_value_is_midnight_utc():
    assert to_index_value(date(2026, 6, 17)) == "2026-06-17T00:00:00Z"


@pytest.mark.parametrize("value, expected", [
    ("2026-06-17T00:00:00Z", date(2026, 6, 17)),
    ("2026-06-17T00:00:00+00:00", date(2026, 6, 17)),
    (datetime(2026, 6, 17, tzinfo=timezone.utc), date(2026, 6, 17)),
    (date(2026, 6, 17), date(2026, 6, 17)),
    (None, None),
    ("", None),
    ("not a date", None),
])
def test_from_index_value(value, expected):
    assert from_index_value(value) == expected


def test_index_value_round_trip():
    day = date(2023, 7, 26)
    assert from_index_value(to_index_value(day)) == day
