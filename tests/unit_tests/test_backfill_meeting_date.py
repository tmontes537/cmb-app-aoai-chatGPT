"""Tests for scripts/backfill_meeting_date.py against an in-memory index."""

import importlib.util
import os
from types import SimpleNamespace

import pytest

SCRIPT = os.path.join(
    os.path.dirname(__file__), "..", "..", "scripts", "backfill_meeting_date.py"
)


@pytest.fixture(scope="module")
def backfill():
    spec = importlib.util.spec_from_file_location("backfill_meeting_date", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeIndex:
    """A tiny in-memory search index: documents keyed by content_id."""

    def __init__(self, titles, fail_keys=(), lag_rounds=0):
        self.docs = {
            f"doc{i:05d}": {"content_id": f"doc{i:05d}", "document_title": title, "meeting_date": None}
            for i, title in enumerate(titles)
        }
        self.fail_keys = set(fail_keys)
        self.lag_rounds = lag_rounds      # searches before a write becomes visible
        self.pending = []                 # [rounds_left, key, value]
        self.merges = []
        self.searches = []

    def _matches(self, doc, filter_string):
        value = doc["meeting_date"]
        if filter_string == "meeting_date eq null":
            return value is None
        if filter_string == "meeting_date ne null":
            return value is not None
        return value == filter_string.split(" eq ")[1]

    def search(self, search_text, filter, select=None, order_by=None, top=0, skip=0, facets=None):
        self.searches.append({"filter": filter, "skip": skip, "top": top})
        for entry in self.pending:
            entry[0] -= 1
        for _, key, value in [e for e in self.pending if e[0] <= 0]:
            self.docs[key]["meeting_date"] = value
        self.pending = [e for e in self.pending if e[0] > 0]

        matched = sorted(
            (dict(doc) for doc in self.docs.values() if self._matches(doc, filter)),
            key=lambda doc: doc["content_id"],
        )
        if facets:
            counts = {}
            for doc in matched:
                counts[doc["meeting_date"]] = counts.get(doc["meeting_date"], 0) + 1
            values = [{"value": value, "count": count} for value, count in sorted(counts.items())]
            return SimpleNamespace(get_facets=lambda: {"meeting_date": values})
        return matched[skip:skip + top]

    def merge_documents(self, documents):
        self.merges.append(documents)
        results = []
        for document in documents:
            key = document["content_id"]
            ok = key not in self.fail_keys and key in self.docs
            if ok:
                if self.lag_rounds:
                    self.pending.append([self.lag_rounds, key, document["meeting_date"]])
                else:
                    self.docs[key]["meeting_date"] = document["meeting_date"]
            results.append(SimpleNamespace(
                key=key, succeeded=ok, status_code=200 if ok else 404,
                error_message=None if ok else "Document not found.",
            ))
        return results


def run_missing(backfill, index, **kwargs):
    stats = backfill.Stats()
    backfill.backfill_missing(index, "content_id", "document_title", stats, sleep=lambda s: None, **kwargs)
    return stats


def test_missing_pass_writes_only_key_and_date(backfill):
    index = FakeIndex(["2025-12-17_mbc-spc_minutes_part_new_002.pdf", "2023-07-26_mbc-rg_agenda_part_007.pdf"])

    stats = run_missing(backfill, index)

    assert (stats.seen, stats.updated, stats.skipped, stats.failed) == (2, 2, 0, 0)
    assert index.merges == [[
        {"content_id": "doc00000", "meeting_date": "2025-12-17T00:00:00Z"},
        {"content_id": "doc00001", "meeting_date": "2023-07-26T00:00:00Z"},
    ]]


def test_missing_pass_pages_through_more_than_one_page(backfill, monkeypatch):
    monkeypatch.setattr(backfill, "PAGE_SIZE", 3)
    index = FakeIndex([f"2024-01-{day:02d}_mbc-rg_agenda.pdf" for day in range(1, 11)])

    stats = run_missing(backfill, index)

    assert (stats.seen, stats.updated) == (10, 10)
    assert all(doc["meeting_date"] for doc in index.docs.values())
    assert [len(batch) for batch in index.merges] == [3, 3, 3, 1]


def test_missing_pass_skips_and_counts_undated_and_failed_documents(backfill, monkeypatch):
    monkeypatch.setattr(backfill, "PAGE_SIZE", 2)
    index = FakeIndex(
        ["City Charter.pdf", "Zoning Map.pdf", "2024-01-03_mbc-rg_agenda.pdf",
         "2024-01-04_mbc-rg_agenda.pdf", "2024-01-05_mbc-rg_agenda.pdf"],
        fail_keys={"doc00003"},
    )

    stats = run_missing(backfill, index)

    assert (stats.seen, stats.updated, stats.skipped, stats.failed) == (5, 2, 2, 1)
    assert index.docs["doc00002"]["meeting_date"] == "2024-01-03T00:00:00Z"
    assert index.docs["doc00004"]["meeting_date"] == "2024-01-05T00:00:00Z"
    assert index.docs["doc00000"]["meeting_date"] is None
    assert index.docs["doc00003"]["meeting_date"] is None
    assert "doc00000: 'City Charter.pdf'" in stats.examples["skipped"]


def test_missing_pass_waits_for_the_index_to_show_its_writes(backfill, monkeypatch):
    monkeypatch.setattr(backfill, "PAGE_SIZE", 2)
    index = FakeIndex([f"2024-01-{day:02d}_mbc-rg_agenda.pdf" for day in range(1, 7)], lag_rounds=3)

    stats = run_missing(backfill, index)

    assert (stats.seen, stats.updated, stats.failed) == (6, 6, 0)   # nothing written twice
    assert sum(len(batch) for batch in index.merges) == 6


def test_missing_pass_is_idempotent(backfill):
    index = FakeIndex(["2025-12-17_mbc-spc_minutes_part_new_002.pdf", "City Charter.pdf"])
    run_missing(backfill, index)
    index.merges.clear()

    stats = run_missing(backfill, index)

    assert (stats.updated, stats.skipped) == (0, 1)
    assert index.merges == []


def test_dry_run_writes_nothing(backfill):
    index = FakeIndex(["2025-12-17_mbc-spc_minutes_part_new_002.pdf", "City Charter.pdf"])

    stats = run_missing(backfill, index, dry_run=True)

    assert (stats.seen, stats.updated, stats.skipped) == (2, 1, 1)
    assert index.merges == []


def test_recheck_pass_corrects_dates_that_no_longer_match_the_title(backfill):
    index = FakeIndex(["2025-12-17_mbc-spc_minutes_part_new_002.pdf", "2023-07-26_mbc-rg_agenda_part_007.pdf"])
    run_missing(backfill, index)
    index.docs["doc00001"]["document_title"] = "2023-07-27_mbc-rg_agenda_part_007.pdf"
    index.merges.clear()

    stats = backfill.Stats()
    backfill.recheck_dated(index, "content_id", "document_title", stats, sleep=lambda s: None)

    assert (stats.seen, stats.updated, stats.unchanged) == (2, 1, 1)
    assert index.merges == [[{"content_id": "doc00001", "meeting_date": "2023-07-27T00:00:00Z"}]]
