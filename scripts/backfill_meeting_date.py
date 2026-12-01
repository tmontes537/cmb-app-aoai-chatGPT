"""Fill the search index's `meeting_date` field from each document's title.

The index is populated by an Azure AI Search indexer, which knows nothing about
`meeting_date`; this script derives it from the date at the start of the title
(e.g. "2025-12-17_mbc-spc_minutes_part_new_002.pdf" -> 2025-12-17) so that the
bot can order and filter by meeting date (see backend/retrieval.py). The date
parsing is shared with the app: backend/meeting_dates.py.

Usage (from the repo root, with AZURE_SEARCH_SERVICE, AZURE_SEARCH_INDEX and an
admin key in AZURE_SEARCH_ADMIN_KEY or AZURE_SEARCH_KEY, in .env or the
environment):

    python scripts/backfill_meeting_date.py --only-missing   # after each indexer run
    python scripts/backfill_meeting_date.py                  # full pass
    python scripts/backfill_meeting_date.py --dry-run        # report only

Two passes:

1. Missing: documents whose meeting_date is null get one. This is all that
   --only-missing does, and all that is needed after an indexer run.
2. Recheck (full pass only): documents that already have a meeting_date are
   compared against their title and corrected if they differ. Normally this
   writes nothing.

The script is idempotent and safe to interrupt and re-run: it only ever merges
{key, meeting_date} into existing documents, and a re-run simply finds fewer
documents with a null meeting_date. There is deliberately no "resume after key"
option: the index's key field is not filterable, so the scan cannot be driven
by key ranges; it is driven by the meeting_date field itself instead.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.meeting_dates import (  # noqa: E402
    MEETING_DATE_FIELD,
    from_index_value,
    parse_document_date,
    to_index_value,
)

PAGE_SIZE = 1000           # the service's maximum page and a full merge batch
MAX_SKIP = 100000          # the service's $skip limit
PROGRESS_EVERY = 10000
IDLE_WAIT_SECONDS = 2
MAX_IDLE_ROUNDS = 45       # how long to wait for merged documents to show up


class Stats:
    def __init__(self):
        self.seen = 0
        self.updated = 0
        self.skipped = 0       # title has no date
        self.failed = 0
        self.unchanged = 0     # recheck pass: value already correct
        self.examples = {"skipped": [], "failed": []}
        self._next_progress = PROGRESS_EVERY

    def note(self, kind: str, text: str):
        if len(self.examples[kind]) < 10:
            self.examples[kind].append(text)

    def progress(self, label: str, force: bool = False):
        if force or self.seen >= self._next_progress:
            print(
                f"[{label}] seen {self.seen:,}  updated {self.updated:,}  "
                f"skipped {self.skipped:,}  failed {self.failed:,}",
                flush=True,
            )
            while self._next_progress <= self.seen:
                self._next_progress += PROGRESS_EVERY


def with_retries(call, attempts: int = 4, sleep=time.sleep):
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Exception as e:  # network / throttling: back off and retry
            if attempt == attempts:
                raise
            print(f"  retrying after error ({attempt}/{attempts - 1}): {e}", flush=True)
            sleep(2 ** attempt)


def fetch_page(client, filter_string, key_field, title_field, skip=0, sleep=time.sleep):
    def call():
        results = client.search(
            search_text="*",
            filter=filter_string,
            select=[key_field, title_field, MEETING_DATE_FIELD],
            order_by=[f"{key_field} asc"],
            top=PAGE_SIZE,
            skip=skip,
        )
        return list(results)

    return with_retries(call, sleep=sleep)


def write_batch(client, actions, key_field, stats, dry_run, sleep=time.sleep):
    """Merge {key, meeting_date} into existing documents. Returns the keys that
    were written. `merge` (not mergeOrUpload) so that a document deleted by the
    indexer in the meantime is reported instead of being re-created empty."""
    if not actions:
        return set()
    if dry_run:
        stats.updated += len(actions)
        return {action[key_field] for action in actions}

    written = set()
    for start in range(0, len(actions), PAGE_SIZE):
        batch = actions[start:start + PAGE_SIZE]
        results = with_retries(lambda: client.merge_documents(documents=batch), sleep=sleep)
        for result in results:
            if result.succeeded:
                stats.updated += 1
                written.add(result.key)
            else:
                stats.failed += 1
                stats.note("failed", f"{result.key}: {result.status_code} {result.error_message}")
    return written


def backfill_missing(client, key_field, title_field, stats, dry_run=False, limit=None, sleep=time.sleep):
    """Pass 1: give every document with a null meeting_date its date.

    Works in sweeps over the null-dated documents (in key order, a page at a
    time), writing dates as it goes. Written documents drop out of the filter,
    but only once the index has caught up, so within a sweep the positions
    shift and some documents are passed over; the next sweep picks them up.
    It finishes when a sweep finds nothing left to write.

    Documents that stay null (no date in the title, or a failed write) are
    remembered and not retried.
    """
    done = set()      # written; may still be returned until the index catches up
    stuck = set()     # will stay null: no date in the title, or the write failed
    idle = 0

    def limit_reached() -> bool:
        return limit is not None and stats.seen >= limit

    while not limit_reached():
        wrote_or_skipped = 0
        lagging = False
        skip = 0

        while skip <= MAX_SKIP and not limit_reached():
            page = fetch_page(client, f"{MEETING_DATE_FIELD} eq null", key_field, title_field, skip, sleep)
            if not page:
                break

            lagging = lagging or any(doc[key_field] in done for doc in page)
            fresh = [doc for doc in page if doc[key_field] not in done and doc[key_field] not in stuck]
            if limit is not None:
                fresh = fresh[: max(0, limit - stats.seen)]

            actions = []
            for doc in fresh:
                stats.seen += 1
                parsed = parse_document_date(doc.get(title_field))
                if parsed is None:
                    stats.skipped += 1
                    stuck.add(doc[key_field])
                    stats.note("skipped", f"{doc[key_field]}: {doc.get(title_field)!r}")
                else:
                    actions.append({key_field: doc[key_field], MEETING_DATE_FIELD: to_index_value(parsed)})

            written = write_batch(client, actions, key_field, stats, dry_run, sleep)
            done |= written
            stuck |= {action[key_field] for action in actions} - written
            wrote_or_skipped += len(fresh)
            stats.progress("missing")

            if len(page) < PAGE_SIZE:
                break
            skip += PAGE_SIZE

        if dry_run:
            if skip > MAX_SKIP:
                print(f"Dry run stops after the first {MAX_SKIP + PAGE_SIZE:,} documents.", flush=True)
            break

        if wrote_or_skipped:
            idle = 0
            continue

        # Nothing new in a whole sweep.
        if not lagging:
            if len(stuck) > MAX_SKIP:
                print(
                    f"Stopping: more than {MAX_SKIP:,} documents cannot be given a date, "
                    "which is beyond what this scan can page past.",
                    flush=True,
                )
            break
        # Only already-written documents came back: wait for the index.
        idle += 1
        if idle > MAX_IDLE_ROUNDS:
            print("Stopping: the index is not reflecting recent writes; re-run later.", flush=True)
            break
        sleep(IDLE_WAIT_SECONDS)


def list_meeting_dates(client, sleep=time.sleep):
    """Every distinct meeting_date value in the index, with its document count."""
    def call():
        results = client.search(
            search_text="*",
            filter=f"{MEETING_DATE_FIELD} ne null",
            facets=[f"{MEETING_DATE_FIELD},count:100000,sort:value"],
            top=0,
        )
        return results.get_facets() or {}

    facets = with_retries(call, sleep=sleep)
    return [(facet["value"], facet["count"]) for facet in facets.get(MEETING_DATE_FIELD, [])]


def recheck_dated(client, key_field, title_field, stats, dry_run=False, limit=None, sleep=time.sleep):
    """Pass 2: make sure every existing meeting_date still matches the title."""
    for value, count in list_meeting_dates(client, sleep):
        if count > MAX_SKIP + PAGE_SIZE:
            print(f"  note: {value} has {count:,} documents; only the first {MAX_SKIP + PAGE_SIZE:,} are rechecked", flush=True)

        current = from_index_value(value)
        skip = 0
        while skip <= MAX_SKIP and (limit is None or stats.seen < limit):
            page = fetch_page(
                client,
                f"{MEETING_DATE_FIELD} eq {to_index_value(current)}",
                key_field, title_field, skip, sleep,
            )
            if not page:
                break

            actions = []
            for doc in page:
                stats.seen += 1
                parsed = parse_document_date(doc.get(title_field))
                if parsed is None or parsed == current:
                    stats.unchanged += 1
                else:
                    actions.append({key_field: doc[key_field], MEETING_DATE_FIELD: to_index_value(parsed)})

            write_batch(client, actions, key_field, stats, dry_run, sleep)
            stats.progress("recheck")

            if len(page) < PAGE_SIZE:
                break
            # Corrected documents leave this date's filter, so only step past
            # the ones that stayed.
            skip += len(page) - (0 if dry_run else len(actions))


def print_summary(label: str, stats: Stats):
    print(f"\n{label}")
    print(f"  documents examined : {stats.seen:,}")
    print(f"  updated            : {stats.updated:,}")
    print(f"  skipped (no date)  : {stats.skipped:,}")
    print(f"  failed             : {stats.failed:,}")
    if stats.unchanged:
        print(f"  already correct    : {stats.unchanged:,}")
    for kind in ("skipped", "failed"):
        for example in stats.examples[kind]:
            print(f"    {kind}: {example}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only-missing", action="store_true",
                        help="only fill documents whose meeting_date is null (the fast run after an indexer run)")
    parser.add_argument("--dry-run", action="store_true", help="report what would change without writing")
    parser.add_argument("--limit", type=int, default=None, help="stop after examining this many documents (per pass)")
    parser.add_argument("--service", default=None, help="search service name (default: AZURE_SEARCH_SERVICE)")
    parser.add_argument("--index", default=None, help="index name (default: AZURE_SEARCH_INDEX)")
    parser.add_argument("--key-field", default="content_id", help="the index's key field")
    parser.add_argument("--title-field", default="document_title", help="the field holding the dated document title")
    args = parser.parse_args(argv)

    from dotenv import load_dotenv
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    load_dotenv(os.environ.get("DOTENV_PATH") or os.path.join(repo_root, ".env"))

    service = args.service or os.environ.get("AZURE_SEARCH_SERVICE")
    index = args.index or os.environ.get("AZURE_SEARCH_INDEX")
    key = os.environ.get("AZURE_SEARCH_ADMIN_KEY") or os.environ.get("AZURE_SEARCH_KEY")
    if not (service and index and key):
        print("AZURE_SEARCH_SERVICE, AZURE_SEARCH_INDEX and AZURE_SEARCH_ADMIN_KEY (or AZURE_SEARCH_KEY) are required.")
        return 2

    suffix = os.environ.get("AZURE_SEARCH_ENDPOINT_SUFFIX") or "search.windows.net"
    client = SearchClient(f"https://{service}.{suffix}", index, AzureKeyCredential(key))

    print(f"Index {index} on {service}: {client.get_document_count():,} documents"
          f"{'  (dry run)' if args.dry_run else ''}", flush=True)
    started = time.time()

    missing = Stats()
    backfill_missing(client, args.key_field, args.title_field, missing, args.dry_run, args.limit)
    missing.progress("missing", force=True)
    print_summary("Pass 1 - documents without a meeting_date", missing)

    failed = missing.failed
    if not args.only_missing:
        recheck = Stats()
        recheck_dated(client, args.key_field, args.title_field, recheck, args.dry_run, args.limit)
        recheck.progress("recheck", force=True)
        print_summary("Pass 2 - recheck of documents that already had a meeting_date", recheck)
        failed += recheck.failed

    print(f"\nFinished in {time.time() - started:,.0f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
