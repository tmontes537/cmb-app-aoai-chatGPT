"""In-app retrieval (RAG) over Azure AI Search.

Replaces the retired Azure OpenAI "On Your Data" extension: the app queries the
search index itself, builds the grounding context and citations, and then calls
plain chat completions. Everything is driven by the existing AZURE_SEARCH_* /
AZURE_OPENAI_* settings, so it is shared by every bot deployed from this repo.
"""

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import List, Optional, Tuple
from zoneinfo import ZoneInfo

from azure.core.credentials import AzureKeyCredential
from azure.identity.aio import DefaultAzureCredential
from azure.search.documents.aio import SearchClient
from azure.search.documents.models import VectorizedQuery

from azure.core.exceptions import HttpResponseError

from backend.meeting_dates import (
    FULL_DATE_PATTERNS,
    MEETING_DATE_FIELD,
    MONTH,
    MONTH_YEAR_RE,
    YEAR,
    from_index_value,
    match_date,
    month_number,
    parse_document_date,
    to_index_value,
)
from backend.settings import app_settings

MAX_CITATION_CONTENT_CHARS = 6000
INTENT_HISTORY_MESSAGES = 6
# Where a citation's text is looked for when AZURE_SEARCH_CONTENT_COLUMNS is
# not set (or names no field the index returns), in this order. Azure AI
# Search's "Import and vectorize data" wizard names it "chunk" (text) or
# "content_text" (multimodal).
DEFAULT_CONTENT_FIELDS = ["content", "content_text", "chunk", "text", "page_content", "merged_content"]
DEFAULT_TITLE_FIELD = "title"
DEFAULT_FILEPATH_FIELD = "filepath"
DEFAULT_URL_FIELD = "url"
CITATION_ID_FIELDS = ["id", "chunk_id"]

INTENT_PROMPT = (
    "Given the conversation below, rewrite the user's latest message as a "
    "single standalone search query that can be understood without the rest "
    "of the conversation. Reply with the search query only: no quotation "
    "marks, no explanation."
)

CITATION_INSTRUCTIONS = (
    "Cite every fact with the source's marker in square brackets, e.g. [doc1] "
    "or [doc2][doc4]. Do not merge markers ([doc1][doc2], never [doc1, doc2])."
)
IN_DOMAIN_INSTRUCTIONS = (
    "Answer ONLY using the sources below. If the answer is not in the "
    "sources, say that you could not find it in the available records."
)
OUT_OF_DOMAIN_INSTRUCTIONS = (
    "Use the sources below to answer whenever they are relevant, and only "
    "cite a source for facts that come from it."
)

LOCAL_TIMEZONE = "America/New_York"

# How many keyword results are scanned for dates when a question asks for the
# latest / oldest documents or for a specific period.
RECENCY_CANDIDATES = 50

_search_client: Optional[SearchClient] = None

# The $select list for every search that produces citations: learned from the
# first full result (see citation_select_fields), None until then.
_citation_select: Optional[List[str]] = None
_warned_content_columns = False


# --- Date awareness ---------------------------------------------------------

def _now() -> datetime:
    try:
        return datetime.now(ZoneInfo(LOCAL_TIMEZONE))
    except Exception:
        # No time zone database on this machine (e.g. Windows without the
        # tzdata package): US Eastern standard time is close enough for a date.
        return datetime.now(timezone(timedelta(hours=-5)))


def today_line(now: Optional[datetime] = None) -> str:
    now = now or _now()
    return f"Today's date is {now:%A}, {now:%Y-%m-%d} ({LOCAL_TIMEZONE})."


# --- Recency intent ---------------------------------------------------------
#
# "Latest meeting" style questions cannot be answered by similarity ranking
# alone. We detect the intent and then order / filter by meeting date:
#   * exactly, on the index's `meeting_date` field, when the index has one
#     (filled by scripts/backfill_meeting_date.py);
#   * otherwise approximately, from the date in each candidate's title / file
#     name (e.g. "2025-12-17_mbc-spc_minutes_part_002.pdf"). This also covers
#     documents whose `meeting_date` has not been backfilled yet.

_MEETING_NOUN = r"(?:meetings?|agendas?|minutes|sessions?|hearings?|workshops?|votes?|time)"

_BARE_MONTH_RE = re.compile(
    r"\b(?:in|during|of|for|from|since)\s+" + MONTH + r"\b", re.IGNORECASE
)
# A year on its own, but not the start of a number such as "2023-32567".
_YEAR_RE = re.compile(r"(?<!\d)" + YEAR + r"(?!\d|-\d{3,})")
_RELATIVE_RE = re.compile(r"\b(?P<which>this|last|previous)\s+(?P<unit>year|month)\b", re.IGNORECASE)

_LATEST_RE = re.compile(
    r"\b(?P<kw>latest|newest|most\s+recent(?:ly)?|recent(?:ly)?)\b"
    r"|\b(?P<kw2>last|previous)\s+(?!name\b)(?:[\w-]+\s+){0,3}?" + _MEETING_NOUN + r"\b",
    re.IGNORECASE,
)
_UPCOMING_RE = re.compile(
    r"\b(?P<kw>upcoming)\b"
    r"|\b(?P<kw2>next)\s+(?:[\w-]+\s+){0,3}?" + _MEETING_NOUN + r"\b",
    re.IGNORECASE,
)
_OLDEST_RE = re.compile(
    r"\b(?P<kw>oldest|earliest|first\s+ever)\b"
    r"|\b(?P<kw2>first)\s+(?!reading\b)(?:[\w-]+\s+){0,3}?" + _MEETING_NOUN + r"\b",
    re.IGNORECASE,
)


@dataclass
class RecencyIntent:
    # "latest", "oldest", "upcoming", or None when only a period was named.
    order: Optional[str]
    # Inclusive (start, end) when the question names a year, month or date.
    date_range: Optional[Tuple[date, date]]
    # The question with the recency / date wording removed.
    topic: str


def _month_range(year: int, month: int) -> Tuple[date, date]:
    start = date(year, month, 1)
    next_month = date(year + (month == 12), month % 12 + 1, 1)
    return start, next_month - timedelta(days=1)


def citation_date(citation: dict) -> Optional[date]:
    for field in ("title", "filepath", "url"):
        parsed = parse_document_date(citation.get(field))
        if parsed:
            return parsed
    return None


def detect_recency_intent(query: str, today: Optional[date] = None) -> Optional[RecencyIntent]:
    """Detect "latest / oldest / upcoming" wording or an explicit year, month
    or date in a search query. Returns None for every other query, which then
    takes the normal search path unchanged."""
    if not query:
        return None
    today = today or _now().date()

    spans = []       # wording to strip from the topic
    ranges = []

    def claimed(match) -> bool:
        return any(match.start() < end and start < match.end() for start, end in spans)

    for pattern in FULL_DATE_PATTERNS:
        for match in pattern.finditer(query):
            parsed = match_date(match)
            if parsed and not claimed(match):
                spans.append(match.span())
                ranges.append((parsed, parsed))

    for match in MONTH_YEAR_RE.finditer(query):
        if not claimed(match):
            spans.append(match.span())
            ranges.append(_month_range(int(match["year"]), month_number(match["month"])))

    for match in _BARE_MONTH_RE.finditer(query):
        if not claimed(match):
            month = month_number(match["month"])
            year = today.year if month <= today.month else today.year - 1
            spans.append(match.span("month"))
            ranges.append(_month_range(year, month))

    for match in _YEAR_RE.finditer(query):
        if not claimed(match):
            spans.append(match.span())
            ranges.append((date(int(match["year"]), 1, 1), date(int(match["year"]), 12, 31)))

    for match in _RELATIVE_RE.finditer(query):
        if claimed(match):
            continue
        back = 0 if match["which"].lower() == "this" else 1
        spans.append(match.span())
        if match["unit"].lower() == "year":
            ranges.append((date(today.year - back, 1, 1), date(today.year - back, 12, 31)))
        else:
            month_index = today.year * 12 + today.month - 1 - back
            ranges.append(_month_range(month_index // 12, month_index % 12 + 1))

    order = None
    for name, pattern in (("oldest", _OLDEST_RE), ("upcoming", _UPCOMING_RE), ("latest", _LATEST_RE)):
        for match in pattern.finditer(query):
            group = "kw" if match["kw"] else "kw2"
            span = match.span(group)
            if any(span[0] < end and start < span[1] for start, end in spans):
                continue
            spans.append(span)
            order = order or name

    if not order and not ranges:
        return None

    date_range = None
    if ranges:
        date_range = (min(start for start, _ in ranges), max(end for _, end in ranges))

    topic = query
    for start, end in sorted(spans, reverse=True):
        topic = topic[:start] + " " + topic[end:]
    topic = re.sub(r"\s+", " ", topic).strip(" ,.?!")

    return RecencyIntent(order=order, date_range=date_range, topic=topic)


def rank_by_recency(
    citations: List[dict],
    intent: RecencyIntent,
    today: Optional[date] = None,
    date_of=None,
) -> List[dict]:
    """Keep the citations that have a date (inside the requested period, if
    any) and order them for the intent. Ties keep their relevance order.

    `date_of(citation)` supplies the date; by default it is parsed from the
    citation's title / file name."""
    today = today or _now().date()
    date_of = date_of or citation_date

    dated = [(citation, date_of(citation)) for citation in citations]
    dated = [(citation, when) for citation, when in dated if when]
    if intent.date_range:
        start, end = intent.date_range
        dated = [(citation, when) for citation, when in dated if start <= when <= end]

    if intent.order == "oldest":
        dated.sort(key=lambda pair: pair[1])
    elif intent.order == "latest":
        # Newest meeting that has already happened first; anything dated in
        # the future (a published agenda) comes after.
        dated.sort(key=lambda pair: (pair[1] > today, -pair[1].toordinal()))
    elif intent.order == "upcoming":
        # Soonest future meeting first; if there is none, the newest past one.
        dated.sort(
            key=lambda pair: (pair[1] < today, pair[1].toordinal() if pair[1] >= today else -pair[1].toordinal())
        )

    return [citation for citation, _ in dated]


def _dedupe_key(citation: dict):
    return (citation.get("title"), citation.get("filepath"), citation.get("content"))


def merge_citations(primary: List[dict], secondary: List[dict], limit: int) -> List[dict]:
    """`primary` first, then `secondary`, without duplicates, capped at `limit`."""
    merged, seen = [], set()
    for citation in list(primary) + list(secondary):
        key = _dedupe_key(citation)
        if key in seen:
            continue
        seen.add(key)
        merged.append(citation)
        if len(merged) >= limit:
            break
    return merged


def _recency_search_text(intent: RecencyIntent, today: date) -> str:
    """Topic terms plus the years to look in.

    Dates only exist in document titles, and the plain keyword ranking does
    not favor new documents, so the relevant years are added as search terms
    to pull documents from that period into the candidates.
    """
    if intent.date_range:
        start, end = intent.date_range
        years = list(range(start.year, end.year + 1))[-5:]
    elif intent.order == "latest":
        years = [today.year, today.year - 1]
    elif intent.order == "upcoming":
        years = [today.year, today.year + 1]
    else:
        years = []

    return " ".join([intent.topic] + [str(year) for year in years]).strip() or "*"


# --- The index's meeting_date field -----------------------------------------

# None until the first recency question; then whether the index has the field.
_index_has_meeting_date: Optional[bool] = None


async def index_has_meeting_date(search_client) -> bool:
    """Whether the search index has a `meeting_date` field. Checked lazily,
    once per process, with a query (so a query key or the Search Index Data
    Reader role is enough): the service rejects a filter on an unknown field
    with a 400."""
    global _index_has_meeting_date
    if _index_has_meeting_date is not None:
        return _index_has_meeting_date

    try:
        results = await search_client.search(
            search_text="*",
            filter=f"{MEETING_DATE_FIELD} ne null",
            select=[MEETING_DATE_FIELD],
            top=1,
        )
        async for _ in results:
            break
        _index_has_meeting_date = True
    except HttpResponseError as e:
        if getattr(e, "status_code", None) == 400:
            _index_has_meeting_date = False
        else:
            # Not an answer about the schema: use the fallback now, ask again
            # on the next recency question.
            logging.warning(f"Could not check the index for {MEETING_DATE_FIELD}: {e}")
            return False
    except Exception as e:
        logging.warning(f"Could not check the index for {MEETING_DATE_FIELD}: {e}")
        return False

    logging.info(
        f"Search index {'has' if _index_has_meeting_date else 'does not have'} "
        f"a {MEETING_DATE_FIELD} field"
    )
    return _index_has_meeting_date


def _and_filters(*filters: Optional[str]) -> Optional[str]:
    parts = [f"({f})" for f in filters if f]
    return " and ".join(parts) if parts else None


def _period_filter(date_range: Optional[Tuple[date, date]]) -> Optional[str]:
    if not date_range:
        return None
    start, end = date_range
    return (
        f"{MEETING_DATE_FIELD} ge {to_index_value(start)} and "
        f"{MEETING_DATE_FIELD} le {to_index_value(end)}"
    )


# Words that say nothing about what a question is about: question words and
# the vocabulary every meeting document shares. If nothing else is left, the
# question is about the meeting itself ("what was on the latest agenda?").
_GENERIC_WORDS = frozenset("""
    a about all an and any are as at be been by can could did do does for from
    had has have how i in is it its me of on or please show tell that the their
    there this to was were what when where which who will with would you
    summarize summary summarise list give find get describe explain
    agenda agendas minutes meeting meetings session sessions hearing hearings
    workshop workshops item items record records document documents file files
    city commission commissioners committee committees board boards council
    discussed discussion discussions discuss happened happen held took place
    approved approve voted vote votes decided decide said say topic topics
    regular special time date dated
""".split())


def _subject_terms(topic: str) -> List[str]:
    """The words of a recency question's topic that name a subject."""
    return [
        word for word in re.findall(r"[\w'-]+", topic or "")
        if word.lower() not in _GENERIC_WORDS and len(word) > 1
    ]


def build_meeting_date_searches(
    intent: RecencyIntent,
    search_args: dict,
    filter_string: Optional[str],
    top_k: int,
    today: date,
) -> List[List[dict]]:
    """The searches that answer a recency question on the `meeting_date` field.

    Returns a list of attempts, tried in order until one returns results; each
    attempt is a list of searches whose results are concatenated.

    * latest / oldest / upcoming: keyword searches ordered by meeting_date
      (relevance breaks ties, i.e. orders the chunks of the same meeting).
      If the question names a subject, documents that mention all of it come
      first, then documents matching any word of the question.
    * a period only ("in July 2023"): the normal search, restricted to it.
    """
    field = MEETING_DATE_FIELD
    period = _period_filter(intent.date_range)

    if intent.order is None:
        period_search = dict(search_args)
        period_search["filter"] = _and_filters(filter_string, period)
        return [[period_search]]

    subject = _subject_terms(intent.topic)

    def ordered(direction: str, date_filter: str) -> List[dict]:
        base = {
            "search_text": intent.topic or "*",
            "order_by": [f"{field} {direction}", "search.score() desc"],
            "filter": _and_filters(filter_string, date_filter, period),
            "top": top_k,
        }
        if not intent.topic:
            return [base]
        anything = dict(base, search_mode="any")
        if not subject:
            # "the latest commission agenda": no subject, so simply the newest
            # (oldest) meeting, its most relevant chunks first.
            return [anything]
        # "the latest discussion of short-term rentals": the newest documents
        # that mention the whole subject, then the newest of anything.
        return [dict(base, search_text=" ".join(subject), search_mode="all"), anything]

    today_value = to_index_value(today)
    latest = ordered("desc", f"{field} le {today_value}")
    if intent.order == "oldest":
        return [ordered("asc", f"{field} ne null")]
    if intent.order == "upcoming":
        # The soonest meeting still to come; if none is on file, the newest one.
        return [ordered("asc", f"{field} ge {today_value}"), latest]
    # "latest": the newest meeting that has already happened; if everything on
    # file is dated in the future, the newest of those.
    return [latest, ordered("desc", f"{field} ne null")]


def _get_search_client(config: dict) -> SearchClient:
    """One lazily initialized, module-level async SearchClient."""
    global _search_client
    if _search_client is None:
        if config["key"]:
            credential = AzureKeyCredential(config["key"])
        else:
            logging.debug("No AZURE_SEARCH_KEY found, using Azure Entra ID auth")
            credential = DefaultAzureCredential()

        _search_client = SearchClient(
            endpoint=config["endpoint"],
            index_name=config["index"],
            credential=credential,
        )
    return _search_client


def _message_text(content) -> str:
    """Text of a chat message's content, which is either a string or a list of
    content parts (e.g. text plus an uploaded image)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ).strip()
    return ""


async def generate_search_query(query: str, messages, openai_client) -> str:
    """Rewrite the latest user message as a standalone search query.

    This is what On Your Data called "intent generation". It only matters for
    follow-up questions, so it is skipped on the first turn, and any failure
    falls back to the raw user message.
    """
    history = [
        {"role": m["role"], "content": _message_text(m.get("content"))}
        for m in (messages or [])
        if m
        and m.get("role") in ("user", "assistant")
        and _message_text(m.get("content"))
    ][-INTENT_HISTORY_MESSAGES:]

    if openai_client is None or len(history) < 2:
        return query

    try:
        response = await openai_client.chat.completions.create(
            model=app_settings.azure_openai.model,
            messages=[
                {"role": "system", "content": f"{today_line()}\n{INTENT_PROMPT}"}
            ] + history,
            temperature=0,
            max_tokens=100,
        )
        rewritten = (response.choices[0].message.content or "").strip().strip('"').strip()
        return rewritten or query
    except Exception as e:
        logging.warning(f"Search query rewrite failed, using the raw user message: {e}")
        return query


async def _embed_query(query: str, openai_client) -> Optional[List[float]]:
    embedding_name = app_settings.azure_openai.embedding_name
    if not embedding_name:
        logging.warning(
            "AZURE_SEARCH_QUERY_TYPE requests vector search but "
            "AZURE_OPENAI_EMBEDDING_NAME is not set; falling back to "
            "keyword/semantic search."
        )
        return None

    if openai_client is None:
        logging.warning(
            "No Azure OpenAI client available to embed the query; falling "
            "back to keyword/semantic search."
        )
        return None

    embedding_args = {"model": embedding_name, "input": query}
    dimensions = app_settings.search.vectorization_dimensions
    if dimensions:
        embedding_args["dimensions"] = dimensions

    try:
        response = await openai_client.embeddings.create(**embedding_args)
        return response.data[0].embedding
    except Exception as e:
        logging.warning(
            f"Query embedding failed, falling back to keyword/semantic search: {e}"
        )
        return None


async def _build_search_args(query: str, config: dict, openai_client) -> dict:
    query_type = config["query_type"]
    top_k = config["top_k"]
    vector_columns = [c.strip() for c in (config["vector_columns"] or []) if c.strip()]

    use_keyword = query_type != "vector"
    use_semantic = query_type in ("semantic", "vector_semantic_hybrid")
    use_vector = query_type in ("vector", "vector_simple_hybrid", "vector_semantic_hybrid")

    search_args = {"top": top_k}

    if use_vector:
        embedding = None
        if vector_columns:
            embedding = await _embed_query(query, openai_client)
        else:
            logging.warning(
                "AZURE_SEARCH_QUERY_TYPE requests vector search but "
                "AZURE_SEARCH_VECTOR_COLUMNS is not set; falling back to "
                "keyword/semantic search."
            )

        if embedding:
            search_args["vector_queries"] = [
                VectorizedQuery(
                    vector=embedding,
                    k_nearest_neighbors=top_k,
                    fields=",".join(vector_columns),
                )
            ]
        else:
            use_keyword = True

    if use_semantic and not config["semantic_search_config"]:
        logging.warning(
            "AZURE_SEARCH_QUERY_TYPE requests semantic ranking but "
            "AZURE_SEARCH_SEMANTIC_SEARCH_CONFIG is not set; falling back to "
            "keyword search."
        )
        use_semantic = False

    search_args["search_text"] = query if (use_keyword or use_semantic) else None
    if use_semantic:
        search_args["query_type"] = "semantic"
        search_args["semantic_configuration_name"] = config["semantic_search_config"]

    return search_args


def _build_filter(config: dict, request) -> Optional[str]:
    if not config["permitted_groups_column"]:
        return None

    if request is None:
        raise ValueError(
            "Document-level access control is enabled, but no request was "
            "provided to fetch the user access token from."
        )

    # Same behavior as the On Your Data payload: generateFilterString() over
    # the signed-in user's groups.
    return app_settings.datasource._set_filter_string(request)


def _field(result, name: Optional[str]):
    if not name:
        return None
    value = result.get(name)
    if value is None or value == "":
        return None
    return value if isinstance(value, str) else str(value)


def _citation_field_names(config: dict) -> dict:
    """The index fields a citation's title, file path and URL come from."""
    return {
        "title": config["title_column"] or DEFAULT_TITLE_FIELD,
        "filepath": config["filename_column"] or DEFAULT_FILEPATH_FIELD,
        "url": config["url_column"] or DEFAULT_URL_FIELD,
    }


def _content_fields(result, config: dict, allow_guess: bool = True) -> List[str]:
    """The fields of `result` that hold the citation's text.

    1. AZURE_SEARCH_CONTENT_COLUMNS, if the index returns any of them.
    2. Otherwise the first of DEFAULT_CONTENT_FIELDS the index returns.
    3. Otherwise (allow_guess) the longest text field that is not an id,
       title, URL or path: On Your Data picked the content field itself, so
       bots that never set AZURE_SEARCH_CONTENT_COLUMNS still get their text.
    """
    global _warned_content_columns
    configured = [c.strip() for c in (config["content_columns"] or []) if c.strip()]
    present = [c for c in configured if c in result]
    if present:
        return present
    if configured and not _warned_content_columns:
        _warned_content_columns = True
        logging.warning(
            f"None of AZURE_SEARCH_CONTENT_COLUMNS {configured} is returned by the "
            "search index; looking for the content in other fields."
        )

    for name in DEFAULT_CONTENT_FIELDS:
        if name in result:
            return [name]

    if not allow_guess:
        return []
    excluded = set(_citation_field_names(config).values()) | set(CITATION_ID_FIELDS)
    candidates = [
        (len(value), name)
        for name, value in result.items()
        if isinstance(value, str)
        and value
        and not name.startswith("@")
        and name not in excluded
        and not name.lower().endswith(("id", "url", "path", "title", "name"))
    ]
    return [max(candidates)[1]] if candidates else []


def citation_select_fields(result, config: dict) -> Optional[List[str]]:
    """The $select list for searches that produce citations, worked out from
    one full search result (which carries every retrievable field, null or
    not, so only fields the index really has are selected).

    Every search that produces citations goes through retrieve()'s search
    helper, which applies this list, so no search path can leave out the
    content. It also keeps large fields such as embedding vectors out of the
    responses. None when the content field cannot be identified reliably;
    searches then return every field.
    """
    content = _content_fields(result, config, allow_guess=False)
    if not content:
        return None
    wanted = (
        content
        + list(_citation_field_names(config).values())
        + CITATION_ID_FIELDS
        + [MEETING_DATE_FIELD]
    )
    return list(dict.fromkeys(name for name in wanted if name in result))


def map_citation(result, index: int, config: dict) -> dict:
    """Map one search result to the frontend's Citation shape.

    `index` is the 0-based position in the result set; the model sees the same
    document as [doc{index + 1}].
    """
    parts = [_field(result, name) for name in _content_fields(result, config)]
    content = "\n".join(part for part in parts if part)

    chunk_id = _field(result, "chunk_id")
    fields = _citation_field_names(config)

    return {
        "content": content[:MAX_CITATION_CONTENT_CHARS],
        "id": _field(result, "id") or chunk_id or str(index + 1),
        "title": _field(result, fields["title"]),
        "filepath": _field(result, fields["filepath"]),
        "url": _field(result, fields["url"]),
        "metadata": None,
        "chunk_id": chunk_id,
        "reindex_id": None,
        "part_index": None,
    }


async def retrieve(
    query: str,
    request=None,
    *,
    messages=None,
    openai_client=None,
) -> Tuple[List[dict], str]:
    """Query Azure AI Search for `query`.

    Returns `(citations, intent)`: `citations` are in the order the model must
    number them ([doc1] is citations[0]) and `intent` is the search query text
    that was actually used.

    `messages` (the conversation so far) and `openai_client` are optional; they
    enable the standalone-query rewrite and the query embedding.
    """
    config = app_settings.datasource.retrieval_config()

    query = _message_text(query)
    intent = await generate_search_query(query, messages, openai_client)
    search_args = await _build_search_args(intent, config, openai_client)

    filter_string = _build_filter(config, request)
    if filter_string:
        search_args["filter"] = filter_string

    search_client = _get_search_client(config)

    async def search(args: dict) -> List[dict]:
        """Every search that produces citations goes through here, so all of
        them select the same fields (see citation_select_fields)."""
        global _citation_select
        select = _citation_select
        if select and "select" not in args:
            args = dict(args, select=select)

        try:
            results = [result async for result in await search_client.search(**args)]
        except HttpResponseError as e:
            if not (select and args.get("select") is select and getattr(e, "status_code", None) == 400):
                raise
            # A selected field no longer exists (index schema changed):
            # forget the list and search for every field again.
            logging.warning(f"Search with $select {select} failed, retrying without it: {e}")
            _citation_select = None
            args = {key: value for key, value in args.items() if key != "select"}
            results = [result async for result in await search_client.search(**args)]

        if _citation_select is None and results:
            _citation_select = citation_select_fields(results[0], config)
        return results

    recency = detect_recency_intent(intent)
    if recency is None:
        results = await search(search_args)
    else:
        has_date_field = await index_has_meeting_date(search_client)
        results = await _search_by_recency(
            recency, search, search_args, filter_string, config, has_date_field
        )

    citations = [map_citation(result, i, config) for i, result in enumerate(results)]

    logging.debug(f"Retrieved {len(citations)} documents for search query: {intent}")
    return citations, intent


async def _search_by_recency(
    recency: RecencyIntent,
    search,
    search_args: dict,
    filter_string: Optional[str],
    config: dict,
    has_date_field: bool = False,
) -> List[dict]:
    """Search results for a "latest / oldest / in <period>" question.

    1. If the index has a `meeting_date` field: exact, date-ordered / filtered
       searches on it (build_meeting_date_searches).
    2. Title fallback: scan the top keyword results for a date in their title
       or file name. With the field present this only looks at documents whose
       `meeting_date` is still empty (not backfilled yet); without it, at all
       documents.
    3. The normal search backs these up, without duplicates, when they do not
       fill top_k.
    """
    today = _now().date()
    top_k = config["top_k"]

    result_of = {}
    date_of = {}

    def as_citations(results: List[dict]) -> List[dict]:
        citations = []
        for i, result in enumerate(results):
            citation = map_citation(result, i, config)
            result_of[id(citation)] = result
            date_of[id(citation)] = (
                from_index_value(result.get(MEETING_DATE_FIELD)) or citation_date(citation)
            )
            citations.append(citation)
        return citations

    # 1. Exact: the meeting_date field.
    by_field = []
    if has_date_field:
        for attempt in build_meeting_date_searches(recency, search_args, filter_string, top_k, today):
            for args in attempt:
                by_field = merge_citations(by_field, as_citations(await search(args)), top_k)
                if len(by_field) >= top_k:
                    break
            if by_field:
                break

    # 2. Title fallback.
    candidate_args = {
        "search_text": _recency_search_text(recency, today),
        "top": RECENCY_CANDIDATES,
    }
    candidate_filter = _and_filters(
        filter_string, f"{MEETING_DATE_FIELD} eq null" if has_date_field else None
    )
    if has_date_field:
        candidate_args["filter"] = candidate_filter
    elif filter_string:
        candidate_args["filter"] = filter_string
    by_title = rank_by_recency(as_citations(await search(candidate_args)), recency, today)

    if by_field and by_title:
        # Some documents are not backfilled yet: order both groups together.
        ranked = rank_by_recency(
            by_field + by_title, recency, today, date_of=lambda c: date_of[id(c)]
        )
    else:
        ranked = by_field or by_title
    ranked = merge_citations(ranked, [], top_k)
    logging.debug(
        f"Recency intent {recency}: {len(by_field)} by {MEETING_DATE_FIELD}, "
        f"{len(by_title)} by title date"
    )

    # 3. Backfill from the normal search.
    if len(ranked) < top_k:
        ranked = merge_citations(ranked, as_citations(await search(search_args)), top_k)

    return [result_of[id(citation)] for citation in ranked]


def build_grounded_system_message(citations: List[dict]) -> str:
    """Compose the system message On Your Data used to inject server-side:
    the bot's persona, the citation rules, then the numbered sources."""
    instructions = [CITATION_INSTRUCTIONS]
    if app_settings.datasource.enable_in_domain:
        instructions.insert(0, IN_DOMAIN_INSTRUCTIONS)
    else:
        instructions.insert(0, OUT_OF_DOMAIN_INSTRUCTIONS)

    if citations:
        sources = "\n".join(
            f"[doc{i}]: {citation['title'] or citation['filepath'] or 'Untitled'}"
            f" — {citation['content']}"
            for i, citation in enumerate(citations, start=1)
        )
    else:
        sources = "(no sources were found for this question)"

    return (
        f"{today_line()}\n"
        f"{app_settings.azure_openai.system_message}\n\n"
        f"{' '.join(instructions)}\n\n"
        f"Sources:\n{sources}"
    )
