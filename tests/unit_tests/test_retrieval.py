"""Tests for the in-app RAG path that replaced Azure OpenAI On Your Data.

No live Azure calls: both the SearchClient and AsyncAzureOpenAI are faked.
"""

import json
import os
from datetime import date, datetime
from importlib import import_module, reload
from types import SimpleNamespace

import pytest
from azure.core.exceptions import HttpResponseError

from backend.utils import (
    format_non_streaming_response,
    format_stream_context_response,
)


DOTENV_PATH = os.path.join(
    os.path.dirname(__file__),
    "dotenv_data",
    "dotenv_with_azure_search_success"
)

SEARCH_RESULTS = [
    {
        "id": "a1",
        "content1": "The Commission approved the budget.",
        "content2": "Vote was 7-0.",
        "title": "Minutes 2026-09-10",
        "filepath": "minutes_2026_09_10.pdf",
        "url": "https://example.org/minutes_2026_09_10.pdf",
        "chunk_id": "3",
    },
    {
        "id": "b2",
        "content1": "The agenda included item R5A.",
        "title": "Agenda 2026-10-01",
        "filepath": "agenda_2026_10_01.pdf",
        "url": None,
    },
]


NOW = datetime(2026, 11, 10, 9, 30)
TODAY = NOW.date()


class FakeSearchClient:
    """Stands in for the async SearchClient.

    * `results`: the normal search.
    * `candidate_results`: the wide (top=50) title-date search that recency
      questions run.
    * `has_meeting_date`: whether the index has a meeting_date field. Without
      it, any filter on meeting_date is rejected with a 400, as the service
      does. The schema probe is recorded in `probes`, not `calls`.
    * `ordered_results`: results of date-ordered searches, by search mode.
    """

    def __init__(self, results=SEARCH_RESULTS, candidate_results=None):
        self.results = results
        self.candidate_results = candidate_results
        self.has_meeting_date = False
        self.probe_error = None
        self.ordered_results = {}
        self.period_results = None
        self.known_fields = None
        self.calls = []
        self.probes = []

    async def search(self, **kwargs):
        is_probe = kwargs.get("select") == ["meeting_date"]
        (self.probes if is_probe else self.calls).append(kwargs)

        if is_probe and self.probe_error:
            raise self.probe_error
        filter_string = kwargs.get("filter") or ""
        if "meeting_date" in filter_string and not self.has_meeting_date:
            error = HttpResponseError(message="Could not find a property named 'meeting_date'")
            error.status_code = 400
            raise error

        results = self.results
        if "order_by" in kwargs:
            results = self.ordered_results.get(kwargs.get("search_mode"), [])
        elif kwargs.get("top") == 50:
            if self.candidate_results is not None:
                results = self.candidate_results
            elif self.has_meeting_date:
                results = []    # every document has been backfilled
        elif "meeting_date ge" in filter_string and self.period_results is not None:
            results = self.period_results

        # Honor $select like the service: only the selected fields come back,
        # and selecting a field the index does not have is a 400.
        select = kwargs.get("select")
        if select and not is_probe:
            known = self.known_fields or {name for result in results for name in result}
            unknown = [name for name in select if name not in known]
            if unknown and results:
                error = HttpResponseError(message=f"Could not find a property named '{unknown[0]}'")
                error.status_code = 400
                raise error
            results = [{name: result.get(name) for name in select} for result in results]

        async def iterate():
            for result in results:
                yield result

        return iterate()


def completion(content):
    return SimpleNamespace(
        id="chatcmpl-1",
        model="my_model",
        created=123,
        object="chat.completion",
        choices=[SimpleNamespace(message=SimpleNamespace(role="assistant", content=content))],
    )


def chunk(content):
    return SimpleNamespace(
        id="chatcmpl-1",
        model="my_model",
        created=123,
        object="chat.completion.chunk",
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(role="assistant", content=content, tool_calls=None)
            )
        ],
    )


class FakeOpenAIClient:
    """Stands in for AsyncAzureOpenAI: chat completions (plain and
    with_raw_response) and embeddings."""

    def __init__(self, answer_parts=("The budget was approved [doc1].",), stream=False,
                 rewrite="standalone search query", rewrite_error=None):
        self.answer_parts = answer_parts
        self.stream = stream
        self.rewrite = rewrite
        self.rewrite_error = rewrite_error
        self.rewrite_calls = []
        self.chat_calls = []
        self.embedding_calls = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                create=self._rewrite_create,
                with_raw_response=SimpleNamespace(create=self._raw_create),
            )
        )
        self.embeddings = SimpleNamespace(create=self._embeddings_create)

    async def _rewrite_create(self, **kwargs):
        self.rewrite_calls.append(kwargs)
        if self.rewrite_error:
            raise self.rewrite_error
        return completion(self.rewrite)

    async def _raw_create(self, **kwargs):
        self.chat_calls.append(kwargs)

        if self.stream:
            async def iterate():
                for part in self.answer_parts:
                    yield chunk(part)

            parsed = iterate()
        else:
            parsed = completion("".join(self.answer_parts))

        return SimpleNamespace(
            parse=lambda: parsed,
            headers={"apim-request-id": "apim-1"},
        )

    async def _embeddings_create(self, **kwargs):
        self.embedding_calls.append(kwargs)
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])])


@pytest.fixture(scope="function")
def modules(monkeypatch):
    """Reload settings -> retrieval -> app against the Azure Search dotenv and
    pin every setting these tests depend on, so that variables already present
    in the environment (e.g. CI secrets) cannot change the outcome."""
    monkeypatch.setenv("DOTENV_PATH", DOTENV_PATH)
    monkeypatch.setenv("DATASOURCE_TYPE", "AzureCognitiveSearch")
    monkeypatch.setenv("AZURE_SEARCH_SERVICE", "search_service")
    monkeypatch.setenv("AZURE_SEARCH_INDEX", "search_index")
    monkeypatch.setenv("AZURE_OPENAI_MODEL", "my_model")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://dummy.openai.azure.com/")

    settings_module = reload(import_module("backend.settings"))
    retrieval_module = reload(import_module("backend.retrieval"))
    app_module = reload(import_module("app"))

    app_settings = settings_module.app_settings
    app_settings.azure_openai.system_message = "You are the test persona."
    app_settings.azure_openai.embedding_name = "embedding_model"
    app_settings.azure_openai.stream = False
    app_settings.azure_openai.function_call_azure_functions_enabled = False
    app_settings.base_settings.use_promptflow = False
    app_settings.search.vectorization_dimensions = None

    datasource = app_settings.datasource
    datasource.key = "dummy"
    datasource.query_type = "simple"
    datasource.semantic_search_config = ""
    datasource.top_k = 5
    datasource.enable_in_domain = True
    datasource.content_columns = ["content1", "content2"]
    datasource.vector_columns = ["vector1"]
    datasource.title_column = "title"
    datasource.url_column = "url"
    datasource.filename_column = "filepath"
    datasource.permitted_groups_column = None

    search_client = FakeSearchClient()
    monkeypatch.setattr(retrieval_module, "_get_search_client", lambda config: search_client)
    monkeypatch.setattr(retrieval_module, "_now", lambda: NOW)

    return SimpleNamespace(
        settings=app_settings,
        retrieval=retrieval_module,
        app=app_module,
        search_client=search_client,
    )


def use_openai_client(monkeypatch, modules, client):
    async def init_openai_client():
        return client

    monkeypatch.setattr(modules.app, "init_openai_client", init_openai_client)
    return client


# --- Citation mapping -------------------------------------------------------

def test_map_citation_matches_frontend_citation_type(modules):
    config = modules.settings.datasource.retrieval_config()

    citation = modules.retrieval.map_citation(SEARCH_RESULTS[0], 0, config)

    assert citation == {
        "content": "The Commission approved the budget.\nVote was 7-0.",
        "id": "a1",
        "title": "Minutes 2026-09-10",
        "filepath": "minutes_2026_09_10.pdf",
        "url": "https://example.org/minutes_2026_09_10.pdf",
        "metadata": None,
        "chunk_id": "3",
        "reindex_id": None,
        "part_index": None,
    }


def test_map_citation_fallbacks_and_truncation(modules):
    modules.settings.datasource.content_columns = None
    modules.settings.datasource.title_column = None
    config = modules.settings.datasource.retrieval_config()

    citation = modules.retrieval.map_citation({"chunk": "x" * 10000}, 4, config)

    assert citation["content"] == "x" * modules.retrieval.MAX_CITATION_CONTENT_CHARS
    assert citation["id"] == "5"
    assert citation["title"] is None
    assert citation["filepath"] is None
    assert citation["url"] is None
    assert citation["chunk_id"] is None


# --- Search query construction ----------------------------------------------

@pytest.mark.asyncio
async def test_retrieve_simple_keyword_search(modules):
    citations, intent = await modules.retrieval.retrieve("budget vote")

    assert intent == "budget vote"
    assert [c["id"] for c in citations] == ["a1", "b2"]
    assert modules.search_client.calls == [{"top": 5, "search_text": "budget vote"}]


@pytest.mark.asyncio
async def test_retrieve_semantic(modules):
    modules.settings.datasource.query_type = "semantic"
    modules.settings.datasource.semantic_search_config = "my-semantic-config"

    await modules.retrieval.retrieve("budget vote")

    assert modules.search_client.calls == [
        {
            "top": 5,
            "search_text": "budget vote",
            "query_type": "semantic",
            "semantic_configuration_name": "my-semantic-config",
        }
    ]


@pytest.mark.asyncio
async def test_retrieve_vector_only(modules):
    modules.settings.datasource.query_type = "vector"
    modules.settings.search.vectorization_dimensions = 256
    client = FakeOpenAIClient()

    await modules.retrieval.retrieve("budget vote", openai_client=client)

    assert client.embedding_calls == [
        {"model": "embedding_model", "input": "budget vote", "dimensions": 256}
    ]
    call = modules.search_client.calls[0]
    assert call["search_text"] is None
    assert "query_type" not in call
    assert len(call["vector_queries"]) == 1
    assert call["vector_queries"][0].vector == [0.1, 0.2, 0.3]
    assert call["vector_queries"][0].fields == "vector1"


@pytest.mark.asyncio
async def test_retrieve_vector_semantic_hybrid(modules):
    modules.settings.datasource.query_type = "vector_semantic_hybrid"
    modules.settings.datasource.semantic_search_config = "my-semantic-config"
    client = FakeOpenAIClient()

    await modules.retrieval.retrieve("budget vote", openai_client=client)

    call = modules.search_client.calls[0]
    assert call["search_text"] == "budget vote"
    assert call["query_type"] == "semantic"
    assert call["semantic_configuration_name"] == "my-semantic-config"
    assert len(call["vector_queries"]) == 1


@pytest.mark.asyncio
async def test_retrieve_vector_without_embedding_deployment_falls_back(modules):
    modules.settings.datasource.query_type = "vector_simple_hybrid"
    modules.settings.azure_openai.embedding_name = None
    client = FakeOpenAIClient()

    await modules.retrieval.retrieve("budget vote", openai_client=client)

    assert client.embedding_calls == []
    assert modules.search_client.calls == [{"top": 5, "search_text": "budget vote"}]


@pytest.mark.asyncio
async def test_retrieve_rewrites_follow_up_question(modules):
    client = FakeOpenAIClient(rewrite='"commission budget vote count"')
    messages = [
        {"role": "user", "content": "Was the budget approved?"},
        {"role": "assistant", "content": "Yes [doc1]."},
        {"role": "user", "content": "What was the vote?"},
    ]

    _, intent = await modules.retrieval.retrieve(
        "What was the vote?", messages=messages, openai_client=client
    )

    assert intent == "commission budget vote count"
    assert modules.search_client.calls[0]["search_text"] == intent
    assert client.rewrite_calls[0]["messages"][1:] == messages
    # The rewrite prompt carries today's date so "last month" can be resolved.
    assert client.rewrite_calls[0]["messages"][0]["content"].startswith(
        "Today's date is Tuesday, 2026-11-10 (America/New_York)."
    )


@pytest.mark.asyncio
async def test_retrieve_falls_back_to_raw_message_when_rewrite_fails(modules):
    client = FakeOpenAIClient(rewrite_error=RuntimeError("boom"))
    messages = [
        {"role": "user", "content": "Was the budget approved?"},
        {"role": "assistant", "content": "Yes [doc1]."},
        {"role": "user", "content": "What was the vote?"},
    ]

    _, intent = await modules.retrieval.retrieve(
        "What was the vote?", messages=messages, openai_client=client
    )

    assert intent == "What was the vote?"


@pytest.mark.asyncio
async def test_retrieve_requires_request_for_document_level_access_control(modules):
    modules.settings.datasource.permitted_groups_column = "group_ids"

    with pytest.raises(ValueError):
        await modules.retrieval.retrieve("budget vote")

    assert modules.search_client.calls == []


# --- Search client auth parity ----------------------------------------------

@pytest.mark.parametrize("key, credential_type", [
    ("dummy", "AzureKeyCredential"),
    (None, "DefaultAzureCredential"),
])
def test_search_client_uses_key_or_managed_identity(monkeypatch, key, credential_type):
    retrieval_module = reload(import_module("backend.retrieval"))
    created = []
    monkeypatch.setattr(
        retrieval_module,
        "SearchClient",
        lambda **kwargs: created.append(kwargs) or SimpleNamespace(**kwargs)
    )
    monkeypatch.setattr(
        retrieval_module,
        "DefaultAzureCredential",
        type("DefaultAzureCredential", (), {})
    )
    config = {
        "endpoint": "https://search_service.search.windows.net",
        "index": "search_index",
        "key": key,
    }

    client = retrieval_module._get_search_client(config)

    assert retrieval_module._get_search_client(config) is client
    assert len(created) == 1
    assert created[0]["endpoint"] == "https://search_service.search.windows.net"
    assert created[0]["index_name"] == "search_index"
    assert type(created[0]["credential"]).__name__ == credential_type


# --- System prompt ----------------------------------------------------------

def test_grounded_system_message_has_persona_rules_and_source_blocks(modules):
    config = modules.settings.datasource.retrieval_config()
    citations = [
        modules.retrieval.map_citation(result, i, config)
        for i, result in enumerate(SEARCH_RESULTS)
    ]

    system_message = modules.retrieval.build_grounded_system_message(citations)

    assert system_message.startswith(
        "Today's date is Tuesday, 2026-11-10 (America/New_York).\n"
        "You are the test persona."
    )
    assert "Answer ONLY using the sources below." in system_message
    assert "[doc1][doc2], never [doc1, doc2]" in system_message
    assert (
        "Sources:\n"
        "[doc1]: Minutes 2026-09-10 — The Commission approved the budget.\nVote was 7-0.\n"
        "[doc2]: Agenda 2026-10-01 — The agenda included item R5A."
    ) in system_message


def test_grounded_system_message_in_domain_clause_is_conditional(modules):
    modules.settings.datasource.enable_in_domain = False

    system_message = modules.retrieval.build_grounded_system_message([])

    assert "Answer ONLY using the sources below." not in system_message
    assert "[doc1]" in system_message  # citation rules are always present


# --- Response formatters ----------------------------------------------------

def test_format_non_streaming_response_emits_tool_message_first():
    context = {"citations": [{"id": "a1"}], "intent": "budget vote"}

    response = format_non_streaming_response(completion("Approved [doc1]."), {}, "apim-1", context)

    assert response["choices"][0]["messages"] == [
        {"role": "tool", "content": json.dumps(context)},
        {"role": "assistant", "content": "Approved [doc1]."},
    ]


def test_format_non_streaming_response_without_context():
    response = format_non_streaming_response(completion("Hello."), {}, "apim-1")

    assert response["choices"][0]["messages"] == [
        {"role": "assistant", "content": "Hello."}
    ]


def test_format_stream_context_response_shape():
    context = {"citations": [{"id": "a1"}], "intent": "budget vote"}

    response = format_stream_context_response(context, "my_model", {"conversation_id": "c1"}, "apim-1")

    assert set(response) == {
        "id", "model", "created", "object", "choices", "history_metadata", "apim-request-id"
    }
    assert response["model"] == "my_model"
    assert response["object"] == "extensions.chat.completion.chunk"
    assert isinstance(response["created"], int)
    assert response["history_metadata"] == {"conversation_id": "c1"}
    assert response["apim-request-id"] == "apim-1"
    assert response["choices"] == [
        {"messages": [{"role": "tool", "content": json.dumps(context)}]}
    ]


# --- /conversation end to end (faked Azure) ---------------------------------

REQUEST = {
    "messages": [
        {"role": "user", "content": "Was the budget approved?"}
    ]
}


@pytest.mark.asyncio
async def test_conversation_non_streaming_returns_tool_then_assistant(monkeypatch, modules):
    client = use_openai_client(monkeypatch, modules, FakeOpenAIClient())

    response = await modules.app.app.test_client().post("/conversation", json=REQUEST)

    assert response.status_code == 200
    body = await response.get_json()
    assert body["object"] == "chat.completion"
    assert body["apim-request-id"] == "apim-1"

    tool_message, assistant_message = body["choices"][0]["messages"]
    assert tool_message["role"] == "tool"
    context = json.loads(tool_message["content"])
    assert context["intent"] == "Was the budget approved?"
    assert [c["id"] for c in context["citations"]] == ["a1", "b2"]
    assert assistant_message == {
        "role": "assistant",
        "content": "The budget was approved [doc1].",
    }

    # The model call is plain chat completions, grounded via the system message.
    model_args = client.chat_calls[0]
    assert "data_sources" not in model_args.get("extra_body", {})
    assert [m["role"] for m in model_args["messages"]] == ["system", "user"]
    system_message = model_args["messages"][0]["content"]
    assert system_message.startswith("Today's date is Tuesday, 2026-11-10 (America/New_York).")
    assert "You are the test persona." in system_message
    assert "[doc1]: Minutes 2026-09-10 — The Commission approved the budget." in system_message
    assert "[doc2]: Agenda 2026-10-01 — The agenda included item R5A." in system_message


@pytest.mark.asyncio
async def test_conversation_streaming_starts_with_citations_chunk(monkeypatch, modules):
    modules.settings.azure_openai.stream = True
    use_openai_client(
        monkeypatch,
        modules,
        FakeOpenAIClient(answer_parts=("The budget ", "was approved [doc1]."), stream=True)
    )

    response = await modules.app.app.test_client().post("/conversation", json=REQUEST)

    assert response.status_code == 200
    lines = [
        json.loads(line)
        for line in (await response.get_data(as_text=True)).splitlines()
        if line.strip()
    ]
    assert len(lines) == 3

    first = lines[0]
    assert first["object"] == "extensions.chat.completion.chunk"
    assert first["apim-request-id"] == "apim-1"
    assert len(first["choices"][0]["messages"]) == 1
    assert first["choices"][0]["messages"][0]["role"] == "tool"
    context = json.loads(first["choices"][0]["messages"][0]["content"])
    assert isinstance(context["intent"], str)
    assert [c["id"] for c in context["citations"]] == ["a1", "b2"]

    assert [line["choices"][0]["messages"] for line in lines[1:]] == [
        [{"role": "assistant", "content": "The budget "}],
        [{"role": "assistant", "content": "was approved [doc1]."}],
    ]


@pytest.mark.asyncio
async def test_conversation_multi_turn_reruns_retrieval_and_drops_tool_messages(monkeypatch, modules):
    client = use_openai_client(
        monkeypatch, modules, FakeOpenAIClient(rewrite="budget vote count")
    )
    request = {
        "messages": [
            {"role": "user", "content": "Was the budget approved?"},
            {"role": "tool", "content": json.dumps({"citations": [], "intent": "old"})},
            {"role": "assistant", "content": "Yes [doc1].", "context": "{\"citations\": []}"},
            {"role": "user", "content": "What was the vote?"},
        ]
    }

    response = await modules.app.app.test_client().post("/conversation", json=request)

    assert response.status_code == 200
    body = await response.get_json()
    context = json.loads(body["choices"][0]["messages"][0]["content"])
    assert context["intent"] == "budget vote count"
    assert modules.search_client.calls[0]["search_text"] == "budget vote count"

    sent_messages = client.chat_calls[0]["messages"]
    assert [m["role"] for m in sent_messages] == ["system", "user", "assistant", "user"]
    assert all("context" not in m for m in sent_messages)


@pytest.mark.asyncio
async def test_conversation_without_datasource_is_ungrounded(monkeypatch, modules):
    modules.settings.datasource = None
    client = use_openai_client(monkeypatch, modules, FakeOpenAIClient(answer_parts=("Hello.",)))

    response = await modules.app.app.test_client().post("/conversation", json=REQUEST)

    assert response.status_code == 200
    body = await response.get_json()
    assert body["choices"][0]["messages"] == [{"role": "assistant", "content": "Hello."}]
    assert modules.search_client.calls == []
    assert client.chat_calls[0]["messages"][0] == {
        "role": "system",
        "content": "You are the test persona.",
    }


@pytest.mark.asyncio
async def test_conversation_fails_fast_for_unmigrated_datasource(monkeypatch, modules):
    modules.settings.datasource = SimpleNamespace(_type="elasticsearch")
    client = use_openai_client(monkeypatch, modules, FakeOpenAIClient())

    response = await modules.app.app.test_client().post("/conversation", json=REQUEST)

    assert response.status_code == 500
    body = await response.get_json()
    assert body["error"] == "This datasource requires migration off Azure OpenAI On Your Data"
    assert client.chat_calls == []


# --- Date awareness ---------------------------------------------------------

def test_today_line_format(modules):
    assert modules.retrieval.today_line() == (
        "Today's date is Tuesday, 2026-11-10 (America/New_York)."
    )


# --- Recency intent detection -----------------------------------------------

@pytest.mark.parametrize("query, order, topic", [
    ("What was on the latest City Commission agenda?", "latest", "What was on the City Commission agenda"),
    ("most recent commission meeting", "latest", "commission meeting"),
    ("newest resolution about Ocean Drive", "latest", "resolution about Ocean Drive"),
    ("What happened at the last meeting?", "latest", "What happened at the meeting"),
    ("summarize the last regular commission meeting", "latest", "summarize the regular commission meeting"),
    ("any recent discussion of short-term rentals", "latest", "any discussion of short-term rentals"),
    ("When is the upcoming meeting?", "upcoming", "When is the meeting"),
    ("what is on the next commission agenda", "upcoming", "what is on the commission agenda"),
    ("What is the oldest meeting on record?", "oldest", "What is the meeting on record"),
    ("earliest minutes mentioning Lincoln Road", "oldest", "minutes mentioning Lincoln Road"),
    ("What was the first meeting in the records?", "oldest", "What was the meeting in the records"),
])
def test_detects_recency_order(modules, query, order, topic):
    intent = modules.retrieval.detect_recency_intent(query, TODAY)

    assert intent is not None
    assert intent.order == order
    assert intent.date_range is None
    assert intent.topic == topic


@pytest.mark.parametrize("query, date_range", [
    ("What did the commission approve in 2023?", (date(2023, 1, 1), date(2023, 12, 31))),
    ("agenda items from July 2023", (date(2023, 7, 1), date(2023, 7, 31))),
    ("minutes of the July 26, 2023 meeting", (date(2023, 7, 26), date(2023, 7, 26))),
    ("minutes of the 2023-07-26 meeting", (date(2023, 7, 26), date(2023, 7, 26))),
    ("what was decided on 7/26/2023", (date(2023, 7, 26), date(2023, 7, 26))),
    ("budget votes between 2020 and 2022", (date(2020, 1, 1), date(2022, 12, 31))),
    ("what was discussed in September", (date(2026, 9, 1), date(2026, 9, 30))),
    ("what was discussed in December", (date(2025, 12, 1), date(2025, 12, 31))),
    ("items approved this year", (date(2026, 1, 1), date(2026, 12, 31))),
    ("items approved last year", (date(2025, 1, 1), date(2025, 12, 31))),
    ("what was approved last month", (date(2026, 10, 1), date(2026, 10, 31))),
])
def test_detects_explicit_period(modules, query, date_range):
    intent = modules.retrieval.detect_recency_intent(query, TODAY)

    assert intent is not None
    assert intent.order is None
    assert intent.date_range == date_range


def test_detects_order_and_period_together(modules):
    intent = modules.retrieval.detect_recency_intent("latest budget discussion in 2024", TODAY)

    assert intent.order == "latest"
    assert intent.date_range == (date(2024, 1, 1), date(2024, 12, 31))
    assert intent.topic == "budget discussion in"


@pytest.mark.parametrize("query", [
    "Was the budget approved?",
    "What is the noise ordinance for Ocean Drive?",
    "ordinance approved on first reading",
    "When is the first reading of the short-term rental ordinance?",
    "What is the last name of the city clerk?",
    "What is the lasting impact of the sea level rise plan?",
    "May the commission waive competitive bidding?",
    "Who voted against Resolution 2023-32567?",
    "How many votes does it take to pass at the next step?",
    "parking rates on Lincoln Road",
    "",
])
def test_ignores_non_recency_queries(modules, query):
    assert modules.retrieval.detect_recency_intent(query, TODAY) is None


# --- Dates of citations (the parser itself: test_meeting_dates.py) ----------

def test_citation_date_falls_back_from_title_to_filepath(modules):
    citation = {"title": "Regular Meeting Minutes", "filepath": "2025-02-26_mbc-reg_minutes_part_003.pdf", "url": None}

    assert modules.retrieval.citation_date(citation) == date(2025, 2, 26)


# --- Re-ranking, merging and de-duplication ---------------------------------

def titled(*titles):
    return [{"title": title, "filepath": None, "url": None, "content": f"text of {title}"} for title in titles]


CANDIDATES = titled(
    "2019-04-10_mbc-rg_agenda_part_008.pdf",
    "2025-12-17_mbc-spc_minutes_part_new_002.pdf",
    "City Charter.pdf",
    "2026-05-20_mbc-rg_agenda_part_001.pdf",
    "2016-09-14_mbc-reg_minutes_part_001.pdf",
    "2026-05-20_mbc-rg_agenda_part_004.pdf",
    "2026-12-09_mbc-rg_agenda_part_001.pdf",
)


def ranked_titles(modules, order=None, date_range=None):
    intent = modules.retrieval.RecencyIntent(order=order, date_range=date_range, topic="")
    return [c["title"] for c in modules.retrieval.rank_by_recency(CANDIDATES, intent, TODAY)]


def test_rank_latest_puts_newest_past_meeting_first_and_drops_undated(modules):
    assert ranked_titles(modules, order="latest") == [
        "2026-05-20_mbc-rg_agenda_part_001.pdf",  # same date keeps relevance order
        "2026-05-20_mbc-rg_agenda_part_004.pdf",
        "2025-12-17_mbc-spc_minutes_part_new_002.pdf",
        "2019-04-10_mbc-rg_agenda_part_008.pdf",
        "2016-09-14_mbc-reg_minutes_part_001.pdf",
        "2026-12-09_mbc-rg_agenda_part_001.pdf",  # future-dated agenda goes last
    ]


def test_rank_oldest(modules):
    assert ranked_titles(modules, order="oldest")[:2] == [
        "2016-09-14_mbc-reg_minutes_part_001.pdf",
        "2019-04-10_mbc-rg_agenda_part_008.pdf",
    ]


def test_rank_upcoming_puts_soonest_future_meeting_first(modules):
    assert ranked_titles(modules, order="upcoming")[:2] == [
        "2026-12-09_mbc-rg_agenda_part_001.pdf",
        "2026-05-20_mbc-rg_agenda_part_001.pdf",
    ]


def test_rank_period_filters_and_keeps_relevance_order(modules):
    assert ranked_titles(modules, date_range=(date(2026, 1, 1), date(2026, 12, 31))) == [
        "2026-05-20_mbc-rg_agenda_part_001.pdf",
        "2026-05-20_mbc-rg_agenda_part_004.pdf",
        "2026-12-09_mbc-rg_agenda_part_001.pdf",
    ]


def test_merge_citations_orders_primary_first_dedupes_and_caps(modules):
    a, b, c, d = titled("a.pdf", "b.pdf", "c.pdf", "d.pdf")
    duplicate_of_a = dict(a)

    merged = modules.retrieval.merge_citations([b, a], [duplicate_of_a, c, b, d], limit=3)

    assert [m["title"] for m in merged] == ["b.pdf", "a.pdf", "c.pdf"]


# --- retrieve() with a recency question (faked search) ----------------------

def results_titled(*titles):
    return [{"id": title, "title": title, "content1": f"text of {title}"} for title in titles]


@pytest.mark.asyncio
async def test_retrieve_latest_reranks_wide_keyword_search_by_title_date(modules):
    modules.settings.datasource.top_k = 2
    modules.search_client.candidate_results = results_titled(
        "2019-04-10_mbc-rg_agenda_part_008.pdf",
        "2025-12-17_mbc-spc_minutes_part_new_002.pdf",
        "2026-05-20_mbc-rg_agenda_part_001.pdf",
    )

    citations, intent = await modules.retrieval.retrieve("What was on the latest City Commission agenda?")

    assert intent == "What was on the latest City Commission agenda?"
    # One wide keyword search: topic terms plus this year and last year.
    assert modules.search_client.calls == [
        {"search_text": "What was on the City Commission agenda 2026 2025", "top": 50}
    ]
    assert [c["title"] for c in citations] == [
        "2026-05-20_mbc-rg_agenda_part_001.pdf",
        "2025-12-17_mbc-spc_minutes_part_new_002.pdf",
    ]


@pytest.mark.asyncio
async def test_retrieve_period_backfills_from_normal_search_without_duplicates(modules):
    modules.settings.datasource.top_k = 3
    modules.search_client.candidate_results = results_titled(
        "2019-04-10_mbc-rg_agenda_part_008.pdf",
        "2023-07-26_mbc-rg_agenda_part_007.pdf",
    )
    modules.search_client.results = results_titled(
        "2023-07-26_mbc-rg_agenda_part_007.pdf",
        "2021-05-12_mbc-rg_agenda_part_016.pdf",
        "2020-09-16_mbc-rg_agenda_part_009.pdf",
    )

    citations, _ = await modules.retrieval.retrieve("budget items in 2023")

    assert [(call["search_text"], call["top"]) for call in modules.search_client.calls] == [
        ("budget items in 2023", 50),   # topic + year term, wide
        ("budget items in 2023", 3),    # the unchanged normal search
    ]
    assert [c["title"] for c in citations] == [
        "2023-07-26_mbc-rg_agenda_part_007.pdf",   # in the period: first
        "2021-05-12_mbc-rg_agenda_part_016.pdf",   # backfill, duplicate skipped
        "2020-09-16_mbc-rg_agenda_part_009.pdf",
    ]


@pytest.mark.asyncio
async def test_retrieve_recency_without_dated_titles_falls_back_to_normal_results(modules):
    modules.search_client.candidate_results = results_titled("City Charter.pdf")

    citations, _ = await modules.retrieval.retrieve("latest budget vote")

    assert [c["id"] for c in citations] == ["a1", "b2"]


# --- Detecting the index's meeting_date field -------------------------------

@pytest.mark.asyncio
async def test_index_without_meeting_date_is_detected_once(modules):
    client = modules.search_client

    assert await modules.retrieval.index_has_meeting_date(client) is False
    assert await modules.retrieval.index_has_meeting_date(client) is False

    assert client.probes == [
        {"search_text": "*", "filter": "meeting_date ne null", "select": ["meeting_date"], "top": 1}
    ]


@pytest.mark.asyncio
async def test_index_with_meeting_date_is_detected_once(modules):
    client = modules.search_client
    client.has_meeting_date = True

    assert await modules.retrieval.index_has_meeting_date(client) is True
    assert await modules.retrieval.index_has_meeting_date(client) is True

    assert len(client.probes) == 1


@pytest.mark.asyncio
async def test_failed_schema_check_uses_fallback_and_is_retried(modules):
    client = modules.search_client
    client.has_meeting_date = True
    client.probe_error = HttpResponseError(message="service unavailable")
    client.probe_error.status_code = 503

    assert await modules.retrieval.index_has_meeting_date(client) is False

    client.probe_error = None
    assert await modules.retrieval.index_has_meeting_date(client) is True
    assert len(client.probes) == 2


# --- Query construction on the meeting_date field ---------------------------

NORMAL_ARGS = {"top": 5, "search_text": "ocean drive", "query_type": "semantic",
               "semantic_configuration_name": "my-semantic-config"}


def date_searches(modules, order=None, date_range=None, topic="ocean drive", acl_filter=None):
    intent = modules.retrieval.RecencyIntent(order=order, date_range=date_range, topic=topic)
    return modules.retrieval.build_meeting_date_searches(intent, NORMAL_ARGS, acl_filter, 5, TODAY)


def test_latest_orders_by_meeting_date_desc_up_to_today(modules):
    latest, any_date = date_searches(modules, order="latest")

    assert latest == [
        {
            "search_text": "ocean drive",
            "order_by": ["meeting_date desc", "search.score() desc"],
            "filter": "(meeting_date le 2026-11-10T00:00:00Z)",
            "top": 5,
            "search_mode": mode,
        }
        for mode in ("all", "any")
    ]
    # Second attempt, only used if nothing is dated today or earlier.
    assert [s["filter"] for s in any_date] == ["(meeting_date ne null)"] * 2
    assert all(s["order_by"][0] == "meeting_date desc" for s in any_date)


def test_oldest_orders_by_meeting_date_asc_and_excludes_undated(modules):
    (oldest,) = date_searches(modules, order="oldest")

    assert [s["order_by"] for s in oldest] == [["meeting_date asc", "search.score() desc"]] * 2
    assert [s["filter"] for s in oldest] == ["(meeting_date ne null)"] * 2


def test_upcoming_looks_ahead_then_falls_back_to_latest(modules):
    upcoming, latest = date_searches(modules, order="upcoming")

    assert upcoming[0]["order_by"][0] == "meeting_date asc"
    assert upcoming[0]["filter"] == "(meeting_date ge 2026-11-10T00:00:00Z)"
    assert latest[0]["order_by"][0] == "meeting_date desc"
    assert latest[0]["filter"] == "(meeting_date le 2026-11-10T00:00:00Z)"


def test_date_ordered_search_without_topic_matches_everything_once(modules):
    latest, _ = date_searches(modules, order="latest", topic="")

    assert len(latest) == 1
    assert latest[0]["search_text"] == "*"
    assert "search_mode" not in latest[0]


def test_period_filters_the_normal_search(modules):
    ((search,),) = date_searches(modules, date_range=(date(2023, 7, 1), date(2023, 7, 31)))

    assert search == dict(
        NORMAL_ARGS,
        filter="(meeting_date ge 2023-07-01T00:00:00Z and meeting_date le 2023-07-31T00:00:00Z)",
    )
    assert "filter" not in NORMAL_ARGS    # the normal search itself is untouched


def test_order_and_period_and_access_filter_are_combined(modules):
    latest, _ = date_searches(
        modules,
        order="latest",
        date_range=(date(2024, 1, 1), date(2024, 12, 31)),
        acl_filter="group_ids/any(g:search.in(g, 'a, b'))",
    )

    assert latest[0]["filter"] == (
        "(group_ids/any(g:search.in(g, 'a, b'))) and "
        "(meeting_date le 2026-11-10T00:00:00Z) and "
        "(meeting_date ge 2024-01-01T00:00:00Z and meeting_date le 2024-12-31T00:00:00Z)"
    )


# --- retrieve() on an index that has meeting_date ---------------------------

def dated_results(*titles):
    return [
        {"id": title, "title": title, "content1": f"text of {title}", "meeting_date": f"{title[:10]}T00:00:00Z"}
        for title in titles
    ]


@pytest.mark.asyncio
async def test_retrieve_latest_uses_meeting_date_order(modules):
    modules.settings.datasource.top_k = 3
    client = modules.search_client
    client.has_meeting_date = True
    client.ordered_results = {
        "any": dated_results(
            "2026-06-17_ferc_agenda.pdf",
            "2026-06-10_mbc_hpa_minutes_part_new_002.pdf",
            "2026-05-20_mbc_hcm_agenda_part_new_004.pdf",
        ),
    }

    citations, _ = await modules.retrieval.retrieve("What was on the latest City Commission agenda?")

    assert [c["title"] for c in citations] == [
        "2026-06-17_ferc_agenda.pdf",
        "2026-06-10_mbc_hpa_minutes_part_new_002.pdf",
        "2026-05-20_mbc_hcm_agenda_part_new_004.pdf",
    ]
    # No subject in the question: one date-ordered search, newest meeting first.
    ordered, not_backfilled = client.calls
    assert ordered["order_by"] == ["meeting_date desc", "search.score() desc"]
    assert ordered["search_text"] == "What was on the City Commission agenda"
    assert ordered["search_mode"] == "any"
    assert ordered["filter"] == "(meeting_date le 2026-11-10T00:00:00Z)"
    # The title fallback now only looks at documents without a meeting_date.
    assert not_backfilled["filter"] == "(meeting_date eq null)"
    assert not_backfilled["top"] == 50


@pytest.mark.asyncio
async def test_retrieve_latest_stops_at_the_all_words_search_when_it_fills_top_k(modules):
    modules.settings.datasource.top_k = 2
    client = modules.search_client
    client.has_meeting_date = True
    client.ordered_results = {
        "all": dated_results("2026-06-17_ferc_agenda.pdf", "2026-06-10_mbc_hpa_minutes_part_new_002.pdf"),
        "any": dated_results("2026-05-20_mbc_hcm_agenda_part_new_004.pdf"),
    }

    citations, _ = await modules.retrieval.retrieve("latest short-term rental discussion")

    assert [c["title"] for c in citations] == [
        "2026-06-17_ferc_agenda.pdf",
        "2026-06-10_mbc_hpa_minutes_part_new_002.pdf",
    ]
    assert [call.get("search_mode") for call in client.calls] == ["all", None]
    # Only the subject words are required; "discussion" is not.
    assert client.calls[0]["search_text"] == "short-term rental"


@pytest.mark.parametrize("topic, subject", [
    ("What was on the City Commission agenda", []),
    ("What happened at the meeting", []),
    ("summarize the regular commission meeting", []),
    ("discussion about short-term rentals", ["short-term", "rentals"]),
    ("resolution about Ocean Drive", ["resolution", "Ocean", "Drive"]),
    ("", []),
])
def test_subject_terms(modules, topic, subject):
    assert modules.retrieval._subject_terms(topic) == subject


@pytest.mark.asyncio
async def test_retrieve_latest_includes_newer_documents_not_backfilled_yet(modules):
    modules.settings.datasource.top_k = 2
    client = modules.search_client
    client.has_meeting_date = True
    client.ordered_results = {
        "any": dated_results("2026-06-17_ferc_agenda.pdf", "2026-06-10_mbc_hpa_minutes_part_new_002.pdf"),
    }
    # Added by the indexer after the last backfill: no meeting_date yet.
    client.candidate_results = results_titled("2026-09-09_mbc-rg_agenda_part_001.pdf")

    citations, _ = await modules.retrieval.retrieve("latest commission agenda")

    assert [c["title"] for c in citations] == [
        "2026-09-09_mbc-rg_agenda_part_001.pdf",
        "2026-06-17_ferc_agenda.pdf",
    ]


@pytest.mark.asyncio
async def test_retrieve_period_filters_on_meeting_date(modules):
    modules.settings.datasource.top_k = 2
    client = modules.search_client
    client.has_meeting_date = True
    client.period_results = dated_results(
        "2023-07-26_mbc-rg_agenda_part_015.pdf",
        "2023-07-06_mbc-spc_minutes_part_003.pdf",
    )

    citations, _ = await modules.retrieval.retrieve("What did the commission approve in July 2023?")

    assert [c["title"] for c in citations] == [
        "2023-07-26_mbc-rg_agenda_part_015.pdf",   # relevance order is kept
        "2023-07-06_mbc-spc_minutes_part_003.pdf",
    ]
    assert client.calls[0] == {
        "top": 2,
        "search_text": "What did the commission approve in July 2023?",
        "filter": "(meeting_date ge 2023-07-01T00:00:00Z and meeting_date le 2023-07-31T00:00:00Z)",
    }


@pytest.mark.asyncio
async def test_non_recency_question_does_not_check_the_schema(modules):
    modules.search_client.has_meeting_date = True

    await modules.retrieval.retrieve("What is the noise ordinance for Ocean Drive?")

    assert modules.search_client.probes == []
    assert modules.search_client.calls == [
        {"top": 5, "search_text": "What is the noise ordinance for Ocean Drive?"}
    ]


# --- Citation content on every search path ----------------------------------
#
# Regression: on the City Clerk index the text is in "content_text". With
# AZURE_SEARCH_CONTENT_COLUMNS unset, citations used to come back with empty
# content (the citation panel showed only the title), on every path.

def city_clerk_doc(title, text=None):
    """A result shaped like the City Clerk index (cityclerkindexmultimodalrag)."""
    return {
        "content_id": f"{title}_pages_0",
        "text_document_id": "19885f98be9d_aHR0cHM6Ly9zdGFpYWdlbnRwb2M4NTUzOTk3MzU4MDIuYmxvYi5jb3JlLndpbmRvd3MubmV0" + title,
        "document_title": title,
        "image_document_id": None,
        "content_text": text if text is not None else f"Chunk text of {title}. " * 20,
        "content_embedding": [0.01] * 1024,
        "content_path": None,
        "locationMetadata": {"pageNumber": 1, "boundingPolygons": "[]"},
        "meeting_date": f"{title[:10]}T00:00:00Z",
    }


CITY_CLERK_DOCS = [
    city_clerk_doc("2026-06-17_ferc_agenda.pdf"),
    city_clerk_doc("2026-06-10_mbc_hpa_minutes_part_new_002.pdf"),
    city_clerk_doc("2025-09-03_mbc-rg_minutes_part_new_005.pdf"),
    city_clerk_doc("2023-07-26_mbc-rg_agenda_part_015.pdf"),
    city_clerk_doc("2023-03-27_mbc-rg_agenda_part_006.pdf"),
]


def use_city_clerk_index(modules, content_columns, has_meeting_date):
    datasource = modules.settings.datasource
    datasource.content_columns = content_columns
    datasource.title_column = "document_title"
    datasource.url_column = None
    datasource.filename_column = None

    client = modules.search_client
    client.has_meeting_date = has_meeting_date
    docs = CITY_CLERK_DOCS if has_meeting_date else [
        {k: v for k, v in doc.items() if k != "meeting_date"} for doc in CITY_CLERK_DOCS
    ]
    client.results = docs
    client.candidate_results = docs
    client.period_results = docs
    client.ordered_results = {"all": docs, "any": docs}
    return client


RETRIEVAL_PATHS = [
    ("normal", "What is the noise ordinance for Ocean Drive?"),
    ("resolution number with a year", "status of Resolution No. 2023-32345"),
    ("latest", "What was on the most recent City Commission agenda?"),
    ("latest with a subject", "latest discussion about short-term rentals"),
    ("oldest", "What is the oldest meeting on record?"),
    ("upcoming", "When is the upcoming meeting?"),
    ("period: month", "What did the commission approve in July 2023?"),
    ("period: bare year", "budget items in 2025"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("label, query", RETRIEVAL_PATHS, ids=[label for label, _ in RETRIEVAL_PATHS])
@pytest.mark.parametrize("has_meeting_date", [True, False], ids=["meeting_date", "no_meeting_date"])
@pytest.mark.parametrize("content_columns", [["content_text"], None], ids=["columns_set", "columns_unset"])
async def test_every_retrieval_path_returns_citation_content(modules, label, query, has_meeting_date, content_columns):
    client = use_city_clerk_index(modules, content_columns, has_meeting_date)

    citations, _ = await modules.retrieval.retrieve(query)
    # Ask twice: the second question runs with the learned $select list.
    citations_again, _ = await modules.retrieval.retrieve(query)

    for found in (citations, citations_again):
        assert found, label
        assert all(c["content"].startswith("Chunk text of ") for c in found), label
        assert all(c["title"] for c in found), label

    selected = [call["select"] for call in client.calls if "select" in call]
    assert selected, "searches after the first must carry the $select list"
    for select in selected:
        assert "content_text" in select
        assert "document_title" in select
        assert "content_embedding" not in select
        assert ("meeting_date" in select) == has_meeting_date


@pytest.mark.asyncio
async def test_regression_bare_year_query_has_content(modules):
    use_city_clerk_index(modules, None, has_meeting_date=True)

    citations, _ = await modules.retrieval.retrieve("status of Resolution No. 2023-32345")

    # "2023-32345" is a resolution number, not a period...
    assert modules.retrieval.detect_recency_intent("status of Resolution No. 2023-32345") is None
    assert all(len(c["content"]) > 0 for c in citations)

    # ...while a bare year is one, and its citations still carry the text.
    citations, _ = await modules.retrieval.retrieve("budget items in 2025")
    assert modules.retrieval.detect_recency_intent("budget items in 2025").date_range is not None
    assert citations and all(len(c["content"]) > 0 for c in citations)


def test_map_citation_finds_content_text_without_configured_columns(modules):
    config = dict(modules.settings.datasource.retrieval_config(), content_columns=None, title_column="document_title")

    citation = modules.retrieval.map_citation(city_clerk_doc("2026-06-17_ferc_agenda.pdf", "Item R5A"), 0, config)

    assert citation["content"] == "Item R5A"
    assert citation["title"] == "2026-06-17_ferc_agenda.pdf"


def test_map_citation_falls_back_when_configured_columns_are_missing(modules):
    config = dict(modules.settings.datasource.retrieval_config(), content_columns=["no_such_field"])

    citation = modules.retrieval.map_citation({"content_text": "Item R5A", "title": "t"}, 0, config)

    assert citation["content"] == "Item R5A"


def test_map_citation_guesses_an_unknown_content_field(modules):
    config = dict(modules.settings.datasource.retrieval_config(), content_columns=None)
    result = {
        "doc_id": "x" * 500,                 # ids are never content
        "source_url": "https://example.org/" + "y" * 400,
        "title": "Minutes",
        "body": "The Commission approved the budget.",
    }

    citation = modules.retrieval.map_citation(result, 0, config)

    assert citation["content"] == "The Commission approved the budget."


def test_citation_select_fields_for_the_city_clerk_index(modules):
    config = dict(modules.settings.datasource.retrieval_config(), content_columns=None,
                  title_column="document_title", url_column=None, filename_column=None)

    select = modules.retrieval.citation_select_fields(city_clerk_doc("2026-06-17_ferc_agenda.pdf"), config)

    assert select == ["content_text", "document_title", "meeting_date"]


def test_citation_select_fields_is_none_when_content_must_be_guessed(modules):
    config = dict(modules.settings.datasource.retrieval_config(), content_columns=None)

    assert modules.retrieval.citation_select_fields({"title": "Minutes", "body": "text"}, config) is None


@pytest.mark.asyncio
async def test_stale_select_list_is_dropped_and_relearned(modules):
    client = use_city_clerk_index(modules, ["content_text"], has_meeting_date=False)
    modules.retrieval._citation_select = ["content_text", "document_title", "field_removed_from_index"]
    client.known_fields = set(CITY_CLERK_DOCS[0]) - {"meeting_date"}

    citations, _ = await modules.retrieval.retrieve("What is the noise ordinance for Ocean Drive?")

    assert citations and all(c["content"] for c in citations)
    assert "select" not in client.calls[-1]   # the retry
    assert modules.retrieval._citation_select == ["content_text", "document_title"]
