# FIX: Migrate off retired Azure OpenAI "On Your Data" (data_sources 400 error)

> **How to use this file:** place it in the repo root of `cmb-cityclerk-gpt`, open the repo in VS Code,
> start Claude Code, and prompt: `Read FIX_OYD_RETIREMENT.md and implement it exactly. Ask before deviating.`

---

## 1. Context and root cause

This app is a fork of Microsoft's `sample-app-aoai-chatGPT` (Quart backend `app.py` + React frontend,
deployed to Azure App Service, embedded in the miamibeachfl.gov WordPress site as the City Clerk
"AgendaChat" bot). Grounding over the City Commission agendas/minutes index was done with
**Azure OpenAI On Your Data**: `prepare_model_args()` in `app.py` attaches
`extra_body={"data_sources": [...]}` (built by `_AzureSearchSettings.construct_payload_configuration()`
in `backend/settings.py`) to every chat completions call.

**Microsoft retired Azure OpenAI On Your Data on October 14, 2026.** Every `/conversation` request now
fails with:

```
Error code: 400 - "The 'data_sources' parameter is no longer supported following the retirement of
Azure OpenAI On Your Data. For migration guidance, see aka.ms/oyd-migration"
```

The "Chat history can't be saved" message in the UI is a downstream symptom: the completion call throws
before any answer exists to save. CosmosDB history code is fine — do not touch it.

**The fix:** replace the service-side OYD extension with **in-app RAG**: query Azure AI Search directly
with the `azure-search-documents` SDK, build the grounding context and citations ourselves, and call
plain chat completions (no `extra_body.data_sources`). All Azure resources (the AI Search index, the
Azure OpenAI deployment, the embedding deployment) stay exactly as they are — only the app changes.

## 2. Hard constraints — do not break these

1. **The frontend response contract must not change.** The React frontend (`frontend/src/`) and the
   compiled bundle in `static/assets/` are NOT rebuilt by this fix. The backend must keep emitting the
   exact NDJSON / JSON shapes described in §4. Do not modify anything under `frontend/` or `static/`.
2. **Citations must keep working.** `AnswerParser.tsx` matches `/\[(doc\d\d?\d?)]/g` in the answer text
   and maps `[docN]` (1-based) to `citations[N-1]` from the preceding `role: "tool"` message. The model
   must therefore be instructed to cite sources as `[doc1]`, `[doc2]`, … and the citations array order
   must match the numbering of the source blocks given to the model.
3. **All existing env vars keep their meaning.** The deployed App Service configs
   (`AZURE_SEARCH_SERVICE`, `AZURE_SEARCH_INDEX`, `AZURE_SEARCH_KEY`, `AZURE_SEARCH_QUERY_TYPE`,
   `AZURE_SEARCH_SEMANTIC_SEARCH_CONFIG`, `AZURE_SEARCH_CONTENT_COLUMNS`, `AZURE_SEARCH_TITLE_COLUMN`,
   `AZURE_SEARCH_URL_COLUMN`, `AZURE_SEARCH_FILENAME_COLUMN`, `AZURE_SEARCH_VECTOR_COLUMNS`,
   `AZURE_SEARCH_TOP_K`, `AZURE_OPENAI_EMBEDDING_NAME`, etc.) must keep working with no renames, so the
   fix deploys with zero portal changes (one optional exception in §6).
3a. **Auth parity.** Wherever the current code supports key-or-managed-identity (Azure OpenAI client,
   OYD search authentication), the new search client must too: use `AZURE_SEARCH_KEY` /
   `AzureKeyCredential` when set, else `DefaultAzureCredential`.
4. **CosmosDB chat history, auth (`backend/auth/`), `/history/*` routes, frontend_settings, Promptflow
   path, and the Azure Functions function-calling path stay as-is.** Only the grounded-chat path changes.
5. **This repo deploys multiple sibling bots** (see `.github/workflows/`: cityclerkagendas, hrexpert,
   buildingexpert, cityattorneyexpert, procurementexpert, FireExpert, infotechexpert, cmbleohandbook).
   The fix must be generic (driven by the same env vars), not City-Clerk-specific.

## 3. Implementation plan

### 3.1 `requirements.txt`
- Upgrade `azure-search-documents==11.4.0b6` → `azure-search-documents==11.5.2` (GA, has async client
  and `VectorizedQuery`). Keep `openai==1.55.3` and everything else unchanged.

### 3.2 New module: `backend/retrieval.py`
Create an async retrieval layer that replicates what OYD did server-side:

- `async def retrieve(query: str, request=None) -> tuple[list[dict], str]` returning
  `(citations, intent)` where `intent` is the search query text used.
- Build the search query from the **latest user message** plus (nice-to-have) a short rewrite: issue a
  cheap non-streaming chat completions call with the last ~6 messages asking the model to produce a
  standalone search query (OYD's "intent generation"). If that call fails, fall back to the raw user
  message. Keep this helper small and isolated.
- Use `azure.search.documents.aio.SearchClient` (one module-level instance, lazily initialized), built
  from `app_settings.datasource` fields: endpoint `https://{service}.{endpoint_suffix}`, index, and
  credential per constraint 3a.
- Honor `AZURE_SEARCH_QUERY_TYPE` (values arrive snake_cased by the existing validator):
  - `simple` → keyword search
  - `semantic` → `query_type=semantic`, `semantic_configuration_name=semantic_search_config`
  - `vector` → `VectorizedQuery` only
  - `vector_simple_hybrid` → keyword + vector
  - `vector_semantic_hybrid` → keyword + vector + semantic config
- For vector modes: embed the query with the existing `AsyncAzureOpenAI` client using deployment
  `app_settings.azure_openai.embedding_name` (dimensions from `SEARCH_VECTORIZATION_DIMENSIONS` if set),
  and search the fields in `vector_columns`. If vector mode is configured but no embedding deployment is
  set, log a warning and fall back to keyword/semantic.
- `top` = `app_settings.datasource.top_k` (default 5). If `permitted_groups_column` is set, reuse the
  existing `generateFilterString()` from `backend/utils.py` as the `$filter` (same behavior as
  `_set_filter_string` today).
- Map each result to a citation dict matching the frontend's `Citation` type exactly:
  ```json
  {
    "content": "<joined content_columns text>",
    "id": "<result key or running index as string>",
    "title": "<title_column value or null>",
    "filepath": "<filename_column value or null>",
    "url": "<url_column value or null>",
    "metadata": null,
    "chunk_id": "<chunk id field if present, else null>",
    "reindex_id": null,
    "part_index": null
  }
  ```
  Content fields: use `content_columns` if set, else try common field names (`content`, `chunk`, `text`).
  Truncate each citation's content to a sane bound (e.g., 6,000 chars) to protect the context window.

### 3.3 `app.py` — rewire the grounded path
In `prepare_model_args()` (and its callers):

- Make `prepare_model_args` **async** (callers `send_chat_request` → `complete_chat_request` /
  `stream_chat_request` are already async; update the call sites).
- When `app_settings.datasource` is set **and** the last message is from the user:
  1. Call `backend.retrieval.retrieve(...)` to get `(citations, intent)`.
  2. **Do not** set `extra_body["data_sources"]` anymore. Delete that block and the related
     secret-scrubbing block for `data_sources` (keep the `user_security_context` extra_body logic).
  3. Build the system message yourself (OYD used to inject it). Compose:
     - `app_settings.azure_openai.system_message` (the per-bot persona from env), then
     - retrieval instructions, e.g.:
       > Answer ONLY using the sources below. Cite every fact with the source's marker in square
       > brackets, e.g. [doc1] or [doc2][doc4]. Do not merge markers ([doc1][doc2], never [doc1, doc2]).
       > If the answer is not in the sources, say you could not find it in the City Clerk records.
       (Keep the "only from sources / say you don't know" clause conditional on
       `app_settings.datasource.enable_in_domain` / `SEARCH_ENABLE_IN_DOMAIN`.)
     - the sources block:
       ```
       Sources:
       [doc1]: <title> — <content>
       [doc2]: ...
       ```
  4. Prepend that system message to `messages` (note: today the system message is only added when
     `datasource` is **not** set — change that logic so the grounded path gets the composed system
     message, and the ungrounded path keeps its current behavior).
  5. Return the citations/intent alongside model_args (e.g., return a tuple or attach to a context
     object) so the response formatters can emit them.
- Strip any `[docN]`-bearing `context` recursion issues: when replaying history, assistant messages are
  passed back as-is (fine), and `tool` messages are already filtered out in `send_chat_request` — keep that.

### 3.4 Emit the citations in both response modes
The frontend expects, **before** the assistant text, a message `{"role": "tool", "content":
"<json string of {\"citations\": [...], \"intent\": \"...\"}"}` inside `choices[0].messages`.

- **Non-streaming** (`format_non_streaming_response` in `backend/utils.py`): add an optional
  `context` parameter; when provided, append the tool message first (the old code path keyed off
  `message.context` from OYD — that attribute no longer exists on plain completions).
- **Streaming** (`stream_chat_request` in `app.py`): before iterating the completion chunks, `yield` one
  synthetic response object shaped exactly like `format_stream_response` output:
  ```json
  {
    "id": "<uuid>", "model": "<deployment>", "created": <unix ts>,
    "object": "extensions.chat.completion.chunk",
    "choices": [{"messages": [{"role": "tool", "content": "{\"citations\": [...], \"intent\": \"...\"}"}]}],
    "history_metadata": {...}, "apim-request-id": "..."
  }
  ```
  then stream the real chunks through `format_stream_response` unchanged.
- `intent` must be a **string** (the frontend types it as string; put the search query text there).

### 3.5 `backend/settings.py`
- Keep `_AzureSearchSettings` and its env parsing (we reuse every field). Its
  `construct_payload_configuration` is now unused for the OYD payload; leave the class fields intact and
  either repurpose the method or add a small `retrieval_config()` helper the new module consumes.
- `_AppSettings.set_datasource_settings` currently raises for unknown `DATASOURCE_TYPE`s; for the
  non-AzureSearch datasource classes (Elasticsearch, Pinecone, CosmosDB Mongo, MLIndex, MongoDB,
  SqlServer) leave the settings classes alone but make the **chat path** fail fast with a clear
  `NotImplementedError("This datasource requires migration off Azure OpenAI On Your Data")` if one of
  them is configured — only `azure_search` gets the manual RAG path (that's what all CMB bots use).
- Bump `MINIMUM_SUPPORTED_AZURE_OPENAI_PREVIEW_API_VERSION` default to a GA api-version
  (`2024-10-21`) since OYD preview versions are no longer needed; still overridable via
  `AZURE_OPENAI_PREVIEW_API_VERSION`.

### 3.6 Tests
- Update/add tests under `tests/` for: citation mapping from a fake search result set; the composed
  system prompt containing `[doc1]` source blocks; streaming output starting with the tool/citations
  chunk; non-streaming output containing tool message then assistant message. Mock both the
  SearchClient and AsyncAzureOpenAI (no live Azure calls in CI).
- Run existing test suite; `.github/workflows/python-app.yml` must stay green.

## 4. Response contract (verbatim — the frontend depends on this)

Non-streaming `/conversation` response:
```json
{
  "id": "...", "model": "...", "created": 123, "object": "chat.completion",
  "choices": [{ "messages": [
    { "role": "tool", "content": "{\"citations\": [ {Citation...} ], \"intent\": \"search query\"}" },
    { "role": "assistant", "content": "The Commission approved ... [doc1][doc3]." }
  ]}],
  "history_metadata": {}, "apim-request-id": "..."
}
```
Streaming: same objects, one per NDJSON line; first line carries the tool/citations message, subsequent
lines carry assistant `content` deltas. `Citation` fields are listed in §3.2; `[docN]` is 1-based into
the `citations` array.

## 5. Acceptance criteria

1. `python -m pytest` passes; app boots locally with `./start.sh` using a `.env` with the Azure Search
   vars set.
2. `curl -X POST http://127.0.0.1:50505/conversation -H 'Content-Type: application/json' -d
   '{"messages":[{"role":"user","content":"What was on the agenda for the most recent City Commission meeting?"}]}'`
   returns a streamed response whose first line contains the tool/citations message and whose answer
   text contains `[docN]` markers; no 400 `data_sources` error.
3. Citation panel in the UI opens and shows the chunk text; clicking a citation with a URL opens it.
4. Multi-turn follow-ups work (history replayed, retrieval re-run per user turn).
5. Chat history saves again (the CosmosDB error disappears because the completion succeeds).
6. No remaining references to `data_sources` in the request path (`grep -rn "data_sources" app.py
   backend/` only matches dead/removed code or comments).

## 6. Deployment notes (for the human, not for code changes)

- Deploy via the existing GitHub workflow for each affected app (start with
  `main_cityclerkagendas.yml`; the same commit fixes the sibling expert bots on their next deploy).
- Optional App Service config change: set `AZURE_OPENAI_PREVIEW_API_VERSION=2024-10-21` (code default
  covers it if unset).
- If the search service uses managed identity, the App Service identity needs **Search Index Data
  Reader** on the search service (previously the OpenAI resource did the querying; now the web app does).
  If `AZURE_SEARCH_KEY` is set in App Service config, nothing changes.
- Model note: this migration also unblocks moving `AZURE_OPENAI_MODEL` to newer deployments (gpt-4o
  replacements) since the app no longer depends on OYD-supported models.
