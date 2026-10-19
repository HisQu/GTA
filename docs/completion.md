# Completion boundary (0.4.0a1)

## Model discovery for a selected API connection

The explicit catalogue takes the same per-call `Credentials` value as completion.
It returns raw provider model IDs; a model's presence in a listing does not prove
tool support. Unknown context, output and tool capabilities remain `None`.

```python
from gta.capabilities import list_registered_model_capabilities
from gta.completion import Credentials

entries = await list_registered_model_capabilities(
    credentials_by_provider={
        "openai": Credentials(api_key=selected_connection_key),
    },
    prefer_live=True,
)
# Each entry has provider, model_name, source and nullable capabilities.
```

`list_available_models(credentials_by_provider=...)` returns only the selected
providers. Explicit calls require credentials and never inspect environment keys;
KISSKI uses GTA's default endpoint unless the selected connection supplies a base URL. Anthropic discovery
requires the optional `anthropic` extra. Provider failures raise typed errors
with sanitized messages. The no-argument discovery functions remain available
for older environment-configured callers during their migration.

Prompt builders that need a synchronous, offline context limit can call
`get_static_model_capabilities(raw_model_id, provider="google")`. It reads the
same GTA metadata table as the async lookup and returns unknown fields as `None`;
it does not verify model availability or spawn an event loop.

The `gta.completion` API supplies a stateless, versioned boundary for DMW and
its local runner. Applications must test their complete dependency graph before
changing a GTA pin.

## Capability discovery, probes and route status

`gta.completion.discovery.CapabilityDiscovery(cache_folder)` learns what a route
offers and keeps it in JSON files in the folder the caller passes in, one per route
(`Route(id, provider, base_url)`). Each fact carries its source: `reported` by the
model listing, `probed` by a test request, `observed` from a real request, or
`unknown` (no value; GTA never guesses).

| Provider | The listing reports |
|---|---|
| OpenAI, KISSKI | Model IDs only |
| Anthropic | Display name, `max_input_tokens`, `max_tokens`, thinking support |
| Gemini | Display name, `inputTokenLimit`, `outputTokenLimit`, thinking flag |

`discover(route, credentials, key_fingerprint=...)` answers from the cache and
lists again only when due. Facts are rediscovered only when:

- the listing's digest differs (re-listed after `listing_recheck`, default one day);
- the caller's key fingerprint changes (the caller passes a fingerprint, never a key);
- GTA's version or the adapter's version (`ADAPTER_VERSIONS`) changes;
- `invalidate(route, model)` reports that a request contradicted a cached fact; or
- `max_age` passes (default 7 days).

`probe(route, model, ...)` sends one request with a dummy tool, a 512-token output
cap and a 30-second limit, and records `native_tool_calls` as `probed`: a tool call
means yes; text, or a provider that rejects the tool parameter, means no. It runs
once per (route, model, adapter version) unless invalidated. Output cut off before
a call is inconclusive and not cached. `observe_context_window(route, model, n)`
records a window a provider measured in an overflow error. `cached(route,
key_fingerprint=...)` reads valid facts without any request.

Route status: `RouteStatusBoard` keeps the latest state per route: `ok`,
`invalid_key`, `insufficient_credits`, `rate_limited` (with the provider's wait)
or `unavailable`. Discovery and probes update it, and so does
`CompletionService(status=board)` for calls made with `route_id=...`. Failures of
one request (invalid input, context, output limit, the caller's deadline) leave it
unchanged. A caller can show it and fall back to another route.

`InsufficientCreditsError` is never retried. GTA classifies these documented shapes:

| Provider | Exhausted credits or quota | Passing rate limit |
|---|---|---|
| OpenAI | 429 with `insufficient_quota`, `credit_balance_exhausted`, `organization_spend_limit_exceeded`, `project_spend_limit_exceeded` or `organization_usage_limit_exceeded` ([error codes](https://developers.openai.com/api/docs/guides/error-codes)) | Other 429s, with `retry-after` |
| Anthropic | 402 `billing_error`; 400 at a spend limit or low credit balance; a 429 without `retry-after` (tier spend cap) ([errors](https://platform.claude.com/docs/en/api/errors)) | 429 `rate_limit_error` with `retry-after` |
| Gemini | 402 (Prepay credits depleted); 400 `FAILED_PRECONDITION` naming billing; 429 `RESOURCE_EXHAUSTED` whose `QuotaFailure` quota is per day ([troubleshooting](https://ai.google.dev/gemini-api/docs/troubleshooting)) | Other 429s, waiting `RetryInfo.retryDelay` |
| KISSKI | 429 with `x-ratelimit-remaining-day` or `-month` at 0, waiting `ratelimit-reset` ([SAIA](https://docs.hpc.gwdg.de/services/ai-services/saia/index.html)) | Other 429s, waiting `ratelimit-reset` |

Only codes, types, statuses and headers are read, plus message text where a
provider documents no code (Anthropic spend limits, Gemini billing); no provider
text reaches GTA's errors.

## Non-Python callers

`gta serve --stdio` serves this contract over JSON-RPC 2.0 on stdin and stdout; see
[the stdio service](stdio-service.md).

## Ownership

- GTA owns provider calls, wire translation, typed failures, bounded transport
  retries, concurrency, usage and provider-native replay data. It executes no DMW
  tools and stores no threads, keys or workflow records.
- DMW owns the full transcript, project/actor authorization, tool execution,
  review/acceptance, selected connection and persistence. Installation versus
  personal billing is DMW policy, not a separate GTA transport.
- A local runner owns device pairing and dispatch transport. Provider-owned
  sign-in and session files remain local. API adapters reject
  `connection_mode="local"`; separate restricted native adapters support it.

## Example without network access

```python
import asyncio
from gta.completion import (
    CompletionRequest, CompletionResponse, CompletionService, Message, MockAdapter,
)

async def main():
    fixture = CompletionResponse(message=Message(role="assistant", content="Ready"))
    async with CompletionService(MockAdapter([fixture])) as completion:
        result = await completion.complete(CompletionRequest(
            provider="fixture", model="fixture", connection_mode="mock",
            messages=(Message(role="user", content="Check the workflow"),),
        ))
        print(result.message.content)

asyncio.run(main())
```

For API calls, choose `KISSKIAdapter`, `GeminiAdapter`, `OpenAIAdapter`, or
`AnthropicAdapter` from `gta.completion.providers`. Their explicit provider IDs are
`kisski`, `google`, `openai`, and `anthropic`. Use the provider's exact model ID and
pass `Credentials(api_key=...)` separately to `complete`; credentials never appear
in the serialized request. Only KISSKI accepts an explicitly supplied compatible
`base_url`. Anthropic requires the optional `gta[anthropic]` installation.

OpenAI uses Responses with `store=False` by default. KISSKI uses Chat Completions; Gemini and
Anthropic use their official asynchronous SDKs. Each call owns and closes its SDK
client, including cancellation paths; clients are not cached by API key. SDK
retries are disabled, and the service is the only immediate retry owner.

## Local Claude Code transport

Install the optional `gta[local]` extra, which pins
`claude-agent-sdk==0.2.159`. `gta.completion.local` exports `probe_local_cli`,
`probe_local_providers`, `probe_claude_capability`, and `ClaudeLocalAdapter`.
The adapter invokes the user's stock Claude Code executable with their
existing Claude.ai sign-in. It neither reads tokens nor signs in. The capability
probe starts the SDK without a prompt and reports exact model identifiers and
labels from Claude Code. A model catalogue does not establish quota or plan
eligibility.

Local requests use `provider="anthropic"`, `connection_mode="local"`, and an
SDK-advertised model identifier. The adapter passes the full transcript, with
system and developer messages in the SDK system prompt. It disables local
tools, MCP, hooks, plugins, project settings, and session persistence, denies
all tool permissions, checks the runtime init roster for zero tools and MCP
servers, and permits one model turn. Temperature and tool execution are
unsupported. `max_output_tokens`, when supplied, sets Claude Code's official
output-token environment setting. An inherited provider API key or backend
override fails closed so local execution cannot silently use API billing.
Cancellation disconnects the SDK process; interrupted or ambiguous attempts
have unknown usage and are not automatically retried.

Restricted Gemini CLI completion uses an explicit dedicated provider profile;
see [its version, authentication and usage contract](completion-gemini-local.md).
Anthropic's terms for third-party subscription integrations remain a separate
release decision.

## Local Codex transport

`CodexLocalProfile(state_home=Path(...), native_executable=Path(...) | None)`
selects a dedicated existing provider-owned `CODEX_HOME`; the normal personal
`.codex` directory is rejected. GTA never reads or copies authentication files,
performs login, or passes API credentials. The user signs into that dedicated
profile through the official CLI in a separate terminal. A caller can leave
`native_executable` unset to resolve npm's official Windows x64 platform package.
GTA verifies its package ownership and native `--version` before every launch.
Only **0.159.2 on Windows x64** is verified; other versions/platforms stay blocked.

Use `local_completion_adapter("openai", codex_profile=profile)` or
`CodexLocalAdapter(profile)` with `provider="openai"`, `connection_mode="local"`,
and an exact model ID returned by
`probe_local_providers(codex_profile=profile)`. That probe also owns Claude
readiness refinement. Without a dedicated profile, Codex returns
`dedicated_profile_required` without personal auth/model discovery. Readiness
requires subscription authentication, a model catalogue, restricted thread
initialization and confirmed native process cleanup; it does not assert quota.

Codex accepts `max_output_tokens=None` (provider-managed output), and rejects a
supplied cap, temperature, native tools, credentials and resume state before
submission. `ConnectionCapabilities.supports_max_output_tokens` is `False` for
Codex local, `True` for supported API transports and Claude local, and `None`
where unknown. GTA supplies no accounting estimates or pretend token limit.
The workflow owner decides whether provider-managed output is acceptable and
reserves its own estimate. Existing requests that supply an enforced cap remain
blocked on Codex.

The adapter starts a fresh ephemeral App Server thread and replays the full
ordered application transcript as text, with system/developer guidance separate.
It isolates `HOME`, `USERPROFILE`, `APPDATA`, `LOCALAPPDATA`, temporary files and
workspace; only essential OS variables reach the child. Dedicated configuration
permits model/reasoning/verbosity and ChatGPT login settings, rejects provider
overrides and extensions, and tolerates native-generated databases and system
skills. Native system skills are never selected: both thread and turn use
`environments=[]`, with empty dynamic tools and capability roots. Shell, image,
browser, web, MCP, plugins, apps, hooks, subagents and other tool features are
disabled; thread sandbox is read-only without tool networking and approvals
are never granted. No native tool, question, approval or auth-refresh request is
translated into an application action.

The two tool settings
`tools.experimental_request_user_input.enabled=false` and
`tools.update_plan.enabled=false` are recognized by the exact versioned
[configuration source](https://github.com/openai/codex/blob/rust-v0.159.2/codex-rs/config/src/config_toml.rs)
and [schema](https://github.com/openai/codex/blob/rust-v0.159.2/codex-rs/core/config.schema.json).
The first is experimental and absent from the public App Server config DTO;
upgrading Codex requires a new native restriction proof, schema review and
explicit version update. Unknown flags/settings are not assumed to work.

An unpaid native 0.159.2 loopback proof used dummy credentials and the production
restriction arguments/thread parameters. Text, shell, patch, MCP and native
question scenarios all advertised `tools: []`, created no execution marker and
surfaced no tool/approval/question requests. Synthetic ancestor AGENTS and
isolated HOME instructions were absent; a default-environment positive control
loaded the ancestor instructions. The local receipts are in
`.local/codex-boundary-0.159.2/` and `.local/codex-context-review/` (ignored).
This establishes the tested native boundary, not live account execution or
model quality. See [App Server](https://learn.chatgpt.com/docs/app-server) and
[state locations](https://learn.chatgpt.com/docs/config-file/config-advanced).

One GTA submission can cause several native HTTP inferences: App Server handled
the adversarial unknown function by internally continuing inference. GTA never
replays a submitted or ambiguous turn. It reports the latest native cumulative
thread usage (a fresh thread), or leaves usage unknown if absent; it does not
claim exact HTTP counts. Completion is bounded by deadline, frame/aggregate
stream budgets, cancellation, and confirmed direct native process cleanup.
Unconfirmed launch/cleanup or post-submission failure is nonretryable; external
cancellation stays cancellation while its late-process reaper retains cleanup
ownership. No successful response or ready capability is returned on uncertainty.

## Contract and policy

`CompletionRequest`/`CompletionResponse` use strict Pydantic validation and wire
schema version 1. `to_dict`, `request_from_dict` and `response_from_dict` round-trip
JSON. Models prevent attribute assignment; nested JSON objects are copied at
validation but remain mutable. Pass serialized copies across trust boundaries.

Every request contains the full ordered transcript. A response message can carry
identity-bound opaque `provider_state`: OpenAI ordered output/encrypted reasoning,
or Gemini content/thought signatures. Persist this with the message and leave its
interpretation to GTA. This data can be necessary for correct native tool replay;
it is different from the optional request `session` cursor. OpenAI API callers can
explicitly opt into provider retention with `RetainedSessionContext(connection_id=..., scope=...)`.
This sets `store=True`; OpenAI's application-state retention applies. The adapter
returns a cursor only for an actually stored, completed response, binds it to the
exact message prefix, tools/settings, connection/stage scope and private credential
values, and sends only new input after verifying that retained response still exists.
Known missing responses fall back before inference; uncertain submitted calls never
trigger a second inference. New adapters or changed context replay all supplied messages.
Cursors are transient optimizations, not authoritative history. Previous chain input
remains billed; smaller submitted payload does not establish billing savings. See
[conversation state](https://developers.openai.com/api/docs/guides/conversation-state) and
[provider retention](https://developers.openai.com/api/docs/guides/your-data).
Emulation starts from the text transcript and discards retention, cursors and native
state. Unknown wire versions and state for another provider/model/mode are rejected.

Use one `CompletionLimiter` shared by all services in a worker event loop. Its
provider/model limits apply across credentials. Separate limiter instances do not
coordinate; sharing one across event loops is rejected. Multiple worker processes
need a separate coordination policy. `RetryPolicy` configures attempts, total
deadline and backoff. The deadline covers the concurrency queue, calls, retries
and the one allowed emulation correction. Provider `Retry-After` is never shortened;
an excessive wait returns the typed rate-limit failure for DMW to reschedule.
API SDK transport waits are capped at 60 seconds; the service may impose a shorter
overall deadline. Cancellation propagates as `asyncio.CancelledError`.

Native tools require an explicit `native_tools=True` adapter configuration after
the selected model's support is verified. For other text models, set
`tool_mode="emulated"`. Emulation returns the same `ToolCall` objects and requests
at most one malformed-output correction. GTA never executes tools; the caller
must validate arguments and authorization before execution. A model listed by a
provider is not proof of chat, tool, or subscription eligibility.

`ToolDefinition.strict` controls OpenAI's strict function calling, which enforces
the schema exactly. A strict schema lists every property as required and sets
`additionalProperties: false` on every object; most tool schemas with optional
arguments do not. When `strict` is omitted, the Responses API makes a schema strict
where it can, and Chat Completions stays non-strict
([function calling](https://developers.openai.com/api/docs/guides/function-calling)).
GTA therefore keeps strict opt-in:

| Adapter | `strict=None` (default) | `True` / `False` |
|---|---|---|
| OpenAI (Responses) | sends `strict: false` | sends it as given |
| KISSKI (Chat Completions) | omits it | sends it inside `function` |
| Anthropic, Gemini, emulated tools | ignored | ignored |

Unknown usage is `None`, never zero. `input_tokens` counts every input token,
including cache reads (`cached_input_tokens`) and cache writes
(`cache_write_input_tokens`); `output_tokens` includes `reasoning_tokens`. The two
newer fields are omitted from JSON when unknown. Emulation correction usage is
added only where both values are known. Monetary cost and quota are not fabricated. `estimate_tokens` is a rough,
model-independent character heuristic marked as an estimate, unsuitable for a
hard context-limit guarantee. `gta.capabilities` remains the single model
catalogue; selected personal connections use its explicit credentials contract.

## Streaming

`CompletionService.stream(request, credentials, deadline_seconds=...)` returns an
async iterator of typed events: `TextDeltaEvent`, `ReasoningDeltaEvent` (where the
provider exposes reasoning text: OpenAI reasoning summaries, Anthropic thinking,
Gemini thought parts, `reasoning_content` from vLLM-based servers), `ToolCallEvent`
once a call's arguments are complete, then exactly one `UsageEvent` and one
`ResponseEvent` with the full `CompletionResponse`. Concatenated text deltas equal
the final content. Failures are raised from the iterator; a response cut off at
the output limit raises `OutputLimitReachedError` after its deltas.

```python
async for event in service.stream(request, credentials):
    if event.type == "text_delta":
        show(event.text)
    elif event.type == "response":
        store(event.response)
```

`complete` is a thin wrapper that reads the stream to its response. Every API
adapter streams natively (OpenAI Responses events, Anthropic `messages.stream`,
Gemini `generate_content_stream`, Chat Completions with `include_usage`), and its
own `complete` reads that stream, so each provider has one transport path. Adapters
without `stream` (local CLIs, `MockAdapter`, caller wrappers that only implement
`complete`) yield their whole response as events. Tool emulation streams no deltas;
it yields the parsed response's events.

The service runs each call in one producer task that owns the provider stream,
the limiter slot, retries and deadlines; the caller reads relayed events. A call
is retried only before its first event. Closing the iterator (`aclose`), leaving
it early, cancelling the reading task or reaching the deadline closes the provider
stream and its client. Read a stream to the end or close it; an abandoned stream
holds its limiter slot until it is garbage-collected. The events are Pydantic
models; `COMPLETION_EVENT` validates and dumps them as JSON.

## Prompt caching

Every API adapter keeps the start of a conversation byte-identical from one
request to the next, so providers can bill it at their cached rate: instructions
and tools in a fixed order, earlier messages and provider state unchanged, and
nothing that varies per call (time, random IDs) before the new turn. Changing the
system or developer messages, the tools or their order, or an earlier message
starts a new cache prefix. Offline tests check this per provider.

| Provider | What GTA sends | Usage mapped |
|---|---|---|
| OpenAI Responses | `store=False`, `include=["reasoning.encrypted_content"]`; system and developer messages as developer input items, never top-level `instructions`; the request's opaque `prompt_cache_key`. Encrypted reasoning items return as provider state and go back unchanged. A model that rejects `include` (400 naming it) is asked once more without it, and the adapter remembers that model. | `input_tokens_details.cached_tokens`, `.cache_write_tokens`, `output_tokens_details.reasoning_tokens` |
| Anthropic Messages | Top-level `cache_control: {"type": "ephemeral"}` (automatic caching, five-minute lifetime). Content blocks, thinking blocks and signatures included, return as provider state and go back unchanged. | `cache_read_input_tokens`, `cache_creation_input_tokens` (GTA's `input_tokens` adds both to Anthropic's uncached count) |
| Gemini | Nothing extra: implicit caching on Gemini 2.5 and later. Returned content with thought signatures goes back unchanged. | `usageMetadata.cachedContentTokenCount`, `thoughtsTokenCount` (counted as output); a count missing from reported metadata is 0 |
| KISSKI and other Chat Completions servers | Nothing extra; `prompt_cache_key` is not sent. | `prompt_tokens_details.cached_tokens` and `completion_tokens_details.reasoning_tokens` when present |

Sources: OpenAI [prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)
and [Prompt Caching 201](https://developers.openai.com/cookbook/examples/prompt_caching_201);
Anthropic [prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching);
Gemini [caching](https://ai.google.dev/gemini-api/docs/caching). Anthropic merges
all system and developer messages into its top-level `system`, and Gemini into
`system_instruction`, so a mid-conversation instruction changes the whole prefix
there. A prompt below a provider's minimum cacheable length is not cached.

## Responses cut off at the output limit

A response that stopped because it reached the output cap raises
`OutputLimitReachedError`: OpenAI `incomplete_details.reason="max_output_tokens"`,
Anthropic `stop_reason="max_tokens"` or `"model_context_window_exceeded"`, Gemini
`finishReason="MAX_TOKENS"` and Chat Completions `finish_reason="length"`. The
provider billed it, so the service never retries it and tool emulation sends no
correction. The error carries `partial` (the text and complete tool calls, or
None), `usage`, `provider_reason` and the applied `output_budget`. A tool call
cut off mid-arguments is dropped from the partial response.

## Output budgets

A request may carry `output_budget=OutputBudgetPolicy(context_window_tokens=...,
prompt_tokens=..., safety_margin_tokens=1024)`. The service then sends
`min(max_output_tokens, window - prompt - margin)` and returns the applied cap as
`CompletionResponse.output_budget` (effective and configured cap, inputs, source).
`prompt_tokens` must be measured, by a provider token count or the caller's
tokenizer; `estimate_tokens` is not a measurement. An unknown window or prompt
size gives no window cap, only the configured one. A prompt that leaves no room
raises `ContextTooLongError` before any provider call. The policy never reaches
the provider wire or a retained-session binding.

A provider can reject a request for context overflow and report its own window
and prompt count; vLLM-based OpenAI-compatible servers such as KISSKI do. The
error then carries `context_window_tokens` and `prompt_tokens`, and the service
retries once with the refitted cap (at least 512 tokens). The rejected request
generated nothing, so the refit does not bill twice. Other overflow errors are
not retried.

## Observed runtime facts

A completion may carry `runtime_facts: CompletionRuntimeFacts`. The frozen DTO
records the actual adapter class identifier and observed GTA/package versions.
`gta_revision` is present only when installed GTA distribution metadata provides
an immutable VCS commit hash. Editable/local installs and missing or malformed
metadata leave it absent; the DTO never retains the source URL or local paths.

API adapters identify the SDK only when using their default SDK client factory.
Injected clients do not inherit whichever SDK happens to be installed. Local
Claude responses reuse the CLI version already observed by the completion's
preflight, and identify the Claude Agent SDK. Restricted Codex and Gemini responses
reuse the exact native version check already performed when opening that session;
no provider SDK is claimed. Capturing these facts launches no additional process or
provider request. Requested model IDs, advertised model lists and earlier device
heartbeats never become provider-reported model or per-call runtime facts.

The runtime field and its unknown optional values are omitted from serialization.
Old responses round-trip without new facts, and readers never reconstruct old
runtime facts using today's installation. DMW persists the reported response facts
with the existing completion receipt and timestamps; GTA stores no run history.
Pydantic 2.12 or later is required for this omission contract.

## Verification and remaining gates

```text
uv sync --frozen --extra test --extra anthropic --group quality
uv run --no-sync python -m pytest -q
uv run --no-sync mypy --strict --follow-imports=silent src/gta/completion
```

Tests default to offline execution, clear ambient provider keys and block external
sockets. Loopback remains available for Windows asyncio internals. Legacy live
tests are collected only with `GTA_LIVE_TESTS=1`; they can incur provider charges.
The offline suite tests actual SDK-shaped serialization and fake transports. It
does not certify a live model, quota, API key, or CLI login. Record live smoke
evidence for every enabled provider/model/tool mode before production cutover.

Upgrade pinned GTA consumers on the DMW server and DMW Connect together.
New consumers can read old responses with absent runtime facts, but older strict
consumers reject unknown response fields. Test the coordinated pins and the
complete dependency graph before deployment. DMW workflow, pairing, installer,
and scientific acceptance status belongs to its
[completion plan](https://github.com/HisQu/datamodel-workflow/blob/refactor/datamodel-workflow/docs/RefactorCompletionPlan.md).
