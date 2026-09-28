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

The new `gta.completion` API supplies a stateless, versioned boundary for DMW and
future local runners. It is additive: existing Chat/Assistant consumers have not
been migrated. The branch builds on the explicit-provider 0.3 API; applications
must test their complete dependency graph before changing a GTA pin.

## Ownership

- GTA owns provider calls, wire translation, typed failures, bounded transport
  retries, concurrency, usage and provider-native replay data. It executes no DMW
  tools and stores no threads, keys or workflow records.
- DMW owns the full transcript, project/actor authorization, tool execution,
  review/acceptance, selected connection and persistence. Installation versus
  personal billing is DMW policy, not a separate GTA transport.
- A local runner owns device pairing and dispatch transport. Provider-owned
  sign-in and session files remain local. API adapters reject
  `connection_mode="local"`; the separate Claude Code adapter supports it.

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

OpenAI uses Responses with `store=False`. KISSKI uses Chat Completions; Gemini and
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

Codex and Gemini CLI have read-only installation/auth probes only; no local
completion adapter is enabled for them. Anthropic's terms for third-party
subscription integrations remain a separate release decision; this technical
adapter does not claim product approval.

An offline Codex App Server 0.158.0 probe used a separate `CODEX_HOME`, empty
workspace, dummy credential and localhost fake Responses provider. Explicit
tool and extension settings plus experimental `thread/start.environments=[]`
produced a request with `tools: []`; a fake streamed `pong` then completed one
turn. The ignored `.local/codex-boundary/` harness records this transport proof.
It does not establish ChatGPT sign-in, subscription execution or a production
adapter. App Server supports provider-owned browser and device-code sign-in;
a future DMW-specific persistent Codex home could use that flow without GTA
reading or copying credentials ([App Server auth](https://learn.chatgpt.com/docs/app-server),
[Codex state locations](https://learn.chatgpt.com/docs/config-file/config-advanced)).

The output limit is a separate contract gap. Claude local passes a supplied
`max_output_tokens` through `CLAUDE_CODE_MAX_OUTPUT_TOKENS`. Codex 0.158.0
exposes no output-token cap in its App Server
[thread](https://github.com/openai/codex/blob/rust-v0.158.0/codex-rs/app-server-protocol/src/protocol/v2/thread.rs)
or [turn](https://github.com/openai/codex/blob/rust-v0.158.0/codex-rs/app-server-protocol/src/protocol/v2/turn.rs)
parameters. The fake Responses request also omitted `max_output_tokens`.
Do not silently discard the
request field or treat a reserved estimate as a provider-enforced limit. Codex
remains unavailable for workflows that require that limit until DMW's workflow
policy explicitly distinguishes an enforced cap from estimate-only budgeting;
the existing default behavior stays unchanged. This does not affect the API
adapters or Claude local path.

## Contract and policy

`CompletionRequest`/`CompletionResponse` use strict Pydantic validation and wire
schema version 1. `to_dict`, `request_from_dict` and `response_from_dict` round-trip
JSON. Models prevent attribute assignment; nested JSON objects are copied at
validation but remain mutable. Pass serialized copies across trust boundaries.

Every request contains the full ordered transcript. A response message can carry
identity-bound opaque `provider_state`: OpenAI ordered output/encrypted reasoning,
or Gemini content/thought signatures. Persist this with the message and leave its
interpretation to GTA. This data can be necessary for correct native tool replay;
it is different from the optional request `session` cursor. Resume optimization is
not implemented. Emulation starts from the text transcript and discards native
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

Unknown usage is `None`, never zero. Returned usage includes cached input tokens
where exposed; emulation correction usage is added only where both values are
known. Monetary cost and quota are not fabricated. `estimate_tokens` is a rough,
model-independent character heuristic marked as an estimate, unsuitable for a
hard context-limit guarantee. Existing `gta.capabilities` remains the single model
catalogue; migration of its legacy environment-based credential lookup is still
required before DMW exposes personal model discovery.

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

DMW, OPA and NER still have legacy aliases and calls without an explicit provider.
Migrate those pinned consumers together; do not update only GTA inside a running
DMW environment. Connections, pairing, installers, sessions and provider batch
APIs remain separate delivery steps. The local Claude adapter does not make DMW
dispatch or deployed pairing available by itself.
