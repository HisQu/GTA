# The `dev` integration branch

`dev` gathers GTA's open pull requests and the follow-up work on the completion
contract in one tested line. DMW pins a commit on `dev` until a release is tagged.
The source PRs stay open and unchanged; this file records what came from each.

## Origin

`dev` starts at `refactor/completion-contract` (#25, "Unify provider access and
restricted local Claude, Codex and Gemini") at `c7667e1`.

## Merged and ported

| PR | Branch | How | What arrived |
|---|---|---|---|
| #25 | `refactor/completion-contract` | Base | The completion contract, API and local adapters. |
| #24 | `DynamicModelSelection` | Merged, then ported in part | Merged: explicit Assistant fallback model, `validate_provider`, Google ID normalisation in the legacy facades. Ported: chat/image/audio/`gta_supported` flags on `ModelCapabilities` and `list_available_model_details`. |
| #21 | `agent/provider-routing-overflow-recovery` | Ported | Measured context-overflow facts on `ContextTooLongError` and one refit of the output cap from them; the LM Studio `qwen/qwen3.6-27b` capability entry. |
| #22 | `agent/predictive-request-budgets` | Ported | `OutputBudgetPolicy` on the request: `min(configured cap, window - measured prompt - margin)`, recorded as `CompletionResponse.output_budget`. |

### What was not taken, and why

- **#24's capability cache and result shape.** #24 changed `list_available_models`
  to return records and `list_registered_model_capabilities` to return
  `RegisteredModelCapabilities` with a cache in `./.gta/`. That breaks #25's
  explicit-credentials API that DMW pins, and a cache relative to the working
  directory is not one the caller controls. The caller-supplied capability cache
  on `dev` replaces it.
- **#21's fixed 4,096-token step-down.** The provider's overflow message already
  states the window and prompt size; GTA refits once from those numbers instead of
  guessing in steps.
- **#21's LM Studio alias mapping and #21/#22's Assistant-facade metadata.** Both
  sit on the old static alias table that #24 removed. On the contract, a caller
  passes the raw model ID and the server's base URL, and the response carries usage,
  finish reason and the output budget.

## Fixes to merged code

- **#25, Codex profile TOML import:** Python 3.10 CI failed `mypy` because `tomllib`
  does not exist there. A `sys.version_info` branch replaces the `try`/`except`
  import (commit on `feat/streaming-events`). #25's own head had not run CI, since
  the PR conflicts with its base.

## Feature branches merged into `dev`

Each is a pull request, merged here once its tests passed. #26 to #29 are stacked;
#30 targets `dev` directly; `feat/tool-loop` was merged without a pull request.

| PR | Branch | What it adds |
|---|---|---|
| #26 | `feat/prompt-caching-usage` | Prompt caching and cache usage on every API provider; length-limited responses as a typed, non-retryable outcome. |
| #27 | `feat/streaming-events` | Typed streaming events from the service; one transport path per provider. |
| #28 | `feat/capability-discovery` | Capability discovery with a persistent cache, the tool-use probe, credit and quota errors, route status. |
| #29 | `feat/stdio-service` | `gta serve --stdio` (JSON-RPC 2.0) and `gta schema export`. |
| #30 | `feat/tool-strict-mode` | Optional `ToolDefinition.strict`: OpenAI Responses sends `false` unless a caller sets it, KISSKI sends it only when set, Anthropic and Gemini ignore it. Stdio contract 1.1.0. |
| — | `feat/tool-loop` | `completion.tool_loop`: a model with an MCP server's tools (Streamable HTTP, bearer token) until it answers, the round limit or the output limit; `completion.tool_result` notifications; a refused tool call returns to the model as a tool error; `ErrorData.loop_usage`. Stdio contract 1.2.0. DMW's connector and server both call it. Merged directly (Johannes, 2026-10-21: "The dev branch of GTA is all yours"). |

## Open points

- **Agent sessions move into GTA (after DMW MVP 2).** GTA is to drive models both
  through API providers and through local agents. Local agents would run through ACP
  with the official Python SDK
  ([`agent-client-protocol`](https://agentclientprotocol.com/libraries/python)) and
  replace GTA's per-CLI adapters over time; DMW's connector would then stop driving
  ACP itself. Not built yet. The stdio contract reserves a `session.*` namespace for
  it: new, prompt with streamed updates, permission requests answered by a
  caller-supplied policy, cancel and close.
- **Batch completion.** The stdio contract reserves a `batch.*` namespace for bulk
  requests, for example a DMW Workflow that issues many model steps.
