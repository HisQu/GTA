# The stdio service (`gta serve --stdio`)

Non-Python callers, such as DMW's TypeScript connector, run a pinned GTA as a
local sidecar process and talk to it over stdin and stdout. The protocol is
JSON-RPC 2.0, one JSON message per line (newline-delimited JSON), the same framing
as ACP. Python callers import `gta.completion` instead; both use the same code.

```text
gta serve --stdio --cache-dir <folder>     # or: python -m gta serve --stdio ...
gta schema export <folder>                 # JSON Schema for the whole contract
```

`--cache-dir` is the capability cache folder; discovery and probes need it. The
server prints nothing but protocol lines on stdout, logs nothing, and exits with
code 0 after `shutdown` or when stdin closes. It never reads `.env` files or
environment keys.

## Methods (contract 1.2.0)

| Method | Params → result |
|---|---|
| `initialize` | `contract_version`, `client`, `routes[]` → `gta_version`, `gta_revision`, `contract_version`, `providers[]` with adapter versions, `routes`, `reserved` namespaces. Call it first. |
| `routes.status` | `route_ids?` → the latest `RouteStatus` per route, or null before any evidence |
| `capabilities.discover` | `route_id`, `force?`, `credentials?` → `RouteCapabilities` |
| `capabilities.probe` | `route_id`, `model`, `force?`, `credentials?` → `ModelFacts` |
| `completion.stream` | `route_id`, `request` (`CompletionRequest`), `deadline_seconds?`, `credentials?` → `{response}`. Before the result, the server sends one `completion.event` notification per event (`{request_id, event}`): text and reasoning deltas, tool calls, usage. |
| `completion.tool_loop` | `route_id`, `request` (the messages so far), `mcp` (`{url, token}` of an MCP server over Streamable HTTP), `allowed_tools`, `maximum_tool_rounds`, `deadline_seconds?`, `credentials?` → `{messages, stop_reason, usage[]}`. Lists the allowed MCP tools (sorted by name), calls the model, runs every tool call against the MCP server and calls the model again, until it answers without tool calls (`end_turn`), its output is cut off (`max_tokens`) or the round limit is reached (`max_tool_rounds`; every requested call still gets an answer). Native tool calls where the route or a cached probe saw them, emulated otherwise; the probe runs once per model and key. Sends `completion.event` notifications for the model's events and `completion.tool_result` (`{request_id, tool_call_id, name, is_error}`) after each tool call. `messages` are the new assistant and tool messages; the caller keeps the history. A failure's `error.data.loop_usage` holds the usage of the model calls that ran. |
| `completion.cancel` | `request_id` → `{cancelled}`. The cancelled `completion.stream` or `completion.tool_loop` request answers with error -32800, and its provider stream is closed. |
| `shutdown` | `{}` → `null`, then the process exits. |

A route is `{id, provider, base_url?, credentials?, key_fingerprint?, native_tools?}`.
Native tools are sent when the route says so on the caller's evidence or a cached
probe saw a native tool call; otherwise use `tool_mode: "emulated"`.

## Credentials

The caller reads keys from the OS keychain and passes them per route in
`initialize` or per call (`credentials: {api_key, base_url?}`). GTA keeps them in
memory only, as `Credentials` with a redacted repr, and never writes or logs them.
The capability cache receives the caller's `key_fingerprint`, never the key.

## Errors

JSON-RPC codes: -32700 parse error, -32600 invalid request, -32601 method not found,
-32602 invalid params, -32603 internal error, -32001 provider error, -32002 not
initialized, -32800 request cancelled. `error.data` follows `ErrorData`: a stable
`gta_code` (for example `rate_limited`, `insufficient_credits`, `output_limit`,
`context_too_long`, `authentication`, `mcp_unavailable`) and only non-secret facts: the wait, the
measured window and prompt size, or the partial response, usage and output budget
of a response cut off at its limit. Validation errors never echo the input.

## Reserved namespaces

These names are reserved for later; calling them now returns -32601 with
`gta_code: "reserved_method"`:

- `session.*`: local agent sessions through ACP with the official Python SDK
  ([`agent-client-protocol`](https://agentclientprotocol.com/libraries/python)).
  Planned: `session.new`, `session.prompt` with streamed `session.update`
  notifications, `session.request_permission` answered by a caller-supplied policy,
  `session.cancel` and `session.close`. GTA would then drive local agents too,
  replacing its per-CLI adapters over time (planned after DMW MVP 2).
- `batch.*`: bulk completions (`batch.submit`, `batch.status`, `batch.results`,
  `batch.cancel`), for example a Workflow that issues many model steps.

## Contract and versioning

`gta schema export <folder>` writes `contract.json` (methods, notifications, error
codes, reserved namespaces, contract version) and one JSON Schema (draft 2020-12)
per params, result, event and error-data type. Callers generate their types from
it. `CONTRACT_VERSION` changes with every contract change: the major part on a
breaking change, the minor part on an addition. `initialize` rejects a caller
whose major version differs.

| Version | Change |
|---|---|
| 1.2.0 | `completion.tool_loop`, the `completion.tool_result` notification and `ErrorData.loop_usage`. |
| 1.1.0 | Optional `strict` on `ToolDefinition` (see [completion](completion.md)). |
| 1.0.0 | First contract. |
