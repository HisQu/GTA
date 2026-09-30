# Restricted Gemini CLI completion

GTA supports the official bundled Gemini CLI **0.62.0 on Windows x64** through
ACP. It verifies the package/version, the complete bundled file tree and the
runtime ACP version. Other versions/platforms remain unverified. No installation,
login or credential extraction happens through GTA.

```python
from pathlib import Path
from gta.completion.local import GeminiLocalProfile, local_completion_adapter, probe_local_providers

profile = GeminiLocalProfile(
    state_home=Path(r"C:\local-provider-state\gemini"),
    cli_bundle=Path(r"C:\provider-cli\gemini-cli\bundle\gemini.js"),
    node_executable=Path(r"C:\Program Files\nodejs\node.exe"),
)
status = await probe_local_providers(gemini_profile=profile)
adapter = local_completion_adapter("google", gemini_profile=profile)
```

`state_home` is a dedicated existing `GEMINI_CLI_HOME`, with native authentication
under `.gemini`. The user signs in separately using the stock CLI and that same
home. Stop the runner while doing manual login or editing the profile. GTA never
reads/copies the authentication files. Profile settings must be absent, `{}`, or
only `security.auth.selectedType="oauth-personal"`.

Each request leases this profile using a nonblocking Windows OS byte-range lock.
GTA writes its canonical restricted settings, retains the lease throughout the
native process, and restores the original settings only after confirmed cleanup.
The lock excludes other GTA processes as well as adapter instances. Ordinary
per-run system settings fail native administrator ACL checks, and untrusted
workspace settings are ignored; neither is used as an effective override.
Unconfirmed cleanup retains the lease and reports a typed cleanup failure.

Use `provider="google"`, `connection_mode="local"`, and an exact concrete model
ID from the current native catalogue. Automatic aliases, native tools, external
API credentials and resume state are unavailable. Catalogue discovery performs no
inference and does not establish quota or subscription entitlement. A completion
uses singleton native model chains to prevent fallback selection. CLI-owned
translation of advertised IDs to Code Assist backend identifiers is preserved;
GTA reports `provider_model=None` rather than inventing inference identity.

`max_output_tokens` and `temperature`, when supplied, are passed through native
model configuration into the OAuth generation request. They are not implemented
by truncating output. Missing values retain provider defaults. Native ACP usage
excludes thinking tokens from its output count, so GTA returns unknown
`output_tokens`; native input usage is retained when reported. No accounting
estimate substitutes for provider usage.

The child is hidden, has browser launch suppressed, and runs in a fresh managed
untrusted workspace with isolated native HOME/application-data directories.
Tools, discovery commands, MCP, hooks, skills, extensions, agents, automatic
memory and extra context directories are disabled. The dedicated profile rejects
memory/environment files, user extension surfaces and filesystem aliases. Global
and project memory must be absent: native context settings alone do not suppress
their loading. Native system policies may be read; they do not create tool
registry entries or override the untrusted MCP boundary. Provider bootstrap
metadata and platform checks still occur.

GTA sends research material only after valid versioned ACP initialization and
confirmation of the requested advertised model. Invalid cached authentication can
make the hidden stock CLI wait for manual authorization. Its human diagnostics
are not forwarded or parsed: failed protocol startup is unverified/unavailable
and the process is terminated within the deadline. It opens no browser and GTA
does not ask the user for an authorization code.

The ordered transcript and authored system/developer instructions are sent in one
neutral text envelope. Native slash/shell/file syntax remains transcript data.
Only assistant text chunks contribute to the result. Cancellation notifies ACP
then confirms bounded process cleanup; uncertain or interrupted submissions are
not automatically retried and have unknown usage.

Offline tests cover profile preservation, real cross-process contention, version
and bundle drift, rejection before user submission, native execution requests,
stream limits, cancellation, late launch cleanup and uncertain cleanup. The
manual exact-release loopback proof also exercises the production adapter's
parameters, identifier translation, caps, quota failures and invalid cached auth.
No live provider calls were used for that proof. The experimental driver and
receipts are ignored local artifacts, not part of the default pytest suite.

## Reproducing the manual native proof

The experiment used Node **23.11.0**, the stock official package from
`https://registry.npmjs.org/@google/gemini-cli/-/gemini-cli-0.62.0.tgz`, and verified
the npm integrity value before extraction:

```text
sha512-A1rw0Tf2sHLpGncfYdaq5WaJIufKAP8il4BmHD5Yw4ewmB/Wo0vRQb2bEvx7OqyaPFPZCh0hVhcMKsICZyIBww==
```

Recreate it in disposable ignored storage with synthetic OAuth fixtures and no
real profile access. Use the production `GeminiLocalAdapter` unchanged. Test-only
Node interception redirects Google OAuth/Code Assist HTTP requests to loopback,
blocks other sockets, and observes filesystem/process effects. It is not a
production restriction. Fake responses cover token validation/refresh, user info,
Code Assist loading, experiments, remote administrator controls, quota metadata
and the SSE generation stream.

Assert actual outbound transcript, empty function declarations, requested caps
17/29 and temperatures 0/0.3; send normal text, forced tool calls, quota429, delayed
stream cancellation and invalid cached OAuth. Select concrete models from the
native ACP catalogue, including the advertised-to-backend identifier translation.
Every case must confirm original settings restoration and workspace removal,
with no blocked attempted tool/context escape. Additional negative controls put
sentinel memory, extension/hook/skill/MCP definitions and a permissive native
system-policy fixture in isolated storage. Memory fixtures must demonstrate why
profile validation rejects them; permissive policy must not create registry or
MCP access. Do not contact live Google endpoints or attempt login.
