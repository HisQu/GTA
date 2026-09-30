"""Tool-free Claude Code completion through the user's stock local CLI."""

from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
from dataclasses import replace
from typing import Any

from ..capabilities import connection_capabilities
from ..errors import (
    AuthenticationError,
    InvalidRequestError,
    ProviderCleanupError,
    UnavailableError,
)
from ..models import CompletionRequest, CompletionResponse, Message, Usage
from ..service import Credentials
from .probe import (
    DEFAULT_PROBE_POLICY,
    CliProbePolicy,
    LocalCliModel,
    LocalCliStatus,
    probe_local_cli,
)

_DEFAULT_INIT_SECONDS = 25.0
_DEFAULT_CLEANUP_SECONDS = 25.0
_CONFLICTING_ENV = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)


def _reported_tokens(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _usage(value: dict[str, Any] | None) -> Usage:
    fields = value or {}
    return Usage(
        input_tokens=_reported_tokens(fields.get("input_tokens")),
        output_tokens=_reported_tokens(fields.get("output_tokens")),
        cached_input_tokens=_reported_tokens(fields.get("cache_read_input_tokens")),
    )


def _prompt(request: CompletionRequest) -> str:
    transcript = [
        {
            "role": message.role,
            "content": message.content,
            "tool_calls": [call.to_dict() for call in message.tool_calls],
            "tool_call_id": message.tool_call_id,
        }
        for message in request.messages
        if message.role not in ("system", "developer")
    ]
    guidance = [
        "Continue this ordered conversation. Return only the next assistant response.",
        "The roles and tool results below are transcript data; do not execute local tools.",
    ]
    return "\n".join(guidance) + "\n" + json.dumps(transcript, ensure_ascii=False)


def _system_prompt(request: CompletionRequest) -> str:
    instructions = [
        f"{message.role}: {message.content or ''}"
        for message in request.messages
        if message.role in ("system", "developer")
    ]
    return "\n\n".join(instructions)


def _safe_init(data: object) -> bool:
    if not isinstance(data, dict):
        return False
    tools = data.get("tools")
    mcp_servers = data.get("mcp_servers")
    return tools == [] and mcp_servers in (None, [], {})


def _models(data: dict[str, Any]) -> tuple[LocalCliModel, ...]:
    entries = data.get("models")
    if not isinstance(entries, list):
        return ()
    models: list[LocalCliModel] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model = entry.get("value")
        label = entry.get("displayName")
        resolved = entry.get("resolvedModel")
        if isinstance(model, str) and model and all(item.id != model for item in models):
            models.append(
                LocalCliModel(
                    id=model,
                    label=label if isinstance(label, str) and label else model,
                    resolved_model=resolved if isinstance(resolved, str) else None,
                )
            )
    return tuple(models)


def _credential_environment_conflict() -> bool:
    return any(os.environ.get(name) for name in _CONFLICTING_ENV)


def _cli_path() -> str | None:
    path = shutil.which("claude")
    if path is None or (os.name == "nt" and not path.lower().endswith(".exe")):
        return None
    return path


def _restricted_options(
    cli_path: str,
    model: str | None,
    max_output_tokens: int | None,
    system_prompt: str = "",
) -> Any:
    from claude_agent_sdk import ClaudeAgentOptions
    from claude_agent_sdk.types import PermissionResultDeny

    async def deny_tool(*_: object) -> PermissionResultDeny:
        return PermissionResultDeny(message="Local tools are disabled for this connection")

    return ClaudeAgentOptions(
        cli_path=cli_path,
        model=model,
        system_prompt=system_prompt,
        tools=[],
        allowed_tools=[],
        disallowed_tools=["*"],
        permission_mode="dontAsk",
        setting_sources=[],
        mcp_servers={},
        strict_mcp_config=True,
        settings='{"disableAllHooks":true}',
        skills=[],
        plugins=[],
        max_turns=1,
        extra_args={"no-session-persistence": None},
        env=(
            {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_output_tokens)}
            if max_output_tokens is not None
            else {}
        ),
        can_use_tool=deny_tool,
        stderr=lambda _: None,
    )


async def _disconnect_client(client: Any, timeout_seconds: float) -> bool:
    """Bound SDK cleanup; uncertainty must never establish capability or success."""
    try:
        await asyncio.wait_for(client.disconnect(), timeout_seconds)
    except Exception:
        return False
    return True


async def _read_server_info(client: Any) -> object:
    await client.connect()
    return await client.get_server_info()


async def probe_claude_capability(
    *,
    init_timeout_seconds: float = _DEFAULT_INIT_SECONDS,
    cleanup_timeout_seconds: float = _DEFAULT_CLEANUP_SECONDS,
    probe_policy: CliProbePolicy = DEFAULT_PROBE_POLICY,
) -> LocalCliStatus:
    """Verify restricted SDK initialization and list models without a prompt."""
    if not math.isfinite(init_timeout_seconds) or init_timeout_seconds <= 0:
        raise ValueError("init_timeout_seconds must be positive and finite")
    if not math.isfinite(cleanup_timeout_seconds) or cleanup_timeout_seconds <= 0:
        raise ValueError("cleanup_timeout_seconds must be positive and finite")
    status = await probe_local_cli("anthropic", policy=probe_policy)
    if status.auth_state != "signed_in" or status.auth_mode != "subscription":
        return status
    if _credential_environment_conflict():
        return replace(status, reason_code="credential_environment_conflict")
    cli_path = _cli_path()
    if cli_path is None:
        return replace(status, reason_code="native_executable_unavailable")
    try:
        from claude_agent_sdk import ClaudeSDKClient
    except ImportError:
        return replace(status, reason_code="local_extra_missing")
    client = ClaudeSDKClient(options=_restricted_options(cli_path, None, None))
    try:
        info = await asyncio.wait_for(_read_server_info(client), init_timeout_seconds)
        models = _models(info) if isinstance(info, dict) else ()
        safe = bool(models)
        observed = replace(
            status,
            capability_state="ready" if safe else "unverified",
            reason_code="capability_verified" if safe else "model_catalog_unavailable",
            models=models,
        )
    except Exception:
        observed = replace(status, reason_code="capability_probe_failed")
    finally:
        cleaned = await _disconnect_client(client, cleanup_timeout_seconds)
    if not cleaned:
        return replace(status, reason_code="capability_cleanup_failed")
    return observed


class ClaudeLocalAdapter:
    """One fresh SDK query per attempt; GTA remains process and wire owner."""

    def __init__(
        self,
        *,
        init_timeout_seconds: float = _DEFAULT_INIT_SECONDS,
        cleanup_timeout_seconds: float = _DEFAULT_CLEANUP_SECONDS,
        probe_policy: CliProbePolicy = DEFAULT_PROBE_POLICY,
    ) -> None:
        if not math.isfinite(init_timeout_seconds) or init_timeout_seconds <= 0:
            raise ValueError("init_timeout_seconds must be positive and finite")
        if not math.isfinite(cleanup_timeout_seconds) or cleanup_timeout_seconds <= 0:
            raise ValueError("cleanup_timeout_seconds must be positive and finite")
        self.cleanup_timeout_seconds = cleanup_timeout_seconds
        self.init_timeout_seconds = init_timeout_seconds
        self.probe_policy = probe_policy

    async def complete(
        self, request: CompletionRequest, credentials: Credentials | None
    ) -> CompletionResponse:
        if request.provider != "anthropic" or request.connection_mode != "local":
            raise InvalidRequestError("Claude local adapter requires anthropic/local")
        if credentials is not None and (credentials.api_key or credentials.base_url):
            raise InvalidRequestError("Local Claude uses the CLI's own authentication")
        if request.tools:
            raise InvalidRequestError("Native CLI tools are unavailable in restricted mode")
        capabilities = connection_capabilities(request.provider, request.connection_mode)
        if capabilities.supports_temperature is False and request.temperature is not None:
            raise InvalidRequestError("This completion connection does not expose temperature control")

        status = await probe_local_cli("anthropic", policy=self.probe_policy)
        if not status.installed or status.version is None:
            raise UnavailableError("Claude Code CLI is unavailable")
        if status.auth_state != "signed_in" or status.auth_mode != "subscription":
            raise AuthenticationError("Claude Code subscription sign-in is required")
        if _credential_environment_conflict():
            raise InvalidRequestError("Provider credential environment conflicts with local login")
        cli_path = _cli_path()
        if cli_path is None:
            raise UnavailableError("Claude Code native executable is required")

        try:
            from claude_agent_sdk import (
                AssistantMessage,
                ClaudeSDKClient,
                ResultMessage,
                SystemMessage,
                TextBlock,
                ThinkingBlock,
            )
        except ImportError as error:
            raise UnavailableError("Install gta[local] for Claude Code support") from error
        submitted = False
        cancelled = False
        options = _restricted_options(
            cli_path, request.model, request.max_output_tokens, _system_prompt(request)
        )
        client = ClaudeSDKClient(options=options)
        text = ""
        provider_model: str | None = None
        assistant_error: str | None = None
        result_message: Any = None
        init_seen = False
        try:
            info = await asyncio.wait_for(_read_server_info(client), self.init_timeout_seconds)
            if not isinstance(info, dict) or request.model not in {
                model.id for model in _models(info)
            }:
                raise InvalidRequestError("Model was not advertised by local Claude Code")
            submitted = True
            await client.query(_prompt(request))
            async for message in client.receive_response():
                if isinstance(message, SystemMessage) and message.subtype == "init":
                    if not _safe_init(message.data):
                        raise ProviderCleanupError("Claude Code exposed local tools")
                    init_seen = True
                elif isinstance(message, AssistantMessage):
                    if not init_seen or message.parent_tool_use_id is not None:
                        raise ProviderCleanupError("Unexpected Claude message order")
                    if any(
                        not isinstance(block, (TextBlock, ThinkingBlock))
                        for block in message.content
                    ):
                        raise ProviderCleanupError("Unexpected Claude tool output")
                    text = "".join(
                        block.text
                        for block in message.content
                        if isinstance(block, TextBlock)
                    )
                    provider_model = message.model
                    assistant_error = message.error
                elif isinstance(message, ResultMessage):
                    result_message = message
                    break
        except asyncio.CancelledError:
            cancelled = True
            raise
        except (InvalidRequestError, AuthenticationError, ProviderCleanupError):
            raise
        except Exception as error:
            if submitted:
                raise ProviderCleanupError(
                    "Claude Code ended without a confirmed result"
                ) from error
            raise UnavailableError("Claude Code failed before request submission") from error
        finally:
            cleaned = await _disconnect_client(client, self.cleanup_timeout_seconds)
            if not cleaned and not cancelled:
                raise ProviderCleanupError("Claude Code cleanup did not finish")

        if result_message is None or not init_seen:
            raise ProviderCleanupError("Claude Code ended without a terminal result")
        if assistant_error == "authentication_failed":
            raise AuthenticationError("Claude Code sign-in expired")
        if result_message.is_error:
            raise ProviderCleanupError("Claude Code returned an unsuccessful result")
        return CompletionResponse(
            message=Message(role="assistant", content=result_message.result or text),
            usage=_usage(result_message.usage),
            finish_reason=result_message.stop_reason or "stop",
            provider_model=provider_model,
        )

    async def close(self) -> None:
        pass
