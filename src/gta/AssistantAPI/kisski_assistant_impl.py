from __future__ import annotations

import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import backoff
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from gta.AssistantAPI.run_result import RunResult
from gta.model_definitions import (
    get_kisski_chat_completion_params,
    get_kisski_timeout_seconds,
)
from gta.provider_errors import ProviderRequestTimeoutError

logger = logging.getLogger(__name__)

_KISSKI_RETRYABLE = (
    RateLimitError,
    InternalServerError,
    APIConnectionError,
)
_CONTEXT_OVERFLOW_PATTERN = re.compile(
    r"maximum context length is (?P<context>[\d,]+) tokens.*?"
    r"requested (?P<output>[\d,]+) output tokens.*?"
    r"prompt contains at least (?P<input>[\d,]+) input tokens",
    flags=re.IGNORECASE | re.DOTALL,
)
_CONTEXT_OUTPUT_SAFETY_TOKENS = 1024
_CONTEXT_OUTPUT_REDUCTION_TOKENS = 4096
_MIN_CONTEXT_ADJUSTED_OUTPUT_TOKENS = 512
_MAX_CONTEXT_ADJUSTMENTS = 4


def _log_kisski_backoff(details: dict) -> None:
    logger.warning(
        "KISSKI transient error (attempt %d, %.1fs elapsed): %s - retrying in %.1fs",
        details["tries"],
        details["elapsed"],
        details.get("exception"),
        details["wait"],
    )


def _adjust_context_overflow_params(
    exc: BadRequestError,
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, int]] | None:
    """Reduce the output cap when KISSKI reports exact prompt overflow.

    The provider is authoritative for its chat-template token count. A small
    reserve keeps the corrected request below the boundary even if wrapper
    tokens differ between validation and execution.

    :param exc: Non-transient provider rejection.
    :param params: Completion parameters used by the rejected request.
    :return: Adjusted parameters and audit metadata, or ``None`` when the
        rejection is unrelated or leaves no useful output budget.
    """
    match = _CONTEXT_OVERFLOW_PATTERN.search(str(exc))
    requested_max_tokens = params.get("max_tokens")
    if match is None or not isinstance(requested_max_tokens, int):
        return None

    context_tokens = int(match.group("context").replace(",", ""))
    input_tokens = int(match.group("input").replace(",", ""))
    available_tokens = context_tokens - input_tokens - _CONTEXT_OUTPUT_SAFETY_TOKENS
    adjusted_max_tokens = min(requested_max_tokens, available_tokens)
    adjusted_max_tokens = min(
        adjusted_max_tokens,
        requested_max_tokens - _CONTEXT_OUTPUT_REDUCTION_TOKENS,
    )
    if (
        adjusted_max_tokens >= requested_max_tokens
        or adjusted_max_tokens < _MIN_CONTEXT_ADJUSTED_OUTPUT_TOKENS
    ):
        return None

    adjusted_params = dict(params)
    adjusted_params["max_tokens"] = adjusted_max_tokens
    return adjusted_params, {
        "context_tokens": context_tokens,
        "input_tokens": input_tokens,
        "provider_reported_output_tokens": int(match.group("output").replace(",", "")),
        "requested_max_tokens": requested_max_tokens,
        "effective_max_tokens": adjusted_max_tokens,
        "reduction_tokens": requested_max_tokens - adjusted_max_tokens,
        "safety_tokens": _CONTEXT_OUTPUT_SAFETY_TOKENS,
    }


def _response_finish_reason(response: Any) -> str | None:
    """Read the OpenAI-compatible finish reason at the provider boundary.

    :param response: Provider response object.
    :return: String finish reason, if the provider returned one.
    """
    # !! Provider SDK response objects are intentionally dynamic here.
    choices = getattr(response, "choices", None)
    if not choices:
        return None
    finish_reason = getattr(choices[0], "finish_reason", None)
    return finish_reason if isinstance(finish_reason, str) else None


def _provider_prompt_tokens(response: Any) -> int | None:
    """Read provider prompt usage from mapping or SDK response objects.

    :param response: Provider response object.
    :return: Provider-reported prompt tokens, if available.
    """
    # !! Provider SDK usage objects are intentionally dynamic here.
    usage = getattr(response, "usage", None)
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens")
    else:
        prompt_tokens = getattr(usage, "prompt_tokens", None)
    return prompt_tokens if isinstance(prompt_tokens, int) else None


def _complete_generation_budget(
    generation_budget: dict[str, Any] | None,
    *,
    completion_params: dict[str, Any],
    response: Any,
    context_adjustments: list[dict[str, int]],
) -> dict[str, Any] | None:
    """Complete a caller-provided predictive budget with provider metadata.

    :param generation_budget: Predictive request record, if supplied.
    :param completion_params: Final provider parameters after retries.
    :param response: Successful provider response.
    :param context_adjustments: Overflow retry audit records.
    :return: Completed generation budget, if supplied by the caller.
    """
    if generation_budget is None:
        return None
    completed = dict(generation_budget)
    effective = completion_params.get("max_tokens")
    requested = completed.get("requested_max_output_tokens")
    finish_reason = _response_finish_reason(response)
    completed.update(
        {
            "effective_max_output_tokens": effective,
            "provider_prompt_tokens": _provider_prompt_tokens(response),
            "finish_reason": finish_reason,
            "output_truncated": (
                None if finish_reason is None else finish_reason == "length"
            ),
            "adjustments": list(context_adjustments),
        }
    )
    if isinstance(effective, int) and isinstance(requested, int):
        completed["output_constrained"] = effective < requested
    return completed


class KisskiAssistantImplementation:
    """
    Local assistant facade backed by KISSKI's OpenAI-compatible chat API.

    KISSKI exposes chat completions rather than OpenAI Assistants/Responses, so
    this class keeps assistant and thread state locally like the Gemini adapter.
    """

    def __init__(
        self,
        api_key: str,
        model_name: str,
        assistant_id: Optional[str] = None,
        *,
        base_url: str,
        max_retries: int = 3,
        retry_max_wait: float = 60.0,
    ) -> None:
        self.timeout_seconds = get_kisski_timeout_seconds()
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=0,
            timeout=self.timeout_seconds,
        )
        self.initial_model_name = model_name
        self.current_model_name = model_name
        self.local_assistant_id = (
            assistant_id or f"local_kisski_asst_{uuid.uuid4().hex}"
        )
        self.system_instruction: Optional[str] = None
        self.thread_id: Optional[str] = None
        self.history: dict[str, list[dict[str, Any]]] = {}
        self.last_run: Optional[RunResult] = None
        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait

    @staticmethod
    def _local_provider_model(model: str, base_url: str) -> str:
        """Map a GTA alias to the model ID exposed by a local OpenAI server."""
        local_model_id = os.getenv("LMSTUDIO_MODEL_ID", "").strip()
        if local_model_id and any(
            host in base_url.lower() for host in ("127.0.0.1", "localhost", "172.20.")
        ):
            return local_model_id
        return model

    async def initialize(self) -> None:
        logger.info(
            "Initialized KISSKI impl with local assistant ID %s",
            self.local_assistant_id,
        )

    async def create_assistant(
        self, name: str, instructions: str, model: str
    ) -> tuple[dict[str, Any], str]:
        self.system_instruction = instructions
        self.current_model_name = self._local_provider_model(
            model, base_url=str(self.client.base_url)
        )
        assistant_config = {
            "id": self.local_assistant_id,
            "name": name,
            "instructions": instructions,
            "model": self.current_model_name,
            "object": "kisski_assistant_config",
        }
        thread_id = await self.create_thread()
        return assistant_config, thread_id

    async def create_thread(self) -> str:
        thread_id = str(uuid.uuid4())
        self.history[thread_id] = []
        self.thread_id = thread_id
        return thread_id

    async def delete_thread(self, thread_id: str) -> bool:
        self.history.pop(thread_id, None)
        if self.thread_id == thread_id:
            self.thread_id = None
        return True

    def _log_message(
        self, thread_id: str, role: str, content: str, annotations: list | None = None
    ) -> None:
        self.history.setdefault(thread_id, []).append(
            {
                "role": role,
                "content": content,
                "annotations": annotations or [],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

    def _make_messages(
        self, thread_id: str, message_content: str
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if self.system_instruction:
            messages.append({"role": "system", "content": self.system_instruction})
        for msg in self.history.get(thread_id, []):
            if msg["role"] in {"user", "assistant"}:
                messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": message_content})
        return messages

    async def submit_message_to_assistant(
        self,
        message_content: str,
        thread_id: Optional[str] = None,
        *,
        max_tokens: int | None = None,
        generation_budget: dict[str, Any] | None = None,
    ) -> RunResult:
        """Submit one message with optional request-local output controls.

        :param message_content: User message.
        :param thread_id: Existing local conversation thread.
        :param max_tokens: Request-local completion cap.
        :param generation_budget: Predictive budget audit record.
        :return: Completed provider run.
        """
        active_thread_id = thread_id or self.thread_id
        if not active_thread_id:
            raise ValueError("No active thread")
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        messages = self._make_messages(active_thread_id, message_content)
        completion_params = get_kisski_chat_completion_params(self.current_model_name)
        if max_tokens is not None:
            completion_params["max_tokens"] = max_tokens
        context_adjustments: list[dict[str, int]] = []

        @backoff.on_exception(
            backoff.expo,
            _KISSKI_RETRYABLE,
            max_tries=self.max_retries,
            max_value=self.retry_max_wait,
            on_backoff=_log_kisski_backoff,
        )
        async def _call() -> Any:
            nonlocal completion_params
            while True:
                try:
                    return await self.client.chat.completions.create(
                        model=self.current_model_name,
                        messages=messages,
                        **completion_params,
                    )
                except APITimeoutError as exc:
                    raise ProviderRequestTimeoutError(
                        provider="KISSKI",
                        model=self.current_model_name,
                        timeout_seconds=self.timeout_seconds,
                    ) from exc
                except BadRequestError as exc:
                    if len(context_adjustments) >= _MAX_CONTEXT_ADJUSTMENTS:
                        raise
                    adjustment = _adjust_context_overflow_params(
                        exc,
                        completion_params,
                    )
                    if adjustment is None:
                        raise
                    completion_params, adjustment_metadata = adjustment
                    context_adjustments.append(adjustment_metadata)
                    logger.warning(
                        "KISSKI context overflow for model '%s': reducing "
                        "max_tokens from %d to %d with %d safety tokens.",
                        self.current_model_name,
                        adjustment_metadata["requested_max_tokens"],
                        adjustment_metadata["effective_max_tokens"],
                        adjustment_metadata["safety_tokens"],
                    )

        response = await _call()
        response_text = response.choices[0].message.content or ""
        finish_reason = _response_finish_reason(response)
        completed_generation_budget = _complete_generation_budget(
            generation_budget,
            completion_params=completion_params,
            response=response,
            context_adjustments=context_adjustments,
        )

        self._log_message(active_thread_id, "user", message_content)
        self._log_message(active_thread_id, "assistant", response_text)
        self.last_run = RunResult(
            id=getattr(response, "id", str(uuid.uuid4())),
            status="completed",
            model=getattr(response, "model", self.current_model_name),
            usage=getattr(response, "usage", None),
            metadata={
                "completion_params": completion_params,
                "context_window_adjustment": (
                    context_adjustments[-1] if context_adjustments else None
                ),
                "context_window_adjustments": context_adjustments,
                "finish_reason": finish_reason,
                "output_truncated": (
                    None if finish_reason is None else finish_reason == "length"
                ),
                "generation_budget": completed_generation_budget,
            },
        )
        return self.last_run

    async def get_response_messages(
        self, thread_id: Optional[str] = None
    ) -> list[dict[str, Any]]:
        active_thread_id = thread_id or self.thread_id
        if active_thread_id is None:
            return []
        messages = []
        for idx, msg_log in enumerate(self.history.get(active_thread_id, [])):
            messages.append(
                {
                    "id": f"msg_{active_thread_id}_{idx}",
                    "object": "thread.message",
                    "role": msg_log["role"],
                    "content": [
                        {
                            "type": "text",
                            "text": {"value": msg_log["content"], "annotations": []},
                        }
                    ],
                }
            )
        return messages

    async def wait_on_run(
        self, run: RunResult, thread_id: Optional[str] = None
    ) -> RunResult:
        return run

    async def upload_file_to_assistant(self, path_to_file: str) -> dict[str, Any]:
        raise NotImplementedError(
            "KISSKI file upload is not implemented by this adapter."
        )

    async def update_assistant_files(
        self,
        assistant_id: str,
        file_ids: list[str],
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        return {
            "id": assistant_id,
            "instructions": self.system_instruction,
            "model": self.current_model_name,
            "file_ids_associated": file_ids,
            "tools_configured": tools,
            "object": "kisski_assistant_config",
        }

    async def update_assistant_prompt(
        self, assistant_id: str, prompt: str
    ) -> dict[str, Any]:
        if self.local_assistant_id != assistant_id:
            logger.warning(
                "ID mismatch in update_prompt: %s != %s",
                assistant_id,
                self.local_assistant_id,
            )
        self.system_instruction = prompt
        return {
            "id": self.local_assistant_id,
            "instructions": prompt,
            "model": self.current_model_name,
            "object": "kisski_assistant_config",
        }

    def extract_message_content(
        self, messages: list[dict[str, Any]]
    ) -> list[tuple[str, list[Any]]]:
        extracted: list[tuple[str, list[Any]]] = []
        for message in messages:
            for block in message.get("content", []):
                if block.get("type") == "text":
                    text = block["text"].get("value", "")
                    annotations = block["text"].get("annotations", [])
                    extracted.append((text, annotations))
        return extracted

    def get_latest_message_content(
        self, messages: list[dict[str, Any]]
    ) -> Optional[tuple[str, list[Any]]]:
        if not messages:
            return None
        return self.extract_message_content([messages[-1]])[0]

    def save_conversation_to_file(
        self, thread_id: Optional[str] = None, output_dir: Optional[str] = None
    ) -> None:
        thread_id = thread_id or self.thread_id
        if thread_id not in self.history:
            return
        output_dir = output_dir or os.path.join(
            os.path.dirname(__file__), "conversations", "assistant"
        )
        os.makedirs(output_dir, exist_ok=True)
        filename = datetime.now(timezone.utc).strftime(
            f"conversation_kisski_{thread_id}_%Y%m%dT%H%M%SZ.json"
        )
        with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as fh:
            json.dump(self.history[thread_id], fh, ensure_ascii=False, indent=2)

    async def delete_assistant(self) -> bool:
        self.system_instruction = None
        return True

    async def close(self) -> None:
        await self.client.close()
