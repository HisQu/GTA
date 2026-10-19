"""``ToolDefinition.strict`` in each adapter's request body, offline."""

from __future__ import annotations

import unittest
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import AsyncMock

from gta.completion import CompletionRequest, Credentials, Message, ToolDefinition
from gta.completion.models import request_from_dict
from gta.completion.providers import KISSKIAdapter
from gta.completion.providers.anthropic_api import message_params
from gta.completion.providers.gemini_api import generate_content_args
from gta.completion.providers.openai_responses import response_params
from gta.completion.tools import render_emulated_request
from tests.support.provider_streams import chat_create

# One optional property: a schema OpenAI's strict mode would reject as it stands.
SCHEMA = {"type": "object", "properties": {"note": {"type": "string"}}}
SETTINGS = (None, True, False)


def request(provider: str, strict: bool | None) -> CompletionRequest:
    return CompletionRequest(
        provider=provider, model="exact-model",
        messages=(Message(role="user", content="Note it"),),
        tools=(ToolDefinition(name="note", description="Take a note", parameters=SCHEMA, strict=strict),),
    )


class ToolStrictTests(unittest.IsolatedAsyncioTestCase):
    def test_openai_responses_sends_false_unless_strict_is_true(self) -> None:
        for strict, sent in zip(SETTINGS, (False, True, False)):
            with self.subTest(strict=strict):
                tool = response_params(request("openai", strict))["tools"][0]
                self.assertIs(tool["strict"], sent)

    async def test_kisski_sends_strict_inside_the_function_only_when_set(self) -> None:
        raw = NS(choices=[NS(message=NS(content="Done", tool_calls=None), finish_reason="stop")],
                 usage=None, model="exact-model", _request_id="req")
        for strict in SETTINGS:
            with self.subTest(strict=strict):
                create = chat_create(raw)
                adapter = KISSKIAdapter(native_tools=True, client_factory=lambda **_: NS(
                    chat=NS(completions=NS(create=create)), close=AsyncMock()))
                await adapter.complete(request("kisski", strict), Credentials(api_key="fixture-key"))
                tool: dict[str, Any] = create.call_args.kwargs["tools"][0]
                self.assertEqual(set(tool), {"type", "function"})
                if strict is None:
                    self.assertNotIn("strict", tool["function"])
                else:
                    self.assertIs(tool["function"]["strict"], strict)

    def test_anthropic_and_gemini_ignore_strict(self) -> None:
        for strict in SETTINGS:
            with self.subTest(strict=strict):
                anthropic = message_params(request("anthropic", strict))["tools"][0]
                self.assertEqual(set(anthropic), {"name", "description", "input_schema"})
                declaration = generate_content_args(request("google", strict))["config"].tools[0] \
                    .function_declarations[0]
                self.assertNotIn("strict", declaration.model_dump(exclude_none=True))

    def test_emulated_tools_leave_strict_out_of_the_prompt(self) -> None:
        for strict in SETTINGS:
            with self.subTest(strict=strict):
                rendered = render_emulated_request(request("kisski", strict))
                self.assertNotIn("strict", rendered.messages[0].content or "")

    def test_strict_is_optional_on_the_wire(self) -> None:
        older = request("openai", None).to_dict()
        del older["tools"][0]["strict"]
        self.assertIsNone(request_from_dict(older).tools[0].strict)
        explicit = request("openai", True)
        self.assertEqual(request_from_dict(explicit.to_dict()), explicit)


if __name__ == "__main__":
    unittest.main()
