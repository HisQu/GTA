import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gta.completion import (
    CompletionRequest,
    CompletionResponse,
    Credentials,
    Message,
    SessionState,
    ToolCall,
    ToolDefinition,
    Usage,
    estimate_tokens,
    request_from_dict,
    response_from_dict,
)


class ContractTests(unittest.TestCase):
    def test_native_tool_call_roundtrip_and_immutable_payload(self):
        raw = {"city": "Berlin", "options": [1, {"units": "metric"}]}
        call = ToolCall(id="call-1", name="weather", arguments=raw)
        raw["city"] = "Paris"
        raw["options"][1]["units"] = "imperial"
        session = SessionState(
            version=1,
            provider="openai",
            model="gpt-4o",
            connection_mode="api",
            data={"cursor": ["abc"]},
        )
        request = CompletionRequest(
            provider="openai",
            model="gpt-4o",
            messages=(
                Message(role="user", content="Weather?"),
                Message(role="assistant", tool_calls=(call,), provider_state=session),
                Message(role="tool", content="12 C", tool_call_id="call-1"),
            ),
            tools=(
                ToolDefinition(
                    name="weather",
                    description="Find weather",
                    parameters={"type": "object"},
                ),
            ),
            session=session,
        )
        encoded = json.loads(json.dumps(request.to_dict()))
        self.assertEqual(request_from_dict(encoded), request)
        self.assertEqual(call.arguments["city"], "Berlin")
        self.assertEqual(call.arguments["options"][1]["units"], "metric")

        response = CompletionResponse(
            message=Message(
                role="assistant", tool_calls=(call,), provider_state=session
            ),
            usage=Usage(input_tokens=14),
            session=session,
            finish_reason="tool_calls",
        )
        self.assertEqual(
            response_from_dict(json.loads(json.dumps(response.to_dict()))), response
        )
        self.assertIsNone(response.usage.cached_input_tokens)
        self.assertIsNone(response.usage.output_tokens)
        self.assertEqual(
            response_from_dict(response.to_dict()).message.provider_state, session
        )

    def test_validation_and_estimate(self):
        with self.assertRaises(ValueError):
            CompletionRequest(
                provider="openai",
                model="gpt-4o",
                messages=(Message(role="user", content="Hi"),),
                session=SessionState(
                    version=1,
                    provider="google",
                    model="gpt-4o",
                    connection_mode="api",
                    data={},
                ),
            )
        wrong_state = SessionState(
            version=1,
            provider="google",
            model="gpt-4o",
            connection_mode="api",
            data={"thought": "opaque"},
        )
        with self.assertRaises(ValueError):
            CompletionRequest(
                provider="openai",
                model="gpt-4o",
                messages=(
                    Message(role="assistant", content="Hi", provider_state=wrong_state),
                ),
            )
        with self.assertRaises(ValueError):
            Message(role="user", content="Hi", provider_state=wrong_state)
        with self.assertRaises(ValueError):
            ToolCall(id="id", name="name", arguments={"bad": float("nan")})
        with self.assertRaises(ValueError):
            request_from_dict(
                {"provider": "x", "model": "y", "messages": [], "secret": "x"}
            )
        valid = CompletionRequest(
            provider="openai",
            model="gpt-4o",
            messages=(Message(role="user", content="Hi"),),
        ).to_dict()
        valid["schema_version"] = 2
        with self.assertRaises(ValueError):
            request_from_dict(valid)
        with self.assertRaises(ValueError):
            CompletionRequest(
                provider="openai",
                model="gpt-4o",
                messages=(Message(role="user", content="Hi"),),
                max_output_tokens=0,
            )
        with self.assertRaises(ValueError):
            CompletionRequest(
                provider="openai",
                model="gpt-4o",
                messages=(Message(role="user", content="Hi"),),
                temperature=float("nan"),
            )
        with self.assertRaises(ValueError):
            Usage(input_tokens=True)
        estimate = estimate_tokens([Message(role="user", content="hello")])
        self.assertTrue(estimate.is_estimate)
        self.assertGreater(estimate.tokens, 0)

    def test_usage_unknown_is_distinct_from_zero(self):
        unknown = CompletionResponse(message=Message(role="assistant", content="ok"))
        measured_zero = CompletionResponse(
            message=Message(role="assistant", content="ok"),
            usage=Usage(input_tokens=0, output_tokens=0, cached_input_tokens=0),
        )
        self.assertNotEqual(unknown.usage, measured_zero.usage)
        self.assertIsNone(
            response_from_dict(unknown.to_dict()).usage.cached_input_tokens
        )
        self.assertEqual(
            response_from_dict(measured_zero.to_dict()).usage.cached_input_tokens, 0
        )

    def test_credentials_are_separate_and_redacted(self):
        credentials = Credentials(api_key="top-secret", base_url="https://example.test")
        request = CompletionRequest(
            provider="openai",
            model="raw-model",
            messages=(Message(role="user", content="Hi"),),
        )
        self.assertNotIn("top-secret", repr(credentials))
        self.assertNotIn("top-secret", json.dumps(request.to_dict()))
        self.assertNotIn("top-secret", repr(request))


if __name__ == "__main__":
    unittest.main()
