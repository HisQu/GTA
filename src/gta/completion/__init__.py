"""Shared completion contract and async service."""

from .errors import (
    AuthenticationError,
    ContextTooLongError,
    GTAProviderError,
    InvalidRequestError,
    ProviderCleanupError,
    ProviderRequestTimeoutError,
    RateLimitedError,
    UnavailableError,
)
from .mock import MockAdapter
from .models import (
    CompletionRequest,
    CompletionResponse,
    Message,
    SessionState,
    TokenEstimate,
    ToolCall,
    ToolDefinition,
    Usage,
    estimate_tokens,
    request_from_dict,
    response_from_dict,
)
from .service import (
    CompletionAdapter,
    CompletionLimiter,
    CompletionService,
    Credentials,
    RetryPolicy,
)

__all__ = [
    "AuthenticationError",
    "CompletionAdapter",
    "CompletionLimiter",
    "CompletionRequest",
    "CompletionResponse",
    "CompletionService",
    "ContextTooLongError",
    "Credentials",
    "GTAProviderError",
    "InvalidRequestError",
    "Message",
    "MockAdapter",
    "ProviderCleanupError",
    "ProviderRequestTimeoutError",
    "RateLimitedError",
    "RetryPolicy",
    "SessionState",
    "TokenEstimate",
    "ToolCall",
    "ToolDefinition",
    "UnavailableError",
    "Usage",
    "estimate_tokens",
    "request_from_dict",
    "response_from_dict",
]
