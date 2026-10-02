"""Shared completion contract and async service."""

from .capabilities import ConnectionCapabilities, connection_capabilities
from .errors import (
    AuthenticationError,
    ContextTooLongError,
    DeadlineExceededError,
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
    CompletionRuntimeFacts,
    Message,
    RetainedSessionContext,
    SamplingSettings,
    SessionState,
    TokenEstimate,
    ToolCall,
    ToolDefinition,
    Usage,
    estimate_tokens,
    request_from_dict,
    response_from_dict,
)
from .policy import default_retry_policy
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
    "CompletionRuntimeFacts",
    "CompletionService",
    "ConnectionCapabilities",
    "ContextTooLongError",
    "Credentials",
    "DeadlineExceededError",
    "GTAProviderError",
    "InvalidRequestError",
    "Message",
    "MockAdapter",
    "ProviderCleanupError",
    "ProviderRequestTimeoutError",
    "RateLimitedError",
    "RetainedSessionContext",
    "RetryPolicy",
    "SamplingSettings",
    "SessionState",
    "TokenEstimate",
    "ToolCall",
    "ToolDefinition",
    "UnavailableError",
    "Usage",
    "connection_capabilities",
    "default_retry_policy",
    "estimate_tokens",
    "request_from_dict",
    "response_from_dict",
]
