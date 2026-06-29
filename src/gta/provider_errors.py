from __future__ import annotations


class GTAProviderError(RuntimeError):
    """Base class for provider-boundary failures raised by GTA."""

    code = "provider_error"


class ProviderRequestTimeoutError(GTAProviderError):
    """Raised when a provider request exceeds GTA's configured request timeout."""

    code = "provider_timeout"

    def __init__(self, *, provider: str, model: str, timeout_seconds: float) -> None:
        self.provider = provider
        self.model = model
        self.timeout_seconds = timeout_seconds
        super().__init__(
            f"{provider} request for model '{model}' timed out after "
            f"{timeout_seconds:g}s."
        )
