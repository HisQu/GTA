"""Capability facts with their source, for one route and model.

A fact's source says how GTA knows it: ``reported`` by the provider's model
listing, ``probed`` by a test request, ``observed`` from a real request's outcome,
or ``unknown``. An unknown fact has no value; GTA never guesses one.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from ..models import ContractModel

FactSource = Literal["reported", "probed", "observed", "unknown"]


class TokenFact(ContractModel):
    value: int | None = Field(default=None, ge=1)
    source: FactSource = "unknown"
    # ISO 8601 UTC time when GTA learned the fact; None while unknown.
    learned_at: str | None = None

    @model_validator(mode="after")
    def value_matches_source(self) -> TokenFact:
        _check_fact(self.value is not None, self.source, self.learned_at)
        return self


class FlagFact(ContractModel):
    value: bool | None = None
    source: FactSource = "unknown"
    learned_at: str | None = None

    @model_validator(mode="after")
    def value_matches_source(self) -> FlagFact:
        _check_fact(self.value is not None, self.source, self.learned_at)
        return self


def _check_fact(known: bool, source: FactSource, learned_at: str | None) -> None:
    if known == (source == "unknown"):
        raise ValueError("A fact has a value exactly when its source is known")
    if known != (learned_at is not None):
        raise ValueError("A known fact records when it was learned")


class Route(ContractModel):
    """A caller-named connection: one provider, one endpoint, one credential."""

    id: str = Field(min_length=1, max_length=120)
    provider: str = Field(min_length=1)
    base_url: str | None = Field(default=None, min_length=1)


class ModelFacts(ContractModel):
    model: str = Field(min_length=1)
    display_name: str | None = None
    context_window_tokens: TokenFact = Field(default_factory=TokenFact)
    max_output_tokens: TokenFact = Field(default_factory=TokenFact)
    native_tool_calls: FlagFact = Field(default_factory=FlagFact)
    thinking: FlagFact = Field(default_factory=FlagFact)


class RouteCapabilities(ContractModel):
    """What one route offers, as of its last discovery."""

    route: Route
    listing_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    discovered_at: str
    listed_at: str
    models: tuple[ModelFacts, ...]

    def facts_for(self, model: str) -> ModelFacts | None:
        return next((facts for facts in self.models if facts.model == model), None)


__all__ = [
    "FactSource",
    "FlagFact",
    "ModelFacts",
    "Route",
    "RouteCapabilities",
    "TokenFact",
]
