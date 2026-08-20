"""Provider boundary types."""

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class ProviderResponse:
    status_code: int
    data: Any
    quota: dict[str, str]
    raw_payload_ref: str | None = None


class ProviderAdapter(Protocol):
    def healthcheck(self) -> ProviderResponse: ...

    def capabilities(self) -> dict[str, Any]: ...

    def list_events(self) -> ProviderResponse: ...
