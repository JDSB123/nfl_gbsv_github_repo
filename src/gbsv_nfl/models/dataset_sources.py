"""Injectable fetch functions used to construct an auditable model dataset."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class DatasetFetchers:
    """Provider fetch functions for one dataset build.

    The default build path supplies live adapters. Offline replay supplies functions
    that normalize immutable raw payloads without issuing network requests.
    """

    schedule: Callable[[int], Any]
    team_stats: Callable[[int], Any]
    injuries: Callable[[int], Any]
    period_boxes: Callable[[int], Any]
