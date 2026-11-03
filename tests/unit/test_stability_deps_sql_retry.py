"""Telemetry exporter ships with the deployed app; SQL schema init survives a resume."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

from gbsv_nfl.storage import sql_observations as so

ROOT = Path(__file__).resolve().parents[2]


def _names(lines: list[str]) -> set[str]:
    return {re.split(r"[<>=!~\[ ;]", x.strip(), maxsplit=1)[0].lower() for x in lines if x.strip()}


def test_requirements_txt_covers_runtime_deps_including_exporter() -> None:
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    req = [
        x
        for x in (ROOT / "requirements.txt").read_text().splitlines()
        if x.strip() and not x.startswith("#")
    ]
    assert "azure-monitor-opentelemetry" in _names(req)
    assert "opencensus-ext-azure" not in _names(req)
    assert _names(deps) <= _names(req)


class _Store(so.SqlObservationStore):
    def __init__(self, errors: list[Exception]) -> None:  # no real connection
        self._connection = None
        self.errors = errors
        self.calls = 0

    def _initialize_schema_once(self) -> None:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    monkeypatch.setattr(time, "sleep", lambda _s: None)


def test_schema_init_retries_through_resume() -> None:
    s = _Store([RuntimeError("[HY000] Database 'x' is not currently available. (40613)")] * 2)
    s.initialize_schema()
    assert s.calls == 3


@pytest.mark.parametrize(
    "message",
    [
        "This database has reached the monthly free amount allowance for the month",
        "Login failed for user '<token-identified principal>'. (18456)",
        "syntax error",
    ],
)
def test_schema_init_does_not_retry_permanent_errors(message: str) -> None:
    s = _Store([RuntimeError(message)])
    with pytest.raises(RuntimeError):
        s.initialize_schema()
    assert s.calls == 1


def test_schema_init_gives_up_after_attempts() -> None:
    errs: list[Any] = [RuntimeError("40613 not currently available")] * 10
    s = _Store(errs)
    with pytest.raises(RuntimeError):
        s.initialize_schema()
    assert s.calls == so.SCHEMA_INIT_ATTEMPTS
