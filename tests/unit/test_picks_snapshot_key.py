from __future__ import annotations

import azure.functions as func
import pytest

import function_app
from gbsv_nfl.evaluation.picks import DEFAULT_LOOKAHEAD_HOURS
from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season


def _req(params: dict[str, str]) -> func.HttpRequest:
    return func.HttpRequest(method="GET", url="/api/nfl/fetch", body=b"", params=params)


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, ("", "")),
        ({"season": str(get_current_nfl_season())}, ("", "")),
        ({"lookahead_hours": str(DEFAULT_LOOKAHEAD_HOURS)}, ("", "")),
        ({"season": str(get_current_nfl_season()), "lookahead_hours": "168"}, ("", "168")),
        ({"season": str(get_current_nfl_season()), "lookahead_hours": "0240"}, ("", "240")),
        ({"season": "2019", "lookahead_hours": "168"}, ("2019", "168")),
    ],
)
def test_snapshot_key_normalizes_dashboard_params(
    params: dict[str, str], expected: tuple[str, str]
) -> None:
    assert function_app._picks_snapshot_key(_req(params)) == expected
    assert (expected in function_app._PICKS_SNAPSHOT_KEYS) == (expected[0] == "")


def test_explicit_params_serve_snapshot_without_compute(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(function_app, "_load_picks_snapshot", lambda key, allow_stale: b'{"ok":1}')

    def _boom(*args: object, **kwargs: object) -> func.HttpResponse:
        raise AssertionError("live compute must not run when a snapshot exists")

    monkeypatch.setattr(function_app, "_picks_response_uncached", _boom)
    req = _req({"season": str(get_current_nfl_season()), "lookahead_hours": "168"})
    resp = function_app._picks_response(req, dashboard_safe=True)
    assert resp.status_code == 200 and resp.get_body() == b'{"ok":1}'
