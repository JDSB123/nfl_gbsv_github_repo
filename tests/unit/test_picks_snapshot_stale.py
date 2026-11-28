import json
from datetime import UTC, datetime, timedelta
from typing import Any


def test_dashboard_read_serves_stale_snapshot_without_compute(monkeypatch: Any) -> None:
    import azure.functions as func

    import function_app as fa

    old = (datetime.now(UTC) - timedelta(hours=3)).isoformat()
    body = json.dumps({"snapshot_generated_at_utc": old, "games": []}).encode()

    class _C:
        def download_blob(self, name: str) -> bytes | None:
            return body if name == "predictions/picks_snapshot_lh168.json" else None

    monkeypatch.setattr(fa, "open_container", lambda: _C())
    monkeypatch.setattr(fa, "_snapshot_cache", {})

    def _boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("live compute must not run when a snapshot exists")

    monkeypatch.setattr(fa, "_picks_response_uncached", _boom)
    req = func.HttpRequest(
        method="GET", url="/api/nfl/fetch", body=b"", params={"lookahead_hours": "168"}
    )
    resp = fa._picks_response(req, dashboard_safe=True)
    assert resp.status_code == 200
    served = json.loads(resp.get_body())
    assert served["snapshot_generated_at_utc"] == old
    assert served["snapshot_freshness"]["status"] == "STALE"
    assert served["serving_status"] == "STALE_RESEARCH_ONLY"
    assert served["pick_count"] == served["tracking_lean_count"] == 0
    # strict (fresh-only) load ignores the stale copy
    assert fa._load_picks_snapshot(("", "168")) is None
