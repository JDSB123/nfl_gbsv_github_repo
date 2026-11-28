import csv
import gzip
import io
import json
from typing import Any
from unittest.mock import MagicMock, patch

import azure.functions as func
import pytest

import function_app
from gbsv_nfl.storage.odds_export import (
    EXPORT_COLUMNS,
    build_export_query,
    export_blob_name,
    export_season,
    season_window,
)


class _Cursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.rows = list(rows)
        self.executed: tuple[str, Any] = ("", ())
        self.closed = False

    def execute(self, sql: str, params: Any) -> None:
        self.executed = (sql, params)

    def fetchmany(self, n: int) -> list[tuple[Any, ...]]:
        out, self.rows = self.rows[:n], self.rows[n:]
        return out

    def close(self) -> None:
        self.closed = True


def test_query_is_select_only_and_parameterized() -> None:
    sql = build_export_query(("spread", "total"))
    assert sql.startswith("SELECT ")
    for word in ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "MERGE"):
        assert word not in sql.upper()
    assert sql.count("?") == 4
    assert season_window(2026) == ("2026-08-01", "2027-03-01")


def test_export_season_streams_gzip_csv() -> None:
    rows = [
        (
            "a",
            "g",
            "e",
            "pinnacle",
            "FG",
            "spread",
            "Team",
            "-3.5",
            "-110",
            "2026-09-01T00:00:00Z",
            None,
        )
    ] * 7
    cur = _Cursor(rows)
    conn = MagicMock()
    conn.cursor.return_value = cur
    fh = io.BytesIO()
    n = export_season(conn, fh, season=2026)
    assert n == 7 and cur.closed
    assert cur.executed[1] == ("2026-08-01", "2027-03-01", "spread", "total")
    lines = list(csv.reader(io.StringIO(gzip.decompress(fh.getvalue()).decode())))
    assert tuple(lines[0]) == EXPORT_COLUMNS and len(lines) == 8 and lines[1][-1] == ""


def test_blob_name() -> None:
    assert export_blob_name(2026, "X") == "exports/odds_observations/2026_spread_total_X.csv.gz"


def _req(params: dict[str, str]) -> func.HttpRequest:
    return func.HttpRequest(
        method="POST", url="https://localhost/api/admin/odds-export", body=b"", params=params
    )


def test_route_rejects_bad_season(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        function_app, "Settings", lambda: MagicMock(sql_server_name="s", sql_database_name="d")
    )
    assert function_app.admin_odds_export(_req({"season": "x"})).status_code == 400


def test_route_exports_and_uploads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        function_app, "Settings", lambda: MagicMock(sql_server_name="s", sql_database_name="d")
    )
    store = MagicMock()
    conn = MagicMock()
    conn.cursor.return_value = _Cursor([("a",) * 11])
    store._get_connection = lambda: conn
    uploaded: dict[str, Any] = {}

    def fake_upload(settings: Any, name: str, data: Any) -> None:
        uploaded["name"] = name
        uploaded["bytes"] = data.read()

    # Patch time.sleep to prevent actual sleeping if retry logic triggers
    with (
        patch("gbsv_nfl.storage.odds_export.time.sleep"),
        patch("gbsv_nfl.storage.sql_observations.SqlObservationStore", return_value=store),
    ):
        monkeypatch.setattr(function_app, "_upload_export_blob", fake_upload)
        resp = function_app.admin_odds_export(_req({"season": "2026"}))
    body = json.loads(resp.get_body())
    assert resp.status_code == 200 and body["rows"] == 1
    assert uploaded["name"].startswith("exports/odds_observations/2026_spread_total_")
    assert gzip.decompress(uploaded["bytes"]).startswith(b"observation_id,")
    store.close.assert_called_once()
