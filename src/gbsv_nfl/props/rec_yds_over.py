"""Receiving-yards Over player-prop picks (approved for production 2026-10-14).

Exactly the rule set tested on 2023-2025 (research script elo538/props2.py):
- projection = EWMA(alpha=0.1, pandas adjust=True) of the player's prior receiving yards
  over games with targets > 0; requires >= 3 prior such games;
- P(over) = share of (projection x 2015-2022 actual/projection ratio quantiles) > line;
- price = median American price across main books (pinnacle, draftkings, fanduel, betmgm,
  williamhill_us) at the T-24h snapshot (captured 22-26h before kickoff), |median|<100 -> -100;
- edge = P - implied(price) >= 0.04, both sides evaluated, one pick per player per game
  (max edge); only Over picks are published.
- CLV = implied(close median price at the same line) - implied(T-24h price).
Market lines are never score-model inputs; this is a separate prop layer.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import re
import statistics
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from gbsv_nfl.canonical.teams import resolve_team

logger = logging.getLogger(__name__)

MARKET = "player_reception_yds"
MAIN_BOOKS = ("pinnacle", "draftkings", "fanduel", "betmgm", "williamhill_us")
ALPHA = 0.1
MIN_PRIOR_GAMES = 6  # 3 prior games produced implausible edges (2026-10-18 audit)
EDGE_MIN = 0.04
T24_WINDOW_HOURS = (22.0, 26.0)
CLOSE_WINDOW_HOURS = 3.0
STATS_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/stats_player/"
    "stats_player_week_{season}.csv"
)
PREFIX = "props/rec_yds_over"
RULES = {
    "market": MARKET,
    "side": "Over",
    "projection": "EWMA(alpha=0.1) prior receiving yards, games with targets>0, >=6 prior",
    "probability": "projection x 2015-22 actual/projection ratio quantiles",
    "price": "median main-book American price at T-24h snapshot (22-26h pre-kickoff)",
    "main_books": list(MAIN_BOOKS),
    "edge_min": EDGE_MIN,
    "test_2023_2025": "1835 bets, 56.6% vs 53.2% BE, z 2.95, CLV +0.0008",
}
_RATIOS: list[float] | None = None


def ratio_quantiles() -> list[float]:
    global _RATIOS
    if _RATIOS is None:
        path = Path(__file__).with_name("rec_yds_ratio_quantiles.json")
        _RATIOS = [float(v) for v in json.loads(path.read_text())["quantiles"]]
    return _RATIOS


def implied(price: float) -> float:
    return 100.0 / (price + 100.0) if price > 0 else -price / (-price + 100.0)


def norm_name(name: str) -> str:
    text = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", str(name).lower())
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", text)).strip()


def ewma(values: list[float], alpha: float = ALPHA) -> float:
    """pandas Series.ewm(alpha, adjust=True).mean() last value."""
    num = den = 0.0
    weight = 1.0
    for value in reversed(values):
        num += weight * value
        den += weight
        weight *= 1.0 - alpha
    return num / den


def prob_over(projection: float, line: float) -> float:
    q = ratio_quantiles()
    return sum(projection * r > line for r in q) / len(q)


def to_american(price: float) -> float:
    """American odds from either format; The Odds API is requested with oddsFormat=decimal."""
    if abs(price) >= 100:
        return float(price)
    if price <= 1:
        raise ValueError(f"invalid odds price {price}")
    return round((price - 1) * 100, 1) if price >= 2 else round(-100 / (price - 1), 1)


def median_price(prices: Iterable[float]) -> float:
    """Median American price; decimal quotes are converted first (never a -100 fallback)."""
    m = float(statistics.median([to_american(p) for p in prices]))
    return -100.0 if abs(m) < 100 else m


# ---------------------------------------------------------------- storage
class _Store:
    """Blob container when configured (production), else local data dir."""

    def __init__(self, data_dir: Path | None = None) -> None:
        from gbsv_nfl.storage.blob_sync import open_container

        self.container = open_container()
        self.data_dir = data_dir or Path("./data")

    def get(self, name: str) -> dict[str, Any] | None:
        if self.container is not None:
            raw = self.container.download_blob(name)
        else:
            path = self.data_dir / name
            raw = path.read_bytes() if path.is_file() else None
        if raw is None:
            return None
        loaded = json.loads(raw)
        return loaded if isinstance(loaded, dict) else None

    def put(self, name: str, obj: dict[str, Any]) -> None:
        data = json.dumps(obj, indent=1, sort_keys=True, default=str).encode()
        if self.container is not None:
            self.container.upload_blob(name, data)
        else:
            path = self.data_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


# ---------------------------------------------------------------- quotes
def extract_lines(payload: dict[str, Any]) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """{player: {side: {point: {book: price}}}} for main books, reception-yards market."""
    out: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for book in payload.get("bookmakers") or []:
        key = book.get("key")
        if key not in MAIN_BOOKS:
            continue
        for market in book.get("markets") or []:
            if market.get("key") != MARKET:
                continue
            for o in market.get("outcomes") or []:
                player, side, point, price = (
                    o.get("description"),
                    o.get("name"),
                    o.get("point"),
                    o.get("price"),
                )
                if not player or side not in ("Over", "Under") or point is None or price is None:
                    continue
                out.setdefault(player, {}).setdefault(side, {}).setdefault(str(float(point)), {})[
                    key
                ] = float(price)
    return out


def record_quotes(store: _Store, record: Any, payload: dict[str, Any], now: datetime) -> str | None:
    """Keep the T-24h snapshot nearest 24h and the latest snapshot inside 3h of kickoff."""
    game = record.game
    hours = (game.scheduled_start_utc - now).total_seconds() / 3600
    lines = extract_lines(payload)
    if not lines or hours <= 0:
        return None
    name = f"{PREFIX}/quotes/{game.game_id}.json"
    doc = store.get(name) or {
        "game_id": game.game_id,
        "season": game.season,
        "week": game.week,
        "kickoff_utc": game.scheduled_start_utc.isoformat(),
        "home": game.home_team_id,
        "away": game.away_team_id,
    }
    snap = {"snap_utc": now.isoformat(), "hours_to_kickoff": round(hours, 3), "lines": lines}
    tag = None
    if T24_WINDOW_HOURS[0] <= hours <= T24_WINDOW_HOURS[1]:
        cur = doc.get("t24")
        if cur is None or abs(hours - 24) < abs(float(cur["hours_to_kickoff"]) - 24):
            doc["t24"], tag = snap, "t24"
    elif hours <= CLOSE_WINDOW_HOURS:
        doc["close"], tag = snap, "close"
    if tag:
        store.put(name, doc)
    return tag


def record_quotes_sink() -> Any:
    store = _Store()

    def sink(record: Any, payload: dict[str, Any], now: datetime) -> None:
        record_quotes(store, record, payload, now)

    return sink


# ---------------------------------------------------------------- stats
def _load_week_stats(season: int, cache_dir: Path) -> list[dict[str, str]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"stats_player_week_{season}.csv"
    fresh = path.is_file() and (datetime.now(UTC).timestamp() - path.stat().st_mtime < 6 * 3600)
    if not fresh:
        try:
            r = httpx.get(STATS_URL.format(season=season), follow_redirects=True, timeout=60)
            if r.status_code == 200:
                path.write_bytes(r.content)
        except httpx.HTTPError:
            logger.warning("nflverse weekly stats download failed for %s", season)
    if not path.is_file():
        return []
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))


def load_player_history(season: int, cache_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """player_id -> chronological rows (season-4..season) with targets/yards/team/name."""
    hist: dict[str, list[dict[str, Any]]] = {}
    for s in range(season - 4, season + 1):
        for row in _load_week_stats(s, cache_dir):
            try:
                rec = {
                    "season": int(row["season"]),
                    "week": int(row["week"]),
                    "game_id": row.get("game_id") or "",
                    "targets": float(row.get("targets") or 0),
                    "yds": float(row.get("receiving_yards") or 0),
                    "team": row.get("team") or "",
                    "name": row.get("player_display_name") or "",
                }
            except (KeyError, ValueError):
                continue
            hist.setdefault(row["player_id"], []).append(rec)
    for rows in hist.values():
        rows.sort(key=lambda r: (r["season"], r["week"]))
    return hist


def _team_id(abbr: str) -> str | None:
    try:
        return resolve_team(abbr).team_id
    except Exception:
        return None


# ---------------------------------------------------------------- picks
def compute_picks(
    quotes: dict[str, Any], hist: dict[str, list[dict[str, Any]]], now: datetime
) -> list[dict[str, Any]]:
    t24 = quotes.get("t24")
    if not t24:
        return []
    gid = quotes["game_id"]
    teams = {quotes["home"], quotes["away"]}
    by_name: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    ambiguous: set[str] = set()
    for pid, rows in hist.items():
        prior = [r for r in rows if r["game_id"] != gid]
        if prior and _team_id(prior[-1]["team"]) in teams:
            key = norm_name(prior[-1]["name"])
            if key in by_name and by_name[key][0] != pid:
                ambiguous.add(key)
            by_name[key] = (pid, prior)
    picks = []
    for player, sides in t24["lines"].items():
        match = None if norm_name(player) in ambiguous else by_name.get(norm_name(player))
        if match is None:
            continue
        pid, prior = match
        used = [r["yds"] for r in prior if r["targets"] > 0]
        if len(used) < MIN_PRIOR_GAMES:
            continue
        proj = ewma(used)
        best: dict[str, Any] | None = None
        for side, points in sides.items():
            for point, raw_books in points.items():
                line = float(point)
                books = {b: to_american(v) for b, v in raw_books.items()}
                price = median_price(books.values())
                po = prob_over(proj, line)
                p = po if side == "Over" else 1 - po
                edge = p - implied(price)
                if edge >= EDGE_MIN and (best is None or edge > best["edge"]):
                    best_book = max(books, key=lambda b: books[b])
                    best = {
                        "side": side,
                        "line": line,
                        "price": price,
                        "books": books,
                        "best_book": best_book,
                        "best_price": books[best_book],
                        "model_prob": round(p, 4),
                        "implied_prob": round(implied(price), 4),
                        "edge": round(edge, 4),
                    }
        if best is None or best["side"] != "Over":
            continue
        picks.append(
            {
                "pick_id": f"{gid}|{pid}|{MARKET}|Over",
                "game_id": gid,
                "season": quotes["season"],
                "week": quotes["week"],
                "kickoff_utc": quotes["kickoff_utc"],
                "player": player,
                "player_id": pid,
                "team": prior[-1]["team"],
                "market": MARKET,
                "projection": round(proj, 2),
                "prior_games": len(used),
                "priced_at_utc": t24["snap_utc"],
                "published_at_utc": now.isoformat(),
                "status": "pending",
                **best,
            }
        )
    return picks


def grade_pick(
    pick: dict[str, Any], hist: dict[str, list[dict[str, Any]]], quotes: dict[str, Any] | None
) -> None:
    rows = [
        r
        for r in hist.get(pick["player_id"], [])
        if r["game_id"] == pick["game_id"]
        or (r["season"] == pick["season"] and r["week"] == pick["week"])
    ]
    if not rows:
        team = pick.get("team")
        team_final = bool(team) and any(
            r["season"] == pick["season"] and r["week"] == pick["week"] and r["team"] == team
            for player_rows in hist.values()
            for r in player_rows
        )
        if team_final:
            # The team's week is published but the player has no row: inactive / DNP.
            pick["status"] = "void"
            pick["void_reason"] = "dnp: not in nflverse weekly stats for a final game"
        return  # otherwise not final yet; voided after 4 days by caller
    actual = rows[0]["yds"]
    pick["actual"] = actual
    pick["status"] = (
        "push" if actual == pick["line"] else ("won" if actual > pick["line"] else "lost")
    )
    close = (quotes or {}).get("close")
    books = (
        (close or {})
        .get("lines", {})
        .get(pick["player"], {})
        .get("Over", {})
        .get(str(float(pick["line"])))
    )
    if books:
        cp = median_price(books.values())
        pick["close_price"] = cp
        pick["clv"] = round(implied(cp) - implied(pick["price"]), 4)


def summarize(picks: Iterable[dict[str, Any]]) -> dict[str, Any]:
    graded = [p for p in picks if p["status"] in ("won", "lost")]
    n = len(graded)
    w = sum(p["status"] == "won" for p in graded)
    imp = [p["implied_prob"] for p in graded]
    clv = [p["clv"] for p in graded if "clv" in p]
    var = sum(i * (1 - i) for i in imp)
    return {
        "graded": n,
        "won": w,
        "lost": n - w,
        "win_pct": round(100 * w / n, 1) if n else None,
        "breakeven_pct": round(100 * sum(imp) / n, 2) if n else None,
        "z": round((w - sum(imp)) / math.sqrt(var), 2) if var else None,
        "clv_mean": round(sum(clv) / len(clv), 4) if clv else None,
    }


PRICING_VERSION = 2  # v2: decimal quotes converted to American before median/edge


def _reprice_unstarted_games(
    store: _Store, ledger: dict[str, Any], season: int, now: datetime
) -> bool:
    """Re-evaluate picks frozen under pricing v1 for games not yet kicked off.

    The old ledger is copied to an audit blob and superseded picks are kept under
    ``superseded_v1``; graded/started games are left untouched.
    """
    if int(ledger.get("pricing_version", 1)) >= PRICING_VERSION:
        return False
    store.put(f"{PREFIX}/audit/ledger_{season}_pricing_v1.json", json.loads(json.dumps(ledger)))
    unstarted = {
        p["game_id"]
        for p in ledger["picks"].values()
        if datetime.fromisoformat(p["kickoff_utc"]) > now
    }
    with_picks = {p["game_id"] for p in ledger["picks"].values()}
    for gid in [g for g in ledger["games_priced"] if g not in with_picks]:
        quotes = store.get(f"{PREFIX}/quotes/{gid}.json") or {}
        kickoff = quotes.get("kickoff_utc")
        if kickoff and datetime.fromisoformat(kickoff) > now:
            unstarted.add(gid)
    superseded = ledger.setdefault("superseded_v1", {})
    for pick_id in [k for k, p in ledger["picks"].items() if p["game_id"] in unstarted]:
        superseded[pick_id] = ledger["picks"].pop(pick_id)
    for gid in unstarted:
        ledger["games_priced"].pop(gid, None)
    ledger["pricing_version"] = PRICING_VERSION
    return True


def publish_and_grade(
    season: int, game_ids: Iterable[str], data_dir: Path, now: datetime | None = None
) -> dict[str, Any]:
    """Freeze picks for games with a T-24h snapshot, grade finished ones; board section."""
    now = (now or datetime.now(UTC)).astimezone(UTC)
    store = _Store(data_dir)
    ledger_name = f"{PREFIX}/ledger_{season}.json"
    ledger = store.get(ledger_name) or {
        "season": season,
        "picks": {},
        "games_priced": {},
        "pricing_version": PRICING_VERSION,
    }
    repriced = _reprice_unstarted_games(store, ledger, season, now)
    hist_cache: dict[str, list[dict[str, Any]]] | None = None

    def history() -> dict[str, list[dict[str, Any]]]:
        nonlocal hist_cache
        if hist_cache is None:
            hist_cache = load_player_history(season, data_dir / "cache" / "nflverse_stats")
        return hist_cache

    changed = repriced
    wanted = set(game_ids)
    pending_games = {p["game_id"] for p in ledger["picks"].values() if p["status"] == "pending"}
    for gid in sorted(wanted | pending_games):
        quotes = store.get(f"{PREFIX}/quotes/{gid}.json")
        if quotes and quotes.get("t24") and gid not in ledger["games_priced"]:
            for pick in compute_picks(quotes, history(), now):
                ledger["picks"].setdefault(pick["pick_id"], pick)
            ledger["games_priced"][gid] = quotes["t24"]["snap_utc"]
            changed = True
        for pick in ledger["picks"].values():
            if pick["game_id"] != gid or pick["status"] != "pending":
                continue
            kickoff = datetime.fromisoformat(pick["kickoff_utc"])
            if now < kickoff + timedelta(hours=5):
                continue
            grade_pick(pick, history(), quotes)
            if pick["status"] == "pending" and now > kickoff + timedelta(days=4):
                pick["status"] = "void"
            changed = changed or pick["status"] != "pending"
    if changed:
        ledger["rules"] = RULES
        ledger["updated_at_utc"] = now.isoformat()
        store.put(ledger_name, ledger)
    picks = list(ledger["picks"].values())
    return {
        "rules": RULES,
        "picks": sorted(
            (p for p in picks if p["game_id"] in wanted),
            key=lambda p: (p["kickoff_utc"], -p["edge"]),
        ),
        "tracker": summarize(picks),
    }
