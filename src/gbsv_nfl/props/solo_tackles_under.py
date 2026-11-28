"""Solo-tackles Under player-prop picks (approved for production 2026-10-15).

Statistical model retained from the 2024-2025 research (elo538/props_tackles_espn.py;
honest re-run recyds_bt/bt3.py, conservative config):
- history = official ESPN box-score solo tackles (defensive table rows only);
- projection = EWMA(alpha=0.1, tuned 2016-22 by MAE) of the player's prior ESPN solo
  tackles; requires >= 3 prior ESPN rows;
- P(over) = share of (projection x 2015-2022 actual/projection ratio quantiles) > line;
- price = an actual two-sided layer-book offer at the T-24h snapshot (22-26h);
  a game with no T-24h line from any layer book is priced once at the T-6h snapshot
  (5.5-6.5h, the pregame odds checkpoint) instead (2026-10-17 coverage backtest);
- edge = P - implied(price) >= 0.04, both sides evaluated, one pick per player per game
  (max edge); only Under picks are published; picks freeze when first priced;
- grading on the official ESPN box score; player absent from a final box score = void (DNP);
- CLV = selected-side no-vig probability movement at the same book and line.
Corrected pricing and CLV require forward revalidation; legacy results are labeled.
"""

from __future__ import annotations

import csv
import gzip
import json
import logging
import statistics
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from gbsv_nfl.props.rec_yds_over import (
    CLOSE_WINDOW_HOURS,
    MAIN_BOOKS,
    PRICING_VERSION,
    T24_WINDOW_HOURS,
    _reprice_unstarted_games,
    _Store,
    _team_id,
    attach_matched_clv,
    attach_pricing_provenance,
    ewma,
    executable_offer,
    implied,
    norm_name,
    quote_snapshot,
    summarize,
    to_american,
)

logger = logging.getLogger(__name__)

MARKET = "player_solo_tackles"
# Main books + extra US books with tackle history (Odds API us / us2; solo-tackle quotes exist
# only for 2024-25, no 2023 market). Validated in the 2026-10-17 coverage backtest
# (median across these books, same honest rules).
# Fliff is excluded: its tackle quotes are flat +100/+100 placeholders, not prices.
EXCLUDED_BOOKS: frozenset[str] = frozenset({"fliff"})
EXTRA_BOOKS: tuple[str, ...] = (
    "espnbet",
    "hardrockbet",
    "ballybet",
    "betparx",
    "betonlineag",
    "betrivers",
    "bovada",
    "unibet_us",
    "barstool",
)
BOOKS: tuple[str, ...] = (*MAIN_BOOKS, *EXTRA_BOOKS)
# Fallback snapshot: the T-6h pregame odds checkpoint (345-360 min before kickoff).
T6_WINDOW_HOURS = (5.5, 6.5)
ALPHA = 0.1
MIN_PRIOR_GAMES = 3
EDGE_MIN = 0.04
GRADE_AFTER_HOURS = 5  # ESPN only lists completed games; 5h covers OT + box lag
PREFIX = "props/solo_tackles_under"
ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
ESPN_SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary"
ESPN_TEAM_FIX = {"WSH": "WAS"}
# (ESPN seasontype, ESPN week, nflverse/canonical week); ESPN postseason week 4 is the Pro Bowl.
ESPN_WEEKS: tuple[tuple[int, int, int], ...] = (
    *((2, w, w) for w in range(1, 19)),
    (3, 1, 19),
    (3, 2, 20),
    (3, 3, 21),
    (3, 5, 22),
)
RULES = {
    "market": MARKET,
    "side": "Under",
    "projection": "EWMA(alpha=0.1) prior ESPN official solo tackles, >=3 prior ESPN rows",
    "probability": "projection x 2015-22 actual/projection ratio quantiles",
    "price": "best actual two-sided layer-book offer at T-24h (22-26h pre-kickoff)",
    "consensus": "descriptive median implied probability; not an executable offer",
    "clv": "same-book, same-line, two-sided no-vig probability movement",
    "validation_status": "corrected pricing and CLV require forward revalidation",
    "fallback": "game with no T-24h line: priced once at the T-6h snapshot (5.5-6.5h)",
    "main_books": list(BOOKS),
    "edge_min": EDGE_MIN,
    "grading": "official ESPN box score; absent from final box score = void (DNP)",
    "legacy_test_2024_2025": (
        "old pricing: 1434 bets, 58.7% vs 52.7% BE, z 4.58, CLV +0.0025 (2026 holdout 38 bets)"
    ),
    # Labelled "2023-2025" until 2026-10-20; the Odds API has no 2023 player_solo_tackles
    # quotes, so the test window is effectively 2024-2025 only.
    "legacy_test_2024_2025_coverage": (
        "test seasons with solo quotes: 2024-2025 only (no 2023 market). "
        "T-24h else T-6h, all layer books: 2245 bets, 59.1% vs 51.8% BE, z 6.97, CLV +0.0028; "
        "T-6h fallback games only: 566 bets, z 4.36, CLV +0.0021 (2026 holdout 112, z 0.10)"
    ),
}
_RATIOS: list[float] | None = None


def ratio_quantiles() -> list[float]:
    global _RATIOS
    if _RATIOS is None:
        path = Path(__file__).with_name("solo_tackles_ratio_quantiles.json")
        _RATIOS = [float(v) for v in json.loads(path.read_text())["quantiles"]]
    return _RATIOS


def projection_median(projection: float) -> float:
    """Median outcome implied by the ratio quantiles (the side is chosen on P at the price)."""
    q = sorted(ratio_quantiles())
    return round(projection * statistics.median(q), 3)


def prob_over(projection: float, line: float) -> float:
    q = ratio_quantiles()
    return sum(projection * r > line for r in q) / len(q)


def _espn_team(abbr: str) -> str:
    return ESPN_TEAM_FIX.get(abbr, abbr)


# ---------------------------------------------------------------- quotes
def extract_lines(payload: dict[str, Any]) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """{player: {side: {point: {book: american price}}}} for the layer books, solo tackles."""
    out: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for book in payload.get("bookmakers") or []:
        key = book.get("key")
        if key not in BOOKS:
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
                ] = to_american(float(price))
    return out


def snapshot_tag(doc: dict[str, Any], hours: float) -> str | None:
    """Slot for a snapshot ``hours`` before kickoff: t24 / t6 (nearest target) or close."""
    for tag, (lo, hi), target in (
        ("t24", T24_WINDOW_HOURS, 24.0),
        ("t6", T6_WINDOW_HOURS, 6.0),
    ):
        if lo <= hours <= hi:
            cur = doc.get(tag)
            if cur is None or abs(hours - target) < abs(float(cur["hours_to_kickoff"]) - target):
                return tag
            return None
    return "close" if 0 < hours <= CLOSE_WINDOW_HOURS else None


def pricing_snapshot(quotes: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """T-24h snapshot when it exists, else the T-6h fallback snapshot (per game)."""
    for tag in ("t24", "t6"):
        snap = quotes.get(tag)
        if snap and snap.get("lines"):
            return tag, snap
    return None


def record_quotes(store: _Store, record: Any, payload: dict[str, Any], now: datetime) -> str | None:
    """Keep the snapshots nearest T-24h and T-6h and the latest one inside 3h of kickoff."""
    game = record.game
    hours = (game.scheduled_start_utc - now).total_seconds() / 3600
    lines = extract_lines(payload)
    if hours <= 0:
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
    snap = quote_snapshot(payload, MARKET, lines, now, hours)
    tag = snapshot_tag(doc, hours)
    if tag:
        doc[tag] = snap
        store.put(name, doc)
    return tag


def record_quotes_sink() -> Any:
    store = _Store()

    def sink(record: Any, payload: dict[str, Any], now: datetime) -> None:
        record_quotes(store, record, payload, now)

    return sink


# ---------------------------------------------------------------- ESPN stats
def _seed_rows() -> list[dict[str, Any]]:
    path = Path(__file__).with_name("espn_solo_tackles_2021_2025.csv.gz")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [
            {
                "season": int(r["season"]),
                "week": int(r["week"]),
                "team": r["team"],
                "name": r["name"],
                "solo": float(r["solo"]),
            }
            for r in csv.DictReader(f)
        ]


def parse_box_score(boxscore: dict[str, Any], season: int, week: int) -> list[dict[str, Any]]:
    rows = []
    for team in boxscore.get("players") or []:
        abbr = _espn_team(str((team.get("team") or {}).get("abbreviation") or ""))
        for cat in team.get("statistics") or []:
            if cat.get("name") != "defensive":
                continue
            keys = cat.get("keys") or cat.get("labels") or []
            for a in cat.get("athletes") or []:
                stats = dict(zip(keys, a.get("stats") or [], strict=False))
                try:
                    solo = float(stats.get("soloTackles"))  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    continue
                try:
                    total: float | None = float(stats.get("totalTackles"))  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    total = None
                athlete = a.get("athlete") or {}
                name = athlete.get("displayName")
                if name:
                    row: dict[str, Any] = {
                        "season": season,
                        "week": week,
                        "team": abbr,
                        "name": name,
                        "solo": solo,
                        "total": total,
                    }
                    if athlete.get("id"):
                        row["espn_id"] = str(athlete["id"])
                    rows.append(row)
    return rows


def refresh_season_box_scores(
    store: _Store, season: int, client: httpx.Client | None = None, max_fetch: int = 150
) -> dict[str, Any]:
    """Incrementally cache final ESPN box scores (regular season + playoffs) for ``season``."""
    name = f"{PREFIX}/espn/box_{season}.json"
    doc = store.get(name) or {"season": season, "games": {}}
    own = client is None
    http = client or httpx.Client(timeout=20, follow_redirects=True)
    fetched = 0
    try:
        for seasontype, espn_week, week in ESPN_WEEKS:
            try:
                sb = http.get(
                    ESPN_SCOREBOARD,
                    params={"seasontype": seasontype, "week": espn_week, "dates": season},
                ).json()
            except (httpx.HTTPError, ValueError):
                logger.warning("ESPN scoreboard fetch failed season=%s week=%s", season, week)
                continue
            events = sb.get("events") or []
            if not any(
                ((ev.get("status") or {}).get("type") or {}).get("completed") for ev in events
            ):
                break  # first week with no final games: later weeks are not played yet
            for ev in events:
                eid = str(ev.get("id"))
                done = ((ev.get("status") or {}).get("type") or {}).get("completed")
                if not done or eid in doc["games"] or fetched >= max_fetch:
                    continue
                try:
                    box = http.get(ESPN_SUMMARY, params={"event": eid}).json().get("boxscore")
                except (httpx.HTTPError, ValueError):
                    logger.warning("ESPN summary fetch failed event=%s", eid)
                    continue
                fetched += 1
                rows = parse_box_score(box or {}, season, week)
                teams = sorted(
                    {
                        _espn_team(str(c.get("team", {}).get("abbreviation", "")))
                        for c in (ev.get("competitions") or [{}])[0].get("competitors", [])
                    }
                )
                if rows:
                    doc["games"][eid] = {"week": week, "teams": teams, "rows": rows}
    finally:
        if own:
            http.close()
    if fetched:
        store.put(name, doc)
    return doc


def load_player_history(
    season: int, current: dict[str, Any] | None
) -> dict[str, list[dict[str, Any]]]:
    """normalized name -> chronological ESPN rows (seed seasons + cached current season)."""
    rows = [r for r in _seed_rows() if r["season"] < season]
    for g in ((current or {}).get("games") or {}).values():
        rows.extend(g["rows"])
    hist: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        hist.setdefault(norm_name(r["name"]), []).append(r)
    for v in hist.values():
        v.sort(key=lambda r: (r["season"], r["week"]))
    return hist


def is_ambiguous(rows: list[dict[str, Any]]) -> bool:
    """True when one name has rows for two teams in the same game week (a name collision)."""
    seen: dict[tuple[int, int], str] = {}
    for r in rows:
        key = (int(r["season"]), int(r["week"]))
        team = str(r.get("team"))
        if seen.setdefault(key, team) != team:
            return True
    return False


# ---------------------------------------------------------------- picks
def compute_picks(
    quotes: dict[str, Any], hist: dict[str, list[dict[str, Any]]], now: datetime
) -> list[dict[str, Any]]:
    priced = pricing_snapshot(quotes)
    if priced is None:
        return []
    snap_tag, t24 = priced
    gid = quotes["game_id"]
    season, week = int(quotes["season"]), int(quotes["week"])
    teams = {quotes["home"], quotes["away"]}
    picks = []
    for player, sides in t24["lines"].items():
        rows = hist.get(norm_name(player)) or []
        prior = [r for r in rows if (r["season"], r["week"]) < (season, week)]
        if is_ambiguous(prior):
            continue  # two players share this name (e.g. Byron Young LAR/PHI): no pick
        if len(prior) < MIN_PRIOR_GAMES or _team_id(prior[-1]["team"]) not in teams:
            continue
        proj = ewma([r["solo"] for r in prior], ALPHA)
        best: dict[str, Any] | None = None
        for side, points in sides.items():
            for point in points:
                line = float(point)
                offer = executable_offer(sides, side, point, set(BOOKS) - EXCLUDED_BOOKS)
                if offer is None:
                    continue
                price = offer["price"]
                po = prob_over(proj, line)
                p = po if side == "Over" else 1 - po
                edge = p - implied(price)
                if edge >= EDGE_MIN and (best is None or edge > best["edge"]):
                    best = {
                        **offer,
                        "side": side,
                        "line": line,
                        "model_prob": round(p, 4),
                        "implied_prob": round(implied(price), 4),
                        "edge": round(edge, 4),
                    }
        if best is None or best["side"] != "Under":
            continue
        picks.append(
            {
                "pick_id": f"{gid}|{norm_name(player)}|{MARKET}|Under",
                "game_id": gid,
                "season": season,
                "week": week,
                "kickoff_utc": quotes["kickoff_utc"],
                "player": player,
                "team": _team_id(prior[-1]["team"]),
                "market": MARKET,
                "projection": round(proj, 3),
                "projection_median": projection_median(proj),
                "prior_games": len(prior),
                "priced_at_utc": t24["snap_utc"],
                "price_snapshot": snap_tag,
                "published_at_utc": now.isoformat(),
                "status": "pending",
                **best,
            }
        )
        attach_pricing_provenance(picks[-1], t24)
    return picks


def grade_pick(pick: dict[str, Any], box: dict[str, Any], quotes: dict[str, Any] | None) -> None:
    """Grade on the official ESPN box score; absent from the final box score = void (DNP)."""
    team = pick.get("team")
    games = [
        g
        for g in (box.get("games") or {}).values()
        if g["week"] == pick["week"] and any(_team_id(t) == team for t in g["teams"])
    ]
    if not games:
        return  # box score not final/cached yet
    key = norm_name(pick["player"])
    rows = [r for g in games for r in g["rows"] if norm_name(r["name"]) == key]
    if not rows:
        pick["status"] = "void"
        pick["void_reason"] = "dnp: not in official ESPN box score"
        return
    actual = rows[0]["solo"]
    pick["actual"] = actual
    line = pick["line"]
    pick["status"] = "push" if actual == line else ("won" if actual < line else "lost")
    attach_matched_clv(pick, quotes)


def publish_and_grade(
    season: int,
    game_ids: Iterable[str],
    data_dir: Path,
    now: datetime | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Freeze picks once a game is priced (T-24h, else T-6h), grade finished ones."""
    now = (now or datetime.now(UTC)).astimezone(UTC)
    store = _Store(data_dir)
    ledger_name = f"{PREFIX}/ledger_{season}.json"
    ledger = store.get(ledger_name) or {
        "season": season,
        "picks": {},
        "games_priced": {},
        "pricing_version": PRICING_VERSION,
    }
    box_cache: dict[str, Any] | None = None

    def box() -> dict[str, Any]:
        nonlocal box_cache
        if box_cache is None:
            box_cache = refresh_season_box_scores(store, season, client)
        return box_cache

    changed = _reprice_unstarted_games(store, ledger, season, now, prefix=PREFIX)
    wanted = set(game_ids)
    pending = {p["game_id"] for p in ledger["picks"].values() if p["status"] == "pending"}
    for gid in sorted(wanted | pending):
        quotes = store.get(f"{PREFIX}/quotes/{gid}.json")
        priced = pricing_snapshot(quotes) if quotes else None
        if quotes and priced and gid not in ledger["games_priced"]:
            for pick in compute_picks(quotes, load_player_history(season, box()), now):
                ledger["picks"].setdefault(pick["pick_id"], pick)
            ledger["games_priced"][gid] = priced[1]["snap_utc"]
            changed = True
        for pick in ledger["picks"].values():
            if pick["game_id"] != gid or pick["status"] != "pending":
                continue
            kickoff = datetime.fromisoformat(pick["kickoff_utc"])
            if now < kickoff + timedelta(hours=GRADE_AFTER_HOURS):
                continue
            grade_pick(pick, box(), quotes)
            if pick["status"] == "pending" and now > kickoff + timedelta(days=4):
                pick["status"] = "void"
                pick["void_reason"] = "no final box score within 4 days"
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
