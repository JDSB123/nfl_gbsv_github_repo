"""Tackles+assists Under player-prop picks (approved for production 2026-10-15).

Exactly the pre-registered sweep config (research: propsweep/sweep.py, market
player_tackles_assists, side Under; test 2023-25: 3079 bets, 56.2% vs 53.0% BE, z 3.59,
CLV +0.0015; 2026 holdout 78 bets z 1.05):
- stat = official ESPN total tackles (solo + assists); a player who played (nflverse snap
  counts > 0) but is absent from the ESPN defensive table counts as 0;
- projection = recursive EWMA (alpha=0.2, tuned on 2015-22 MAE) over prior played games,
  >= 3 prior played games (kNN pool also requires a prior tackle);
- P(over/under) = empirical share of the K=500 nearest 2015-22 projections' outcomes above /
  below the line, pushes excluded;
- price: main books DraftKings/FanDuel/BetMGM/Caesars plus the extra US books of
  ``solo.EXTRA_BOOKS`` at the T-24h snapshot; per book the most balanced two-sided line, modal
  line across books, median implied probability per side, overround 1.00-1.15 required; a game
  with no T-24h line from any layer book is priced once at the T-6h snapshot instead
  (2026-10-17 coverage backtest);
- edge = P - implied >= 0.04, larger-edge side only; only Under picks are published and they
  freeze when first priced;
- graded on the ESPN box score (played but absent = 0, did not play = void); CLV = median
  implied at the same line at close - implied at T-24h.
"""

from __future__ import annotations

import bisect
import csv
import gzip
import io
import json
import logging
import re
import statistics
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from gbsv_nfl.props import solo_tackles_under as solo
from gbsv_nfl.props.rec_yds_over import (
    _load_week_stats,
    _Store,
    _team_id,
    implied,
    summarize,
    to_american,
)

logger = logging.getLogger(__name__)

MARKET = "player_tackles_assists"
MAIN_BOOKS = ("draftkings", "fanduel", "betmgm", "williamhill_us")
BOOKS: tuple[str, ...] = (*MAIN_BOOKS, *solo.EXTRA_BOOKS)
ALPHA = 0.2
MIN_PRIOR_GAMES = 3
EDGE_MIN = 0.04
GRADE_AFTER_HOURS = solo.GRADE_AFTER_HOURS
K_HALF = 250
OVERROUND = (1.0, 1.15)
PREFIX = "props/tackles_assists_under"
SNAPS_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/snap_counts/"
    "snap_counts_{season}.csv"
)
RULES = {
    "market": MARKET,
    "side": "Under",
    "projection": "EWMA(alpha=0.2) ESPN total tackles over prior played games (0 if absent)",
    "probability": "K=500 nearest 2015-22 projections, empirical, pushes excluded",
    "price": "median implied prob at modal balanced line, layer books, T-24h (22-26h)",
    "fallback": "game with no T-24h line: priced once at the T-6h snapshot (5.5-6.5h)",
    "main_books": list(BOOKS),
    "edge_min": EDGE_MIN,
    "grading": "ESPN box score; played (snaps>0) but absent = 0; did not play = void",
    "test_2023_2025": "3079 bets, 56.2% vs 53.0% BE, z 3.59, CLV +0.0015 (2026 holdout 78, z 1.05)",
    "test_2023_2025_coverage": (
        "T-24h else T-6h, all layer books: 4032 bets, 56.6% vs 53.3% BE, z 4.23, CLV +0.0014; "
        "T-6h fallback games only: 59 bets, z 2.48, CLV +0.0052 (2026 holdout 160, z 0.44)"
    ),
}
_POOL: tuple[list[float], list[int]] | None = None


def nk(name: str) -> str:
    text = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(name).lower())
    return re.sub(r"[^a-z]", "", text)


def pool() -> tuple[list[float], list[int]]:
    global _POOL
    if _POOL is None:
        path = Path(__file__).with_name("tackles_assists_knn_pool.json.gz")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            doc = json.load(f)
        _POOL = ([float(v) for v in doc["proj"]], [int(v) for v in doc["y"]])
    return _POOL


def probs(projection: float, line: float) -> tuple[float, float]:
    """(P over, P under) from the K nearest 2015-22 projections, pushes excluded."""
    pp, py = pool()
    i = bisect.bisect_left(pp, projection)
    ys = py[max(0, i - K_HALF) : min(len(pp), i + K_HALF)]
    po = sum(y > line for y in ys) / len(ys)
    pu = sum(y < line for y in ys) / len(ys)
    pv = 1 - po - pu
    if pv < 1:
        po, pu = po / (1 - pv), pu / (1 - pv)
    return po, pu


def outcome_median(projection: float) -> float:
    """Median outcome of the K nearest 2015-22 projections.

    The side is chosen in probability space at the price: tackle counts are right-skewed,
    so with an EWMA mean just above the line the median outcome (and P(under)) can still
    sit below it. Publishing the median next to the mean shows why such an Under is
    consistent with the projection.
    """
    pp, py = pool()
    i = bisect.bisect_left(pp, projection)
    ys = sorted(py[max(0, i - K_HALF) : min(len(pp), i + K_HALF)])
    return float(statistics.median(ys))


# ---------------------------------------------------------------- identity
Identity = dict[str, dict[str, Any]]  # nk -> {"team", "player_id", "espn_id"}


def player_identities(
    season: int,
    box: dict[str, Any],
    data_dir: Path | None = None,
) -> Identity:
    """Latest team plus nflverse gsis id / ESPN athlete id per player key."""
    out: Identity = {}
    for g in sorted((box.get("games") or {}).values(), key=lambda g: int(g["week"])):
        for r in g["rows"]:
            ent = out.setdefault(nk(r["name"]), {})
            team = _team_id(str(r.get("team") or ""))
            if team:
                ent["team"] = team
            if r.get("espn_id"):
                ent["espn_id"] = str(r["espn_id"])
    if data_dir is not None:
        try:
            rows = _load_week_stats(season, data_dir / "cache" / "nflverse_stats")
        except Exception:  # identity enrichment must never block picks
            rows = []
        by_key: dict[str, dict[str, str]] = {}
        for row in rows:
            try:
                wk = int(row.get("week") or 0)
            except ValueError:
                continue
            key = nk(row.get("player_display_name") or row.get("player_name") or "")
            if key and wk >= int(by_key.get(key, {}).get("week") or 0):
                by_key[key] = row
        for key, row in by_key.items():
            found = out.get(key)
            team = _team_id(row.get("team") or "")
            if found is None or not team or found.get("team") not in (None, team):
                continue  # only attach a gsis id when the team agrees with ESPN
            found["team"] = team
            if row.get("player_id"):
                found["player_id"] = row["player_id"]
    return out


def enrich_identity(pick: dict[str, Any], ids: Identity, teams: set[Any]) -> None:
    ent = ids.get(nk(pick["player"])) or {}
    team = ent.get("team")
    if team and (not teams or team in teams) and not pick.get("team"):
        pick["team"] = team
    for k in ("player_id", "espn_id"):
        if ent.get(k) and not pick.get(k) and pick.get("team") == team:
            pick[k] = ent[k]


# ---------------------------------------------------------------- state / history
State = dict[str, list[Any]]  # nk -> [ewma, n, ever]


def update(state: State, key: str, y: float) -> None:
    s = state.get(key)
    if s is None:
        state[key] = [float(y), 1, y > 0]
    else:
        state[key] = [s[0] * (1 - ALPHA) + y * ALPHA, s[1] + 1, bool(s[2]) or y > 0]


def seed_state() -> State:
    path = Path(__file__).with_name("tackles_assists_state_2025.json.gz")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {k: list(v) for k, v in json.load(f)["state"].items()}


def load_snap_weeks(season: int, cache_dir: Path) -> dict[int, set[str]]:
    """week -> player keys with any snap, from nflverse snap counts (cached 6h)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"snap_counts_{season}.csv"
    fresh = path.is_file() and (datetime.now(UTC).timestamp() - path.stat().st_mtime < 6 * 3600)
    if not fresh:
        try:
            r = httpx.get(SNAPS_URL.format(season=season), follow_redirects=True, timeout=60)
            if r.status_code == 200:
                path.write_bytes(r.content)
        except httpx.HTTPError:
            logger.warning("nflverse snap counts download failed for %s", season)
    out: dict[int, set[str]] = {}
    if not path.is_file():
        return out
    for row in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))):
        try:
            snaps = sum(
                float(row.get(c) or 0) for c in ("offense_snaps", "defense_snaps", "st_snaps")
            )
            week = int(row["week"])
        except (KeyError, ValueError):
            continue
        if snaps > 0:
            out.setdefault(week, set()).add(nk(row.get("player") or ""))
    return out


def week_totals(box: dict[str, Any]) -> dict[int, dict[str, float]]:
    """week -> {player key: ESPN total tackles} from the cached ESPN box scores."""
    out: dict[int, dict[str, float]] = {}
    for g in (box.get("games") or {}).values():
        wk = out.setdefault(int(g["week"]), {})
        for r in g["rows"]:
            total = r.get("total")
            if total is not None:
                wk[nk(r["name"])] = wk.get(nk(r["name"]), 0.0) + float(total)
    return out


def ambiguous_names(box: dict[str, Any]) -> frozenset[str]:
    """Player keys seen on two different teams in the same week (name collisions)."""
    seen: dict[tuple[int, str], str] = {}
    out: set[str] = set()
    for g in (box.get("games") or {}).values():
        for r in g["rows"]:
            key = (int(g["week"]), nk(r["name"]))
            team = str(r.get("team"))
            if seen.setdefault(key, team) != team:
                out.add(key[1])
    return frozenset(out)


def season_state(box: dict[str, Any], snaps: dict[int, set[str]], before_week: int) -> State:
    """Seed state (through 2025) advanced through current-season weeks < ``before_week``."""
    state = seed_state()
    totals = week_totals(box)
    for week in sorted(set(totals) | set(snaps)):
        if week >= before_week:
            break
        played = snaps.get(week) or set(totals.get(week, {}))  # snaps lag: fall back to ESPN
        for key in sorted(played | set(totals.get(week, {}))):
            update(state, key, totals.get(week, {}).get(key, 0.0))
    return state


# ---------------------------------------------------------------- quotes
def extract_lines(payload: dict[str, Any]) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """{player: {side: {point: {book: american price}}}} for the sweep books."""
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


def record_quotes(store: _Store, record: Any, payload: dict[str, Any], now: datetime) -> str | None:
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
    tag = solo.snapshot_tag(doc, hours)
    if tag:
        doc[tag] = snap
        store.put(name, doc)
    return tag


def record_quotes_sink() -> Any:
    store = _Store()

    def sink(record: Any, payload: dict[str, Any], now: datetime) -> None:
        record_quotes(store, record, payload, now)

    return sink


def price_player(sides: dict[str, dict[str, dict[str, float]]]) -> dict[str, Any] | None:
    """Modal balanced line and median implied probability per side (sweep pricing)."""

    def keep(side: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        return {
            p: {b: v for b, v in books.items() if b not in solo.EXCLUDED_BOOKS}
            for p, books in side.items()
        }

    over, under = keep(sides.get("Over") or {}), keep(sides.get("Under") or {})
    best_by_book: dict[str, tuple[float, str]] = {}
    for point in set(over) & set(under):
        for book in set(over[point]) & set(under[point]):
            bal = abs(implied(over[point][book]) - implied(under[point][book]))
            if book not in best_by_book or bal < best_by_book[book][0]:
                best_by_book[book] = (bal, point)
    if not best_by_book:
        return None
    counts = Counter(p for _, p in best_by_book.values())
    top = max(counts.values())
    line_key = min((p for p, c in counts.items() if c == top), key=float)
    imp_o = statistics.median(implied(v) for v in over.get(line_key, {}).values())
    imp_u = statistics.median(implied(v) for v in under.get(line_key, {}).values())
    if not OVERROUND[0] <= imp_o + imp_u <= OVERROUND[1]:
        return None
    return {"line": float(line_key), "line_key": line_key, "imp_over": imp_o, "imp_under": imp_u}


def _american_from_prob(p: float) -> float:
    return round(-100 * p / (1 - p), 1) if p >= 0.5 else round(100 * (1 - p) / p, 1)


# ---------------------------------------------------------------- picks
def compute_picks(
    quotes: dict[str, Any],
    state: State,
    now: datetime,
    ambiguous: frozenset[str] = frozenset(),
    ids: Identity | None = None,
) -> list[dict[str, Any]]:
    priced_snap = solo.pricing_snapshot(quotes)
    if priced_snap is None:
        return []
    snap_tag, t24 = priced_snap
    gid = quotes["game_id"]
    picks = []
    for player, sides in t24["lines"].items():
        if nk(player) in ambiguous:
            continue  # name collision across teams: never merge two players' tackles
        st = state.get(nk(player))
        if st is None or st[1] < MIN_PRIOR_GAMES:
            continue
        priced = price_player(sides)
        if priced is None:
            continue
        po, pu = probs(float(st[0]), priced["line"])
        e_over, e_under = po - priced["imp_over"], pu - priced["imp_under"]
        if max(e_over, e_under) < EDGE_MIN or e_over >= e_under:
            continue  # larger-edge side only; Over picks are not published
        books = sides["Under"][priced["line_key"]]
        best_book = max(books, key=lambda b: books[b])
        picks.append(
            {
                "pick_id": f"{gid}|{nk(player)}|{MARKET}|Under",
                "game_id": gid,
                "season": int(quotes["season"]),
                "week": int(quotes["week"]),
                "kickoff_utc": quotes["kickoff_utc"],
                "player": player,
                "market": MARKET,
                "side": "Under",
                "line": priced["line"],
                "price": _american_from_prob(priced["imp_under"]),
                "implied_prob": round(priced["imp_under"], 4),
                "model_prob": round(pu, 4),
                "edge": round(e_under, 4),
                "books": books,
                "best_book": best_book,
                "best_price": books[best_book],
                "projection": round(float(st[0]), 3),
                "projection_median": outcome_median(float(st[0])),
                "prior_games": int(st[1]),
                "priced_at_utc": t24["snap_utc"],
                "price_snapshot": snap_tag,
                "published_at_utc": now.isoformat(),
                "status": "pending",
            }
        )
        enrich_identity(picks[-1], ids or {}, {quotes.get("home"), quotes.get("away")} - {None})
        picks[-1]["identity_checked"] = True
    return picks


def grade_pick(
    pick: dict[str, Any],
    box: dict[str, Any],
    snaps: dict[int, set[str]],
    quotes: dict[str, Any] | None,
) -> None:
    week = int(pick["week"])
    key = nk(pick["player"])
    teams = {(quotes or {}).get("home"), (quotes or {}).get("away")} - {None}
    games = [
        g
        for g in (box.get("games") or {}).values()
        if int(g["week"]) == week and (not teams or any(_team_id(t) in teams for t in g["teams"]))
    ]
    if not games:
        return  # box score not final/cached yet
    totals = [
        float(r["total"])
        for g in games
        for r in g["rows"]
        if nk(r["name"]) == key and r.get("total") is not None
    ]
    if totals:
        actual = sum(totals)
    elif week in snaps:
        if key not in snaps[week]:
            pick["status"] = "void"
            pick["void_reason"] = "dnp: no snaps"
            return
        actual = 0.0  # played, absent from ESPN defensive table
    else:
        return  # snap counts not published yet
    pick["actual"] = actual
    line = pick["line"]
    pick["status"] = "push" if actual == line else ("won" if actual < line else "lost")
    close = ((quotes or {}).get("close") or {}).get("lines", {}).get(pick["player"], {})
    books = (close.get("Under") or {}).get(str(float(line)))
    if books:
        cimp = statistics.median(implied(v) for v in books.values())
        pick["close_price"] = _american_from_prob(cimp)
        pick["clv"] = round(cimp - pick["implied_prob"], 4)


def publish_and_grade(
    season: int,
    game_ids: Iterable[str],
    data_dir: Path,
    now: datetime | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    now = (now or datetime.now(UTC)).astimezone(UTC)
    store = _Store(data_dir)
    ledger_name = f"{PREFIX}/ledger_{season}.json"
    ledger = store.get(ledger_name) or {"season": season, "picks": {}, "games_priced": {}}
    cache: dict[str, Any] = {}

    def box() -> dict[str, Any]:
        if "box" not in cache:
            cache["box"] = solo.refresh_season_box_scores(store, season, client)
        return dict(cache["box"])

    def snaps() -> dict[int, set[str]]:
        if "snaps" not in cache:
            cache["snaps"] = load_snap_weeks(season, data_dir / "cache" / "nflverse_snaps")
        return dict(cache["snaps"])

    changed = False
    wanted = set(game_ids)
    pending = {p["game_id"] for p in ledger["picks"].values() if p["status"] == "pending"}
    for gid in sorted(wanted | pending):
        quotes = store.get(f"{PREFIX}/quotes/{gid}.json")
        priced = solo.pricing_snapshot(quotes) if quotes else None
        if quotes and priced and gid not in ledger["games_priced"]:
            state = season_state(box(), snaps(), int(quotes["week"]))
            ids = player_identities(season, box(), data_dir)
            for pick in compute_picks(quotes, state, now, ambiguous_names(box()), ids):
                ledger["picks"].setdefault(pick["pick_id"], pick)
            ledger["games_priced"][gid] = priced[1]["snap_utc"]
            changed = True
        for pick in ledger["picks"].values():
            if pick["game_id"] != gid or pick["status"] != "pending":
                continue
            if quotes and not pick.get("identity_checked"):
                if "ids" not in cache:
                    cache["ids"] = player_identities(season, box(), data_dir)
                pick["identity_checked"] = True
                enrich_identity(
                    pick, cache["ids"], {quotes.get("home"), quotes.get("away")} - {None}
                )
                if "projection_median" not in pick and pick.get("projection") is not None:
                    pick["projection_median"] = outcome_median(float(pick["projection"]))
                changed = True  # identity_checked (and any ids found) must persist
            kickoff = datetime.fromisoformat(pick["kickoff_utc"])
            if now < kickoff + timedelta(hours=GRADE_AFTER_HOURS):
                continue
            grade_pick(pick, box(), snaps(), quotes)
            if pick["status"] == "pending" and now > kickoff + timedelta(days=5):
                pick["status"] = "void"
                pick["void_reason"] = "no final box score / snap counts within 5 days"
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
