"""Settle emitted pick-card leans against realized scores.

Read-only diagnostic. This is the realized, out-of-sample complement to the walk-forward
backtest: it grades exactly what the serving layer emitted (side, line, segment) at the
time it emitted it. It is not a promotion gate and never changes the staking policy.

Unit accounting is explicit about price: when the pick card carries its selected
consensus price reference, grading settles at that contemporaneous reference and
marks it as assumed rather than an executable sportsbook quote. A stored moneyline
price is used only as a legacy fallback. When neither is available, non-moneyline
cards use the labelled ``assumed_price_american`` fallback rather than fabricating
a quote.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import FrozenModel
from gbsv_nfl.evaluation.grading import GradeResult

DEFAULT_ASSUMED_PRICE_AMERICAN = -110
_SIDE_HOME = "home"
_SIDE_AWAY = "away"
_SIDE_OVER = "over"
_SIDE_UNDER = "under"


class GameOutcome(FrozenModel):
    game_id: str
    fg_home: int | None
    fg_away: int | None
    h1_home: int | None = None
    h1_away: int | None = None
    q1_home: int | None = None
    q1_away: int | None = None

    def scores(self, segment: Segment) -> tuple[int | None, int | None]:
        if segment is Segment.FULL_GAME:
            return self.fg_home, self.fg_away
        if segment is Segment.FIRST_HALF:
            return self.h1_home, self.h1_away
        return self.q1_home, self.q1_away


class PickGrade(FrozenModel):
    game_id: str
    card_date: str
    generated_at_utc: str
    kickoff_utc: str
    segment: Segment
    market: Market
    side: str
    line_used: float | None
    grade: GradeResult
    home_score: int | None
    away_score: int | None
    p_model_pick: float | None
    p_market_pick_no_vig: float | None
    edge: float | None
    model_quality: str | None
    price_american: int | None
    price_assumed: bool
    price_source: str
    units: float | None
    reason: str


@dataclass(frozen=True)
class PickGradeSummary:
    cards_read: int
    leans_read: int
    leans_deduplicated: int
    graded: int
    wins: int
    losses: int
    pushes: int
    ungraded: int
    win_rate: float | None
    units: float
    units_moneyline_actual_price: float
    units_assumed_price: float
    units_stored_moneyline_price: float
    units_consensus_price_reference: float
    units_default_assumption: float
    assumed_price_american: int
    price_source_counts: dict[str, int]
    model_logloss: float | None
    market_logloss: float | None
    model_brier: float | None
    market_brier: float | None
    mean_edge_graded: float | None
    by_segment_market: dict[str, dict[str, Any]]
    by_model_quality: dict[str, dict[str, Any]]
    ungraded_reasons: dict[str, int] = field(default_factory=dict)
    note: str = (
        "read-only realized-outcome diagnostic of emitted leans; not a promotion gate; "
        "consensus price references and fallback assumptions are not executable quotes; "
        "staking policy is unchanged"
    )


def _american_to_decimal(price: int) -> float:
    if price == 0:
        raise ValueError("American price cannot be 0")
    return 1 + (price / 100 if price > 0 else 100 / -price)


def _units(grade: GradeResult, price_american: int) -> float | None:
    if grade is GradeResult.WIN:
        return _american_to_decimal(price_american) - 1.0
    if grade is GradeResult.LOSS:
        return -1.0
    if grade is GradeResult.PUSH:
        return 0.0
    return None


def _settle_home_oriented(
    *,
    market: Market,
    home: int,
    away: int,
    line: float | None,
) -> tuple[GradeResult, str] | tuple[None, str]:
    """Return the grade from the HOME / OVER perspective, or (None, reason) if unlabelable."""
    if market is Market.MONEYLINE:
        if home == away:
            return GradeResult.PUSH, "tie"
        return (GradeResult.WIN if home > away else GradeResult.LOSS), "home-win"
    if line is None:
        return None, "no line on pick"
    if market is Market.SPREAD:
        margin = home + line - away
        if margin == 0:
            return GradeResult.PUSH, "landed on spread"
        return (GradeResult.WIN if margin > 0 else GradeResult.LOSS), "home-cover"
    if market is Market.TOTAL:
        combined = home + away
        if combined == line:
            return GradeResult.PUSH, "landed on total"
        return (GradeResult.WIN if combined > line else GradeResult.LOSS), "over"
    scored = home if market is Market.HOME_TEAM_TOTAL else away
    if scored == line:
        return GradeResult.PUSH, "landed on team total"
    return (GradeResult.WIN if scored > line else GradeResult.LOSS), "team-total over"


def _flip(grade: GradeResult) -> GradeResult:
    if grade is GradeResult.WIN:
        return GradeResult.LOSS
    if grade is GradeResult.LOSS:
        return GradeResult.WIN
    return grade


def _as_american_price(value: object) -> int | None:
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    numeric = float(value)
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric == 0.0:
        return None
    return int(numeric)


def _pick_price(
    pick: Mapping[str, Any], market: Market, side: str
) -> tuple[int | None, bool, str]:
    selected = _as_american_price(pick.get("selected_price"))
    if selected is not None:
        source = pick.get("selected_price_source")
        return (
            selected,
            True,
            source.strip()
            if isinstance(source, str) and source.strip()
            else "consensus_price_reference_at_line_used",
        )
    if market is Market.MONEYLINE:
        key = "home_moneyline" if side == _SIDE_HOME else "away_moneyline"
        price = _as_american_price(pick.get(key))
        if price is not None:
            return price, False, "stored_moneyline_price"
        return None, False, "missing_stored_moneyline_price"
    return DEFAULT_ASSUMED_PRICE_AMERICAN, True, "default_assumption_-110"


def grade_pick(
    pick: Mapping[str, Any],
    outcome: GameOutcome | None,
    *,
    card_date: str,
) -> PickGrade:
    segment = Segment(pick["segment"])
    market = Market(pick["market"])
    side = str(pick["side"])
    line_used = pick.get("line_used")
    line = float(line_used) if isinstance(line_used, int | float) else None
    convention = pick.get("line_convention")
    base = {
        "game_id": pick["game_id"],
        "card_date": card_date,
        "generated_at_utc": pick["generated_at_utc"],
        "kickoff_utc": pick["kickoff_utc"],
        "segment": segment,
        "market": market,
        "side": side,
        "line_used": line,
        "p_model_pick": pick.get("p_model_pick"),
        "p_market_pick_no_vig": pick.get("p_market_pick_no_vig"),
        "edge": pick.get("edge"),
        "model_quality": pick.get("model_quality"),
    }
    price, assumed, price_source = _pick_price(pick, market, side)

    def ungraded(reason: str, home: int | None = None, away: int | None = None) -> PickGrade:
        return PickGrade(
            **base,
            grade=GradeResult.UNGRADED,
            home_score=home,
            away_score=away,
            price_american=price,
            price_assumed=assumed,
            price_source=price_source,
            units=None,
            reason=reason,
        )

    if side not in {_SIDE_HOME, _SIDE_AWAY, _SIDE_OVER, _SIDE_UNDER}:
        return ungraded(f"unsupported side {side!r}")
    if market is Market.SPREAD and convention != "home_handicap":
        return ungraded(f"unsupported spread line convention {convention!r}")
    if outcome is None:
        return ungraded("no realized scores for game")
    home, away = outcome.scores(segment)
    if home is None or away is None:
        return ungraded(f"missing {segment.value} scores")

    settled, reason = _settle_home_oriented(market=market, home=home, away=away, line=line)
    if settled is None:
        return ungraded(reason, home, away)
    grade = _flip(settled) if side in {_SIDE_AWAY, _SIDE_UNDER} else settled
    if price is None:
        return ungraded("moneyline pick has no stored price", home, away)
    return PickGrade(
        **base,
        grade=grade,
        home_score=home,
        away_score=away,
        price_american=price,
        price_assumed=assumed,
        price_source=price_source,
        units=_units(grade, price),
        reason=f"{reason}; side={side}",
    )


def outcomes_from_feature_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, GameOutcome]:
    def _score(value: Any) -> int | None:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        return int(value)

    outcomes: dict[str, GameOutcome] = {}
    for row in rows:
        game_id = row.get("game_id")
        if not isinstance(game_id, str):
            continue
        fg_home, fg_away = _score(row.get("home_score")), _score(row.get("away_score"))
        if fg_home is None or fg_away is None:
            continue
        outcomes[game_id] = GameOutcome(
            game_id=game_id,
            fg_home=fg_home,
            fg_away=fg_away,
            h1_home=_score(row.get("home_score_1h")),
            h1_away=_score(row.get("away_score_1h")),
            q1_home=_score(row.get("home_score_1q")),
            q1_away=_score(row.get("away_score_1q")),
        )
    return outcomes


def load_leans(picks_dir: Path) -> tuple[int, list[tuple[str, Mapping[str, Any]]]]:
    """Return (card_count, [(card_date, lean), ...]) from every today_card_*.json."""
    cards = 0
    leans: list[tuple[str, Mapping[str, Any]]] = []
    for path in sorted(picks_dir.glob("*/today_card_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        cards += 1
        card_date = path.parent.name
        for key in ("official_bets", "tracking_leans"):
            items = payload.get(key)
            if isinstance(items, list):
                leans.extend((card_date, item) for item in items if isinstance(item, Mapping))
    return cards, leans


def deduplicate_leans(
    leans: Iterable[tuple[str, Mapping[str, Any]]],
) -> list[tuple[str, Mapping[str, Any]]]:
    """Keep the latest emission per (game, segment, market, side).

    Re-running a card within a day re-emits the same lean; counting it twice would
    double-weight that game. Later emissions supersede earlier ones.
    """
    latest: dict[tuple[str, str, str, str], tuple[str, Mapping[str, Any]]] = {}
    for card_date, lean in leans:
        key = (str(lean["game_id"]), str(lean["segment"]), str(lean["market"]), str(lean["side"]))
        current = latest.get(key)
        if current is None or str(lean["generated_at_utc"]) >= str(current[1]["generated_at_utc"]):
            latest[key] = (card_date, lean)
    return sorted(latest.values(), key=lambda item: (item[1]["kickoff_utc"], item[1]["game_id"]))


def _logloss(probabilities: list[float], outcomes: list[int]) -> float | None:
    if not probabilities:
        return None
    eps = 1e-6
    return -statistics.fmean(
        y * math.log(min(max(p, eps), 1 - eps)) + (1 - y) * math.log(min(max(1 - p, eps), 1 - eps))
        for p, y in zip(probabilities, outcomes, strict=True)
    )


def _brier(probabilities: list[float], outcomes: list[int]) -> float | None:
    if not probabilities:
        return None
    return statistics.fmean((p - y) ** 2 for p, y in zip(probabilities, outcomes, strict=True))


def _bucket(grades: Iterable[PickGrade]) -> dict[str, Any]:
    items = list(grades)
    settled = [g for g in items if g.grade in {GradeResult.WIN, GradeResult.LOSS}]
    wins = sum(1 for g in items if g.grade is GradeResult.WIN)
    losses = sum(1 for g in items if g.grade is GradeResult.LOSS)
    pushes = sum(1 for g in items if g.grade is GradeResult.PUSH)
    return {
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "ungraded": sum(1 for g in items if g.grade is GradeResult.UNGRADED),
        "win_rate": (wins / len(settled)) if settled else None,
        "units": round(sum(g.units or 0.0 for g in items), 4),
    }


def summarize(
    grades: list[PickGrade],
    *,
    cards_read: int,
    leans_read: int,
) -> PickGradeSummary:
    settled = [g for g in grades if g.grade in {GradeResult.WIN, GradeResult.LOSS}]
    wins = sum(1 for g in grades if g.grade is GradeResult.WIN)
    losses = sum(1 for g in grades if g.grade is GradeResult.LOSS)
    pushes = sum(1 for g in grades if g.grade is GradeResult.PUSH)
    ungraded = [g for g in grades if g.grade is GradeResult.UNGRADED]

    scored = [
        g
        for g in settled
        if isinstance(g.p_model_pick, float) and isinstance(g.p_market_pick_no_vig, float)
    ]
    y = [1 if g.grade is GradeResult.WIN else 0 for g in scored]
    p_model = [float(g.p_model_pick) for g in scored]  # type: ignore[arg-type]
    p_market = [float(g.p_market_pick_no_vig) for g in scored]  # type: ignore[arg-type]

    by_sm: dict[str, dict[str, Any]] = {}
    for key in sorted({f"{g.segment.value}/{g.market.value}" for g in grades}):
        by_sm[key] = _bucket(g for g in grades if f"{g.segment.value}/{g.market.value}" == key)
    by_quality: dict[str, dict[str, Any]] = {}
    for quality in sorted({g.model_quality or "unknown" for g in grades}):
        by_quality[quality] = _bucket(
            g for g in grades if (g.model_quality or "unknown") == quality
        )
    reasons: dict[str, int] = {}
    for g in ungraded:
        reasons[g.reason] = reasons.get(g.reason, 0) + 1
    price_source_counts: dict[str, int] = {}
    for grade in grades:
        price_source_counts[grade.price_source] = price_source_counts.get(grade.price_source, 0) + 1

    stored_moneyline_units = round(
        sum(grade.units or 0.0 for grade in grades if not grade.price_assumed), 4
    )
    consensus_reference_units = round(
        sum(
            grade.units or 0.0
            for grade in grades
            if grade.price_assumed and grade.price_source != "default_assumption_-110"
        ),
        4,
    )
    default_assumption_units = round(
        sum(
            grade.units or 0.0
            for grade in grades
            if grade.price_source == "default_assumption_-110"
        ),
        4,
    )

    return PickGradeSummary(
        cards_read=cards_read,
        leans_read=leans_read,
        leans_deduplicated=len(grades),
        graded=len(settled) + pushes,
        wins=wins,
        losses=losses,
        pushes=pushes,
        ungraded=len(ungraded),
        win_rate=(wins / len(settled)) if settled else None,
        units=round(sum(g.units or 0.0 for g in grades), 4),
        units_moneyline_actual_price=stored_moneyline_units,
        units_assumed_price=round(consensus_reference_units + default_assumption_units, 4),
        units_stored_moneyline_price=stored_moneyline_units,
        units_consensus_price_reference=consensus_reference_units,
        units_default_assumption=default_assumption_units,
        assumed_price_american=DEFAULT_ASSUMED_PRICE_AMERICAN,
        price_source_counts=price_source_counts,
        model_logloss=_logloss(p_model, y),
        market_logloss=_logloss(p_market, y),
        model_brier=_brier(p_model, y),
        market_brier=_brier(p_market, y),
        mean_edge_graded=(
            statistics.fmean(float(g.edge) for g in settled if isinstance(g.edge, float))
            if any(isinstance(g.edge, float) for g in settled)
            else None
        ),
        by_segment_market=by_sm,
        by_model_quality=by_quality,
        ungraded_reasons=reasons,
    )


def grade_loaded_leans(
    cards: int,
    raw_leans: Sequence[tuple[str, Mapping[str, Any]]],
    outcomes: Mapping[str, GameOutcome],
) -> tuple[PickGradeSummary, list[PickGrade]]:
    """Grade already-loaded leans against outcomes keyed by canonical game id.

    Outcome source agnostic: ``evaluation.realized_outcomes`` (nflverse schedule + pbp,
    the default) or legacy Stack B feature rows via :func:`outcomes_from_feature_rows`.
    """
    deduped = deduplicate_leans(raw_leans)
    grades = [
        grade_pick(lean, outcomes.get(str(lean["game_id"])), card_date=card_date)
        for card_date, lean in deduped
    ]
    return summarize(grades, cards_read=cards, leans_read=len(raw_leans)), grades


def grade_pick_cards(
    picks_dir: Path, feature_rows: Iterable[Mapping[str, Any]]
) -> tuple[PickGradeSummary, list[PickGrade]]:
    """Legacy entry point: realized scores from Stack B ``features.json`` rows."""
    cards, raw = load_leans(picks_dir)
    return grade_loaded_leans(cards, raw, outcomes_from_feature_rows(feature_rows))
