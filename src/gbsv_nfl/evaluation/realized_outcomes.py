"""Realized game outcomes for research grading, independent of Stack B artifacts.

Sources (the same providers production uses, reused unchanged):

- **FG final scores**: the nflverse schedule (``NflverseSchedules``). This is the source
  ``pipeline.post_game.enrich_completed_games`` settles the bet ledger from: a game is
  final only when the schedule row carries both scores (``GameStatus.FINAL``).
- **1H / 1Q scores**: nflverse play-by-play end-of-quarter rows (``NflversePlayByPlay`` ->
  ``PeriodBoxScore``). This is the period-label source the retired Stack B dataset used
  (``models.baseline``), and the one production ledger grading
  (``pipeline.post_game``) settles 1H/1Q ledger records from.

Join rules:

- outcomes are keyed by the canonical game id the schedule assigns
  (``canonical_scheduled_game_id``: season/type/week/teams, stable across kickoff moves);
- a play-by-play box joins only on the schedule record's nflverse provider event id, and
  only when its canonical home/away team ids agree with the schedule;
- kickoffs stay timezone-aware UTC; no date-string joins.

Missing scores stay missing, with a reason. A full-game score never stands in for a
missing quarter or half, and period scores that exceed a later cumulative score are
rejected rather than repaired. These are post-game labels for grading only; they must
never feed a pre-kickoff feature.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from gbsv_nfl.canonical.clock import parse_utc
from gbsv_nfl.domain.models import GameStatus
from gbsv_nfl.evaluation.pick_grading import GameOutcome
from gbsv_nfl.logging_redact import safe_error_text
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.nflverse_pbp import PeriodBoxScore

OUTCOME_SOURCE = "nflverse_schedule+nflverse_pbp"
SCHEDULE_PROVIDER = "nflverse"
PBP_PROVIDER = "nflverse_pbp"
_SEASON_TIMEZONE = ZoneInfo("America/New_York")

REASON_NO_PBP = "no nflverse pbp record for game"
REASON_AMBIGUOUS_PBP = "multiple nflverse pbp records for game"
REASON_PBP_TEAMS = "nflverse pbp teams disagree with schedule"
REASON_NO_Q1_END = "pbp has no end-of-Q1 row"
REASON_NO_Q2_END = "pbp has no end-of-Q2 row"
REASON_INCONSISTENT = "pbp period score exceeds a later cumulative score"
REASON_PBP_FETCH_FAILED = "nflverse pbp fetch failed for season"
REASON_CONFLICTING_SCHEDULE = "conflicting nflverse schedule rows for game"

ScheduleFetcher = Callable[[int], Sequence[NflverseScheduleRecord]]
PeriodBoxFetcher = Callable[[int], Sequence[PeriodBoxScore]]


@dataclass(frozen=True)
class RealizedOutcomes:
    """Outcomes by canonical game id plus explicit coverage and missingness."""

    source: str
    seasons: tuple[int, ...]
    outcomes: dict[str, GameOutcome]
    kickoffs_utc: dict[str, datetime]
    game_status: dict[str, str]
    schedule_games: int
    final_games: int
    segment_available: dict[str, int]
    segment_missing_reasons: dict[str, dict[str, int]]
    source_errors: tuple[dict[str, object], ...] = ()
    raw_payload_refs: tuple[str, ...] = field(default_factory=tuple)
    # Per-game missingness: {game_id: {segment: reason}} for every segment a game in the
    # schedule could not be scored on. Kept out of ``summary()`` (which has no per-game rows).
    missing_reasons_by_game: dict[str, dict[str, str]] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        """Machine-readable provenance and coverage (no per-game scores)."""
        return {
            "source": self.source,
            "providers": {
                "FG": SCHEDULE_PROVIDER,
                "1H": PBP_PROVIDER,
                "1Q": PBP_PROVIDER,
            },
            "seasons": list(self.seasons),
            "schedule_games": self.schedule_games,
            "final_games": self.final_games,
            "segment_available": dict(self.segment_available),
            "segment_missing_reasons": {
                segment: dict(reasons) for segment, reasons in self.segment_missing_reasons.items()
            },
            "source_errors": [dict(error) for error in self.source_errors],
            "raw_payload_refs": list(self.raw_payload_refs),
            "join": (
                "canonical game_id from the nflverse schedule; pbp boxes join on the "
                "schedule's nflverse provider_event_id with home/away team ids verified"
            ),
            "imputation": "none: missing period scores stay missing",
        }


def nfl_season_for_kickoff(kickoff_utc: datetime) -> int:
    """NFL season of a kickoff: Mar-Dec -> that year, Jan-Feb -> the prior year.

    Evaluated in US Eastern time, the league's schedule timezone, from an aware instant.
    """
    if kickoff_utc.utcoffset() is None:
        raise ValueError("kickoff must be timezone-aware")
    local = kickoff_utc.astimezone(_SEASON_TIMEZONE)
    return local.year if local.month >= 3 else local.year - 1


def seasons_for_leans(leans: Iterable[tuple[str, Mapping[str, Any]]]) -> tuple[int, ...]:
    """Seasons spanned by the leans' aware kickoffs; unparseable kickoffs are skipped."""
    seasons: set[int] = set()
    for _card_date, lean in leans:
        raw = lean.get("kickoff_utc")
        if not isinstance(raw, str):
            continue
        try:
            seasons.add(nfl_season_for_kickoff(parse_utc(raw)))
        except ValueError:
            continue
    return tuple(sorted(seasons))


def _consistent(
    earlier: tuple[int | None, int | None], later: tuple[int | None, int | None]
) -> bool:
    return all(
        first is None or second is None or first <= second
        for first, second in zip(earlier, later, strict=True)
    )


def _schedule_fingerprint(record: NflverseScheduleRecord) -> tuple[object, ...]:
    game = record.game
    return (
        game.status,
        record.home_score,
        record.away_score,
        game.scheduled_start_utc.astimezone(UTC),
        game.home_team_id,
        game.away_team_id,
        record.provider_mapping.provider_event_id,
    )


def build_realized_outcomes(
    schedule_records: Iterable[NflverseScheduleRecord],
    period_boxes: Iterable[PeriodBoxScore],
    *,
    seasons: Sequence[int] = (),
    source_errors: Sequence[Mapping[str, object]] = (),
    pbp_failed_seasons: Iterable[int] = (),
) -> RealizedOutcomes:
    """Combine schedule finals with pbp period scores; never imputes a missing score."""
    boxes_by_id: dict[str, list[PeriodBoxScore]] = {}
    refs: set[str] = set()
    for box in period_boxes:
        boxes_by_id.setdefault(box.provider_game_id, []).append(box)
        if box.raw_payload_ref:
            refs.add(box.raw_payload_ref)
    failed_pbp = set(pbp_failed_seasons)

    outcomes: dict[str, GameOutcome] = {}
    kickoffs: dict[str, datetime] = {}
    status: dict[str, str] = {}
    missing: dict[str, Counter[str]] = {"FG": Counter(), "1H": Counter(), "1Q": Counter()}
    reasons_by_game: dict[str, dict[str, str]] = {}
    # One canonical game can appear on several schedule rows. Identical rows are one game;
    # rows that disagree on status, scores, kickoff or event id leave the game ungraded
    # with an explicit reason rather than letting the last row win.
    rows_by_game: dict[str, list[NflverseScheduleRecord]] = {}
    for record in schedule_records:
        rows_by_game.setdefault(record.game.game_id, []).append(record)
        if record.raw_payload_ref:
            refs.add(record.raw_payload_ref)
    schedule_games = len(rows_by_game)
    final_games = 0
    for game_id, rows in rows_by_game.items():
        if len({_schedule_fingerprint(row) for row in rows}) > 1:
            status[game_id] = "conflicting_schedule_rows"
            for segment in missing:
                missing[segment][REASON_CONFLICTING_SCHEDULE] += 1
                reasons_by_game.setdefault(game_id, {})[segment] = REASON_CONFLICTING_SCHEDULE
            continue
        record = rows[0]
        game = record.game
        kickoffs[game.game_id] = game.scheduled_start_utc.astimezone(UTC)
        is_final = (
            game.status is GameStatus.FINAL
            and record.home_score is not None
            and record.away_score is not None
        )
        status[game.game_id] = (
            "final"
            if is_final
            else "final_without_scores"
            if game.status is GameStatus.FINAL
            else game.status.value
        )
        if not is_final or record.home_score is None or record.away_score is None:
            continue
        final_games += 1
        fg = (record.home_score, record.away_score)

        h1: tuple[int | None, int | None] = (None, None)
        q1: tuple[int | None, int | None] = (None, None)
        candidates = boxes_by_id.get(record.provider_mapping.provider_event_id, [])
        reason_h1: str | None = None
        reason_q1: str | None = None
        if not candidates:
            reason_h1 = reason_q1 = (
                REASON_PBP_FETCH_FAILED if game.season in failed_pbp else REASON_NO_PBP
            )
        elif len(candidates) > 1:
            reason_h1 = reason_q1 = REASON_AMBIGUOUS_PBP
        else:
            box = candidates[0]
            if (box.home_team_id, box.away_team_id) != (game.home_team_id, game.away_team_id):
                reason_h1 = reason_q1 = REASON_PBP_TEAMS
            else:
                h1 = (box.home_score_1h, box.away_score_1h)
                q1 = (box.home_score_1q, box.away_score_1q)
                if None in h1:
                    h1, reason_h1 = (None, None), REASON_NO_Q2_END
                elif not _consistent(h1, fg):
                    h1, reason_h1 = (None, None), REASON_INCONSISTENT
                if None in q1:
                    q1, reason_q1 = (None, None), REASON_NO_Q1_END
                elif not (_consistent(q1, fg) and _consistent(q1, h1)):
                    q1, reason_q1 = (None, None), REASON_INCONSISTENT
        if reason_h1 is not None:
            missing["1H"][reason_h1] += 1
            reasons_by_game.setdefault(game.game_id, {})["1H"] = reason_h1
        if reason_q1 is not None:
            missing["1Q"][reason_q1] += 1
            reasons_by_game.setdefault(game.game_id, {})["1Q"] = reason_q1
        outcomes[game.game_id] = GameOutcome(
            game_id=game.game_id,
            fg_home=fg[0],
            fg_away=fg[1],
            h1_home=h1[0],
            h1_away=h1[1],
            q1_home=q1[0],
            q1_away=q1[1],
        )

    available = {
        "FG": len(outcomes),
        "1H": sum(1 for o in outcomes.values() if o.h1_home is not None),
        "1Q": sum(1 for o in outcomes.values() if o.q1_home is not None),
    }
    return RealizedOutcomes(
        source=OUTCOME_SOURCE,
        seasons=tuple(sorted(set(seasons))),
        outcomes=outcomes,
        kickoffs_utc=kickoffs,
        game_status=status,
        schedule_games=schedule_games,
        final_games=final_games,
        segment_available=available,
        segment_missing_reasons={
            key: dict(sorted(value.items())) for key, value in missing.items()
        },
        source_errors=tuple(dict(error) for error in source_errors),
        raw_payload_refs=tuple(sorted(refs)),
        missing_reasons_by_game=reasons_by_game,
    )


def load_realized_outcomes(
    seasons: Sequence[int],
    *,
    fetch_schedule: ScheduleFetcher,
    fetch_period_boxes: PeriodBoxFetcher,
) -> RealizedOutcomes:
    """Fetch each season's schedule and pbp; a failed fetch is recorded, never filled."""
    records: list[NflverseScheduleRecord] = []
    boxes: list[PeriodBoxScore] = []
    errors: list[dict[str, object]] = []
    pbp_failed: list[int] = []
    for season in sorted(set(seasons)):
        try:
            records.extend(fetch_schedule(season))
        except Exception as error:
            errors.append(
                {
                    "season": season,
                    "provider": SCHEDULE_PROVIDER,
                    "error": f"{type(error).__name__}: {safe_error_text(error)}",
                }
            )
            continue
        try:
            boxes.extend(fetch_period_boxes(season))
        except Exception as error:
            pbp_failed.append(season)
            errors.append(
                {
                    "season": season,
                    "provider": PBP_PROVIDER,
                    "error": f"{type(error).__name__}: {safe_error_text(error)}",
                }
            )
    return build_realized_outcomes(
        records,
        boxes,
        seasons=seasons,
        source_errors=errors,
        pbp_failed_seasons=pbp_failed,
    )


def nflverse_fetchers(data_dir: Path) -> tuple[ScheduleFetcher, PeriodBoxFetcher]:
    """Production nflverse schedule + pbp fetchers; raw payloads persist under data_dir."""
    from gbsv_nfl.providers.nflverse import NflverseSchedules
    from gbsv_nfl.providers.nflverse_pbp import NflversePlayByPlay
    from gbsv_nfl.storage.raw import RawObjectStore

    raw_store = RawObjectStore(data_dir)

    def fetch_schedule(season: int) -> Sequence[NflverseScheduleRecord]:
        return NflverseSchedules(raw_store).fetch(season).records

    def fetch_period_boxes(season: int) -> Sequence[PeriodBoxScore]:
        return NflversePlayByPlay(raw_store).fetch(season)

    return fetch_schedule, fetch_period_boxes


def outcome_join_diagnostics(
    leans: Iterable[tuple[str, Mapping[str, Any]]],
    realized: RealizedOutcomes,
) -> dict[str, object]:
    """How graded leans joined to outcomes; kickoff disagreements are flagged, not dropped.

    The canonical game id is stable across kickoff moves, so a lean whose card kickoff
    differs from the schedule kickoff still joins; the disagreement is reported.
    """
    joined = 0
    unjoined: Counter[str] = Counter()
    mismatched: dict[str, float] = {}
    unparseable_kickoffs = 0
    total = 0
    for _card_date, lean in leans:
        total += 1
        game_id = str(lean.get("game_id"))
        if game_id in realized.outcomes:
            joined += 1
        elif game_id in realized.game_status:
            unjoined[f"game not final in schedule ({realized.game_status[game_id]})"] += 1
        elif realized.source_errors:
            unjoined["game not in fetched schedule (a source fetch failed)"] += 1
        else:
            unjoined["game not in fetched schedule"] += 1
        schedule_kickoff = realized.kickoffs_utc.get(game_id)
        raw = lean.get("kickoff_utc")
        if schedule_kickoff is None:
            continue
        try:
            card_kickoff = parse_utc(str(raw))
        except ValueError:
            unparseable_kickoffs += 1
            continue
        delta = abs((card_kickoff - schedule_kickoff).total_seconds()) / 60.0
        if delta >= 1.0:
            mismatched[game_id] = round(delta, 1)
    return {
        "leans": total,
        "leans_with_outcome": joined,
        "leans_without_outcome": total - joined,
        "unjoined_reasons": dict(sorted(unjoined.items())),
        "kickoff_mismatch_games": dict(sorted(mismatched.items())),
        "unparseable_card_kickoffs": unparseable_kickoffs,
    }
