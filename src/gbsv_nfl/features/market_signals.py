"""Market signal features derived from stored Odds API snapshots.

Proxies betting splits from live scheduled captures and historical backfill.
No additional provider calls; reads only from stored observations with strict
point-in-time enforcement to prevent leakage.

Features per game/market:
- Open->current->close line movement per bookmaker
- Reverse line movement (RLM): movement vs. public-favored side using sharp-vs-square divergence
- Steam detection: >=N books moving same direction within X minutes
- Sharp-vs-square gap: Pinnacle/exchanges/LowVig vs DK/FD/MGM/Caesars, which side moved first
- Key-number crossings: 3,7,10 for spreads; 41,44,47 for totals
- Juice/vig shifts without line change

All features switched off by default behind flag. Exposed for walk-forward backtest evaluation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from gbsv_nfl.canonical.bookmakers import BookClass, book_class
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation

BookTier = Literal["sharp", "square", "reduced_juice", "exchange", "unknown"]

# Key numbers for spread crossings (NFL)
SPREAD_KEY_NUMBERS: frozenset[float] = frozenset({3.0, 7.0, 10.0})

# Key numbers for total crossings (NFL)
TOTAL_KEY_NUMBERS: frozenset[float] = frozenset({41.0, 44.0, 47.0})


@dataclass(frozen=True, slots=True)
class LineMovement:
    """Line movement from open to close for one bookmaker."""

    bookmaker: str
    book_tier: BookTier
    open_line: float | None
    close_line: float | None
    open_timestamp_utc: datetime | None
    close_timestamp_utc: datetime | None
    line_movement: float | None  # close - open (positive = line moved up)
    crossed_key_numbers: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class VigShift:
    """Juice/vig shift without line change for one bookmaker."""

    bookmaker: str
    book_tier: BookTier
    line: float | None
    open_american_price: int | None
    close_american_price: int | None
    open_timestamp_utc: datetime | None
    close_timestamp_utc: datetime | None
    vig_shift_cents: int | None  # close - open in American odds


@dataclass(frozen=True, slots=True)
class SteamMove:
    """Coordinated line movement across multiple bookmakers within short time window."""

    bookmakers: tuple[str, ...]
    direction: Literal["up", "down"]  # Line moved up or down
    magnitude: float  # Average movement across bookmakers
    time_window_minutes: float
    earliest_timestamp_utc: datetime
    latest_timestamp_utc: datetime


@dataclass(frozen=True, slots=True)
class SharpSquareGap:
    """Gap between sharp and square bookmakers at a given timestamp."""

    sharp_line: float | None  # Pinnacle/exchanges/LowVig consensus
    square_line: float | None  # DK/FD/MGM/Caesars consensus
    gap: float | None  # sharp - square (positive = sharp higher)
    sharp_bookmakers: tuple[str, ...]
    square_bookmakers: tuple[str, ...]
    timestamp_utc: datetime
    sharp_moved_first: bool | None  # Did sharp books move before square books?


@dataclass(frozen=True, slots=True)
class ReverseLineMovement:
    """Line movement opposite to public-favored side (sharp-vs-square divergence).
    
    RLM occurs when the line moves toward the side that sharps are betting,
    even though the public is betting the opposite side. Detected using
    sharp-vs-square divergence, not actual betting splits (which we don't have).
    """

    detected: bool
    magnitude: float | None  # How much the line moved against public side
    sharp_side: Literal["home", "away", "over", "under"] | None
    public_side: Literal["home", "away", "over", "under"] | None
    sharp_line: float | None
    square_line: float | None
    line_moved_toward_sharp: bool


@dataclass(frozen=True, slots=True)
class MarketSignals:
    """Complete market signal features for one game/segment/market at a point in time."""

    game_id: str
    segment: str
    market: str
    as_of_utc: datetime  # Feature calculation time (must be < prediction time)
    kickoff_utc: datetime
    
    # Line movements per bookmaker
    line_movements: tuple[LineMovement, ...]
    
    # Vig shifts without line change
    vig_shifts: tuple[VigShift, ...]
    
    # Steam detection
    steam_moves: tuple[SteamMove, ...]
    
    # Sharp-vs-square gap
    sharp_square_gaps: tuple[SharpSquareGap, ...]
    
    # Reverse line movement
    reverse_line_movement: ReverseLineMovement | None
    
    # Summary statistics
    total_bookmakers: int
    sharp_bookmakers_count: int
    square_bookmakers_count: int
    key_number_crossings: int


def extract_market_signals(
    observations: Sequence[OddsObservation],
    *,
    game_id: str,
    segment: Segment,
    market: Market,
    as_of_utc: datetime,
    kickoff_utc: datetime,
    steam_window_minutes: float = 15.0,
    min_steam_bookmakers: int = 3,
) -> MarketSignals:
    """Extract market signal features from stored observations.
    
    Args:
        observations: All stored observations for this game/segment/market
        game_id: Canonical game ID
        segment: Market segment (1Q, 1H, FG)
        market: Market type (spread, total, moneyline, etc.)
        as_of_utc: Feature calculation time (must be < prediction time)
        kickoff_utc: Game kickoff time (for leakage prevention)
        steam_window_minutes: Time window for steam detection
        min_steam_bookmakers: Minimum bookmakers required for steam move
        
    Returns:
        MarketSignals with all derived features
        
    Raises:
        ValueError: If as_of_utc >= kickoff_utc (leakage prevention)
    """
    if as_of_utc >= kickoff_utc:
        raise ValueError(
            f"Leakage: as_of_utc ({as_of_utc}) must be < kickoff_utc ({kickoff_utc})"
        )
    
    # Filter to pre-as_of observations for this cell
    cell_obs = [
        obs for obs in observations
        if obs.game_id == game_id
        and obs.segment is segment
        and obs.market is market
        and obs.provider_timestamp_utc <= as_of_utc
    ]
    
    if not cell_obs:
        return _empty_signals(game_id, segment, market, as_of_utc, kickoff_utc)
    
    # Group by bookmaker+side (observations are per-side for spreads/totals/moneylines)
    by_bookmaker: dict[str, list[OddsObservation]] = {}
    for obs in cell_obs:
        by_bookmaker.setdefault(obs.bookmaker, []).append(obs)
    
    # Sort each bookmaker's observations by timestamp
    for bookmaker in by_bookmaker:
        by_bookmaker[bookmaker].sort(key=lambda obs: obs.provider_timestamp_utc)
    
    # Extract line movements
    line_movements = _extract_line_movements(by_bookmaker, market)
    
    # Extract vig shifts
    vig_shifts = _extract_vig_shifts(by_bookmaker, market)
    
    # Detect steam moves
    steam_moves = _detect_steam(
        by_bookmaker, market, steam_window_minutes, min_steam_bookmakers
    )
    
    # Calculate sharp-vs-square gaps
    sharp_square_gaps = _calculate_sharp_square_gaps(by_bookmaker, market)
    
    # Detect reverse line movement
    rlm = _detect_reverse_line_movement(by_bookmaker, market)
    
    # Count bookmakers by tier
    sharp_count = sum(
        1 for bookmaker in by_bookmaker
        if book_class(bookmaker) in {BookClass.SHARP, BookClass.EXCHANGE}
    )
    square_count = sum(
        1 for bookmaker in by_bookmaker if book_class(bookmaker) is BookClass.SQUARE
    )
    
    # Count key number crossings
    key_crossings = sum(len(lm.crossed_key_numbers) for lm in line_movements)
    
    return MarketSignals(
        game_id=game_id,
        segment=segment.value,
        market=market.value,
        as_of_utc=as_of_utc,
        kickoff_utc=kickoff_utc,
        line_movements=line_movements,
        vig_shifts=vig_shifts,
        steam_moves=steam_moves,
        sharp_square_gaps=sharp_square_gaps,
        reverse_line_movement=rlm,
        total_bookmakers=len(by_bookmaker),
        sharp_bookmakers_count=sharp_count,
        square_bookmakers_count=square_count,
        key_number_crossings=key_crossings,
    )


def _extract_line_movements(
    by_bookmaker: dict[str, list[OddsObservation]],
    market: Market,
) -> tuple[LineMovement, ...]:
    """Extract open->close line movements per bookmaker."""
    movements: list[LineMovement] = []
    key_numbers = SPREAD_KEY_NUMBERS if market is Market.SPREAD else TOTAL_KEY_NUMBERS
    
    for bookmaker, obs_list in by_bookmaker.items():
        if not obs_list:
            continue
        
        if market is Market.MONEYLINE:
            # Moneyline has no line, skip
            continue
        
        open_obs = obs_list[0]
        close_obs = obs_list[-1]
        
        open_line = open_obs.line
        close_line = close_obs.line
        
        if open_line is None or close_line is None:
            continue
        
        movement = close_line - open_line
        
        # Detect key number crossings using absolute values for spreads
        crossed = []
        if market in {Market.SPREAD, Market.TOTAL}:
            for key_num in key_numbers:
                # For spreads, use absolute value to handle negative lines
                if market is Market.SPREAD:
                    abs_open = abs(open_line)
                    abs_close = abs(close_line)
                    # Check if we crossed the key number in either direction
                    if (abs_open < key_num <= abs_close) or (abs_close <= key_num < abs_open):
                        crossed.append(key_num)
                else:
                    # For totals, use direct values
                    if (open_line < key_num <= close_line) or (close_line <= key_num < open_line):
                        crossed.append(key_num)
        
        tier = _classify_book_tier(bookmaker)
        
        movements.append(
            LineMovement(
                bookmaker=bookmaker,
                book_tier=tier,
                open_line=open_line,
                close_line=close_line,
                open_timestamp_utc=open_obs.provider_timestamp_utc,
                close_timestamp_utc=close_obs.provider_timestamp_utc,
                line_movement=movement,
                crossed_key_numbers=tuple(crossed),
            )
        )
    
    return tuple(movements)


def _extract_vig_shifts(
    by_bookmaker: dict[str, list[OddsObservation]],
    market: Market,
) -> tuple[VigShift, ...]:
    """Extract juice/vig shifts without line change."""
    shifts: list[VigShift] = []
    
    for bookmaker, obs_list in by_bookmaker.items():
        if len(obs_list) < 2:
            continue
        
        # Group by line value
        by_line: dict[float | None, list[OddsObservation]] = {}
        for obs in obs_list:
            by_line.setdefault(obs.line, []).append(obs)
        
        # For each line, check if price changed
        for line, line_obs in by_line.items():
            if len(line_obs) < 2:
                continue
            
            line_obs.sort(key=lambda obs: obs.provider_timestamp_utc)
            open_obs = line_obs[0]
            close_obs = line_obs[-1]
            
            open_price = open_obs.american_price
            close_price = close_obs.american_price
            
            if open_price is None or close_price is None:
                continue
            
            if open_price == close_price:
                continue  # No shift
            
            tier = _classify_book_tier(bookmaker)
            
            shifts.append(
                VigShift(
                    bookmaker=bookmaker,
                    book_tier=tier,
                    line=line,
                    open_american_price=open_price,
                    close_american_price=close_price,
                    open_timestamp_utc=open_obs.provider_timestamp_utc,
                    close_timestamp_utc=close_obs.provider_timestamp_utc,
                    vig_shift_cents=close_price - open_price,
                )
            )
    
    return tuple(shifts)


def _detect_steam(
    by_bookmaker: dict[str, list[OddsObservation]],
    market: Market,
    window_minutes: float,
    min_bookmakers: int,
) -> tuple[SteamMove, ...]:
    """Detect coordinated line movements (steam) across bookmakers."""
    if market is Market.MONEYLINE:
        return ()  # Steam detection requires line movements
    
    steam_moves: list[SteamMove] = []
    
    # Collect all line change events
    events: list[tuple[datetime, str, float, float]] = []  # (time, bookmaker, old_line, new_line)
    
    for bookmaker, obs_list in by_bookmaker.items():
        if len(obs_list) < 2:
            continue
        
        for i in range(1, len(obs_list)):
            prev_obs = obs_list[i - 1]
            curr_obs = obs_list[i]
            
            if (
                prev_obs.line is not None
                and curr_obs.line is not None
                and prev_obs.line != curr_obs.line
            ):
                events.append(
                    (
                        curr_obs.provider_timestamp_utc,
                        bookmaker,
                        prev_obs.line,
                        curr_obs.line,
                    )
                )
    
    if not events:
        return ()
    
    events.sort(key=lambda e: e[0])
    
    # Sliding window to detect coordinated moves
    window = timedelta(minutes=window_minutes)
    
    for _i, (time, _, _, _) in enumerate(events):
        # Collect events within window
        window_events = [
            (t, bm, old, new)
            for t, bm, old, new in events
            if time <= t <= time + window
        ]
        
        if len(window_events) < min_bookmakers:
            continue
        
        # Check if moves are coordinated (same direction)
        up_moves = [(bm, new - old) for _, bm, old, new in window_events if new > old]
        down_moves = [(bm, old - new) for _, bm, old, new in window_events if new < old]
        
        if len(up_moves) >= min_bookmakers:
            bookmakers = tuple(bm for bm, _ in up_moves)
            magnitude = sum(mag for _, mag in up_moves) / len(up_moves)
            steam_moves.append(
                SteamMove(
                    bookmakers=bookmakers,
                    direction="up",
                    magnitude=magnitude,
                    time_window_minutes=window_minutes,
                    earliest_timestamp_utc=time,
                    latest_timestamp_utc=window_events[-1][0],
                )
            )
        
        if len(down_moves) >= min_bookmakers:
            bookmakers = tuple(bm for bm, _ in down_moves)
            magnitude = sum(mag for _, mag in down_moves) / len(down_moves)
            steam_moves.append(
                SteamMove(
                    bookmakers=bookmakers,
                    direction="down",
                    magnitude=magnitude,
                    time_window_minutes=window_minutes,
                    earliest_timestamp_utc=time,
                    latest_timestamp_utc=window_events[-1][0],
                )
            )
    
    # Deduplicate overlapping steam moves
    unique_steams: list[SteamMove] = []
    for steam in steam_moves:
        if not any(
            s.bookmakers == steam.bookmakers
            and s.direction == steam.direction
            and abs((s.earliest_timestamp_utc - steam.earliest_timestamp_utc).total_seconds()) < 60
            for s in unique_steams
        ):
            unique_steams.append(steam)
    
    return tuple(unique_steams)


def _calculate_sharp_square_gaps(
    by_bookmaker: dict[str, list[OddsObservation]],
    market: Market,
) -> tuple[SharpSquareGap, ...]:
    """Calculate gap between sharp and square bookmakers over time."""
    if market is Market.MONEYLINE:
        return ()  # Gap calculation requires line comparison
    
    # Collect all unique timestamps where any bookmaker has an observation
    all_timestamps: set[datetime] = set()
    for obs_list in by_bookmaker.values():
        all_timestamps.update(obs.provider_timestamp_utc for obs in obs_list)
    
    gaps: list[SharpSquareGap] = []
    
    for timestamp in sorted(all_timestamps):
        sharp_lines: list[tuple[str, float]] = []
        square_lines: list[tuple[str, float]] = []
        
        for bookmaker, obs_list in by_bookmaker.items():
            # Find the most recent observation at or before this timestamp
            relevant_obs = [
                obs for obs in obs_list
                if obs.provider_timestamp_utc <= timestamp
            ]
            if not relevant_obs:
                continue
            
            latest_obs = max(relevant_obs, key=lambda obs: obs.provider_timestamp_utc)
            if latest_obs.line is None:
                continue
            
            tier = book_class(bookmaker)
            if tier in {BookClass.SHARP, BookClass.EXCHANGE, BookClass.REDUCED_JUICE}:
                sharp_lines.append((bookmaker, latest_obs.line))
            elif tier is BookClass.SQUARE:
                square_lines.append((bookmaker, latest_obs.line))
        
        if not sharp_lines or not square_lines:
            continue
        
        sharp_avg = sum(line for _, line in sharp_lines) / len(sharp_lines)
        square_avg = sum(line for _, line in square_lines) / len(square_lines)
        gap = sharp_avg - square_avg
        
        # Skip gaps where there's no difference (gap ≈ 0)
        if abs(gap) < 0.01:
            continue
        
        # Determine which side moved first (sharp or square)
        # Check for the earliest LINE CHANGE, not first observation
        sharp_moved_first = None
        if len(sharp_lines) > 0 and len(square_lines) > 0:
            # Find earliest line change for sharp books
            sharp_change_times: list[datetime] = []
            for bookmaker in [bm for bm, _ in sharp_lines]:
                if bookmaker in by_bookmaker and len(by_bookmaker[bookmaker]) > 1:
                    obs_list = by_bookmaker[bookmaker]
                    for i in range(1, len(obs_list)):
                        if obs_list[i].line != obs_list[i-1].line:
                            sharp_change_times.append(obs_list[i].provider_timestamp_utc)
                            break
            
            # Find earliest line change for square books
            square_change_times: list[datetime] = []
            for bookmaker in [bm for bm, _ in square_lines]:
                if bookmaker in by_bookmaker and len(by_bookmaker[bookmaker]) > 1:
                    obs_list = by_bookmaker[bookmaker]
                    for i in range(1, len(obs_list)):
                        if obs_list[i].line != obs_list[i-1].line:
                            square_change_times.append(obs_list[i].provider_timestamp_utc)
                            break
            
            if sharp_change_times and square_change_times:
                sharp_moved_first = min(sharp_change_times) < min(square_change_times)
            elif sharp_change_times and not square_change_times:
                sharp_moved_first = True
            elif square_change_times and not sharp_change_times:
                sharp_moved_first = False
        
        gaps.append(
            SharpSquareGap(
                sharp_line=sharp_avg,
                square_line=square_avg,
                gap=gap,
                sharp_bookmakers=tuple(bm for bm, _ in sharp_lines),
                square_bookmakers=tuple(bm for bm, _ in square_lines),
                timestamp_utc=timestamp,
                sharp_moved_first=sharp_moved_first,
            )
        )
    
    return tuple(gaps)


def _detect_reverse_line_movement(
    by_bookmaker: dict[str, list[OddsObservation]],
    market: Market,
) -> ReverseLineMovement | None:
    """Detect reverse line movement using sharp-vs-square divergence.
    
    RLM occurs when the line moves toward the side that sharps are betting,
    even though the public (square books) is betting the opposite side.
    
    We detect this by comparing sharp book lines vs square book lines:
    - If sharp books have a lower line than square books, sharps favor under/away
    - If square books have a higher line than sharp books, public favors over/home
    - If the line is moving toward sharp side despite public favoring opposite, that's RLM
    """
    if market is Market.MONEYLINE:
        return None  # RLM detection requires line comparison
    
    sharp_books = [
        (bookmaker, obs_list)
        for bookmaker, obs_list in by_bookmaker.items()
        if book_class(bookmaker) in {BookClass.SHARP, BookClass.EXCHANGE}
    ]
    square_books = [
        (bookmaker, obs_list)
        for bookmaker, obs_list in by_bookmaker.items()
        if book_class(bookmaker) is BookClass.SQUARE
    ]
    
    if not sharp_books or not square_books:
        return None
    
    # Get latest lines from sharp and square books
    sharp_lines = [
        obs_list[-1].line
        for _, obs_list in sharp_books
        if obs_list and obs_list[-1].line is not None
    ]
    square_lines = [
        obs_list[-1].line
        for _, obs_list in square_books
        if obs_list and obs_list[-1].line is not None
    ]
    
    if not sharp_lines or not square_lines:
        return None
    
    sharp_avg = sum(sharp_lines) / len(sharp_lines)
    square_avg = sum(square_lines) / len(square_lines)
    
    # Get opening lines
    sharp_open_lines = [
        obs_list[0].line
        for _, obs_list in sharp_books
        if obs_list and obs_list[0].line is not None
    ]
    square_open_lines = [
        obs_list[0].line
        for _, obs_list in square_books
        if obs_list and obs_list[0].line is not None
    ]
    
    if not sharp_open_lines or not square_open_lines:
        return None
    
    sharp_open_avg = sum(sharp_open_lines) / len(sharp_open_lines)
    square_open_avg = sum(square_open_lines) / len(square_open_lines)
    
    # Determine movement
    sharp_movement = sharp_avg - sharp_open_avg
    square_movement = square_avg - square_open_avg
    
    # RLM: Sharp and square moving in opposite directions,
    # or sharp moving despite square staying put
    rlm_detected = (
        (sharp_movement > 0 and square_movement < 0)
        or (sharp_movement < 0 and square_movement > 0)
        or (abs(sharp_movement) > 0.5 and abs(square_movement) < 0.1)
    )
    
    if not rlm_detected:
        return ReverseLineMovement(
            detected=False,
            magnitude=None,
            sharp_side=None,
            public_side=None,
            sharp_line=sharp_avg,
            square_line=square_avg,
            line_moved_toward_sharp=False,
        )
    
    # Determine sides
    if market is Market.SPREAD:
        sharp_side: Literal["home", "away", "over", "under"] = (
            "away" if sharp_avg < square_avg else "home"
        )
        public_side: Literal["home", "away", "over", "under"] = (
            "home" if sharp_avg < square_avg else "away"
        )
    else:  # TOTAL
        sharp_side = "under" if sharp_avg < square_avg else "over"
        public_side = "over" if sharp_avg < square_avg else "under"
    
    magnitude = abs(sharp_avg - square_avg)
    line_moved_toward_sharp = abs(sharp_movement) > abs(square_movement)
    
    return ReverseLineMovement(
        detected=True,
        magnitude=magnitude,
        sharp_side=sharp_side,
        public_side=public_side,
        sharp_line=sharp_avg,
        square_line=square_avg,
        line_moved_toward_sharp=line_moved_toward_sharp,
    )


def _classify_book_tier(bookmaker: str) -> BookTier:
    """Classify bookmaker into tier for market signal features."""
    tier = book_class(bookmaker)
    if tier is BookClass.SHARP:
        return "sharp"
    if tier is BookClass.SQUARE:
        return "square"
    if tier is BookClass.REDUCED_JUICE:
        return "reduced_juice"
    if tier is BookClass.EXCHANGE:
        return "exchange"
    return "unknown"


def _empty_signals(
    game_id: str,
    segment: Segment,
    market: Market,
    as_of_utc: datetime,
    kickoff_utc: datetime,
) -> MarketSignals:
    """Return empty market signals when no observations available."""
    return MarketSignals(
        game_id=game_id,
        segment=segment.value,
        market=market.value,
        as_of_utc=as_of_utc,
        kickoff_utc=kickoff_utc,
        line_movements=(),
        vig_shifts=(),
        steam_moves=(),
        sharp_square_gaps=(),
        reverse_line_movement=None,
        total_bookmakers=0,
        sharp_bookmakers_count=0,
        square_bookmakers_count=0,
        key_number_crossings=0,
    )
