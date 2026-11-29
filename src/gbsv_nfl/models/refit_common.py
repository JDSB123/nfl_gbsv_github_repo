"""Shared inputs, validation and publishing for the in-repo coefficient fitters.

Used by ``segment_score_refit``, ``segment_params_refit``, ``segment_calibration_refit`` and
``qb_adjust_refit`` (see docs/evaluation/segment_qb_refit_2026-11-29/REPORT.md).

* Segment outcomes (1Q/1H/FG points per team) come from nflverse play-by-play through the
  production aggregator ``segment_scores.aggregate_segment_pbp``. They are labels only: no fitter
  feeds a game's own segment scores into that game's inputs.
* ``segment_outcomes`` refuses inputs that do not line up: every completed schedule game must have
  exactly one pbp row per team, the pbp final score must equal the schedule's final score, the pbp
  date must equal the schedule date, and the pbp must not hold extra completed games.
* ``publish_dir`` writes every artifact to a staging directory and swaps it into place, so an
  interrupted run never leaves a mix of old and new files.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gbsv_nfl.models.segment_scores import VARS, TeamGameRow, aggregate_segment_pbp
from gbsv_nfl.providers.nflverse_pbp_efficiency import _team

GAME_TYPES: tuple[str, ...] = ("REG", "WC", "DIV", "CON", "SB")
# segment label -> position of "<seg>_for" in a TeamGameRow (date, game_id, team, *VARS)
SEGMENT_FOR_INDEX: dict[str, int] = {
    "q1": 3 + VARS.index("q1_for"),
    "h1": 3 + VARS.index("h1_for"),
    "fg": 3 + VARS.index("fg_for"),
}
OUTCOME_COLUMNS: tuple[str, ...] = tuple(
    f"{seg}_{side}" for seg in ("q1", "h1", "fg") for side in ("h", "a")
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def publish_dir(
    out: Path, artifacts: Mapping[str, object], copies: Mapping[str, Path] | None = None
) -> None:
    """Write JSON ``artifacts`` (and copied files) to a staging dir, then swap it in as ``out``."""
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        for name, body in artifacts.items():
            text = json.dumps(body, indent=2, sort_keys=False, allow_nan=False) + "\n"
            (stage / name).write_text(text, encoding="utf-8")
        for name, src in (copies or {}).items():
            shutil.copyfile(src, stage / name)
        old = None
        if out.exists():
            old = out.with_name(f".{out.name}.old.{os.getpid()}")
            os.replace(out, old)
        try:
            os.replace(stage, out)
        except BaseException:
            if old is not None:  # put the previous artifacts back where readers expect them
                os.replace(old, out)
            raise
        if old is not None:
            shutil.rmtree(old)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def _aggregate_file(path: str) -> list[TeamGameRow]:
    with open(path, "rb") as fh:
        return aggregate_segment_pbp(fh.read())


def load_segment_rows(paths: Mapping[int, Path], workers: int = 1) -> dict[int, list[TeamGameRow]]:
    """Season -> team-game segment rows from nflverse pbp files (production aggregator)."""
    seasons = sorted(paths)
    names = [str(paths[s]) for s in seasons]
    if workers > 1 and len(names) > 1:
        with ProcessPoolExecutor(min(workers, len(names))) as pool:
            parts = list(pool.map(_aggregate_file, names))
    else:
        parts = [_aggregate_file(n) for n in names]
    out: dict[int, list[TeamGameRow]] = {}
    for season, rows in zip(seasons, parts, strict=True):
        wrong = sorted({str(r[1]) for r in rows if not str(r[1]).startswith(f"{season}_")})
        if wrong:
            raise ValueError(f"pbp file for {season} holds other seasons' games: {wrong[:3]}")
        out[season] = rows
    return out


def load_replay(bt: Path, mode: str, seasons: Sequence[int]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Concatenate ``bt_<mode>_<season>.csv`` replay tables; returns (table, {file: sha256}).

    Refuses missing seasons, rows off the joint path, or rows from another replay mode.
    """
    paths = [bt / f"bt_{mode}_{season}.csv" for season in seasons]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise ValueError(f"missing replay tables: {missing}")
    table = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    ids = table["model_id"]
    blank = ids.isna() | (ids.astype(str).str.strip() == "")
    if blank.any():
        raise ValueError(
            f"replay rows are not all on the joint path: {int(blank.sum())} rows have no model_id"
        )
    model_ids = sorted(str(m) for m in ids.unique())
    if model_ids != ["stats_ensemble_v5_joint"]:
        raise ValueError(f"replay rows are not all on the joint path: {model_ids}")
    if set(table["mode"]) != {mode}:
        raise ValueError(f"replay rows are not all mode {mode}: {sorted(set(table['mode']))}")
    return table, {p.name: sha256_file(p) for p in paths}


def completed_games(games: pd.DataFrame, seasons: Iterable[int]) -> pd.DataFrame:
    """Completed REG/POST schedule games of ``seasons`` (nflverse games.csv)."""
    keep = (
        games["game_type"].isin(GAME_TYPES)
        & games["result"].notna()
        & games["season"].isin(list(seasons))
    )
    return games.loc[keep].copy()


def segment_outcomes(
    rows: Iterable[TeamGameRow],
    games: pd.DataFrame,
    seasons: Sequence[int],
    *,
    allow_extra_pbp: Sequence[int] = (),
) -> pd.DataFrame:
    """One row per completed game: q1/h1/fg points for home (``_h``) and away (``_a``).

    Raises unless every completed game of ``seasons`` has exactly one pbp row per team, with the
    schedule's date and final score. pbp games missing from the completed schedule are an error,
    except in ``allow_extra_pbp`` seasons (an in-progress season whose pbp may be newer than the
    schedule snapshot); those are dropped and counted in ``attrs["dropped_extra_pbp"]``.
    """
    by_key: dict[tuple[str, str], TeamGameRow] = {}
    pbp_games: dict[int, set[str]] = {}
    for r in rows:
        key = (str(r[1]), str(r[2]))
        if key in by_key:
            raise ValueError(f"pbp has more than one row for game {key[0]} team {key[1]}")
        by_key[key] = r
        pbp_games.setdefault(int(key[0][:4]), set()).add(key[0])
    done = completed_games(games, seasons)
    dup = done["game_id"][done["game_id"].duplicated()]
    if not dup.empty:
        raise ValueError(f"schedule repeats game_id: {sorted(set(dup))[:3]}")
    records: list[dict[str, Any]] = []
    problems: list[str] = []
    for g in done.itertuples(index=False):
        gid = str(g.game_id)
        home, away = _team(str(g.home_team)), _team(str(g.away_team))
        rh, ra = by_key.get((gid, home)), by_key.get((gid, away))
        if rh is None or ra is None:
            problems.append(f"{gid}: no pbp row for {home if rh is None else away}")
            continue
        if str(rh[0]) != str(g.gameday) or str(ra[0]) != str(g.gameday):
            problems.append(f"{gid}: pbp date {rh[0]} != schedule {g.gameday}")
        fg = SEGMENT_FOR_INDEX["fg"]
        if float(rh[fg]) != float(g.home_score) or float(ra[fg]) != float(g.away_score):
            problems.append(f"{gid}: pbp final {rh[fg]}-{ra[fg]} != {g.home_score}-{g.away_score}")
        rec: dict[str, Any] = {
            "game_id": gid,
            "season": int(g.season),
            "gameday": str(g.gameday),
            "home": home,
            "away": away,
        }
        for seg, idx in SEGMENT_FOR_INDEX.items():
            rec[f"{seg}_h"], rec[f"{seg}_a"] = float(rh[idx]), float(ra[idx])
        records.append(rec)
    want = set(done["game_id"].astype(str))
    dropped = 0
    for season in seasons:
        extra = pbp_games.get(int(season), set()) - want
        if extra and int(season) in allow_extra_pbp:
            dropped += len(extra)
        elif extra:
            problems.append(f"season {season}: pbp games not completed in schedule {sorted(extra)}")
    if problems:
        raise ValueError(f"{len(problems)} pbp/schedule mismatches: {problems[:5]}")
    out = pd.DataFrame.from_records(records)
    out.attrs["dropped_extra_pbp"] = dropped
    return out


def season_counts(frame: pd.DataFrame) -> dict[int, int]:
    return {int(k): int(v) for k, v in frame.groupby("season").size().items()}


def normal_cdf(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    erf = np.vectorize(math.erf, otypes=[float])
    out: np.ndarray[Any, Any] = 0.5 * (1.0 + erf(np.asarray(x, dtype=float) / math.sqrt(2.0)))
    return out


def discrete_normal_nll(actual: Any, mu: Any, sigma: float) -> float:
    """Mean -log P(round(N(mu, sigma)) == actual) for integer outcomes (continuity +-0.5)."""
    a = np.asarray(actual, dtype=float)
    m = np.asarray(mu, dtype=float)
    mass = normal_cdf((a + 0.5 - m) / sigma) - normal_cdf((a - 0.5 - m) / sigma)
    return float(-np.mean(np.log(np.clip(mass, 1e-12, 1.0))))


def logit(p: Any) -> np.ndarray[Any, Any]:
    q = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    out: np.ndarray[Any, Any] = np.log(q / (1 - q))
    return out


def sigmoid(z: Any) -> np.ndarray[Any, Any]:
    out: np.ndarray[Any, Any] = 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))
    return out


def log_loss(prob: Any, won: Any) -> float:
    p = np.clip(np.asarray(prob, dtype=float), 1e-12, 1 - 1e-12)
    y = np.asarray(won, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(prob: Any, won: Any) -> float:
    return float(np.mean((np.asarray(prob, dtype=float) - np.asarray(won, dtype=float)) ** 2))


def fit_logistic(x: Any, y: Any, *, min_slope: float | None = 0.0) -> tuple[float, float]:
    """Unpenalized ``P(y) = sigmoid(a * x + b)`` by Newton's method.

    With ``min_slope`` set, a slope below it is clamped and the intercept refit at that slope
    (the SEGMENT_CALIBRATION convention: slopes are clamped >= 0).
    """
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    if len(xs) < 2 or len(set(ys.tolist())) < 2:
        raise ValueError("logistic fit needs at least two rows with both outcomes")
    design = np.column_stack([xs, np.ones_like(xs)])
    beta = np.zeros(2)
    for _ in range(100):
        p = sigmoid(design @ beta)
        grad = design.T @ (ys - p)
        hess = (design * (p * (1 - p))[:, None]).T @ design
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-12:
            break
    a, b = float(beta[0]), float(beta[1])
    if min_slope is not None and a < min_slope:
        a = float(min_slope)
        b = 0.0
        for _ in range(100):
            p = sigmoid(a * xs + b)
            step_b = float(np.sum(ys - p) / np.sum(p * (1 - p)))
            b += step_b
            if abs(step_b) < 1e-12:
                break
    return a, b
