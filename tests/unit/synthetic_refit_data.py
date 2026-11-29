"""SYNTHETIC TEST-ONLY data for the scheduled refit job (never production inputs).

Builds a small, internally consistent league (8 teams, seasons 2015-2022) in the shapes the
refit reads: an nflverse-like ``games`` table, a ``pregame`` replay table (the columns
``pit_replay`` records) and pbp team-game segment rows (``segment_scores.TeamGameRow``). Every
number is drawn from a seeded RNG; nothing here resembles real NFL results.
"""

from __future__ import annotations

import dataclasses
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from gbsv_nfl.models import coefficient_registry as reg
from gbsv_nfl.models import joint_refit, refit_job
from gbsv_nfl.models.segment_scores import VARS

TEAMS = ("ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE")
SEASONS = tuple(range(2015, 2023))
WEEKS = 36
CUTOFF = (2022, 20)
TEST_PROTOCOL = refit_job.RefitProtocol(
    holdout_seasons=2,
    first_train_season=2016,
    first_feature_season=2015,
    segment_alphas=(10.0, 100.0),
    segment_halflives=(4.0, 6.0),
)


def _american(p: float) -> float:
    p = min(max(p, 0.05), 0.95)
    return -100.0 * p / (1 - p) if p >= 0.5 else 100.0 * (1 - p) / p


def build(
    seed: int = 7, holdout_seed: int | None = None, cutoff_week: int = CUTOFF[1]
) -> refit_job.RefitInputs:
    """SYNTHETIC inputs. ``holdout_seed`` redraws only the 2021-22 final scores (leakage test)."""
    cutoff = (CUTOFF[0], cutoff_week)
    rng = np.random.default_rng(seed)
    strength = dict(zip(TEAMS, rng.normal(0, 3.0, len(TEAMS)), strict=True))
    games: list[dict[str, Any]] = []
    seg_rows: list[tuple[Any, ...]] = []
    replay: list[dict[str, Any]] = []
    features = sorted(
        set(reg.baseline_set().groups.joint.enet_coefs)
        | set(joint_refit.TOTAL_INPUTS)
        | {"epa_m", "sr_m", "qb_epa_d", "inj_d", "cont_d"}
    )
    for season in SEASONS:
        hrng = (
            np.random.default_rng(holdout_seed * 1000 + season)
            if holdout_seed is not None and season >= 2021
            else rng
        )
        for week in range(1, WEEKS + 1):
            order = list(rng.permutation(TEAMS))
            day = (date(season, 1, 1) + timedelta(days=7 * week)).isoformat()
            for i in range(0, len(order), 2):
                home, away = str(order[i]), str(order[i + 1])
                gid = f"{season}_{week:02d}_{away}_{home}"
                # injury differential (SYNTHETIC): own absences lower a team's margin, so the
                # fitted base penalty keeps the served residual's absence-sign invariant.
                inj = float(rng.normal(0, 0.6))
                skill_margin = strength[home] - strength[away] + 1.5
                true_margin = skill_margin - 2.5 * inj
                completed = season < cutoff[0] or week <= cutoff[1] + 3
                rec: dict[str, Any] = {
                    "game_id": gid,
                    "season": season,
                    "week": week,
                    "game_type": "REG",
                    "home_team": home,
                    "away_team": away,
                    "gameday": day,
                    "spread_line": round(true_margin + rng.normal(0, 1.0)) + 0.5,
                    "total_line": round(44 + rng.normal(0, 2.0)) + 0.5,
                }
                p_home = 1 / (1 + np.exp(-true_margin / 6.0))
                rec["home_moneyline"] = _american(p_home + 0.02)
                rec["away_moneyline"] = _american(1 - p_home + 0.02)
                rec["home_spread_odds"], rec["away_spread_odds"] = -110.0, -110.0
                rec["over_odds"], rec["under_odds"] = -108.0, -112.0
                parts = {}
                for side, mu in (("h", 11.5 + true_margin / 2), ("a", 11.5 - true_margin / 2)):
                    q1 = int(hrng.poisson(max(mu * 0.19, 0.5)))
                    h1 = q1 + int(hrng.poisson(max(mu * 0.30, 0.5)))
                    fg = h1 + int(hrng.poisson(max(mu * 0.50, 0.5)))
                    parts[side] = (q1, h1, fg)
                if completed:
                    hs, as_ = parts["h"][2], parts["a"][2]
                    rec.update(home_score=hs, away_score=as_, result=hs - as_, total=hs + as_)
                else:
                    rec.update(home_score=np.nan, away_score=np.nan, result=np.nan, total=np.nan)
                games.append(rec)
                if not completed:
                    continue
                for team, mine, theirs in ((home, "h", "a"), (away, "a", "h")):
                    q1, h1, fg = parts[mine]
                    oq1, oh1, ofg = parts[theirs]
                    noise = rng.normal(0, 1, 9)
                    values = {
                        "q1_for": q1,
                        "q1_ag": oq1,
                        "h1_for": h1,
                        "h1_ag": oh1,
                        "fg_for": fg,
                        "fg_ag": ofg,
                        "od_for": 2.1 + 0.8 * noise[0],
                        "od_ag": 2.1 + 0.8 * noise[1],
                        "plays": 31 + 2 * noise[2],
                        "q1plays": 14 + noise[3],
                        "passr": 0.61 + 0.04 * noise[4],
                        "epa": 0.03 * strength[team] / 3 + 0.1 * noise[5],
                        "dEpa": 0.1 * noise[6],
                        "succ": 0.43 + 0.04 * noise[7],
                        "opp_plays": 31 + 2 * noise[8],
                    }
                    seg_rows.append((day, gid, team, *(float(values[v]) for v in VARS)))
                if season < 2016:
                    continue
                row: dict[str, Any] = {
                    "game_id": gid,
                    "season": season,
                    "week": week,
                    "mode": "pregame",
                    "model_id": "stats_ensemble_v5_joint",
                    "elo_c": skill_margin + rng.normal(0, 3),
                    "massey_c": skill_margin + rng.normal(0, 3),
                    "od_m_c": skill_margin + rng.normal(0, 3),
                    "po_m_c": skill_margin + rng.normal(0, 3),
                    "qbadj_qb_value_diff": rng.normal(0, 0.05),
                    "qbadj_qb_value_sum": rng.normal(-0.05, 0.05),
                    "qbadj_backup_sum": float(rng.random() < 0.1),
                    # board downstream stages (QB/injury and red-zone residuals), SYNTHETIC
                    "residual_margin_adj": round(float(rng.normal(0, 0.4)), 3),
                    "rz_total_adj": round(float(rng.normal(0, 0.3)), 3),
                }
                for name in features:
                    row[f"f_{name}"] = rng.normal(0, 0.05)
                row["f_sr_d"] = skill_margin / 100 + rng.normal(0, 0.02)
                row["f_inj_d"] = inj
                row["f_epa_d"] = skill_margin / 50 + rng.normal(0, 0.05)
                replay.append(row)
    frame = pd.DataFrame(replay)
    base = reg.baseline_set().groups
    margin, total = refit_job.project(frame, base.joint, base.qb_adjust)
    frame["qbadj_margin"], frame["qbadj_total"] = margin, total
    frame["pred_margin"], frame["pred_total"] = margin, total
    j = base.joint
    v4 = np.full(len(frame), j.v4["intercept"])
    for name, col in joint_refit.V4_INPUTS.items():
        v4 = v4 + j.v4[name] * frame[col].to_numpy(dtype=float)
    frame["v4"] = v4
    frame["stacked"] = margin
    frame["v3_total"] = total
    frame["served_margin"], frame["served_total"] = refit_job.served_projection(
        frame, base.joint, base.qb_adjust
    )
    return refit_job.RefitInputs(
        games=pd.DataFrame(games),
        replay=frame,
        segment_rows=seg_rows,
        cutoff=cutoff,
        digests={"synthetic": True, "seed": seed},
    )


def replace_replay(inputs: refit_job.RefitInputs, replay: pd.DataFrame) -> refit_job.RefitInputs:
    """The same SYNTHETIC inputs with another replay table."""
    return dataclasses.replace(inputs, replay=replay)


class FakeBlobStore:
    """SYNTHETIC TEST-ONLY in-memory blob container with ETag semantics (Azure-like errors)."""

    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.etags: dict[str, str] = {}
        self.reads: list[str] = []
        self.fail_reads: Exception | None = None
        self._n = 0

    def _tag(self, name: str) -> None:
        self._n += 1
        self.etags[name] = f"etag-{self._n}"

    def download_blob(self, name: str) -> bytes | None:
        self.reads.append(name)
        if self.fail_reads is not None:
            raise self.fail_reads
        return self.blobs.get(name)

    def download_blob_with_etag(self, name: str) -> tuple[bytes, str] | None:
        data = self.download_blob(name)
        return None if data is None else (data, self.etags[name])

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = bytes(data)
        self._tag(name)

    def upload_blob_with_etag(self, name: str, data: bytes, etag: str | None) -> None:
        from azure.core.exceptions import ResourceExistsError, ResourceModifiedError

        if etag is None and name in self.blobs:
            raise ResourceExistsError("exists")
        if etag is not None and self.etags.get(name) != etag:
            raise ResourceModifiedError("modified")
        self.upload_blob(name, data)

    def list_blobs(self) -> list[str]:
        return sorted(self.blobs)
