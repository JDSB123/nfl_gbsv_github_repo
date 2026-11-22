"""Pre-game roof rule for retractable-roof stadiums (research only; not wired to production).

Live serving sees a blank nflverse ``roof`` before kickoff, so retractable venues (ARI, ATL,
DAL, HOU, IND) are treated as outdoors (dome=0, forecast wind). Training/backtests use the
realized roof. This script builds pre-game rules, tunes on 2018-2022, freezes them, and
evaluates 2023-2025 and 2026-to-date on (a) roof-state accuracy vs nflverse and (b) the
effect on model totals (spreads have no roof term).

Inputs (env): GAMES (nflverse games.csv), BT_DIR (bt_pregame_2018..2025), BT26_DIR
(bt_pregame_2026), OM_DIR (Open-Meteo archive hourly per venue: om_<stadium>.json),
OUT (results json). Weather is the Open-Meteo archive (realized) at kickoff, a proxy for
the pre-game forecast; it never reads nflverse temp/wind (blank when closed: leakage).

Total counterfactual (exact for the shipped stack): final total = qb stack
(0.406899 * v3_total + ...), v3_total has dome +2.215372 and wind_excess -0.315832, and
nothing else in the total depends on roof. So for roof variant v:
    total_v = pred_total + 0.406899 * (2.215372*(dome_v - f_dome) - 0.315832*(wind_v - f_wind))
"""

from __future__ import annotations

import itertools
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

GAMES = os.environ.get("GAMES", "/tmp/games_live.csv")
BT_DIR = os.environ.get("BT_DIR", "/workspace/scoregap_out")
BT26_DIR = os.environ.get("BT26_DIR", "/workspace/feat1018/out")
OM_DIR = os.environ.get("OM_DIR", "/workspace/roofrule")
OUT = os.environ.get("OUT", "/workspace/roofrule/results.json")

VENUES = {"ARI": "PHO00", "ATL": "ATL97", "DAL": "DAL00", "HOU": "HOU00", "IND": "IND00"}
K_STACK = 0.406899  # stats_qb_adjust.TOTAL_STACK["total"]
C_DOME = 2.215372  # stats_joint_coefs.TOTAL_V3["dome"]
C_WIND = -0.315832  # stats_joint_coefs.TOTAL_V3["wind"]
ET = ZoneInfo("America/New_York")
TUNE = range(2018, 2023)
HOLD = range(2023, 2026)


def load_weather() -> dict[str, pd.DataFrame]:
    out = {}
    for sid in VENUES.values():
        with open(f"{OM_DIR}/om_{sid}.json") as fh:
            h = json.load(fh)["hourly"]
        df = pd.DataFrame(h)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        out[sid] = df.set_index("time")
    return out


def kickoff_utc(row: pd.Series) -> datetime:
    local = datetime.strptime(f"{row.gameday} {row.gametime}", "%Y-%m-%d %H:%M").replace(tzinfo=ET)
    return local.astimezone(ZoneInfo("UTC"))


def build() -> pd.DataFrame:
    g = pd.read_csv(GAMES)
    g = g[(g.season >= 2018) & g.home_team.isin(list(VENUES))]
    g = g[g.apply(lambda r: r.stadium_id == VENUES[r.home_team], axis=1)].copy()
    wx = load_weather()
    rows = []
    for _, r in g.iterrows():
        k = kickoff_utc(r)
        w = wx[r.stadium_id]
        hour = pd.Timestamp(k).floor("h")
        win = w.loc[hour - pd.Timedelta(hours=6) : hour + pd.Timedelta(hours=3)]
        at = w.loc[hour] if hour in w.index else None
        roof = r.roof if isinstance(r.roof, str) else None
        rows.append(
            {
                "game_id": r.game_id,
                "season": int(r.season),
                "week": int(r.week),
                "home": r.home_team,
                "away": r.away_team,
                "kickoff_utc": k.isoformat(),
                "month": k.astimezone(ET).month,
                "local_hour": k.astimezone(ZoneInfo("America/Chicago")).hour,
                "temp": float(at.temperature_2m) if at is not None else np.nan,
                "wind": float(at.wind_speed_10m) if at is not None else np.nan,
                "rh": float(at.relative_humidity_2m) if at is not None else np.nan,
                "precip_win": float(win.precipitation.sum()) if len(win) else np.nan,
                "roof": roof,
                "open": None if roof is None else int(roof in ("open", "outdoors")),
                "total": r.total if not pd.isna(r.result) else np.nan,
                "total_line": r.total_line,
            }
        )
    d = pd.DataFrame(rows)
    bts = [pd.read_csv(f"{BT_DIR}/bt_pregame_{s}.csv") for s in range(2018, 2026)]
    bts.append(pd.read_csv(f"{BT26_DIR}/bt_pregame_2026.csv"))
    bt = pd.concat(bts)[["game_id", "pred_total", "pred_margin", "f_dome", "f_wind"]]
    return d.merge(bt, on="game_id", how="left")


# ---------------------------------------------------------------- rules
def rule_outdoor(d: pd.DataFrame, **_) -> np.ndarray:
    return np.ones(len(d), dtype=int)  # current live behavior: treated as open/outdoors


def rule_closed(d: pd.DataFrame, **_) -> np.ndarray:
    return np.zeros(len(d), dtype=int)


def rule_venue_modal(d: pd.DataFrame, hist: pd.DataFrame, **_) -> np.ndarray:
    """Closed unless the venue's open share in prior seasons (strictly before) is > 0.5."""
    out = []
    for _, r in d.iterrows():
        h = hist[(hist.home == r.home) & (hist.season < r.season) & hist.open.notna()]
        out.append(int(len(h) > 0 and h.open.mean() > 0.5))
    return np.array(out, dtype=int)


def rule_weather(
    d: pd.DataFrame, lo: float, hi: float, pmax: float, wmax: float, venues: tuple[str, ...], **_
) -> np.ndarray:
    ok = (
        d.home.isin(venues)
        & (d.temp >= lo)
        & (d.temp <= hi)
        & (d.precip_win <= pmax)
        & (d.wind <= wmax)
    )
    return ok.astype(int).to_numpy()


def tune_weather(train: pd.DataFrame) -> dict:
    best = None
    venue_sets = [tuple(sorted(VENUES))] + [
        tuple(sorted(c)) for n in (1, 2, 3, 4) for c in itertools.combinations(VENUES, n)
    ]
    for lo, hi, pmax, wmax in itertools.product(
        range(55, 81, 5), range(70, 96, 5), (0.0, 0.2, 1.0), (10, 15, 20, 99)
    ):
        if hi <= lo:
            continue
        for vs in venue_sets:
            p = rule_weather(train, lo, hi, pmax, wmax, vs)
            acc = float((p == train.open.to_numpy()).mean())
            key = (acc, -len(vs), hi - lo)  # prefer fewer venues, then wider band
            if best is None or key > best[0]:
                best = (key, dict(lo=lo, hi=hi, pmax=pmax, wmax=wmax, venues=vs))
    return best[1]


# ---------------------------------------------------------------- effects
def variant_total(d: pd.DataFrame, open_pred: np.ndarray) -> np.ndarray:
    dome_v = 1 - open_pred
    wind_v = np.where(open_pred == 1, np.maximum(d.wind.fillna(0) - 10, 0), 0.0)
    return d.pred_total + K_STACK * (C_DOME * (dome_v - d.f_dome) + C_WIND * (wind_v - d.f_wind))


def metrics(d: pd.DataFrame, total: np.ndarray, open_pred: np.ndarray) -> dict:
    m = d.total.notna() & d.pred_total.notna()
    t = total[m.to_numpy()]
    a = d.total[m].to_numpy()
    line = d.total_line[m].to_numpy()
    res = {
        "n": int(m.sum()),
        "roof_acc": float(
            (open_pred[d.open.notna().to_numpy()] == d.open.dropna().to_numpy()).mean()
        )
        if d.open.notna().any()
        else None,
        "mae_total": float(np.mean(np.abs(t - a))),
        "bias_total": float(np.mean(t - a)),
        "mae_vs_close": float(np.mean(np.abs(t - line))),
        "bias_vs_close": float(np.mean(t - line)),
    }
    side = np.sign(t - line)
    out = np.sign(a - line)
    ok = (side != 0) & (out != 0)
    res["ou_hit"] = float((side[ok] == out[ok]).mean())
    res["ou_n"] = int(ok.sum())
    return res


def main() -> None:
    d = build()
    known = d[d.open.notna() & d.temp.notna()]
    train = known[known.season.isin(TUNE)]
    params = tune_weather(train)
    rules = {
        "current_outdoor": lambda x: rule_outdoor(x),
        "always_closed": lambda x: rule_closed(x),
        "venue_modal_prior_seasons": lambda x: rule_venue_modal(x, hist=d),
        "weather_tuned": lambda x: rule_weather(x, **params),
        "oracle_actual_roof": None,
    }
    periods = {"tune_2018_22": TUNE, "hold_2023_25": HOLD, "hold_2026": range(2026, 2027)}
    results: dict = {"weather_params": {**params, "venues": list(params["venues"])}, "periods": {}}
    for pname, seasons in periods.items():
        sub = d[d.season.isin(seasons) & d.open.notna()].reset_index(drop=True)
        results["periods"][pname] = {
            "games": len(sub),
            "open_games": int(sub.open.sum()),
            "open_rate": float(sub.open.mean()),
            "by_venue_open": {
                v: [int(sub[sub.home == v].open.sum()), int((sub.home == v).sum())] for v in VENUES
            },
        }
        for rname, fn in rules.items():
            op = sub.open.astype(int).to_numpy() if fn is None else fn(sub)
            results["periods"][pname][rname] = metrics(sub, variant_total(sub, op), op)
            results["periods"][pname][rname]["pred_open"] = int(op.sum())
    fut = d[d.open.isna()].reset_index(drop=True)
    results["upcoming"] = fut[
        ["game_id", "kickoff_utc", "home", "away", "temp", "wind", "precip_win"]
    ].to_dict("records")
    results["n_upcoming"] = len(fut)
    with open(OUT, "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    d.to_csv(OUT.replace(".json", "_games.csv"), index=False)
    print(json.dumps({k: v for k, v in results.items() if k != "upcoming"}, indent=1, default=str))


if __name__ == "__main__":
    main()
