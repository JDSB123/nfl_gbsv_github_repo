"""Score the FROZEN layer (frozen.json) once: primary 2026 wk1-5, secondary 2023-25.

Reports base (pregame production path), Variant A, Variant B (wind forced), and the
schedule-QB oracle, each vs the close; plus paired change vs base and QB projection accuracy.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from common import score
from common_avail import OUT, avail_feats, base, qb_feats, wind_feats

FROZEN = json.loads(Path(f"{OUT}/frozen.json").read_text())


def apply(d: pd.DataFrame, spec: dict, kind: str) -> np.ndarray:
    parts = []
    for c in spec["selected"]:
        if c["group"] == "qb":
            q = qb_feats(d, c["h"], c["k"], c["r"])
            parts.append(q[["qbd_d"] if kind == "margin" else ["qbd_s"]])
        elif c["group"] == "avail":
            parts.append(avail_feats(d, c["variant"], c["collapse"], kind))
        elif c["group"] == "wind":
            parts.append(wind_feats(d)[c["cols"]])
    co = spec["coefs"] or {"intercept": 0.0}
    adj = np.full(len(d), co["intercept"])
    if parts:
        x = pd.concat(parts, axis=1)
        for col in x.columns:
            adj = adj + co[col] * x[col].to_numpy()
    return adj


def paired(d, new, old, act):
    g = np.abs(d[new] - d[act]) - np.abs(d[old] - d[act])
    return {
        "delta": round(float(g.mean()), 4),
        "se": round(float(g.std(ddof=1) / math.sqrt(len(g))), 4),
    }


def main() -> None:
    d = base("pregame")
    orc = base("sched")[["game_id", "pred_margin", "pred_total"]].rename(
        columns={"pred_margin": "orc_margin", "pred_total": "orc_total"}
    )
    d = d.merge(orc, on="game_id", how="left")
    d["A_margin"] = d.pred_margin + apply(d, FROZEN["margin"], "margin")
    d["A_total"] = d.pred_total + apply(d, FROZEN["total"], "total")
    d["B_total"] = d.pred_total + apply(d, FROZEN["total_wind_forced"], "total")
    out = {}
    for name, sel in (
        ("primary_2026_wk1_5", (d.season == 2026) & (d.week <= 5)),
        ("secondary_2023_25", d.season.between(2023, 2025)),
    ):
        t = d[sel & d.act_margin.notna()]
        r = {
            "base_pregame": score(t),
            "A": score(t, "A_margin", "A_total"),
            "B_wind": score(t, "A_margin", "B_total"),
            "oracle_sched_qb": score(t, "orc_margin", "orc_total"),
            "A_vs_base_margin": paired(t, "A_margin", "pred_margin", "act_margin"),
            "A_vs_base_total": paired(t, "A_total", "pred_total", "act_total"),
            "B_vs_base_total": paired(t, "B_total", "pred_total", "act_total"),
        }
        acc = []
        for s in ("h", "a"):
            ok = t[f"q{s}_actual"].notna() & t[f"q{s}_last"].notna()
            acc.append(
                (
                    (t[f"q{s}_proj"] == t[f"q{s}_actual"])[ok],
                    (t[f"q{s}_last"] == t[f"q{s}_actual"])[ok],
                )
            )
        r["qb_projection_accuracy"] = {
            "projected": round(float(pd.concat([a for a, _ in acc]).mean()), 4),
            "last_starter": round(float(pd.concat([b for _, b in acc]).mean()), 4),
            "n_team_games": int(sum(len(a) for a, _ in acc)),
        }
        out[name] = r
    Path(f"{OUT}/evaluation.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
