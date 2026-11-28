# ruff: noqa
# Live-code backtest for the qb/injury residual (docs/audits/STATS_IMPROVEMENT_2026-10-21.md).
import sys, pickle, multiprocessing as mp

sys.path.insert(0, "/workspace/nfl_gbsv_AZDO/src")
from gbsv_nfl.providers.nflverse_pbp_efficiency import aggregate_pbp_all


def one(y):
    t, q, u = aggregate_pbp_all(open(f"/workspace/feat1018/cache/pbp_{y}.csv.gz", "rb").read())
    pickle.dump(q, open(f"/workspace/stats1021/live/qb_{y}.pkl", "wb"))
    return y, len(q)


if __name__ == "__main__":
    with mp.Pool(4) as p:
        print(p.map(one, range(2015, 2027)))
