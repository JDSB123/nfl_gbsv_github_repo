# ruff: noqa
# Live-code unit rows (aggregate_pbp_all) for 2015-2026 from the nflverse cache.
import sys, pickle
sys.path.insert(0, "/workspace/nfl_gbsv_AZDO/src")
from gbsv_nfl.providers.nflverse_pbp_efficiency import aggregate_pbp_all
from concurrent.futures import ProcessPoolExecutor
def one(y):
    _, _, u = aggregate_pbp_all(open(f"/workspace/feat1018/cache/pbp_{y}.csv.gz", "rb").read())
    return y, u
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        out = dict(ex.map(one, range(2015, 2027)))
    pickle.dump(out, open("units.pkl", "wb")); print({y: len(v) for y, v in out.items()})
