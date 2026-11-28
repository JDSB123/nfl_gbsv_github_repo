"""Step 1 summary: scores-only vs full joint path (sched / blind QB), 2023-25, vs the close."""

from __future__ import annotations

import json
from pathlib import Path

from common import OUT, load, score


def main() -> None:
    out = {}
    for mode in ("scores", "sched", "blind"):
        d = load(mode)
        t = d[d.season.between(2023, 2025)]
        out[mode] = score(t)
        if mode != "scores":
            out[f"{mode}_pre_qb_value_layer"] = score(t, "stacked", "v3_total")
    Path(f"{OUT}/step1.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
