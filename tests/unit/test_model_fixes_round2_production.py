"""Production follows the round-2 pre-registered rules (ADR_MODEL_FIXES_ROUND2).

Each test pins a production constant to ``served_after_rule`` in
docs/evaluation/model_fixes_2026-11-29/<task>/results.json and checks the behaviour that
follows. Synthetic inputs are test-only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gbsv_nfl.models import joint_refit, stats_joint_coefs, stats_qb_adjust
from gbsv_nfl.models import model_fixes_round2 as mf

RESULTS = Path(__file__).resolve().parents[2] / "docs/evaluation/model_fixes_2026-11-29"


def _results(task: str) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((RESULTS / task / "results.json").read_text("utf-8"))
    assert out["rule"]["id"] == mf.RULES_ID
    assert out["inputs"]["test_scored"] is True
    return out


# --- rule 1: QB stacks --------------------------------------------------------------------


def test_qb_stacks_are_the_rules_output() -> None:
    doc = _results("qb_adjust")
    served = doc["served_after_rule"]
    assert stats_qb_adjust.MARGIN_STACK == served["MARGIN_STACK"] == mf.DROP_MARGIN_STACK
    assert stats_qb_adjust.TOTAL_STACK == served["TOTAL_STACK"] == mf.DROP_TOTAL_STACK
    assert stats_qb_adjust.STACK_RULE == mf.RULES_ID
    for kind in ("margin", "total"):
        training = doc["training"][kind]
        assert training["chosen"] == "drop"
        assert training["qualifies"] == {"committed": False, "refit_oof": False}
        assert set(training["training_rows"]["seasons"]) <= set(mf.TRAIN_SEASONS)
    assert doc["pre_round2"]["MARGIN_STACK"] == mf.PRE_ROUND2["MARGIN_STACK"]
    assert doc["pre_round2"]["TOTAL_STACK"] == mf.PRE_ROUND2["TOTAL_STACK"]
    # The FG cover/over calibration slopes stay 0 with the new served projection.
    recheck = doc["downstream_training_check_calibration_shrink"]
    assert recheck["fg_cover"]["a_shrunk"] == stats_joint_coefs.CAL_COVER["a"] == 0.0
    assert recheck["fg_over"]["a_shrunk"] == stats_joint_coefs.CAL_OVER["a"] == 0.0
    assert doc["test"]["margin"]["committed_base"]["n_games"] == 855


def test_served_projection_is_the_base_projection() -> None:
    m, t, feats = stats_qb_adjust.adjust(
        -2.75, 47.25, qb_margin=(0.31, -0.12), qb_total=(0.05, 0.02), backup=(0.0, 1.0)
    )
    assert (m, t) == (-2.75, 47.25)
    assert feats["qb_value_diff"] == pytest.approx(0.43)
    frame = pd.DataFrame(
        {
            "qbadj_qb_value_diff": [0.4, -0.2],
            "qbadj_qb_value_sum": [0.1, 0.0],
            "qbadj_backup_sum": [1.0, 0.0],
        }
    )
    base = np.array([3.5, -1.0])
    assert np.allclose(joint_refit._served_margin(frame, base), base)
    assert np.allclose(joint_refit._served_total(frame, np.array([44.0, 41.5])), [44.0, 41.5])
