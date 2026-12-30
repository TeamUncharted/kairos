"""End-to-end SUMO checks for the wrong-side all-red fallback.

These tests need the SUMO application on PATH (and SUMO_HOME set). They are
skipped when SUMO is not installed, so the plain pytest run still works.
"""

import shutil

import pytest

pytestmark = pytest.mark.skipif(shutil.which("sumo") is None, reason="SUMO is not installed")


def test_delhi_wrong_side_all_red_fallback_has_zero_exposure():
    """Every Delhi green phase serves the flagged lane, so the shield must hold all-red.

    This also guards the SUMO program restore: after setRedYellowGreenState, later
    setPhase calls fail unless the original program is restored.
    """
    from src.evaluate import run_single_eval

    res = run_single_eval(
        "net/delhi_cp.net.xml",
        "demand/delhi_cp.rou.xml",
        "prior_only",
        duration=120,
        seed=42,
        blockage=False,
        wrong_side=True,
    )
    assert res["ws_conflicts"] == 0
