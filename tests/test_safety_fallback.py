import numpy as np

from src.env.safety_shield import NeuroSymbolicSafetyShield
from src.env.sumo_env import select_safe_fallback


class _Phase:
    def __init__(self, state):
        self.state = state


class _StubShield:
    """Minimal shield stub: every green phase has a wrong-side conflict."""

    def __init__(self, conflict_states):
        self.conflict_states = set(conflict_states)

    def has_wrong_side_conflict(self, tl, state):
        return state in self.conflict_states

    def is_phase_safe(self, tl, state, count_veto=True, saturated=False):
        return False

    def max_downstream_occupancy(self, tl, state):
        return 0.0


def test_select_safe_fallback_returns_none_when_every_green_has_wrong_side():
    raw_phases = [_Phase("Gr"), _Phase("rG")]
    g_phases = [0, 1]
    shield = _StubShield({"Gr", "rG"})
    chosen, act_idx = select_safe_fallback(
        "tl0", g_phases, raw_phases, shield, np.zeros(2), 0, 0.0
    )
    assert chosen is None and act_idx == -1


def test_all_red_state_is_all_red_with_same_length(monkeypatch):
    import src.env.safety_shield as shield_mod

    class _FakeTL:
        @staticmethod
        def getRedYellowGreenState(tl):
            return "GrGryr"

    class _FakeTraci:
        trafficlight = _FakeTL

    monkeypatch.setattr(shield_mod, "traci", _FakeTraci)
    shield = NeuroSymbolicSafetyShield()
    assert shield.all_red_state("tl0") == "rrrrrr"


def test_select_safe_fallback_still_returns_green_when_one_phase_is_clean():
    raw_phases = [_Phase("Gr"), _Phase("rG")]
    g_phases = [0, 1]
    shield = _StubShield({"Gr"})
    # is_phase_safe stub returns False, so this goes to the occupancy pool, but the
    # clean phase is the only one in no_wrong_side and must be chosen.
    chosen, act_idx = select_safe_fallback(
        "tl0", g_phases, raw_phases, shield, np.zeros(2), 0, 0.0
    )
    assert chosen == 1 and act_idx == 1
