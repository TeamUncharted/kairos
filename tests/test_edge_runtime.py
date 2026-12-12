import time
import json
import pytest
import numpy as np
from src.env.graph_builder import MAX_GREEN_PHASES
from src.env.sumo_env import NODE_FEATURE_DIM, PHASE_FEAT_DIM
from src.edge.runtime import KairosEdgeController, AUDIT_SCHEMA_VERSION
from src.edge.cctv_adapter import build_edge_features_from_cctv


def _make_dummy_graph(ctrl, n_nodes=12, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_nodes, ctrl.model.in_features)).astype(np.float32)
    ei = np.vstack([np.repeat(np.arange(n_nodes), 4), rng.integers(0, n_nodes, size=n_nodes * 4)]).astype(np.int64)
    ea = rng.standard_normal((n_nodes * 4, ctrl.model.edge_dim)).astype(np.float32)
    mask = np.zeros((n_nodes, MAX_GREEN_PHASES), dtype=bool)
    mask[:, :4] = True
    return x, ei, ea, mask


def test_invalid_watchdog_config_rejected_in_init():
    bad_configs = [
        {"max_sensor_age_s": float("nan")},
        {"max_sensor_age_s": float("inf")},
        {"max_sensor_age_s": 0.0},
        {"max_sensor_age_s": -2.0},
        {"max_sensor_age_s": True},
        {"max_latency_ms": float("nan")},
        {"max_latency_ms": 0.0},
        {"max_future_skew_s": float("nan")},
        {"max_future_skew_s": -1.0},
        {"residual_alpha": float("inf")},
    ]
    for cfg in bad_configs:
        with pytest.raises(ValueError):
            KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", **cfg)


def test_tier1_hybrid_ai_and_unconditional_no_actuation():
    ctrl = KairosEdgeController(
        checkpoint_path="models/kairos_v56_full_s42.pt",
        residual_alpha=0.5,
        shadow_mode=False,  # Audit flag only; does NOT enable actuation
        max_latency_ms=5000.0,
        max_sensor_age_s=5.0,
        audit_log_path="final_eval/edge_shadow_audit.jsonl",
    )
    x, ei, ea, mask = _make_dummy_graph(ctrl, seed=101)
    d = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    assert d.mode == "HYBRID_AI"
    assert d.actuate_relays is False
    parsed = json.loads(ctrl.to_plc_payload(d))
    assert parsed["schema_version"] == AUDIT_SCHEMA_VERSION
    assert parsed["actuate_relays"] is False


def test_deterministic_latency_watchdog_triggers_tier2_and_resets_gru(monkeypatch):
    ctrl = KairosEdgeController(
        checkpoint_path="models/kairos_v56_full_s42.pt",
        residual_alpha=0.5,
        shadow_mode=False,
        max_latency_ms=50.0,
    )
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=6, seed=102)

    ticks = iter([10.000, 10.005])
    monkeypatch.setattr("src.edge.runtime.time.perf_counter", lambda: next(ticks))
    d1 = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    assert d1.mode == "HYBRID_AI" and ctrl.hidden is not None

    slow_ticks = iter([20.000, 20.200, 20.201])
    monkeypatch.setattr("src.edge.runtime.time.perf_counter", lambda: next(slow_ticks))
    d2 = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    assert d2.mode == "FALLBACK_PRIOR"
    assert d2.actuate_relays is False
    assert ctrl.hidden is None


def test_complex_features_and_edge_attrs_rejected():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=4, seed=103)
    d_ok = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    assert d_ok.mode == "HYBRID_AI" and ctrl.hidden is not None

    # Complex node_features -> safe hold and GRU reset
    complex_x = x.astype(np.complex64) + 1j
    d1 = ctrl.step(complex_x, ei, ea, mask, sensor_timestamp=time.time())
    assert d1.mode == "FALLBACK_SAFE_HOLD" and d1.actions == [-1] * 4 and ctrl.hidden is None and d1.actuate_relays is False

    # Re-establish GRU state, then test complex edge_attr -> Tier-2 prior and GRU reset
    d_ok2 = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    assert d_ok2.mode == "HYBRID_AI" and ctrl.hidden is not None
    complex_ea = ea.astype(np.complex64) + 2j
    d2 = ctrl.step(x, ei, complex_ea, mask, sensor_timestamp=time.time())
    assert d2.mode == "FALLBACK_PRIOR" and ctrl.hidden is None and d2.actuate_relays is False


def test_mask_checked_emergency_target_phase_advisory():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=True, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, seed=104)
    d = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time(), emergency_phase_overrides={3: 2, 4: 7})
    assert d.actions[3] == 2 and d.emergency_advisories == [3]
    assert d.rejected_emergency_advisories == [4] and d.actions[4] != 7
    assert d.actuate_relays is False


def test_boolean_emergency_indices_and_phases_rejected():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=True, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=6, seed=105)
    d = ctrl.step(
        x, ei, ea, mask,
        sensor_timestamp=time.time(),
        emergency_phase_overrides={True: 1, 2: False, 3: True},
    )
    assert d.mode == "HYBRID_AI"
    assert d.emergency_advisories == []
    assert len(d.rejected_emergency_advisories) == 3
    assert 2 in d.rejected_emergency_advisories and 3 in d.rejected_emergency_advisories
    assert d.actuate_relays is False


def test_tier2_fallback_prior_on_non_finite_features_resets_gru():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, seed=106)
    d_ok = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    assert d_ok.mode == "HYBRID_AI" and ctrl.hidden is not None

    x_bad = x.copy()
    x_bad[0, 0] = np.nan
    d_fb = ctrl.step(x_bad, ei, ea, mask, sensor_timestamp=time.time())
    assert d_fb.mode == "FALLBACK_PRIOR"
    assert d_fb.actuate_relays is False
    assert ctrl.hidden is None


def test_non_boolean_action_mask_rejected_to_safe_hold():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=4, seed=107)
    d_ok = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    assert d_ok.mode == "HYBRID_AI" and ctrl.hidden is not None

    int_mask = np.zeros((4, MAX_GREEN_PHASES), dtype=np.int64)
    int_mask[:, 0] = 2
    int_mask[:, 1] = -1
    d1 = ctrl.step(x, ei, ea, int_mask, sensor_timestamp=time.time())
    assert d1.mode == "FALLBACK_SAFE_HOLD" and d1.actions == [-1] * 4 and ctrl.hidden is None and d1.actuate_relays is False

    float_mask = np.zeros((4, MAX_GREEN_PHASES), dtype=np.float32)
    float_mask[:, 0] = 0.5
    float_mask[:, 1] = np.nan
    d2 = ctrl.step(x, ei, ea, float_mask, sensor_timestamp=time.time())
    assert d2.mode == "FALLBACK_SAFE_HOLD" and d2.actions == [-1] * 4 and ctrl.hidden is None and d2.actuate_relays is False


def test_non_integer_dtype_edge_index_rejected_to_tier2_prior():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=4, seed=108)
    d_ok = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    assert d_ok.mode == "HYBRID_AI" and ctrl.hidden is not None

    # Strict integer-dtype contract rejects both fractional floats (1.8) and whole-valued floats (1.0)
    float_whole_ei = ei.astype(np.float64)
    d0 = ctrl.step(x, float_whole_ei, ea, mask, sensor_timestamp=time.time())
    assert d0.mode == "FALLBACK_PRIOR" and ctrl.hidden is None and d0.actuate_relays is False

    float_frac_ei = ei.astype(np.float64)
    float_frac_ei[0, 0] = 1.8
    d1 = ctrl.step(x, float_frac_ei, ea, mask, sensor_timestamp=time.time())
    assert d1.mode == "FALLBACK_PRIOR" and ctrl.hidden is None and d1.actuate_relays is False

    bool_ei = np.zeros_like(ei, dtype=bool)
    d2 = ctrl.step(x, bool_ei, ea, mask, sensor_timestamp=time.time())
    assert d2.mode == "FALLBACK_PRIOR" and ctrl.hidden is None and d2.actuate_relays is False


def test_tier3_stale_telemetry_returns_safe_hold_and_resets_gru():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=6, seed=109)
    d_ok = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    assert d_ok.mode == "HYBRID_AI" and ctrl.hidden is not None

    d_stale = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time() - 12.0)
    assert d_stale.mode == "FALLBACK_SAFE_HOLD"
    assert d_stale.actions == [-1] * 6
    assert d_stale.actuate_relays is False
    assert ctrl.hidden is None

    d_recover = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    assert d_recover.mode == "HYBRID_AI" and ctrl.hidden is not None


def test_nan_inf_and_future_timestamps_return_safe_hold():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=4, seed=110)
    for bad_ts in (float("nan"), float("inf"), float("-inf"), time.time() + 15.0):
        d = ctrl.step(x, ei, ea, mask, sensor_timestamp=bad_ts)
        assert d.mode == "FALLBACK_SAFE_HOLD"
        assert d.actions == [-1] * 4
        assert d.actuate_relays is False
        assert ctrl.hidden is None


def test_incorrect_feature_and_mask_dimensions_return_safe_hold():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=4, seed=111)

    bad_x = np.zeros((4, 10), dtype=np.float32)
    d1 = ctrl.step(bad_x, ei, ea, mask, sensor_timestamp=time.time())
    assert d1.mode == "FALLBACK_SAFE_HOLD" and d1.actions == [-1] * 4 and d1.actuate_relays is False

    bad_mask = np.ones((4, 3), dtype=bool)
    d2 = ctrl.step(x, ei, ea, bad_mask, sensor_timestamp=time.time())
    assert d2.mode == "FALLBACK_SAFE_HOLD" and d2.actions == [-1] * 4 and d2.actuate_relays is False


def test_empty_mask_combined_with_emergency_request_stays_safe_hold():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=6, seed=112)
    mask[2, :] = False
    d = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time(), emergency_phase_overrides={2: 0})
    assert d.mode == "FALLBACK_SAFE_HOLD"
    assert d.actions[2] == -1
    assert d.emergency_advisories == []
    assert 2 in d.rejected_emergency_advisories
    assert d.actuate_relays is False


def test_invalid_junction_indices_in_emergency_and_edges():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=4, seed=113)

    d1 = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time(), emergency_phase_overrides={-1: 0, 99: 1, 1: 2})
    assert d1.mode == "HYBRID_AI"
    assert d1.actions[1] == 2 and d1.emergency_advisories == [1]
    assert set(d1.rejected_emergency_advisories) == {-1, 99}

    bad_ei = ei.copy()
    bad_ei[0, 0] = 999
    d2 = ctrl.step(x, bad_ei, ea, mask, sensor_timestamp=time.time())
    assert d2.mode == "FALLBACK_PRIOR" and ctrl.hidden is None and d2.actuate_relays is False


def test_audit_log_schema_and_versioning(tmp_path):
    log_file = tmp_path / "audit_schema_test.jsonl"
    ctrl = KairosEdgeController(
        checkpoint_path="models/kairos_v56_full_s42.pt",
        residual_alpha=0.5,
        shadow_mode=True,
        max_latency_ms=5000.0,
        audit_log_path=str(log_file),
    )
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=4, seed=114)
    ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time() - 10.0)

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    required_keys = {
        "schema_version", "timestamp", "mode", "shadow_mode", "actuate_relays",
        "latency_ms", "actions", "emergency_advisories", "rejected_emergency_advisories", "watchdog_reason",
    }
    for line in lines:
        rec = json.loads(line)
        assert required_keys.issubset(rec.keys())
        assert rec["schema_version"] == AUDIT_SCHEMA_VERSION
        assert rec["actuate_relays"] is False


def test_cctv_shape_compatible_feature_interface():
    sample_stats = {
        "N": {"veh": 10, "halt": 6, "moving": 4, "occ": 0.40, "spd": 3.0},
        "S": {"veh": 8,  "halt": 4, "moving": 4, "occ": 0.30, "spd": 6.0},
        "E": {"veh": 5,  "halt": 2, "moving": 3, "occ": 0.20, "spd": 9.0},
        "W": {"veh": 4,  "halt": 1, "moving": 3, "occ": 0.10, "spd": 12.0},
    }
    wait = np.zeros(MAX_GREEN_PHASES, dtype=np.float32)
    wait[1] = 45.0
    feats, ei, ea, mask = build_edge_features_from_cctv(sample_stats, curr_phase=0, green_elapsed_s=30.0, phase_since_green=wait, has_emergency=True)

    assert feats.shape == (1, NODE_FEATURE_DIM)
    assert np.isclose(feats[0, 0], 13.0 / 30.0)
    assert np.isclose(feats[0, 1], 14.0 / 30.0)
    assert np.isclose(feats[0, 2], 7.5 / 15.0)
    assert np.isclose(feats[0, 3], 0.25)
    assert np.isclose(feats[0, 4], 6.0 / 20.0)
    assert np.isclose(feats[0, 7], 0.0)
    assert np.isclose(feats[0, 8], 0.5)
    assert np.isclose(feats[0, 9], 1.0)

    p = feats[0, 10:].reshape(MAX_GREEN_PHASES, PHASE_FEAT_DIM)
    assert np.isclose(p[0, 0], 10.0 / 25.0 + 0.02)
    assert np.isclose(p[0, 4], 0.0) and np.isclose(p[0, 5], 1.0)
    assert np.isclose(p[1, 4], 45.0 / 90.0) and np.isclose(p[1, 5], 0.0)

    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=True, max_latency_ms=5000.0)
    d = ctrl.step(feats, ei, ea, mask, sensor_timestamp=time.time())
    assert d.mode == "HYBRID_AI" and d.actions[0] in (0, 1) and d.actuate_relays is False


def test_non_boolean_shadow_mode_rejected_in_init():
    for bad_flag in ("False", "True", 1, 0, None, []):
        with pytest.raises(ValueError):
            KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", shadow_mode=bad_flag)
    ctrl_np = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", shadow_mode=np.bool_(False))
    assert ctrl_np.shadow_mode is False


def test_malformed_input_containers_return_controlled_fallback():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=4, seed=115)
    d_ok = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    assert d_ok.mode == "HYBRID_AI" and ctrl.hidden is not None

    # Ragged node_features list -> controlled FALLBACK_SAFE_HOLD (no uncaught ValueError)
    d1 = ctrl.step([[1.0, 2.0], [3.0]], ei, ea, mask, sensor_timestamp=time.time())
    assert d1.mode == "FALLBACK_SAFE_HOLD" and d1.actuate_relays is False and ctrl.hidden is None

    # Ragged safe_action_mask list -> controlled FALLBACK_SAFE_HOLD
    ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    d2 = ctrl.step(x, ei, ea, [[True, False], [True]], sensor_timestamp=time.time())
    assert d2.mode == "FALLBACK_SAFE_HOLD" and d2.actions == [-1] * 4 and d2.actuate_relays is False and ctrl.hidden is None

    # Non-mapping emergency_phase_overrides -> controlled FALLBACK_SAFE_HOLD
    ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    d3 = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time(), emergency_phase_overrides=[0, 1])
    assert d3.mode == "FALLBACK_SAFE_HOLD" and d3.actions == [-1] * 4 and d3.rejected_emergency_advisories == [-999] and ctrl.hidden is None

    # Ragged edge_index list -> controlled Tier-2 FALLBACK_PRIOR with GRU reset
    ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    d4 = ctrl.step(x, [[0, 1], [1]], ea, mask, sensor_timestamp=time.time())
    assert d4.mode == "FALLBACK_PRIOR" and d4.actuate_relays is False and ctrl.hidden is None


def test_malformed_emergency_mapping_entries_and_raising_items():
    from collections.abc import Mapping

    class BadItemsMapping(Mapping):
        def __init__(self, entries):
            self._entries = entries
        def __getitem__(self, key):
            return 0
        def __iter__(self):
            return iter([0])
        def __len__(self):
            return 1
        def items(self):
            return self._entries

    class RaisingItemsMapping(Mapping):
        def __getitem__(self, key):
            raise RuntimeError("broken lookup")
        def __iter__(self):
            return iter([0])
        def __len__(self):
            return 1
        def items(self):
            raise RuntimeError("items() exploded")

    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=4, seed=116)

    for bad_map in (
        BadItemsMapping([(0, 1, 2)]),   # 3-tuple entry
        BadItemsMapping([(0,)]),        # 1-tuple entry
        BadItemsMapping(["01"]),        # 2-char string entry
        BadItemsMapping([42]),          # non-iterable scalar entry
        BadItemsMapping([{0: 1, 2: 3}]),# 2-key dict (must not coerce to (0, 2))
        BadItemsMapping([[0, 1]]),      # 2-element list (not a tuple)
        RaisingItemsMapping(),          # .items() raises exception
    ):
        d_ok = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
        assert d_ok.mode == "HYBRID_AI" and ctrl.hidden is not None

        d_bad = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time(), emergency_phase_overrides=bad_map)
        assert d_bad.mode == "FALLBACK_SAFE_HOLD"
        assert d_bad.actions == [-1] * 4
        assert d_bad.actuate_relays is False
        assert ctrl.hidden is None


def test_malformed_edge_attr_container_returns_tier2_prior():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=4, seed=117)

    d_ok = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    assert d_ok.mode == "HYBRID_AI" and ctrl.hidden is not None

    ragged_ea = [[1.0, 2.0], [3.0]]
    d_bad = ctrl.step(x, ei, ragged_ea, mask, sensor_timestamp=time.time())
    assert d_bad.mode == "FALLBACK_PRIOR"
    assert d_bad.actuate_relays is False
    assert ctrl.hidden is None


def test_randomized_malformed_inputs_never_crash_or_actuate():
    rng = np.random.default_rng(2027)
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x_ok, ei_ok, ea_ok, mask_ok = _make_dummy_graph(ctrl, n_nodes=4, seed=201)

    for trial in range(50):
        kind = trial % 5
        now = time.time()
        if kind == 0:
            x_bad = x_ok.copy()
            x_bad[int(rng.integers(0, 4)), int(rng.integers(0, x_bad.shape[1]))] = np.nan
            d = ctrl.step(x_bad, ei_ok, ea_ok, mask_ok, sensor_timestamp=now)
            assert d.mode == "FALLBACK_PRIOR"
        elif kind == 1:
            bad_mask = np.zeros_like(mask_ok, dtype=bool)
            d = ctrl.step(x_ok, ei_ok, ea_ok, bad_mask, sensor_timestamp=now)
            assert d.mode == "FALLBACK_SAFE_HOLD"
        elif kind == 2:
            d = ctrl.step(x_ok, ei_ok, ea_ok, mask_ok, sensor_timestamp=now - float(rng.uniform(15.0, 120.0)))
            assert d.mode == "FALLBACK_SAFE_HOLD"
        elif kind == 3:
            d = ctrl.step(x_ok, ei_ok, ea_ok, mask_ok, sensor_timestamp=now + float(rng.uniform(10.0, 60.0)))
            assert d.mode == "FALLBACK_SAFE_HOLD"
        else:
            bad_ei = np.array([[0, 99], [1, 0]], dtype=np.int64)
            d = ctrl.step(x_ok, bad_ei, ea_ok, mask_ok, sensor_timestamp=now)
            assert d.mode == "FALLBACK_PRIOR"
        assert d.actuate_relays is False
        assert ctrl.hidden is None


def test_sensor_dropout_and_recovery_sequence():
    ctrl = KairosEdgeController(checkpoint_path="models/kairos_v56_full_s42.pt", residual_alpha=0.5, shadow_mode=False, max_latency_ms=5000.0)
    x, ei, ea, mask = _make_dummy_graph(ctrl, n_nodes=4, seed=202)
    now = time.time()

    d1 = ctrl.step(x, ei, ea, mask, sensor_timestamp=now)
    assert d1.mode == "HYBRID_AI" and d1.actuate_relays is False

    # Stale feed -> Tier 3 SAFE_HOLD & hidden reset
    d2 = ctrl.step(x, ei, ea, mask, sensor_timestamp=now - 30.0)
    assert d2.mode == "FALLBACK_SAFE_HOLD" and ctrl.hidden is None and d2.actuate_relays is False

    # Clean recovery -> back to Tier 1 HYBRID_AI
    d3 = ctrl.step(x, ei, ea, mask, sensor_timestamp=time.time())
    assert d3.mode == "HYBRID_AI" and ctrl.hidden is not None and d3.actuate_relays is False
