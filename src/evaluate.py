import argparse
import json
import math
import os
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import torch
import traci
import traci.constants as tc

from src.baselines.controllers import (
    ActuatedBaseline,
    FixedTimeBaseline,
    MaxPressureBaseline,
    MaxPressureShielded,
)
from src.env.graph_builder import MAX_GREEN_PHASES, NetworkGraphBuilder
from src.env.safety_shield import NeuroSymbolicSafetyShield
from src.env.sumo_env import (
    DECISION_INTERVAL,
    HOLD_SECONDS,
    MIN_SWITCH_GAP,
    MIN_SWITCH_GAP_MULTI,
    YELLOW_DURATION,
    build_node_features,
    get_safe_green_phases,
    select_safe_fallback,
)
from src.model.unified_policy import UnifiedTrafficActorCritic

_ckpt_logged = False
ALL_RED_MAX_HOLD = 30  # seconds an all-red wrong-side fallback may be held before release


def resolve_checkpoint_path(path: str) -> str:
    # no fallback: a mistyped --model must not silently benchmark another checkpoint
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def parse_tripinfo(xml_path: str, warmup: int = 0):
    if not os.path.exists(xml_path):
        return [], []
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return [], []
    t_losses, w_times = [], []
    for ti in root.findall("tripinfo"):
        dep = float(ti.get("depart", "0.0"))
        if dep < warmup:
            continue
        t_losses.append(float(ti.get("timeLoss", "0.0")))
        w_times.append(float(ti.get("waitingTime", "0.0")))
    return t_losses, w_times


def build_aligned_action_mask(graph, tls_ids, raw_logics, shield, sat_flags, enable_shield=True):
    n_tl = len(tls_ids)
    max_p = graph.action_mask.shape[1]
    full_mask = np.zeros((n_tl, max_p), dtype=bool)
    for i, tl in enumerate(tls_ids):
        raw_phases = raw_logics[tl].phases
        g_phases = get_safe_green_phases(graph, tl, raw_phases)[:max_p]
        if not g_phases:
            full_mask[i, 0] = True
            continue
        full_mask[i, :len(g_phases)] = True
        if enable_shield:
            sat = bool(sat_flags[i]) if i < len(sat_flags) else False
            safe_flags = [
                shield.is_phase_safe(tl, raw_phases[rp].state, count_veto=False, saturated=sat)
                for rp in g_phases
            ]
            if any(safe_flags):
                for a_i, ok in enumerate(safe_flags):
                    full_mask[i, a_i] = bool(ok)
    return full_mask


def build_aligned_graph_edges(graph, tls_ids):
    if tls_ids == graph.tls_ids:
        return graph.edge_index, graph.edge_attr
    old_to_new = {graph.tl_to_idx[t]: new_i for new_i, t in enumerate(tls_ids) if t in graph.tl_to_idx}
    keep = [
        k for k in range(graph.edge_index.shape[1])
        if int(graph.edge_index[0, k]) in old_to_new and int(graph.edge_index[1, k]) in old_to_new
    ]
    if keep:
        remapped_index = np.array(
            [
                [old_to_new[int(graph.edge_index[0, k])] for k in keep],
                [old_to_new[int(graph.edge_index[1, k])] for k in keep],
            ],
            dtype=np.int64,
        )
        remapped_attr = graph.edge_attr[keep].astype(np.float32, copy=False)
        return remapped_index, remapped_attr
    n_tl = len(tls_ids)
    self_idx = np.array([list(range(n_tl)), list(range(n_tl))], dtype=np.int64).reshape(2, -1)
    self_attr = (
        np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (n_tl, 1))
        if n_tl > 0
        else np.zeros((0, 3), dtype=np.float32)
    )
    return self_idx, self_attr


def _count_wrong_side_exposure(tls_ids, links_cache, active_ws_lanes) -> int:
    if not active_ws_lanes:
        return 0
    conflicts = 0
    for tl in tls_ids:
        state = traci.trafficlight.getRedYellowGreenState(tl)
        links = links_cache[tl]
        exposed = False
        for j, s in enumerate(state):
            if j >= len(links) or not links[j] or s not in ('G', 'g'):
                continue
            for conn in links[j]:
                if (conn[0] in active_ws_lanes) or (conn[1] in active_ws_lanes):
                    exposed = True
                    break
            if exposed:
                break
        if exposed:
            conflicts += 1
    return conflicts


def _gini(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[arr >= 0.0]
    if arr.size == 0 or float(np.sum(arr)) <= 1e-12:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def run_single_eval(
    net_file,
    route_file,
    mode,
    model_path="models/policy_s42.pt",
    duration=1200,
    seed=42,
    blockage=False,
    wrong_side=False,
    scale=1.0,
    warmup=0,
    enable_shield=True,
    residual_alpha=0.5,
    sat_alpha=None,
    sensor_noise=0.0,
    sensor_dropout=0.0,
):
    global _ckpt_logged
    fd, tripinfo_path = tempfile.mkstemp(prefix="kairos_trip_", suffix=".xml")
    os.close(fd)

    args = [
        "sumo", "-n", net_file, "-r", route_file,
        "--no-step-log", "true", "--no-warnings", "true",
        "--ignore-route-errors", "true",
        "--tripinfo-output", tripinfo_path,
        "--tripinfo-output.write-unfinished", "true",
        "--time-to-teleport", "300", "--seed", str(seed), "--scale", str(scale),
    ]
    traci.start(args)

    veh_time_loss, veh_wait_time = {}, {}
    max_phase_starve_s = 0.0
    policy_decisions = 0
    override_min_green = 0
    override_shield = 0
    override_total = 0
    amb_depart, amb_transit, amb_completed, amb_censored = {}, [], [], []
    tot_co2_mg = idle_co2_mg = 0.0
    arrived_total = teleports = 0
    collisions = emerg_stops = box_stuck = ws_conflicts = 0
    pending = -1
    shield = NeuroSymbolicSafetyShield()

    try:
        traci_tls = set(traci.trafficlight.getIDList())
        graph = NetworkGraphBuilder(net_file)
        tls_ids = [t for t in graph.tls_ids if t in traci_tls]
        extra = traci_tls - set(tls_ids)
        if extra:
            print(f"[EVAL] {len(extra)} TLS not in graph, skipping: {sorted(extra)}", flush=True)
        tls_ids = [
            t for t in tls_ids
            if traci.trafficlight.getAllProgramLogics(t)
            and traci.trafficlight.getAllProgramLogics(t)[0].phases
        ]
        tls_set = set(tls_ids)

        in_lanes, out_lanes, raw_logics, links_cache, lane_to_edge = {}, {}, {}, {}, {}
        program_ids = {}
        safe_green_map = {}
        monitored_lanes = set()
        for tl in tls_ids:
            raw_logics[tl] = traci.trafficlight.getAllProgramLogics(tl)[0]
            program_ids[tl] = traci.trafficlight.getProgram(tl)
            safe_green_map[tl] = get_safe_green_phases(graph, tl, raw_logics[tl].phases)
            links = traci.trafficlight.getControlledLinks(tl)
            links_cache[tl] = links
            in_s, out_s = set(), set()
            for grp in links:
                for c in grp:
                    if c[0]:
                        in_s.add(c[0])
                    if c[1]:
                        out_s.add(c[1])
            in_lanes[tl] = sorted(in_s)
            out_lanes[tl] = sorted(out_s)
            monitored_lanes.update(in_s)
            monitored_lanes.update(out_s)

        lane_sub_vars = [
            tc.LAST_STEP_VEHICLE_HALTING_NUMBER,
            tc.LAST_STEP_VEHICLE_NUMBER,
            tc.LAST_STEP_MEAN_SPEED,
            tc.LAST_STEP_OCCUPANCY,
        ]
        for l_id in monitored_lanes:
            traci.lane.subscribe(l_id, lane_sub_vars)
            lane_to_edge[l_id] = traci.lane.getEdgeID(l_id)

        lane_sub_cache = traci.lane.getAllSubscriptionResults()

        sensor_rng = np.random.default_rng(seed + 10007)
        last_valid_lane = {}

        def lane_stats_fn(lane_id):
            d = lane_sub_cache.get(lane_id)
            if d is None:
                return 0, 0, 0.0, 0.0
            halt = float(d.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0))
            veh  = float(d.get(tc.LAST_STEP_VEHICLE_NUMBER, 0))
            spd  = float(d.get(tc.LAST_STEP_MEAN_SPEED, 0.0))
            occ  = float(d.get(tc.LAST_STEP_OCCUPANCY, 0.0))

            if sensor_dropout > 0.0 and sensor_rng.random() < sensor_dropout:
                return last_valid_lane.get(lane_id, (0, 0, 0.0, 0.0))

            if sensor_noise > 0.0:
                max_occ = 1.0 if occ <= 1.0 else 100.0
                halt = max(0.0, halt * (1.0 + sensor_rng.normal(0.0, sensor_noise)))
                veh  = max(halt, veh * (1.0 + sensor_rng.normal(0.0, sensor_noise)))
                spd  = max(0.0, spd * (1.0 + sensor_rng.normal(0.0, sensor_noise)))
                occ  = float(np.clip(occ * (1.0 + sensor_rng.normal(0.0, sensor_noise)), 0.0, max_occ))

            reading = (int(round(halt)), int(round(veh)), spd, occ)
            last_valid_lane[lane_id] = reading
            return reading

        learned = mode in ("kairos", "prior_only")
        if mode == "fixed":
            ctrl = FixedTimeBaseline(tls_ids)
        elif mode == "actuated":
            ctrl = ActuatedBaseline(tls_ids)
        elif mode == "maxpressure":
            ctrl = MaxPressureBaseline(tls_ids)
        elif mode == "maxpressure_shield":
            ctrl = MaxPressureShielded(tls_ids, shield)
        elif learned:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if mode == "prior_only":
                model = UnifiedTrafficActorCritic(residual_bound=0.0).to(device)
            else:
                resolved = resolve_checkpoint_path(model_path)
                ckpt = torch.load(resolved, map_location=device, weights_only=True)
                model_cfg = ckpt.get("model_config", {})
                model = UnifiedTrafficActorCritic(**model_cfg).to(device)
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                if not _ckpt_logged:
                    cfg_tag = (
                        f"GNN={int(model.use_gnn)} GRU={int(model.use_gru)} "
                        f"Prior={int(model.use_prior)} Shield={int(enable_shield)}"
                    )
                    print(
                        f"[EVAL] Loaded checkpoint: {resolved} "
                        f"(ep={ckpt.get('episode', '?')}, val={ckpt.get('best_val', 0.0):+.2%}, {cfg_tag})",
                        flush=True,
                    )
                    _ckpt_logged = True
            model.eval()

            eval_edge_index, eval_edge_attr = build_aligned_graph_edges(graph, tls_ids)
            edge_index = torch.tensor(eval_edge_index, dtype=torch.long, device=device)
            edge_attr = torch.tensor(eval_edge_attr, dtype=torch.float32, device=device)
            hidden = model.init_hidden(len(tls_ids), device)
            node_min_green = np.array([
                float(MIN_SWITCH_GAP if len(safe_green_map[tl]) <= 2 else MIN_SWITCH_GAP_MULTI)
                for tl in tls_ids
            ], dtype=np.float32)
            green_timer = node_min_green.copy()
            curr_act = np.zeros(len(tls_ids), dtype=np.int64)
            phase_since_green = np.zeros((len(tls_ids), MAX_GREEN_PHASES), dtype=np.float32)
            yellow_timer = np.zeros(len(tls_ids), dtype=np.int32)
            pending_green = [None] * len(tls_ids)
            last_logits_np = None
            last_sat_flags = np.zeros(len(tls_ids), dtype=bool)
            all_red = np.zeros(len(tls_ids), dtype=bool)
            all_red_start = np.zeros(len(tls_ids), dtype=np.int32)

            for tl in tls_ids:
                gp = safe_green_map[tl]
                if gp:
                    traci.trafficlight.setPhase(tl, gp[0])
                    traci.trafficlight.setPhaseDuration(tl, HOLD_SECONDS)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        veh_sub_vars = [
            tc.VAR_CO2EMISSION,
            tc.VAR_SPEED,
            tc.VAR_ROAD_ID,
            tc.VAR_TIMELOSS,
            tc.VAR_ACCUMULATED_WAITING_TIME,
        ]
        emg_ids = set()

        ws_windows = []
        if wrong_side:
            candidate_in_lanes = sorted({
                l for tl in tls_ids if len(safe_green_map[tl]) >= 2 for l in in_lanes[tl]
            })
            if candidate_in_lanes:
                l1 = candidate_in_lanes[len(candidate_in_lanes) // 3]
                l2 = candidate_in_lanes[(2 * len(candidate_in_lanes)) // 3]
                ws_windows = [
                    (int(duration * 0.25), int(duration * 0.25) + 25, l1),
                    (int(duration * 0.60), int(duration * 0.60) + 25, l2),
                ]

        for step in range(duration):
            active_ws = set()
            if ws_windows:
                for t_start, t_end, ws_lane in ws_windows:
                    if t_start <= step < t_end:
                        active_ws.add(ws_lane)
                shield.active_wrong_side_lanes = active_ws

            if blockage and step == int(duration * 0.4):
                controlled_out_edges = sorted({
                    lane_to_edge[l] for tl in tls_ids for l in out_lanes[tl]
                    if l in lane_to_edge and not lane_to_edge[l].startswith(":")
                })
                edges = controlled_out_edges or [e for e in traci.edge.getIDList() if not e.startswith(":")]
                target_e = "A1B1" if "A1B1" in edges else (edges[len(edges) // 2] if edges else None)
                if target_e:
                    traci.edge.setDisallowed(target_e, ["passenger", "motorcycle", "bus"])
                    shield.blocked_edges.add(target_e)
                    for v in traci.vehicle.getIDList():
                        try:
                            if target_e in traci.vehicle.getRoute(v):
                                traci.vehicle.rerouteTraveltime(v, currentTravelTimes=True)
                        except Exception:
                            pass

            if not learned:
                ctrl.step(step)
            elif len(tls_ids) > 0:
                for i, tl in enumerate(tls_ids):
                    if yellow_timer[i] > 0:
                        yellow_timer[i] -= 1
                        if yellow_timer[i] == 0 and pending_green[i] is not None:
                            traci.trafficlight.setPhase(tl, pending_green[i])
                            traci.trafficlight.setPhaseDuration(tl, HOLD_SECONDS)
                            pending_green[i] = None

                if step % DECISION_INTERVAL == 0:
                    lane_sub_cache = traci.lane.getAllSubscriptionResults()
                    shield.begin_step()
                    emg_overrides = (
                        shield.compute_emergency_overrides(
                            step, tls_set, safe_green_map, raw_logics, emergency_ids=emg_ids
                        )
                        if enable_shield
                        else {}
                    )
                    emg_lanes = set()
                    for vid in list(emg_ids):
                        try:
                            emg_lanes.add(traci.vehicle.getLaneID(vid))
                        except traci.TraCIException:
                            emg_ids.discard(vid)

                    feats, sat_flags = build_node_features(
                        tls_ids, in_lanes, out_lanes, graph, raw_logics,
                        links_cache, curr_act, green_timer, lane_stats_fn, emg_lanes, phase_since_green,
                        blocked_edges=shield.blocked_edges, lane_to_edge=lane_to_edge,
                        return_sat_flags=True,
                    )
                    last_sat_flags = sat_flags
                    mask = build_aligned_action_mask(
                        graph, tls_ids, raw_logics, shield, sat_flags, enable_shield=enable_shield
                    )

                    x_t = torch.tensor(feats, dtype=torch.float32, device=device)
                    m_t = torch.tensor(mask, dtype=torch.bool, device=device)

                    if sat_alpha is not None:
                        scale_np = np.where(sat_flags, float(sat_alpha), float(residual_alpha)).astype(np.float32)
                        res_scale = torch.tensor(scale_np, dtype=torch.float32, device=device)
                    else:
                        res_scale = float(residual_alpha)

                    with torch.no_grad():
                        logits, _, _, hidden = model.forward(
                            x_t, edge_index, edge_attr, m_t, hidden, residual_scale=res_scale
                        )
                        logits_np = logits.cpu().numpy()
                        last_logits_np = np.where(np.isfinite(logits_np), logits_np, -1e9)
                        actions = np.argmax(last_logits_np, axis=-1)

                    for i, tl in enumerate(tls_ids):
                        if yellow_timer[i] > 0:
                            continue
                        g_phases = safe_green_map[tl]
                        if not g_phases:
                            continue
                        raw_phases = raw_logics[tl].phases
                        if curr_act[i] >= len(g_phases):
                            curr_act[i] = int(curr_act[i]) % len(g_phases)
                        curr_raw = g_phases[curr_act[i]]
                        sat = bool(sat_flags[i])

                        if all_red[i]:
                            # Currently all-red from the wrong-side fallback. Exit only when a
                            # safe green phase exists (or an emergency override arrives), or
                            # after ALL_RED_MAX_HOLD seconds to avoid a permanent deadlock.
                            exit_candidates = []
                            if tl in emg_overrides and emg_overrides[tl] in g_phases:
                                exit_candidates = [emg_overrides[tl]]
                            else:
                                for rp in g_phases:
                                    if (
                                        not shield.has_wrong_side_conflict(tl, raw_phases[rp].state)
                                        and shield.is_phase_safe(tl, raw_phases[rp].state, count_veto=False, saturated=sat)
                                    ):
                                        exit_candidates.append(rp)
                            if exit_candidates and (step - all_red_start[i]) >= YELLOW_DURATION:
                                best_rp = max(
                                    exit_candidates,
                                    key=lambda rp: (
                                        float(last_logits_np[i][g_phases.index(rp)])
                                        if last_logits_np is not None else 0.0
                                    ),
                                )
                                # setRedYellowGreenState switches SUMO to an online program;
                                # restore the original program so setPhase works again.
                                try:
                                    traci.trafficlight.setProgram(tl, program_ids[tl])
                                except Exception:
                                    pass
                                traci.trafficlight.setPhase(tl, best_rp)
                                traci.trafficlight.setPhaseDuration(tl, HOLD_SECONDS)
                                curr_act[i] = g_phases.index(best_rp)
                                green_timer[i] = 0.0
                                all_red[i] = False
                                if tl in emg_overrides and emg_overrides[tl] == best_rp:
                                    shield.emergency_overrides += 1
                                continue
                            if (step - all_red_start[i]) >= ALL_RED_MAX_HOLD:
                                release_a = min(
                                    range(len(g_phases)),
                                    key=lambda a_i: shield.max_downstream_occupancy(
                                        tl, raw_phases[g_phases[a_i]].state
                                    ),
                                )
                                try:
                                    traci.trafficlight.setProgram(tl, program_ids[tl])
                                except Exception:
                                    pass
                                traci.trafficlight.setPhase(tl, g_phases[release_a])
                                traci.trafficlight.setPhaseDuration(tl, HOLD_SECONDS)
                                curr_act[i] = release_a
                                green_timer[i] = 0.0
                                all_red[i] = False
                                continue
                            continue

                        if tl in emg_overrides and emg_overrides[tl] in g_phases:
                            chosen_raw = emg_overrides[tl]
                            act_idx = g_phases.index(chosen_raw)
                            shield.emergency_overrides += 1
                        else:
                            act_idx = int(actions[i]) % len(g_phases)
                            chosen_raw = g_phases[act_idx]
                            curr_ws_danger = (
                                enable_shield and shield.has_wrong_side_conflict(tl, raw_phases[curr_raw].state)
                            )
                            policy_decisions += 1
                            overridden_here = False
                            can_switch = (green_timer[i] >= node_min_green[i]) or curr_ws_danger
                            if chosen_raw != curr_raw and not can_switch:
                                chosen_raw, act_idx = curr_raw, int(curr_act[i])
                                override_min_green += 1
                                overridden_here = True
                            forced_max_red = False
                            max_red_cap_s = float(os.environ.get("KAIROS_MAX_RED_CAP", "150.0"))
                            if enable_shield and max_red_cap_s > 0.0 and can_switch and (not curr_ws_danger) and (not emg_ids) and len(g_phases) > 1:
                                starve_vec = phase_since_green[i, :len(g_phases)]
                                worst_idx = int(np.argmax(starve_vec))
                                if float(starve_vec[worst_idx]) >= max_red_cap_s and worst_idx != int(curr_act[i]):
                                    cand_raw = g_phases[worst_idx]
                                    if not shield.has_wrong_side_conflict(tl, raw_phases[cand_raw].state):
                                        chosen_raw, act_idx = cand_raw, worst_idx
                                        override_shield += 1
                                        overridden_here = True
                                        forced_max_red = True
                            if enable_shield and can_switch and (not forced_max_red) and not shield.is_phase_safe(
                                tl, raw_phases[chosen_raw].state,
                                count_veto=(chosen_raw != curr_raw or curr_ws_danger), saturated=sat
                            ):
                                chosen_raw, act_idx = select_safe_fallback(
                                    tl, g_phases, raw_phases, shield,
                                    last_logits_np[i], int(curr_act[i]), float(green_timer[i]), saturated=sat,
                                )
                                override_shield += 1
                                overridden_here = True
                            if overridden_here:
                                override_total += 1

                        if chosen_raw is None:
                            # Every green phase serves a wrong-side lane: hold all-red until a
                            # safe phase returns or ALL_RED_MAX_HOLD expires.
                            traci.trafficlight.setRedYellowGreenState(tl, shield.all_red_state(tl))
                            all_red[i] = True
                            all_red_start[i] = step
                            green_timer[i] = 0.0
                            continue

                        if chosen_raw != curr_raw:
                            y_raw = graph.yellow_map.get(tl, {}).get(curr_raw)
                            if y_raw is not None:
                                traci.trafficlight.setPhase(tl, y_raw)
                                traci.trafficlight.setPhaseDuration(tl, HOLD_SECONDS)
                                yellow_timer[i] = YELLOW_DURATION
                                pending_green[i] = chosen_raw
                            else:
                                traci.trafficlight.setPhase(tl, chosen_raw)
                                traci.trafficlight.setPhaseDuration(tl, HOLD_SECONDS)
                            curr_act[i] = act_idx
                            green_timer[i] = 0.0
                elif enable_shield and (active_ws or (emg_ids and step % 2 == 0)):
                    shield.begin_step()
                    emg_overrides = (
                        shield.compute_emergency_overrides(
                            step, tls_set, safe_green_map, raw_logics, emergency_ids=emg_ids
                        )
                        if emg_ids
                        else {}
                    )
                    for i, tl in enumerate(tls_ids):
                        if yellow_timer[i] > 0:
                            continue
                        g_phases = safe_green_map[tl]
                        if not g_phases:
                            continue
                        raw_phases = raw_logics[tl].phases
                        if curr_act[i] >= len(g_phases):
                            curr_act[i] = int(curr_act[i]) % len(g_phases)
                        curr_raw = g_phases[curr_act[i]]
                        if all_red[i]:
                            continue
                        chosen_raw, act_idx = curr_raw, int(curr_act[i])
                        if active_ws and shield.has_wrong_side_conflict(tl, raw_phases[curr_raw].state):
                            shield.is_phase_safe(
                                tl, raw_phases[curr_raw].state,
                                count_veto=True, saturated=bool(last_sat_flags[i]),
                            )
                            chosen_raw, act_idx = select_safe_fallback(
                                tl, g_phases, raw_phases, shield,
                                (last_logits_np[i][:len(g_phases)] if last_logits_np is not None
                                 else np.zeros(len(g_phases), dtype=np.float32)),
                                int(curr_act[i]), float(green_timer[i]),
                                saturated=bool(last_sat_flags[i]),
                            )
                        elif tl in emg_overrides and emg_overrides[tl] in g_phases and emg_overrides[tl] != curr_raw:
                            chosen_raw = emg_overrides[tl]
                            act_idx = g_phases.index(chosen_raw)
                            shield.emergency_overrides += 1

                        if chosen_raw is None:
                            traci.trafficlight.setRedYellowGreenState(tl, shield.all_red_state(tl))
                            all_red[i] = True
                            all_red_start[i] = step
                            green_timer[i] = 0.0
                            continue

                        if chosen_raw != curr_raw:
                            y_raw = graph.yellow_map.get(tl, {}).get(curr_raw)
                            if y_raw is not None:
                                traci.trafficlight.setPhase(tl, y_raw)
                                traci.trafficlight.setPhaseDuration(tl, HOLD_SECONDS)
                                yellow_timer[i] = YELLOW_DURATION
                                pending_green[i] = chosen_raw
                            else:
                                traci.trafficlight.setPhase(tl, chosen_raw)
                                traci.trafficlight.setPhaseDuration(tl, HOLD_SECONDS)
                            curr_act[i] = act_idx
                            green_timer[i] = 0.0

                green_timer += 1.0
                phase_since_green += 1.0
                for i in range(len(tls_ids)):
                    phase_since_green[i, curr_act[i]] = 0.0
                    n_valid = len(safe_green_map.get(tls_ids[i], ()))
                    if n_valid > 1:
                        cur_max = float(np.max(phase_since_green[i, :n_valid]))
                        if cur_max > max_phase_starve_s:
                            max_phase_starve_s = cur_max

            if active_ws:
                ws_conflicts += _count_wrong_side_exposure(tls_ids, links_cache, active_ws)

            traci.simulationStep()

            for vid in traci.simulation.getDepartedIDList():
                traci.vehicle.subscribe(vid, veh_sub_vars)
                if traci.vehicle.getVehicleClass(vid) == "emergency":
                    amb_depart[vid] = step
                    emg_ids.add(vid)

            teleports += traci.simulation.getStartingTeleportNumber()
            try:
                collisions += traci.simulation.getCollidingVehiclesNumber()
                emerg_stops += traci.simulation.getEmergencyStoppingVehiclesNumber()
            except Exception:
                pass

            veh_subs = traci.vehicle.getAllSubscriptionResults()
            sample_delay = (step % 5 == 0)
            for v, vd in veh_subs.items():
                if sample_delay:
                    tl_v = vd.get(tc.VAR_TIMELOSS, -1.0)
                    wt_v = vd.get(tc.VAR_ACCUMULATED_WAITING_TIME, -1.0)
                    if tl_v >= 0.0:
                        veh_time_loss[v] = tl_v
                    if wt_v >= 0.0:
                        veh_wait_time[v] = wt_v
                if step >= warmup:
                    c = vd.get(tc.VAR_CO2EMISSION, -1.0)
                    spd = vd.get(tc.VAR_SPEED, 1.0)
                    if c > 0.0:
                        tot_co2_mg += c
                        if 0.0 <= spd < 0.5:
                            idle_co2_mg += c
                    if 0.0 <= spd < 0.5 and str(vd.get(tc.VAR_ROAD_ID, "")).startswith(":"):
                        box_stuck += 1

            for arr in traci.simulation.getArrivedIDList():
                emg_ids.discard(arr)
                if step >= warmup:
                    arrived_total += 1
                if arr in amb_depart:
                    dt_amb = step - amb_depart.pop(arr)
                    amb_transit.append(dt_amb)
                    amb_completed.append(dt_amb)

        try:
            pending = len(traci.simulation.getPendingVehicles())
        except Exception:
            pending = -1
    finally:
        try:
            traci.close()
        except Exception:
            pass

    t_losses, w_times = parse_tripinfo(tripinfo_path, warmup=warmup)
    try:
        os.remove(tripinfo_path)
    except OSError:
        pass

    if not t_losses:
        if warmup > 0:
            print(
                f"[WARN] No vehicles departed at or after --warmup {warmup}s "
                f"(route ends early); falling back to all-step sampled metrics.",
                flush=True,
            )
        t_losses = list(veh_time_loss.values())
    if not w_times:
        w_times = list(veh_wait_time.values())

    for _, dep_t in amb_depart.items():
        dt_amb = duration - dep_t
        amb_transit.append(dt_amb)
        amb_censored.append(dt_amb)

    shield_active = (learned and enable_shield) or (mode == "maxpressure_shield")
    return {
        "timeloss_s": float(np.mean(t_losses)) if t_losses else 0.0,
        "timeloss_p95_s": float(np.percentile(t_losses, 95)) if t_losses else 0.0,
        "acc_wait_s": float(np.mean(w_times)) if w_times else 0.0,
        "wait_p95_s": float(np.percentile(w_times, 95)) if w_times else 0.0,
        "idle_co2_kg": idle_co2_mg / 1_000_000.0,
        "tot_co2_kg": tot_co2_mg / 1_000_000.0,
        "amb_s": float(np.mean(amb_transit)) if amb_transit else 0.0,
        "amb_completed_n": len(amb_completed),
        "amb_censored_n": len(amb_censored),
        "amb_completed_median_s": float(np.median(amb_completed)) if amb_completed else 0.0,
        "amb_completed_p95_s": float(np.percentile(amb_completed, 95)) if amb_completed else 0.0,
        "arrived": arrived_total,
        "pending": pending,
        "teleports": teleports,
        "vetoes": shield.veto_count if shield_active else 0,
        "veto_blocked": shield.blocked_vetoes if shield_active else 0,
        "veto_spill": shield.spillback_vetoes if shield_active else 0,
        "veto_wrong": shield.wrong_side_vetoes if shield_active else 0,
        "collisions": collisions,
        "emerg_stops": emerg_stops,
        "box_stuck_s": box_stuck,
        "ws_conflicts": ws_conflicts,
        "timeloss_p99_s": float(np.percentile(t_losses, 99)) if t_losses else 0.0,
        "wait_max_s": float(np.max(w_times)) if w_times else 0.0,
        "wait_gini": _gini(w_times),
        "max_phase_starve_s": float(max_phase_starve_s),
        "override_rate_pct": (100.0 * override_total / policy_decisions) if policy_decisions > 0 else 0.0,
        "override_min_green_pct": (100.0 * override_min_green / policy_decisions) if policy_decisions > 0 else 0.0,
        "override_shield_pct": (100.0 * override_shield / policy_decisions) if policy_decisions > 0 else 0.0,
    }


def paired_line(label, a, b, lower_is_better=True):
    d = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    n = len(d)
    ref_mean = float(np.mean(b))
    if abs(ref_mean) < 1e-9:
        pct = 0.0 if abs(float(d.mean())) < 1e-9 else float("nan")
    else:
        pct = 100.0 * float(d.mean()) / ref_mean
    wins = int((d < 0).sum() if lower_is_better else (d > 0).sum())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    t = float(d.mean()) / (sd / math.sqrt(n)) if sd > 0 and n > 1 else float("nan")
    return f"   {label:12s} {pct:+6.1f}% | better in {wins}/{n} seeds | t={t:+.2f}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensor-noise", type=float, default=0.0, help="Relative Gaussian std on CCTV perception (e.g. 0.15 for 15 percent)")
    parser.add_argument("--sensor-dropout", type=float, default=0.0, help="Per-lane frame dropout probability (e.g. 0.10 for 10 percent)")
    parser.add_argument("--residual-alpha", type=float, default=0.5, help="Scale on the learned correction at inference")
    parser.add_argument("--sat-alpha", type=float, default=None, help="Optional residual scale on saturated junctions (congestion-gated)")
    parser.add_argument("--net", default="net/delhi_cp.net.xml")
    parser.add_argument("--route", default="demand/delhi_cp.rou.xml")
    parser.add_argument("--duration", type=int, default=1200)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--blockage", action="store_true")
    parser.add_argument("--wrong-side", action="store_true")
    parser.add_argument("--no-shield", action="store_true", help="Disable safety shield for learned/prior_only ablation")
    parser.add_argument("--model", default="models/policy_s42.pt")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--first-seed", type=int, default=42)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--out-json", type=str, default=None, help="Export JSON results to this path")
    parser.add_argument(
        "--modes", nargs="+",
        choices=["fixed", "actuated", "maxpressure", "maxpressure_shield", "prior_only", "kairos"],
        default=["fixed", "actuated", "maxpressure", "maxpressure_shield", "prior_only", "kairos"],
    )
    parser.add_argument("--min-gap", type=float, default=None, help="override MIN_SWITCH_GAP (2-phase)")
    parser.add_argument("--min-gap-multi", type=float, default=None, help="override MIN_SWITCH_GAP_MULTI")
    parser.add_argument("--interval", type=int, default=None, help="override DECISION_INTERVAL")
    parser.add_argument("--two-phase-occ", type=float, default=None, help="override 2-phase downstream-occ penalty coef (default 0.0)")
    args = parser.parse_args()
    if args.min_gap is not None:
        MIN_SWITCH_GAP = args.min_gap
    if args.min_gap_multi is not None:
        MIN_SWITCH_GAP_MULTI = args.min_gap_multi
    if args.interval is not None:
        DECISION_INTERVAL = args.interval
    if args.two_phase_occ is not None:
        import src.env.sumo_env as _se
        _se.TWO_PHASE_OCC_COEF = args.two_phase_occ

    if "kairos" in args.modes:
        try:
            resolve_checkpoint_path(args.model)
        except FileNotFoundError as e:
            print(f"[EVAL] WARNING: skipping kairos -> {e}", flush=True)
            args.modes = [m for m in args.modes if m != "kairos"]

    enable_shield = not args.no_shield
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    alpha_tag = (
        f"alpha={args.residual_alpha} (sat={args.sat_alpha})"
        if args.sat_alpha is not None
        else f"alpha={args.residual_alpha}"
    )
    print(
        f"\n=== BENCHMARK: {args.net} | {args.route} | Blockage={args.blockage} | WrongSide={args.wrong_side} | "
        f"Shield={enable_shield} | {alpha_tag} | {args.duration}s (warmup={args.warmup}s) | scale={args.scale} | seeds {seeds} | Noise={args.sensor_noise:.0%} | Drop={args.sensor_dropout:.0%} ==="
    )
    res = {m: [] for m in args.modes}
    for s in seeds:
        for m in args.modes:
            r = run_single_eval(
                args.net, args.route, m, model_path=args.model, duration=args.duration,
                seed=s, blockage=args.blockage, wrong_side=args.wrong_side,
                scale=args.scale, warmup=args.warmup, enable_shield=enable_shield,
                residual_alpha=args.residual_alpha, sat_alpha=args.sat_alpha,
                sensor_noise=args.sensor_noise, sensor_dropout=args.sensor_dropout,
            )
            res[m].append(r)
            ws_str = f" | ws_conflicts {r['ws_conflicts']:2d}s" if args.wrong_side else ""
            print(
                f"  seed {s} {m:18s} | TimeLoss {r['timeloss_s']:6.2f}s (p95 {r['timeloss_p95_s']:6.1f}s) | "
                f"AccWait {r['acc_wait_s']:6.2f}s | CO2 {r['tot_co2_kg']:6.2f}kg | Amb {r['amb_s']:5.1f}s | "
                f"arrived {r['arrived']:4d} | pending {r['pending']:3d} | teleports {r['teleports']:2d} | "
                f"vetoes {r['vetoes']} (blocked {r['veto_blocked']}/spill {r['veto_spill']}/wrong {r['veto_wrong']}) | "
                f"box_stuck {r['box_stuck_s']}s{ws_str}",
                flush=True,
            )

    keys = ["timeloss_s", "timeloss_p95_s", "timeloss_p99_s", "acc_wait_s", "wait_p95_s", "wait_max_s", "wait_gini", "max_phase_starve_s", "tot_co2_kg", "amb_s", "amb_completed_n", "amb_censored_n", "amb_completed_median_s", "amb_completed_p95_s", "arrived", "pending", "box_stuck_s", "override_rate_pct"]
    if args.wrong_side:
        keys.append("ws_conflicts")
    summary = {}
    print("\n=== mean +/- std over seeds ===")
    for m in args.modes:
        ddof = 1 if len(res[m]) > 1 else 0
        summary[m] = {
            k: {
                "mean": float(np.mean([r[k] for r in res[m]])),
                "std": float(np.std([r[k] for r in res[m]], ddof=ddof)),
            }
            for k in keys
        }
        cells = " | ".join(f"{k} {summary[m][k]['mean']:.2f}+/-{summary[m][k]['std']:.2f}" for k in keys)
        print(f"  {m:18s} {cells}")

    for ref in ("maxpressure", "prior_only", "actuated"):
        if ref not in res:
            continue
        for m in args.modes:
            if m == ref:
                continue
            print(f"\n{m} vs {ref} (negative % = {m} better, except 'arrived' where higher is better)")
            for k, lbl, low in [
                ("timeloss_s", "time loss", True),
                ("timeloss_p95_s", "p95 loss", True),
                ("tot_co2_kg", "CO2", True),
                ("amb_s", "ambulance", True),
                ("arrived", "arrived", False),
            ]:
                print(paired_line(lbl, [r[k] for r in res[m]], [r[k] for r in res[ref]], low))

    if args.out_json:
        out_dir = os.path.dirname(args.out_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({
                "sensor_noise": args.sensor_noise,
                "sensor_dropout": args.sensor_dropout,
                "residual_alpha": args.residual_alpha,
                "sat_alpha": args.sat_alpha,
                "net": args.net,
                "route": args.route,
                "duration": args.duration,
                "warmup": args.warmup,
                "scale": args.scale,
                "blockage": args.blockage,
                "wrong_side": args.wrong_side,
                "enable_shield": enable_shield,
                "seeds": seeds,
                "model": args.model,
                "per_seed": res,
                "summary": summary,
            }, f, indent=2)
        print(f"\n[EVAL] Exported structured results -> {args.out_json}", flush=True)