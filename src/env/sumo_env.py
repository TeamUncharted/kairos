import os
import random
import sys

import gymnasium as gym
import numpy as np

sumo_home = os.environ.get("SUMO_HOME", "").rstrip("\\/")
if sumo_home:
    tools_path = os.path.join(sumo_home, "tools")
    if tools_path not in sys.path:
        sys.path.append(tools_path)

import traci
import traci.constants as tc

from src.env.graph_builder import MAX_GREEN_PHASES, NetworkGraphBuilder
from src.env.safety_shield import NeuroSymbolicSafetyShield

PHASE_FEAT_DIM = 6
NODE_FEATURE_DIM = 10 + MAX_GREEN_PHASES * PHASE_FEAT_DIM
YELLOW_DURATION = 3
MIN_GREEN_ACTUAL = 5
MIN_SWITCH_GAP = YELLOW_DURATION + MIN_GREEN_ACTUAL
MIN_SWITCH_GAP_MULTI = YELLOW_DURATION + 8
DECISION_INTERVAL = 4
TWO_PHASE_OCC_COEF = 0.0
HOLD_SECONDS = 3600


def get_safe_green_phases(graph, tl: str, raw_phases) -> list:
    gp = graph.green_phases.get(tl)
    if gp:
        valid = [idx for idx in gp if 0 <= idx < len(raw_phases)]
        if valid:
            return valid[:MAX_GREEN_PHASES]
    inferred = [
        idx for idx, p in enumerate(raw_phases)
        if ('G' in getattr(p, "state", "") or 'g' in getattr(p, "state", ""))
        and ('y' not in getattr(p, "state", "").lower())
    ]
    if inferred:
        return inferred[:MAX_GREEN_PHASES]
    return [0] if len(raw_phases) > 0 else []


def is_junction_saturated(num_g: int, in_occ_mean: float, max_out_occ: float) -> bool:
    return (num_g >= 3) and (in_occ_mean > 0.50) and (max_out_occ > 0.50)


def compute_per_phase_features(
    tl, graph, raw_logics, links_cache, lane_stats_fn, curr_act_idx, phase_wait_timers,
    green_timer_val=0.0, in_occ_mean=0.0, max_out_occ=0.0,
    blocked_edges=None, lane_to_edge=None
) -> np.ndarray:
    p_feats = np.zeros((MAX_GREEN_PHASES, PHASE_FEAT_DIM), dtype=np.float32)
    tl_logic = raw_logics.get(tl)
    raw_phases = getattr(tl_logic, "phases", ()) if tl_logic is not None else ()
    g_phases = get_safe_green_phases(graph, tl, raw_phases)
    num_g = len(g_phases)
    links = links_cache.get(tl, [])
    blocked_edges = blocked_edges or ()
    lane_to_edge = lane_to_edge or {}

    is_two_phase = (num_g <= 2)
    saturated = is_junction_saturated(num_g, in_occ_mean, max_out_occ)

    for a_idx, raw_p_idx in enumerate(g_phases):
        if raw_p_idx < 0 or raw_p_idx >= len(raw_phases):
            continue
        state = raw_phases[raw_p_idx].state
        seen_up, seen_down, seen_down_pri = set(), set(), set()
        up_halt_raw = 0.0
        up_halt_cap = 0.0
        up_mov_sum = 0.0
        max_up_occ = 0.0
        down_halt_raw = 0.0
        down_backpressure = 0.0
        max_down_occ = 0.0
        blocked_pri = 0
        unblocked_pri = 0

        for j, s in enumerate(state):
            if j < len(links) and links[j] and s in ('G', 'g'):
                for conn in links[j]:
                    up_l, down_l = conn[0], conn[1]
                    if up_l and up_l not in seen_up:
                        seen_up.add(up_l)
                        halt, tot, _, u_occ = lane_stats_fn(up_l)
                        moving = max(0, tot - halt)
                        up_halt_raw += halt
                        up_halt_cap += halt * (1.0 + 1.5 * (u_occ ** 2))
                        up_mov_sum += moving
                        if u_occ > max_up_occ:
                            max_up_occ = u_occ
                    if down_l:
                        if s == 'G' and down_l not in seen_down_pri:
                            seen_down_pri.add(down_l)
                            is_blk = False
                            if blocked_edges:
                                d_edge = lane_to_edge.get(down_l)
                                if d_edge is None:
                                    d_edge = lane_to_edge[down_l] = traci.lane.getEdgeID(down_l)
                                if d_edge in blocked_edges:
                                    is_blk = True
                            if is_blk:
                                blocked_pri += 1
                            else:
                                unblocked_pri += 1
                        if down_l not in seen_down:
                            seen_down.add(down_l)
                            d_halt, _, _, d_occ = lane_stats_fn(down_l)
                            down_halt_raw += d_halt
                            down_backpressure += d_halt * (1.0 + 1.5 * (d_occ ** 2))
                            if d_occ > max_down_occ:
                                max_down_occ = d_occ

        predominantly_blocked = (blocked_pri > 0 and blocked_pri >= unblocked_pri)
        has_demand = (up_halt_raw + up_mov_sum) > 0.0
        is_curr = 1.0 if a_idx == int(curr_act_idx) else 0.0
        starve_norm = 0.0 if is_curr > 0.5 else min(phase_wait_timers[a_idx] / 90.0, 2.0)

        if is_two_phase:
            pressure = (1.0 * up_halt_raw - 1.0 * down_halt_raw - TWO_PHASE_OCC_COEF * (max_down_occ ** 3)) / 25.0
            if predominantly_blocked:
                pressure -= 3.5
            if is_curr > 0.5:
                pressure += 0.02
        else:
            up_urgency = 10.0 * (max_up_occ ** 3)
            down_penalty = 8.5 * (max_down_occ ** 3)
            up_demand = 1.5 * up_halt_cap + 0.65 * up_mov_sum + up_urgency
            pressure = (up_demand - 0.75 * down_backpressure - down_penalty) / 25.0

            if predominantly_blocked:
                pressure -= 3.5
            elif is_curr > 0.5 and has_demand:
                if saturated:
                    if green_timer_val < 20.0:
                        pressure += 1.15
                    elif green_timer_val > 26.0:
                        pressure -= min(2.4, 0.12 * (green_timer_val - 26.0))
                else:
                    if green_timer_val < 24.0:
                        pressure += 0.38
                    elif green_timer_val > 32.0:
                        pressure -= min(1.2, 0.04 * (green_timer_val - 32.0))
            elif is_curr < 0.5 and up_halt_raw > 0.0:
                if saturated and phase_wait_timers[a_idx] > 32.0:
                    pressure += min(1.2, 0.035 * (phase_wait_timers[a_idx] - 32.0))
                elif not saturated and phase_wait_timers[a_idx] > 45.0:
                    pressure += min(0.45, 0.012 * (phase_wait_timers[a_idx] - 45.0))

        p_feats[a_idx] = [
            float(np.clip(pressure, -5.0, 5.0)),
            min(up_halt_raw / 25.0, 5.0),
            min(up_mov_sum / 25.0, 5.0),
            min(max_down_occ, 1.0),
            starve_norm,
            is_curr,
        ]
    return p_feats


def build_node_features(
    tls_ids, in_lanes, out_lanes, graph, raw_logics, links_cache,
    curr_action_idx, green_timer, lane_stats_fn, emg_lanes, phase_since_green=None,
    blocked_edges=None, lane_to_edge=None, return_sat_flags=False
):
    num_nodes = len(tls_ids)
    feats = np.zeros((num_nodes, NODE_FEATURE_DIM), dtype=np.float32)
    sat_flags = np.zeros(num_nodes, dtype=bool)

    for i, tl in enumerate(tls_ids):
        in_l = in_lanes[tl]
        out_l = out_lanes[tl]

        in_halt, in_tot, spd_sum, occ_sum, max_in_q = 0, 0, 0.0, 0.0, 0
        has_emg = 0.0
        for l in in_l:
            h, t, s, o = lane_stats_fn(l)
            in_halt += h
            in_tot += t
            spd_sum += s
            occ_sum += o
            if h > max_in_q:
                max_in_q = h
            if l in emg_lanes:
                has_emg = 1.0

        in_moving = max(0, in_tot - in_halt)
        in_spd = (spd_sum / len(in_l)) if in_l else 10.0
        in_occ = (occ_sum / len(in_l)) if in_l else 0.0

        out_halt, max_out_occ = 0, 0.0
        for l in out_l:
            h, _, _, o = lane_stats_fn(l)
            out_halt += h
            if o > max_out_occ:
                max_out_occ = o

        raw_phases = getattr(raw_logics.get(tl), "phases", ())
        num_g = max(1, len(get_safe_green_phases(graph, tl, raw_phases)))
        sat_flags[i] = is_junction_saturated(num_g, in_occ, max_out_occ)

        wait_arr = (
            phase_since_green[i]
            if phase_since_green is not None
            else np.zeros(MAX_GREEN_PHASES, dtype=np.float32)
        )
        p_feats = compute_per_phase_features(
            tl, graph, raw_logics, links_cache, lane_stats_fn,
            curr_action_idx[i], wait_arr, float(green_timer[i]),
            in_occ_mean=float(in_occ), max_out_occ=float(max_out_occ),
            blocked_edges=blocked_edges, lane_to_edge=lane_to_edge,
        )

        feats[i, :10] = [
            min(in_halt / 30.0, 5.0),
            min(in_moving / 30.0, 5.0),
            min(in_spd / 15.0, 2.0),
            min(in_occ, 1.0),
            min(max_in_q / 20.0, 5.0),
            min(out_halt / 30.0, 5.0),
            min(max_out_occ, 1.0),
            curr_action_idx[i] / float(num_g),
            min(green_timer[i] / 60.0, 2.0),
            has_emg,
        ]
        feats[i, 10:] = p_feats.reshape(-1)

    if return_sat_flags:
        return feats, sat_flags
    return feats


def select_safe_fallback(
    tl: str,
    g_phases: list,
    raw_phases: list,
    shield: NeuroSymbolicSafetyShield,
    phase_scores: np.ndarray,
    curr_act_idx: int,
    green_timer_val: float,
    saturated: bool = False,
):
    safe_candidates = []
    no_wrong_side = []
    for a_i, rp in enumerate(g_phases):
        st = raw_phases[rp].state
        if not shield.has_wrong_side_conflict(tl, st):
            no_wrong_side.append(a_i)
        if shield.is_phase_safe(tl, st, count_veto=False, saturated=saturated):
            safe_candidates.append(a_i)

    if safe_candidates:
        best_a = max(safe_candidates, key=lambda idx: float(phase_scores[idx]))
        return g_phases[best_a], best_a

    # Every green phase serves a lane with a wrong-side conflict. No green phase is
    # safe, so signal all-red to the caller instead of keeping a conflicting green on.
    if g_phases and not no_wrong_side:
        return None, -1

    pool = no_wrong_side if no_wrong_side else list(range(len(g_phases)))
    occ_scores = [
        (shield.max_downstream_occupancy(tl, raw_phases[g_phases[a_i]].state), -float(phase_scores[a_i]), a_i)
        for a_i in pool
    ]
    occ_scores.sort()
    best_a = occ_scores[0][2]
    if best_a == curr_act_idx and green_timer_val >= 24.0 and len(occ_scores) > 1:
        best_a = occ_scores[1][2]
    return g_phases[best_a], best_a


class KairosGraphEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        net_file: str,
        route_file: str,
        max_steps: int = 900,
        decision_interval: int = DECISION_INTERVAL,
        yellow_duration: int = YELLOW_DURATION,
        min_green: int = MIN_SWITCH_GAP,
        use_gui: bool = False,
        enable_shield: bool = True,
        stress_mode: bool = False,
        demand_scale: float = 1.0,
        seed: int = 42,
    ):
        super().__init__()
        self.net_file = net_file
        self.route_file = route_file
        self.max_steps = max_steps
        self.decision_interval = decision_interval
        self.yellow_duration = yellow_duration
        self.min_green = min_green
        self.use_gui = use_gui
        self.enable_shield = enable_shield
        self.stress_mode = stress_mode
        self.demand_scale = demand_scale
        self._seed = seed

        self.graph = NetworkGraphBuilder(net_file)
        self.tls_ids = self.graph.tls_ids
        self.num_nodes = len(self.tls_ids)
        self._node_min_green = np.array([
            float(min_green if len(self.graph.green_phases.get(tl, [0, 1])) <= 2 else max(min_green, MIN_SWITCH_GAP_MULTI))
            for tl in self.tls_ids
        ], dtype=np.float32)

        self.shield = NeuroSymbolicSafetyShield()
        self._conn_label = f"kairos_{os.getpid()}_{random.randint(1000, 99999)}"
        self._traci_started = False

        self._in_lanes = {}
        self._out_lanes = {}
        self._all_monitored_lanes = set()
        self._raw_logics = {}
        self._tl_program = {}
        self._all_red_tls = set()
        self._links_cache = {}
        self._lane_sub_data = {}
        self._lane_to_edge = {}
        self._green_timer = np.zeros(self.num_nodes, dtype=np.float32)
        self._curr_action_idx = np.zeros(self.num_nodes, dtype=np.int64)
        self._phase_since_green = np.zeros((self.num_nodes, MAX_GREEN_PHASES), dtype=np.float32)
        self._last_phase_pressures = np.zeros((self.num_nodes, MAX_GREEN_PHASES), dtype=np.float32)
        self._last_sat_flags = np.zeros(self.num_nodes, dtype=bool)
        self._emg_ids = set()

        self.observation_space = gym.spaces.Dict({
            "node_features": gym.spaces.Box(
                low=-5.0, high=10.0, shape=(self.num_nodes, NODE_FEATURE_DIM), dtype=np.float32
            ),
            "action_mask": gym.spaces.Box(
                low=0, high=1, shape=(self.num_nodes, MAX_GREEN_PHASES), dtype=np.int8
            ),
        })
        self.action_space = gym.spaces.MultiDiscrete([MAX_GREEN_PHASES] * self.num_nodes)

    def _start_or_reload_sumo(self):
        sumo_bin = "sumo-gui" if self.use_gui else "sumo"
        args = [
            "-n", self.net_file,
            "-r", self.route_file,
            "--no-step-log", "true",
            "--no-warnings", "true",
            "--ignore-route-errors", "true",
            "--time-to-teleport", "300",
            "--scale", str(self.demand_scale),
            "--seed", str(self._seed),
        ]
        if not self._traci_started:
            traci.start([sumo_bin] + args, label=self._conn_label)
            self._traci_started = True
        else:
            traci.switch(self._conn_label)
            traci.load(args)

        self._cache_and_subscribe_lanes()

    def _cache_and_subscribe_lanes(self):
        traci.switch(self._conn_label)
        self._in_lanes.clear()
        self._out_lanes.clear()
        self._raw_logics.clear()
        self._tl_program.clear()
        self._all_red_tls.clear()
        self._links_cache.clear()
        self._all_monitored_lanes.clear()
        self._lane_to_edge.clear()

        for i, tl in enumerate(self.tls_ids):
            logics = traci.trafficlight.getAllProgramLogics(tl)
            self._raw_logics[tl] = logics[0]
            self._tl_program[tl] = traci.trafficlight.getProgram(tl)
            gp = get_safe_green_phases(self.graph, tl, self._raw_logics[tl].phases)
            self._node_min_green[i] = float(
                self.min_green if len(gp) <= 2 else max(self.min_green, MIN_SWITCH_GAP_MULTI)
            )
            links = traci.trafficlight.getControlledLinks(tl)
            self._links_cache[tl] = links
            in_set, out_set = set(), set()
            for group in links:
                for conn in group:
                    if conn[0]:
                        in_set.add(conn[0])
                    if conn[1]:
                        out_set.add(conn[1])
            self._in_lanes[tl] = sorted(in_set)
            self._out_lanes[tl] = sorted(out_set)
            self._all_monitored_lanes.update(in_set)
            self._all_monitored_lanes.update(out_set)

        sub_vars = [
            tc.LAST_STEP_VEHICLE_HALTING_NUMBER,
            tc.LAST_STEP_VEHICLE_NUMBER,
            tc.LAST_STEP_MEAN_SPEED,
            tc.LAST_STEP_OCCUPANCY,
        ]
        for lane_id in self._all_monitored_lanes:
            traci.lane.subscribe(lane_id, sub_vars)
            self._lane_to_edge[lane_id] = traci.lane.getEdgeID(lane_id)

        self._refresh_lane_cache()

    def _refresh_lane_cache(self):
        self._lane_sub_data = traci.lane.getAllSubscriptionResults()

    def _lane_stats(self, lane_id):
        d = self._lane_sub_data.get(lane_id)
        if d is None:
            return 0, 0, 0.0, 0.0
        return (
            d.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0),
            d.get(tc.LAST_STEP_VEHICLE_NUMBER, 0),
            d.get(tc.LAST_STEP_MEAN_SPEED, 0.0),
            d.get(tc.LAST_STEP_OCCUPANCY, 0.0),
        )

    def _compute_dynamic_action_mask(self, sat_flags: np.ndarray) -> np.ndarray:
        mask = np.zeros((self.num_nodes, MAX_GREEN_PHASES), dtype=bool)
        for i, tl in enumerate(self.tls_ids):
            raw_phases = self._raw_logics[tl].phases
            g_phases = get_safe_green_phases(self.graph, tl, raw_phases)
            if not g_phases:
                mask[i, 0] = True
                continue
            mask[i, :len(g_phases)] = True
            if self.enable_shield:
                sat = bool(sat_flags[i])
                safe_flags = [
                    self.shield.is_phase_safe(tl, raw_phases[rp].state, count_veto=False, saturated=sat)
                    for rp in g_phases
                ]
                if any(safe_flags):
                    for a_idx, is_safe in enumerate(safe_flags):
                        mask[i, a_idx] = is_safe
        return mask.astype(np.int8)

    def _update_emergency_cache(self):
        for vid in traci.simulation.getDepartedIDList():
            if traci.vehicle.getVehicleClass(vid) == "emergency":
                self._emg_ids.add(vid)
        for vid in traci.simulation.getArrivedIDList():
            self._emg_ids.discard(vid)

    def _get_obs(self) -> dict:
        traci.switch(self._conn_label)
        self._refresh_lane_cache()
        self.shield.begin_step()

        emg_lanes = set()
        for vid in list(self._emg_ids):
            try:
                emg_lanes.add(traci.vehicle.getLaneID(vid))
            except traci.TraCIException:
                self._emg_ids.discard(vid)

        feats, sat_flags = build_node_features(
            self.tls_ids, self._in_lanes, self._out_lanes, self.graph,
            self._raw_logics, self._links_cache, self._curr_action_idx,
            self._green_timer, self._lane_stats, emg_lanes, self._phase_since_green,
            blocked_edges=self.shield.blocked_edges, lane_to_edge=self._lane_to_edge,
            return_sat_flags=True,
        )
        # phase pressures live at index 0 of each per-phase 6-dim block
        self._last_phase_pressures = feats[:, 10::PHASE_FEAT_DIM].copy()
        self._last_sat_flags = sat_flags
        return {
            "node_features": feats,
            "action_mask": self._compute_dynamic_action_mask(sat_flags),
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._seed = seed
        self._start_or_reload_sumo()
        self.shield.reset_stats()
        self._emg_ids.clear()
        self.sim_step = 0
        self._green_timer = self._node_min_green.copy()
        self._curr_action_idx.fill(0)
        self._phase_since_green.fill(0.0)
        self._last_sat_flags.fill(False)

        for tl in self.tls_ids:
            gp = get_safe_green_phases(self.graph, tl, self._raw_logics[tl].phases)
            if tl in self._all_red_tls:
                try:
                    traci.trafficlight.setProgram(tl, self._tl_program[tl])
                except Exception:
                    pass
                self._all_red_tls.discard(tl)
            if gp:
                traci.trafficlight.setPhase(tl, gp[0])
                traci.trafficlight.setPhaseDuration(tl, HOLD_SECONDS)

        return self._get_obs(), {"edge_index": self.graph.edge_index, "edge_attr": self.graph.edge_attr}

    def _inject_stress_events(self):
        if not self.stress_mode:
            return
        if self.sim_step == int(self.max_steps * 0.35):
            controlled_out_edges = sorted({
                self._lane_to_edge[l] for tl in self.tls_ids for l in self._out_lanes[tl]
                if l in self._lane_to_edge and not self._lane_to_edge[l].startswith(":")
            })
            edges = controlled_out_edges or [e for e in traci.edge.getIDList() if not e.startswith(":")]
            if edges:
                target = "A1B1" if "A1B1" in edges else edges[len(edges) // 2]
                traci.edge.setDisallowed(target, ["passenger", "motorcycle", "bus"])
                self.shield.blocked_edges.add(target)
                for v in traci.vehicle.getIDList():
                    try:
                        if target in traci.vehicle.getRoute(v):
                            traci.vehicle.rerouteTraveltime(v, currentTravelTimes=True)
                    except Exception:
                        pass

    def step(self, actions: np.ndarray):
        traci.switch(self._conn_label)
        target_raw_greens = {}
        needs_yellow = {}
        switched = np.zeros(self.num_nodes, dtype=np.float32)

        safe_green_map = {
            tl: get_safe_green_phases(self.graph, tl, self._raw_logics[tl].phases)
            for tl in self.tls_ids
        }
        emg_overrides = (
            self.shield.compute_emergency_overrides(
                self.sim_step, set(self.tls_ids), safe_green_map, self._raw_logics,
                emergency_ids=self._emg_ids,
            )
            if self.enable_shield
            else {}
        )

        for i, tl in enumerate(self.tls_ids):
            g_phases = safe_green_map[tl]
            if not g_phases:
                needs_yellow[tl] = False
                continue
            raw_phases = self._raw_logics[tl].phases
            if tl in self._all_red_tls:
                # leaving an all-red hold: restore the original program before setPhase
                try:
                    traci.trafficlight.setProgram(tl, self._tl_program[tl])
                except Exception:
                    pass
                self._all_red_tls.discard(tl)
            if self._curr_action_idx[i] >= len(g_phases):
                self._curr_action_idx[i] = int(self._curr_action_idx[i]) % len(g_phases)
            curr_raw = g_phases[self._curr_action_idx[i]]
            sat = bool(self._last_sat_flags[i])

            act_idx = int(actions[i]) % len(g_phases)
            chosen_raw = g_phases[act_idx]

            if tl in emg_overrides and emg_overrides[tl] in g_phases:
                chosen_raw = emg_overrides[tl]
                act_idx = g_phases.index(chosen_raw)
                self.shield.emergency_overrides += 1
            else:
                curr_ws_danger = (
                    self.enable_shield and self.shield.has_wrong_side_conflict(tl, raw_phases[curr_raw].state)
                )
                can_switch = (self._green_timer[i] >= self._node_min_green[i]) or curr_ws_danger
                if chosen_raw != curr_raw and not can_switch:
                    chosen_raw = curr_raw
                    act_idx = int(self._curr_action_idx[i])

                if self.enable_shield and can_switch:
                    if not self.shield.is_phase_safe(
                        tl, raw_phases[chosen_raw].state,
                        count_veto=(chosen_raw != curr_raw or curr_ws_danger), saturated=sat
                    ):
                        chosen_raw, act_idx = select_safe_fallback(
                            tl, g_phases, raw_phases, self.shield,
                            self._last_phase_pressures[i], int(self._curr_action_idx[i]),
                            float(self._green_timer[i]), saturated=sat,
                        )

            if chosen_raw is None:
                # All green phases serve a wrong-side lane: hold all-red and keep the
                # current green action index so recovery can resume from it.
                its = self.shield.all_red_state(tl)
                if len(its) > 0:
                    traci.trafficlight.setRedYellowGreenState(tl, its)
                    self._all_red_tls.add(tl)
                target_raw_greens[tl] = curr_raw
                needs_yellow[tl] = False
                continue

            target_raw_greens[tl] = chosen_raw
            if chosen_raw != curr_raw:
                switched[i] = 1.0
                y_raw = self.graph.yellow_map.get(tl, {}).get(curr_raw)
                if y_raw is not None:
                    traci.trafficlight.setPhase(tl, y_raw)
                    traci.trafficlight.setPhaseDuration(tl, HOLD_SECONDS)
                    needs_yellow[tl] = True
                else:
                    traci.trafficlight.setPhase(tl, chosen_raw)
                    traci.trafficlight.setPhaseDuration(tl, HOLD_SECONDS)
                    needs_yellow[tl] = False
                self._curr_action_idx[i] = act_idx
                self._green_timer[i] = 0.0
            else:
                needs_yellow[tl] = False

        node_halt_accum = np.zeros(self.num_nodes, dtype=np.float32)
        node_moving_accum = np.zeros(self.num_nodes, dtype=np.float32)
        node_max_q_accum = np.zeros(self.num_nodes, dtype=np.float32)
        node_co2_accum = np.zeros(self.num_nodes, dtype=np.float32)

        for sub_t in range(self.decision_interval):
            if sub_t == self.yellow_duration:
                for tl, had_y in needs_yellow.items():
                    if had_y:
                        traci.trafficlight.setPhase(tl, target_raw_greens[tl])
                        traci.trafficlight.setPhaseDuration(tl, HOLD_SECONDS)

            traci.simulationStep()
            self.sim_step += 1
            self._update_emergency_cache()
            self._inject_stress_events()

            self._refresh_lane_cache()
            for i, tl in enumerate(self.tls_ids):
                h_sum, mov_sum, max_q = 0, 0, 0
                for l in self._in_lanes[tl]:
                    h, t, _, _ = self._lane_stats(l)
                    h_sum += h
                    mov_sum += max(0, t - h)
                    if h > max_q:
                        max_q = h
                node_halt_accum[i] += h_sum
                node_moving_accum[i] += mov_sum
                node_max_q_accum[i] += max_q
                # idle vehicles emit roughly 3x per unit what moving ones do
                node_co2_accum[i] += (h_sum * 1.4 + mov_sum * 0.5)

        self._green_timer += self.decision_interval
        self._phase_since_green += self.decision_interval
        for i in range(self.num_nodes):
            self._phase_since_green[i, self._curr_action_idx[i]] = 0.0

        inv_dt = 1.0 / float(self.decision_interval)
        local_cost = (node_halt_accum + 0.12 * node_co2_accum + 0.20 * node_max_q_accum) * inv_dt
        throughput_bonus = 0.25 * (node_moving_accum * inv_dt)
        switch_penalty = 0.45 * switched
        local_reward = -(local_cost + switch_penalty) + throughput_bonus
        global_reward = float(np.mean(local_reward))
        node_rewards = (0.70 * local_reward + 0.30 * global_reward).astype(np.float32)

        obs = self._get_obs()
        terminated = traci.simulation.getMinExpectedNumber() <= 0
        truncated = self.sim_step >= self.max_steps
        info = {
            "sim_step": self.sim_step,
            "avg_halt_per_node": float(np.mean(node_halt_accum) * inv_dt),
            "vetoes": self.shield.veto_count,
            "emg_overrides": self.shield.emergency_overrides,
        }
        return obs, node_rewards, terminated, truncated, info

    def close(self):
        if self._traci_started:
            try:
                traci.switch(self._conn_label)
                traci.close()
            except Exception:
                pass
            self._traci_started = False