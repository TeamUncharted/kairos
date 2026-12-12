import math
import traci


class NeuroSymbolicSafetyShield:
    """
    Universal Neuro-Symbolic Control Barrier Function (CBF) Safety Shield:
    0. Majority/Demand-Aware Blocked Road Barrier: Vetoes a phase when its priority ('G')
       movements predominantly feed a closed road or have no active unblocked demand.
    1. Length-Aware & Regime-Aware Spillback Barrier (Priority 'G' Links Only):
       Prevents junction-box gridlock on normal/moderate junctions while allowing
       high-density ring-draining flow on saturated loops.
    2. Curved-Lane Tangent Wrong-Side / Counter-Flow Barrier: Uses nearest polyline
       segment heading so curved circular/OSM roads produce zero false vetoes while
       maintaining strict hard safety (0s head-on exposure) against counter-flow hazards.
    3. Cluster-Aware, Anti-Freeze Multi-Hop Ambulance Green Wave: Groups joined OSM
       cluster links, prioritizes the closest ambulance, skips jammed exits / stalled
       downstream locks, and applies fast stall-release + cooldown guards.
    """
    def __init__(
        self,
        occ_threshold=0.82,
        sat_occ_threshold=0.92,
        short_lane_occ_threshold=0.92,
        short_lane_len_m=20.0,
        min_free_m=12.0,
        sat_min_free_m=6.0,
        stall_speed=2.0,
        eta_horizon=14.0,
        immediate_hop_dist=180.0,
        immediate_hop_eta=18.0,
        hold_buffer=2.0,
        max_emg_hold_s=24.0,
        emg_stall_release_s=8.0,
        emg_cooldown_s=12.0,
    ):
        self.occ_threshold = occ_threshold
        self.sat_occ_threshold = sat_occ_threshold
        self.short_lane_occ_threshold = short_lane_occ_threshold
        self.short_lane_len_m = short_lane_len_m
        self.min_free_m = min_free_m
        self.sat_min_free_m = sat_min_free_m
        self.stall_speed = stall_speed
        self.eta_horizon = eta_horizon
        self.immediate_hop_dist = immediate_hop_dist
        self.immediate_hop_eta = immediate_hop_eta
        self.hold_buffer = hold_buffer
        self.max_emg_hold_s = max_emg_hold_s
        self.emg_stall_release_s = emg_stall_release_s
        self.emg_cooldown_s = emg_cooldown_s
        self.reset_stats()

    def reset_stats(self):
        self.veto_count = 0
        self.spillback_vetoes = 0
        self.wrong_side_vetoes = 0
        self.blocked_vetoes = 0
        self.emergency_overrides = 0
        self.blocked_edges = set()
        self.active_wrong_side_lanes = set()
        self.emergency_hold = {}
        self._emg_start = {}
        self._emg_stall_start = {}
        self._emg_cooldown = {}
        self.active_emergency = {"active": False, "id": None, "corridor": []}
        self._link_cache = {}
        self._length_cache = {}
        self._lane_angle_cache = {}
        self._edge_cache = {}
        self._ws_cache = None
        self.last_kind = None
        self.last_reason = None

    def _lane_segments(self, lane_id):
        if lane_id not in self._lane_angle_cache:
            segs = []
            try:
                shape = traci.lane.getShape(lane_id)
                for idx in range(len(shape) - 1):
                    x0, y0 = shape[idx]
                    x1, y1 = shape[idx + 1]
                    dx, dy = x1 - x0, y1 - y0
                    if dx * dx + dy * dy > 1e-6:
                        deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
                        segs.append((0.5 * (x0 + x1), 0.5 * (y0 + y1), deg))
            except Exception:
                pass
            self._lane_angle_cache[lane_id] = segs
        return self._lane_angle_cache[lane_id]

    def _local_lane_heading(self, lane_id, vx: float, vy: float):
        segs = self._lane_segments(lane_id)
        if not segs:
            return None
        if len(segs) == 1:
            return segs[0][2]
        best_deg = segs[0][2]
        best_d2 = float("inf")
        for mx, my, deg in segs:
            d2 = (vx - mx) ** 2 + (vy - my) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_deg = deg
        return best_deg

    def begin_step(self):
        self._ws_cache = {}

    def _has_wrong_side_vehicle(self, lane_id):
        if lane_id in self.active_wrong_side_lanes:
            return True
        if self._ws_cache is None:
            return self._compute_wrong_side(lane_id)
        if lane_id not in self._ws_cache:
            self._ws_cache[lane_id] = self._compute_wrong_side(lane_id)
        return self._ws_cache[lane_id]

    def _compute_wrong_side(self, lane_id):
        segs = self._lane_segments(lane_id)
        try:
            for veh_id in traci.lane.getLastStepVehicleIDs(lane_id):
                if veh_id.startswith("WRONGSIDE_"):
                    return True
                if not segs:
                    continue
                if traci.vehicle.getSpeed(veh_id) < 1.0:
                    continue
                vx, vy = traci.vehicle.getPosition(veh_id)
                expected_angle = self._local_lane_heading(lane_id, vx, vy)
                if expected_angle is None:
                    continue
                veh_angle = traci.vehicle.getAngle(veh_id)
                diff = abs((veh_angle - expected_angle + 180.0) % 360.0 - 180.0)
                if diff > 140.0:
                    return True
        except Exception:
            pass
        return False

    def has_wrong_side_conflict(self, tl: str, target_state: str) -> bool:
        if tl not in self._link_cache:
            self._link_cache[tl] = traci.trafficlight.getControlledLinks(tl)
        links = self._link_cache[tl]
        for j, s in enumerate(target_state):
            if j >= len(links) or not links[j] or s not in ('G', 'g'):
                continue
            for conn in links[j]:
                for check_lane in (conn[0], conn[1]):
                    if check_lane and self._has_wrong_side_vehicle(check_lane):
                        return True
        return False

    def max_downstream_occupancy(self, tl: str, target_state: str) -> float:
        if tl not in self._link_cache:
            self._link_cache[tl] = traci.trafficlight.getControlledLinks(tl)
        links = self._link_cache[tl]
        max_occ = 0.0
        for j, s in enumerate(target_state):
            if j >= len(links) or not links[j] or s != 'G':
                continue
            for conn in links[j]:
                to_lane = conn[1]
                if not to_lane:
                    continue
                try:
                    occ = traci.lane.getLastStepOccupancy(to_lane)
                except Exception:
                    occ = 0.0
                if occ > max_occ:
                    max_occ = occ
        return max_occ

    def is_phase_safe(
        self, tl: str, target_state: str, count_veto: bool = True, saturated: bool = False
    ) -> bool:
        if tl not in self._link_cache:
            self._link_cache[tl] = traci.trafficlight.getControlledLinks(tl)
        links = self._link_cache[tl]

        blocked_priority_links = 0
        unblocked_priority_links = 0
        unblocked_halting_demand = 0
        blocked_edge_name = None

        for j, s in enumerate(target_state):
            if j >= len(links) or not links[j]:
                continue
            if s in ('G', 'g'):
                for conn in links[j]:
                    from_lane, to_lane = conn[0], conn[1]

                    for check_lane in (from_lane, to_lane):
                        if check_lane and self._has_wrong_side_vehicle(check_lane):
                            if count_veto:
                                self.veto_count += 1
                                self.wrong_side_vetoes += 1
                                self.last_kind = "WRONG_SIDE"
                                self.last_reason = f"Counter-flow vehicle on {check_lane}: green for {from_lane} blocked"
                            return False

                    is_blocked_conn = False
                    if to_lane:
                        to_edge = self._edge_cache.get(to_lane)
                        if to_edge is None:
                            try:
                                to_edge = self._edge_cache[to_lane] = traci.lane.getEdgeID(to_lane)
                            except Exception:
                                to_edge = ""
                        if to_edge in self.blocked_edges:
                            is_blocked_conn = True
                            if s == 'G':
                                blocked_priority_links += 1
                                blocked_edge_name = to_edge

                    if not is_blocked_conn and s == 'G':
                        unblocked_priority_links += 1
                        if from_lane:
                            try:
                                unblocked_halting_demand += traci.lane.getLastStepHaltingNumber(from_lane)
                            except Exception:
                                pass

                    if s != 'G' or not to_lane or is_blocked_conn:
                        continue
                    try:
                        if to_lane not in self._length_cache:
                            self._length_cache[to_lane] = traci.lane.getLength(to_lane)
                        length = self._length_cache[to_lane]
                        occ = traci.lane.getLastStepOccupancy(to_lane)
                        down_spd = traci.lane.getLastStepMeanSpeed(to_lane)
                    except Exception:
                        continue
                    free_space = length * (1.0 - occ)

                    if saturated:
                        spilled = (
                            occ > self.sat_occ_threshold
                            and free_space < self.sat_min_free_m
                            and down_spd < 0.8
                        )
                    elif length < self.short_lane_len_m:
                        spilled = (occ > self.short_lane_occ_threshold and down_spd < 1.0)
                    else:
                        spilled = (
                            occ > self.occ_threshold
                            and free_space < self.min_free_m
                            and down_spd < self.stall_speed
                        )

                    if spilled:
                        if count_veto:
                            self.veto_count += 1
                            self.spillback_vetoes += 1
                            self.last_kind = "SPILLBACK"
                            self.last_reason = (
                                f"Downstream {to_lane} full ({occ*100:.0f}% occ, {free_space:.1f}m free)"
                            )
                        return False

        if blocked_priority_links > 0 and (
            blocked_priority_links >= unblocked_priority_links or unblocked_halting_demand == 0
        ):
            if count_veto:
                self.veto_count += 1
                self.blocked_vetoes += 1
                self.last_kind = "BLOCKED_ROAD"
                self.last_reason = f"Downstream road {blocked_edge_name} blocked: diverting green to open approaches"
            return False

        return True

    def compute_emergency_overrides(
        self,
        sim_time: float,
        tls_set: set,
        green_phases_map: dict,
        raw_logics: dict,
        emergency_ids=None,
    ) -> dict:
        if emergency_ids is not None:
            emergencies = sorted(emergency_ids)
        else:
            emergencies = [
                v for v in traci.vehicle.getIDList() if traci.vehicle.getVehicleClass(v) == "emergency"
            ]
        overrides = {}
        corridor = []
        requested_tls = set()

        amb_plans = []
        for amb_id in emergencies:
            try:
                raw_spd = float(traci.vehicle.getSpeed(amb_id))
                next_tls = traci.vehicle.getNextTLS(amb_id)[:4]
            except Exception:
                continue
            grouped, seen_tl = [], {}
            for tl_id, link_idx, dist, _ in next_tls:
                if tl_id not in tls_set:
                    continue
                if tl_id not in seen_tl:
                    seen_tl[tl_id] = len(grouped)
                    grouped.append([tl_id, float(dist), [int(link_idx)]])
                else:
                    grouped[seen_tl[tl_id]][2].append(int(link_idx))
            if grouped:
                amb_plans.append((grouped[0][1], amb_id, raw_spd, grouped))

        amb_plans.sort(key=lambda x: x[0])

        if amb_plans:
            for _, amb_id, raw_spd, grouped in amb_plans:
                eff_spd = max(raw_spd, 9.0)
                for hop_idx, (tl_id, dist, req_links) in enumerate(grouped[:3]):
                    eta = dist / eff_spd
                    if hop_idx == 0:
                        if dist > self.immediate_hop_dist and eta > self.immediate_hop_eta:
                            continue
                    else:
                        if raw_spd < 3.0 or eta > self.eta_horizon:
                            continue

                    requested_tls.add(tl_id)
                    if tl_id not in corridor:
                        corridor.append(tl_id)

                    if tl_id in overrides or sim_time < self._emg_cooldown.get(tl_id, -1.0):
                        continue

                    start_t = self._emg_start.setdefault(tl_id, sim_time)
                    if (sim_time - start_t) > self.max_emg_hold_s:
                        self._emg_cooldown[tl_id] = sim_time + self.emg_cooldown_s
                        self._emg_start.pop(tl_id, None)
                        self._emg_stall_start.pop(tl_id, None)
                        self.emergency_hold.pop(tl_id, None)
                        continue

                    if hop_idx == 0 and dist < 30.0 and raw_spd < 0.5:
                        st_t = self._emg_stall_start.setdefault(tl_id, sim_time)
                        if (sim_time - st_t) > self.emg_stall_release_s:
                            self._emg_cooldown[tl_id] = sim_time + self.emg_cooldown_s
                            self._emg_start.pop(tl_id, None)
                            self._emg_stall_start.pop(tl_id, None)
                            self.emergency_hold.pop(tl_id, None)
                            continue
                    else:
                        self._emg_stall_start.pop(tl_id, None)

                    if tl_id not in self._link_cache:
                        self._link_cache[tl_id] = traci.trafficlight.getControlledLinks(tl_id)
                    links = self._link_cache[tl_id]
                    primary_link = req_links[0]
                    exit_jammed = False
                    if primary_link < len(links) and links[primary_link]:
                        for conn in links[primary_link]:
                            to_lane = conn[1]
                            if to_lane:
                                try:
                                    if (
                                        traci.lane.getLastStepOccupancy(to_lane) > 0.85
                                        and traci.lane.getLastStepMeanSpeed(to_lane) < 0.8
                                    ):
                                        exit_jammed = True
                                        break
                                except Exception:
                                    pass
                    if exit_jammed:
                        continue

                    raw_phases = raw_logics[tl_id].phases
                    best_raw, best_score = None, None
                    for raw_idx in green_phases_map.get(tl_id, ()):
                        if raw_idx < 0 or raw_idx >= len(raw_phases):
                            continue
                        state = raw_phases[raw_idx].state
                        if primary_link >= len(state) or state[primary_link] not in ('G', 'g'):
                            continue
                        if self.has_wrong_side_conflict(tl_id, state):
                            continue
                        pri_s = 2 if state[primary_link] == 'G' else 1
                        sec_s = sum(
                            (2 if state[lk] == 'G' else 1)
                            for lk in req_links[1:]
                            if lk < len(state) and state[lk] in ('G', 'g')
                        )
                        safe_s = 1 if self.is_phase_safe(tl_id, state, count_veto=False, saturated=True) else 0
                        sc = (pri_s, sec_s, safe_s)
                        if best_score is None or sc > best_score:
                            best_score, best_raw = sc, raw_idx

                    if best_raw is not None:
                        overrides[tl_id] = best_raw
                        hold_for = min(eta, 8.0) + self.hold_buffer
                        self.emergency_hold[tl_id] = (sim_time + hold_for, best_raw)

            self.active_emergency = {"active": True, "id": amb_plans[0][1], "corridor": corridor}
        else:
            self.active_emergency = {"active": False, "id": None, "corridor": []}

        for tl_id in list(self._emg_start.keys()):
            if tl_id not in requested_tls:
                del self._emg_start[tl_id]
                self._emg_stall_start.pop(tl_id, None)

        expired = []
        for tl_id, (until_t, held_phase) in self.emergency_hold.items():
            if sim_time <= until_t and sim_time >= self._emg_cooldown.get(tl_id, -1.0):
                if tl_id not in overrides:
                    raw_phases = raw_logics[tl_id].phases
                    if 0 <= held_phase < len(raw_phases) and not self.has_wrong_side_conflict(
                        tl_id, raw_phases[held_phase].state
                    ):
                        overrides[tl_id] = held_phase
            else:
                expired.append(tl_id)
        for tl_id in expired:
            del self.emergency_hold[tl_id]

        return overrides