import traci
from src.env.sumo_env import is_junction_saturated

HOLD_SECONDS = 3600


def _hold(tl):
    try:
        traci.trafficlight.setPhaseDuration(tl, HOLD_SECONDS)
    except traci.TraCIException:
        pass


class FixedTimeBaseline:
    """Fair Indian Urban Fixed-Time Controller (25s Green + 3s Yellow)."""
    def __init__(self, tls_ids, green_time=25, yellow_time=3):
        self.tls = tls_ids
        self.green_time = green_time
        self.yellow_time = yellow_time
        self.last_switch = {tl: 0 for tl in tls_ids}
        self._logic_cache = {}
        self._held = set()

    def _logic(self, tl):
        if tl not in self._logic_cache:
            self._logic_cache[tl] = traci.trafficlight.getAllProgramLogics(tl)[0]
        return self._logic_cache[tl]

    def step(self, t):
        for tl in self.tls:
            logic = self._logic(tl)
            if not logic.phases:
                continue
            if tl not in self._held:
                _hold(tl)
                self._held.add(tl)
            curr = traci.trafficlight.getPhase(tl)
            if curr < 0 or curr >= len(logic.phases):
                curr = 0
                traci.trafficlight.setPhase(tl, 0)
                _hold(tl)
            state = logic.phases[curr].state
            req = self.yellow_time if 'y' in state.lower() else self.green_time
            if t - self.last_switch[tl] >= req:
                traci.trafficlight.setPhase(tl, (curr + 1) % len(logic.phases))
                _hold(tl)
                self.last_switch[tl] = t


class ActuatedBaseline:
    """
    Detector-Zone Vehicle-Actuated Controller with Phase Skipping:
    - Checks a 35m stop-line loop detection zone so distant vehicles do not hold green indefinitely.
    - Holds green between min_green (8s) and max_green (45s) while vehicles are within 35m of the stop line.
    - Skips phases with zero waiting/approaching demand instead of cycling through empty phases.
    """
    def __init__(self, tls_ids, min_green=8, max_green=45, max_gap=3, yellow_time=3, det_zone_m=35.0):
        self.tls = tls_ids
        self.min_green = min_green
        self.max_green = max_green
        self.max_gap = max_gap
        self.yellow_time = yellow_time
        self.det_zone_m = det_zone_m
        self.green_timer = {tl: 0 for tl in tls_ids}
        self.gap_timer = {tl: 0 for tl in tls_ids}
        self.yellow_timer = {tl: 0 for tl in tls_ids}
        self.pending_phase = {tl: None for tl in tls_ids}
        self._links_cache = {}
        self._logic_cache = {}
        self._lane_len_cache = {}
        self._held = set()

    def _links(self, tl):
        if tl not in self._links_cache:
            self._links_cache[tl] = traci.trafficlight.getControlledLinks(tl)
        return self._links_cache[tl]

    def _logic(self, tl):
        if tl not in self._logic_cache:
            self._logic_cache[tl] = traci.trafficlight.getAllProgramLogics(tl)[0]
        return self._logic_cache[tl]

    def _lane_len(self, lane_id):
        if lane_id not in self._lane_len_cache:
            self._lane_len_cache[lane_id] = traci.lane.getLength(lane_id)
        return self._lane_len_cache[lane_id]

    def _phase_in_lanes(self, tl, phase_idx):
        logic = self._logic(tl)
        state = logic.phases[phase_idx].state
        links = self._links(tl)
        lanes = set()
        for j, s in enumerate(state):
            if j < len(links) and links[j] and s in ('G', 'g'):
                for conn in links[j]:
                    if conn[0]:
                        lanes.add(conn[0])
        return lanes

    def _has_detector_call(self, tl, phase_idx):
        for up_l in self._phase_in_lanes(tl, phase_idx):
            if traci.lane.getLastStepHaltingNumber(up_l) > 0:
                return True
            if traci.lane.getLastStepVehicleNumber(up_l) > 0:
                l_len = self._lane_len(up_l)
                for vid in traci.lane.getLastStepVehicleIDs(up_l):
                    if (l_len - traci.vehicle.getLanePosition(vid)) <= self.det_zone_m:
                        return True
        return False

    def _phase_has_demand(self, tl, phase_idx):
        for up_l in self._phase_in_lanes(tl, phase_idx):
            if traci.lane.getLastStepVehicleNumber(up_l) > 0:
                return True
        return False

    def _next_demanded_phase(self, tl, green_phases, curr):
        n = len(green_phases)
        g_pos = green_phases.index(curr)
        for offset in range(1, n):
            cand = green_phases[(g_pos + offset) % n]
            if self._phase_has_demand(tl, cand):
                return cand
        return None

    def step(self, t):
        for tl in self.tls:
            logic = self._logic(tl)
            if not logic.phases:
                continue
            if tl not in self._held:
                _hold(tl)
                self._held.add(tl)

            if self.yellow_timer[tl] > 0:
                self.yellow_timer[tl] -= 1
                if self.yellow_timer[tl] == 0 and self.pending_phase[tl] is not None:
                    traci.trafficlight.setPhase(tl, self.pending_phase[tl])
                    _hold(tl)
                    self.pending_phase[tl] = None
                    self.green_timer[tl] = 0
                    self.gap_timer[tl] = 0
                continue

            green_phases = [
                i for i, p in enumerate(logic.phases)
                if ('G' in p.state or 'g' in p.state) and 'y' not in p.state.lower()
            ]
            if not green_phases:
                continue

            curr = traci.trafficlight.getPhase(tl)
            if curr not in green_phases:
                traci.trafficlight.setPhase(tl, green_phases[0])
                _hold(tl)
                self.green_timer[tl] = 0
                self.gap_timer[tl] = 0
                continue

            self.green_timer[tl] += 1
            if self._has_detector_call(tl, curr):
                self.gap_timer[tl] = 0
            else:
                self.gap_timer[tl] += 1

            should_switch = (
                self.green_timer[tl] >= self.max_green
                or (self.green_timer[tl] >= self.min_green and self.gap_timer[tl] >= self.max_gap)
            )
            if should_switch and len(green_phases) > 1:
                next_green = self._next_demanded_phase(tl, green_phases, curr)
                if next_green is None or next_green == curr:
                    continue
                y_idx = (curr + 1) % len(logic.phases)
                if 'y' in logic.phases[y_idx].state.lower():
                    traci.trafficlight.setPhase(tl, y_idx)
                    _hold(tl)
                    self.yellow_timer[tl] = self.yellow_time
                    self.pending_phase[tl] = next_green
                else:
                    traci.trafficlight.setPhase(tl, next_green)
                    _hold(tl)
                    self.green_timer[tl] = 0
                    self.gap_timer[tl] = 0


class MaxPressureBaseline:
    """
    Full-Movement Varaiya Max-Pressure Baseline + 3s Yellow clearance + tie hysteresis.
    """
    def __init__(self, tls_ids, min_green=5, yellow_time=3, hysteresis=0.5):
        self.tls = tls_ids
        self.min_green = min_green
        self.yellow_time = yellow_time
        self.hysteresis = hysteresis
        self.green_timer = {tl: min_green for tl in tls_ids}
        self.yellow_timer = {tl: 0 for tl in tls_ids}
        self.pending_phase = {tl: None for tl in tls_ids}
        self._links_cache = {}
        self._logic_cache = {}
        self._held = set()

    def _links(self, tl):
        if tl not in self._links_cache:
            self._links_cache[tl] = traci.trafficlight.getControlledLinks(tl)
        return self._links_cache[tl]

    def _logic(self, tl):
        if tl not in self._logic_cache:
            self._logic_cache[tl] = traci.trafficlight.getAllProgramLogics(tl)[0]
        return self._logic_cache[tl]

    def _phase_pressure(self, tl, phase_idx):
        logic = self._logic(tl)
        state = logic.phases[phase_idx].state
        links = self._links(tl)
        seen_up, seen_down = set(), set()
        pressure = 0.0
        for j, s in enumerate(state):
            if j < len(links) and links[j] and s in ('G', 'g'):
                for conn in links[j]:
                    up_l, down_l = conn[0], conn[1]
                    if up_l and up_l not in seen_up:
                        seen_up.add(up_l)
                        pressure += traci.lane.getLastStepHaltingNumber(up_l)
                    if down_l and down_l not in seen_down:
                        seen_down.add(down_l)
                        pressure -= traci.lane.getLastStepHaltingNumber(down_l)
        return pressure

    def _choose(self, tl, green_phases, curr):
        scores = {idx: self._phase_pressure(tl, idx) for idx in green_phases}
        best_val = max(scores.values())
        if curr in scores and scores[curr] >= best_val - self.hysteresis:
            return curr
        return max(scores, key=scores.get)

    def step(self, t):
        for tl in self.tls:
            logic = self._logic(tl)
            if not logic.phases:
                continue
            if tl not in self._held:
                _hold(tl)
                self._held.add(tl)

            if self.yellow_timer[tl] > 0:
                self.yellow_timer[tl] -= 1
                if self.yellow_timer[tl] == 0 and self.pending_phase[tl] is not None:
                    traci.trafficlight.setPhase(tl, self.pending_phase[tl])
                    _hold(tl)
                    self.pending_phase[tl] = None
                    self.green_timer[tl] = 0
                continue

            self.green_timer[tl] += 1
            if self.green_timer[tl] < self.min_green:
                continue

            curr = traci.trafficlight.getPhase(tl)
            green_phases = [
                i for i, p in enumerate(logic.phases)
                if ('G' in p.state or 'g' in p.state) and 'y' not in p.state.lower()
            ]
            if not green_phases:
                continue

            best_p = self._choose(tl, green_phases, curr)
            if best_p != curr:
                y_idx = (curr + 1) % len(logic.phases)
                if 'y' in logic.phases[y_idx].state.lower():
                    traci.trafficlight.setPhase(tl, y_idx)
                    _hold(tl)
                    self.yellow_timer[tl] = self.yellow_time
                    self.pending_phase[tl] = best_p
                else:
                    traci.trafficlight.setPhase(tl, best_p)
                    _hold(tl)
                    self.green_timer[tl] = 0


class MaxPressureShielded(MaxPressureBaseline):
    """
    Max-Pressure behind the EXACT SAME NeuroSymbolicSafetyShield (including saturation
    regime awareness and hard wrong-side override) used by the learned controller.
    """
    def __init__(self, tls_ids, shield, min_green=5, yellow_time=3, hysteresis=0.5):
        super().__init__(tls_ids, min_green=min_green, yellow_time=yellow_time, hysteresis=hysteresis)
        self.shield = shield
        self._in_out_cache = {}

    def _in_out_lanes(self, tl):
        if tl not in self._in_out_cache:
            in_s, out_s = set(), set()
            for grp in self._links(tl):
                for conn in grp:
                    if conn[0]:
                        in_s.add(conn[0])
                    if conn[1]:
                        out_s.add(conn[1])
            self._in_out_cache[tl] = (sorted(in_s), sorted(out_s))
        return self._in_out_cache[tl]

    def _is_saturated(self, tl, num_g):
        if num_g < 3:
            return False
        in_l, out_l = self._in_out_lanes(tl)
        in_occ = (sum(traci.lane.getLastStepOccupancy(l) for l in in_l) / len(in_l)) if in_l else 0.0
        max_out_occ = max((traci.lane.getLastStepOccupancy(l) for l in out_l), default=0.0)
        return is_junction_saturated(num_g, in_occ, max_out_occ)

    def _choose_shielded(self, tl, green_phases, curr, saturated):
        logic = self._logic(tl)
        scores = {idx: self._phase_pressure(tl, idx) for idx in green_phases}
        best_val = max(scores.values())
        if curr in scores and scores[curr] >= best_val - self.hysteresis:
            raw_best = curr
        else:
            raw_best = max(scores, key=scores.get)

        if self.shield.is_phase_safe(tl, logic.phases[raw_best].state, count_veto=True, saturated=saturated):
            return raw_best

        safe = [
            p for p in green_phases
            if self.shield.is_phase_safe(tl, logic.phases[p].state, count_veto=False, saturated=saturated)
        ]
        if safe:
            return max(safe, key=lambda idx: scores[idx])

        no_ws = [
            p for p in green_phases
            if not self.shield.has_wrong_side_conflict(tl, logic.phases[p].state)
        ]
        pool = no_ws if no_ws else green_phases
        return min(
            pool,
            key=lambda p: (self.shield.max_downstream_occupancy(tl, logic.phases[p].state), -scores[p]),
        )

    def step(self, t):
        self.shield.begin_step()
        for tl in self.tls:
            logic = self._logic(tl)
            if not logic.phases:
                continue
            if tl not in self._held:
                _hold(tl)
                self._held.add(tl)

            if self.yellow_timer[tl] > 0:
                self.yellow_timer[tl] -= 1
                if self.yellow_timer[tl] == 0 and self.pending_phase[tl] is not None:
                    traci.trafficlight.setPhase(tl, self.pending_phase[tl])
                    _hold(tl)
                    self.pending_phase[tl] = None
                    self.green_timer[tl] = 0
                continue

            self.green_timer[tl] += 1
            curr = traci.trafficlight.getPhase(tl)
            green_phases = [
                i for i, p in enumerate(logic.phases)
                if ('G' in p.state or 'g' in p.state) and 'y' not in p.state.lower()
            ]
            if not green_phases:
                continue

            curr_ws_danger = (
                0 <= curr < len(logic.phases)
                and self.shield.has_wrong_side_conflict(tl, logic.phases[curr].state)
            )
            if self.green_timer[tl] < self.min_green and not curr_ws_danger:
                continue

            sat = self._is_saturated(tl, len(green_phases))
            best_p = self._choose_shielded(tl, green_phases, curr, sat)
            if best_p != curr:
                y_idx = (curr + 1) % len(logic.phases)
                if 'y' in logic.phases[y_idx].state.lower():
                    traci.trafficlight.setPhase(tl, y_idx)
                    _hold(tl)
                    self.yellow_timer[tl] = self.yellow_time
                    self.pending_phase[tl] = best_p
                else:
                    traci.trafficlight.setPhase(tl, best_p)
                    _hold(tl)
                    self.green_timer[tl] = 0