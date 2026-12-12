import os
import math
import time
import json
from collections.abc import Mapping
import torch
import numpy as np
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional

from src.env.graph_builder import MAX_GREEN_PHASES
from src.model.unified_policy import UnifiedTrafficActorCritic

AUDIT_SCHEMA_VERSION = "1.0"


def _is_strict_int(val) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _validate_real_param(name: str, val, min_val: Optional[float] = None, strict_min: bool = False) -> float:
    if isinstance(val, (bool, np.bool_)) or np.iscomplexobj(val):
        raise ValueError(f"{name} must be a real finite number (got {val!r})")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real finite number (got {val!r})") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {val!r})")
    if min_val is not None:
        if strict_min and fval <= min_val:
            raise ValueError(f"{name} must be > {min_val} (got {fval})")
        if (not strict_min) and fval < min_val:
            raise ValueError(f"{name} must be >= {min_val} (got {fval})")
    return fval


@dataclass
class EdgeDecision:
    schema_version: str
    timestamp: float
    mode: str                 # "HYBRID_AI" | "FALLBACK_PRIOR" | "FALLBACK_SAFE_HOLD"
    shadow_mode: bool         # Audit metadata flag only; shadow_mode=False does NOT enable actuation
    actuate_relays: bool      # Unconditionally False in every decision of this advisory prototype
    latency_ms: float
    actions: List[int]        # -1 denotes explicit safe-hold advisory (no action selected)
    emergency_advisories: List[int]
    rejected_emergency_advisories: List[int] = field(default_factory=list)
    watchdog_reason: Optional[str] = None


class KairosEdgeController:
    """
    SUMO-free advisory/shadow-mode edge runtime prototype with versioned JSONL audit logging
    and a 3-tier software fallback state machine:
      Tier 1 (HYBRID_AI):          GATv2+GRU (alpha=0.5) + active Boolean safe action mask
      Tier 2 (FALLBACK_PRIOR):     Physics prior argmax on latency overrun, non-finite values,
                                   complex edge_attr, or malformed / non-integer-dtype /
                                   out-of-bounds edge_index (clears GRU hidden state)
      Tier 3 (FALLBACK_SAFE_HOLD): Explicit action=-1 safe-hold advisory on malformed containers,
                                   stale/invalid/future timestamps, complex/non-numeric features,
                                   non-Boolean masks, mismatched dimensions, or empty safe masks
                                   (clears GRU hidden state).

    Input Contracts & Safety Scope:
      - edge_index requires an integer dtype (floating-point arrays such as 1.0 are rejected).
      - node_features and edge_attr require real numeric dtypes (Boolean and complex arrays rejected).
      - shadow_mode must be a Boolean (bool or np.bool_) and is an audit metadata flag only;
        setting shadow_mode=False does NOT enable relay actuation. actuate_relays is forced to
        False in every decision.
      - Emergency requests act strictly as mask-checked target-phase advisories; physical
        yellow clearance and minimum-green transition locks are enforced in the signal
        controller / simulator rather than this advisory runtime.
    """
    def __init__(
        self,
        checkpoint_path: str = "models/kairos_v56_full_s42.pt",
        residual_alpha: float = 0.5,
        shadow_mode: bool = True,
        max_latency_ms: float = 100.0,
        max_sensor_age_s: float = 5.0,
        max_future_skew_s: float = 1.0,
        device: str = "cpu",
        audit_log_path: Optional[str] = None,
    ):
        if not isinstance(shadow_mode, (bool, np.bool_)):
            raise ValueError(f"shadow_mode must be a Boolean (got {type(shadow_mode).__name__}: {shadow_mode!r})")

        self.device = torch.device(device)
        self.residual_alpha = _validate_real_param("residual_alpha", residual_alpha, min_val=0.0, strict_min=False)
        self.shadow_mode = bool(shadow_mode)
        self.max_latency_ms = _validate_real_param("max_latency_ms", max_latency_ms, min_val=0.0, strict_min=True)
        self.max_sensor_age_s = _validate_real_param("max_sensor_age_s", max_sensor_age_s, min_val=0.0, strict_min=True)
        self.max_future_skew_s = _validate_real_param("max_future_skew_s", max_future_skew_s, min_val=0.0, strict_min=False)
        self.audit_log_path = audit_log_path

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.model = UnifiedTrafficActorCritic(**ckpt.get("model_config", {})).to(self.device).eval()
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.hidden = None

        if self.audit_log_path:
            out_dir = os.path.dirname(self.audit_log_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)

        self._warmup()

    def _warmup(self):
        x = torch.zeros((4, self.model.in_features), dtype=torch.float32, device=self.device)
        ei = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long, device=self.device)
        ea = torch.zeros((4, self.model.edge_dim), dtype=torch.float32, device=self.device)
        m = torch.ones((4, MAX_GREEN_PHASES), dtype=torch.bool, device=self.device)
        h = self.model.init_hidden(4, self.device)
        with torch.no_grad():
            for _ in range(3):
                _, _, _, h = self.model.forward(x, ei, ea, m, h, residual_scale=self.residual_alpha)

    def reset(self, num_junctions: int):
        self.hidden = self.model.init_hidden(num_junctions, self.device)

    def _prior_fallback(self, node_features: np.ndarray, mask: np.ndarray) -> List[int]:
        n_nodes = node_features.shape[0]
        phase_tensor = node_features[:, 10:].reshape(n_nodes, MAX_GREEN_PHASES, self.model.phase_feat_dim)
        actions = []
        for i in range(n_nodes):
            valid_idx = np.flatnonzero(mask[i])
            if valid_idx.size == 0:
                actions.append(-1)
            else:
                best_local = int(np.argmax(phase_tensor[i, valid_idx, 0]))
                actions.append(int(valid_idx[best_local]))
        return actions

    def _write_audit(self, decision: EdgeDecision):
        if not self.audit_log_path:
            return
        with open(self.audit_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(decision)) + "\n")

    def _sanitize_emg_keys(self, overrides) -> List[int]:
        if overrides is None:
            return []
        if not isinstance(overrides, Mapping):
            return [-999]
        try:
            return [int(k) if _is_strict_int(k) else -999 for k in overrides.keys()]
        except Exception:
            return [-999]

    def _safe_hold_decision(
        self, now: float, n_nodes: int, reason: str, rejected_emg: Optional[List[int]] = None
    ) -> EdgeDecision:
        self.hidden = None
        decision = EdgeDecision(
            schema_version=AUDIT_SCHEMA_VERSION,
            timestamp=now,
            mode="FALLBACK_SAFE_HOLD",
            shadow_mode=self.shadow_mode,
            actuate_relays=False,
            latency_ms=0.0,
            actions=[-1] * max(0, n_nodes),
            emergency_advisories=[],
            rejected_emergency_advisories=rejected_emg or [],
            watchdog_reason=reason,
        )
        self._write_audit(decision)
        return decision

    def step(
        self,
        node_features: np.ndarray,
        edge_index: np.ndarray,
        edge_attr: np.ndarray,
        safe_action_mask: np.ndarray,
        sensor_timestamp: float,
        emergency_phase_overrides: Optional[Dict[int, int]] = None,
    ) -> EdgeDecision:
        now = time.time()
        emg_keys = self._sanitize_emg_keys(emergency_phase_overrides)

        # 1. Safely convert and validate node_features container, dtype, and dimensions
        try:
            raw_nf = np.asarray(node_features)
        except Exception as exc:
            return self._safe_hold_decision(
                now, 0,
                f"Malformed node_features container ({type(exc).__name__}: {exc})",
                rejected_emg=emg_keys,
            )

        if (
            raw_nf.dtype == np.bool_
            or not np.issubdtype(raw_nf.dtype, np.number)
            or np.iscomplexobj(raw_nf)
        ):
            n_est = int(raw_nf.shape[0]) if raw_nf.ndim >= 1 and raw_nf.shape[0] > 0 else 0
            return self._safe_hold_decision(
                now, n_est,
                f"node_features must contain real numeric values (got dtype={raw_nf.dtype})",
                rejected_emg=emg_keys,
            )
        nf = raw_nf.astype(np.float32, copy=False)
        if nf.ndim != 2 or nf.shape[0] <= 0 or nf.shape[1] != self.model.in_features:
            n_est = int(nf.shape[0]) if nf.ndim >= 1 and nf.shape[0] > 0 else 0
            return self._safe_hold_decision(
                now, n_est,
                f"Invalid node_features shape {tuple(nf.shape)} (expected (N, {self.model.in_features}))",
                rejected_emg=emg_keys,
            )
        n_nodes = int(nf.shape[0])

        # 2. Validate emergency_phase_overrides container explicitly before use
        emg_items = []
        if emergency_phase_overrides is not None:
            if not isinstance(emergency_phase_overrides, Mapping):
                return self._safe_hold_decision(
                    now, n_nodes,
                    f"emergency_phase_overrides must be a mapping (got {type(emergency_phase_overrides).__name__})",
                    rejected_emg=[-999],
                )
            try:
                raw_items = list(emergency_phase_overrides.items())
                for entry in raw_items:
                    if not isinstance(entry, tuple) or len(entry) != 2:
                        raise ValueError(f"Expected a 2-element mapping item tuple (got {type(entry).__name__})")
                    emg_items.append((entry[0], entry[1]))
            except Exception as exc:
                return self._safe_hold_decision(
                    now, n_nodes,
                    f"Malformed emergency_phase_overrides mapping ({type(exc).__name__}: {exc})",
                    rejected_emg=[-999],
                )

        # 3. Safely convert and validate safe_action_mask container, Boolean dtype, and shape
        try:
            raw_mask = np.asarray(safe_action_mask)
        except Exception as exc:
            return self._safe_hold_decision(
                now, n_nodes,
                f"Malformed safe_action_mask container ({type(exc).__name__}: {exc})",
                rejected_emg=emg_keys,
            )

        if raw_mask.dtype != np.bool_:
            return self._safe_hold_decision(
                now, n_nodes,
                f"safe_action_mask must contain Boolean values (got dtype={raw_mask.dtype})",
                rejected_emg=emg_keys,
            )
        if raw_mask.ndim != 2 or raw_mask.shape != (n_nodes, MAX_GREEN_PHASES):
            return self._safe_hold_decision(
                now, n_nodes,
                f"Invalid safe_action_mask shape {tuple(raw_mask.shape)} (expected ({n_nodes}, {MAX_GREEN_PHASES}))",
                rejected_emg=emg_keys,
            )
        mask = raw_mask.copy()

        # 4. Validate sensor timestamp (reject bool, complex, non-numeric, NaN, Inf, future skew, or stale)
        if isinstance(sensor_timestamp, (bool, np.bool_)) or np.iscomplexobj(sensor_timestamp):
            return self._safe_hold_decision(now, n_nodes, "Invalid sensor timestamp type -> safe-hold advisory", rejected_emg=emg_keys)
        try:
            ts = float(sensor_timestamp)
        except (TypeError, ValueError):
            return self._safe_hold_decision(now, n_nodes, "Non-numeric sensor timestamp -> safe-hold advisory", rejected_emg=emg_keys)

        if not math.isfinite(ts):
            return self._safe_hold_decision(now, n_nodes, f"Non-finite sensor timestamp ({ts}) -> safe-hold advisory", rejected_emg=emg_keys)

        age_s = now - ts
        if age_s < -self.max_future_skew_s:
            return self._safe_hold_decision(
                now, n_nodes,
                f"Future sensor timestamp ({-age_s:.1f}s ahead > {self.max_future_skew_s:.1f}s skew) -> safe-hold advisory",
                rejected_emg=emg_keys,
            )
        if age_s > self.max_sensor_age_s:
            return self._safe_hold_decision(
                now, n_nodes,
                f"Stale telemetry ({age_s:.1f}s > {self.max_sensor_age_s:.1f}s) -> safe-hold advisory (GRU reset)",
                rejected_emg=emg_keys,
            )

        if self.hidden is None or self.hidden.size(0) != n_nodes:
            self.reset(n_nodes)

        empty_nodes = np.flatnonzero(~mask.any(axis=-1)).tolist()
        t0 = time.perf_counter()
        mode = "HYBRID_AI"
        reasons = []

        infer_mask = mask.copy()
        for idx in empty_nodes:
            infer_mask[idx, 0] = True

        try:
            if not np.isfinite(nf).all():
                raise ValueError("Non-finite input node features")

            # Strict integer dtype required for edge_index (rejects floats including 1.0, bools, and ragged inputs)
            raw_ei = np.asarray(edge_index)
            if raw_ei.dtype == np.bool_ or not np.issubdtype(raw_ei.dtype, np.integer):
                raise ValueError(f"edge_index requires an integer dtype (got dtype={raw_ei.dtype})")
            ei = raw_ei.astype(np.int64, copy=False)
            if ei.ndim != 2 or ei.shape[0] != 2:
                raise ValueError(f"Invalid edge_index shape {tuple(ei.shape)}")
            if ei.size > 0 and (int(ei.min()) < 0 or int(ei.max()) >= n_nodes):
                raise ValueError(f"Out-of-bounds junction index in edge_index (valid 0..{n_nodes - 1})")

            # Real numeric dtype required for edge_attr (rejects bool, complex, and ragged inputs)
            raw_ea = np.asarray(edge_attr)
            if (
                raw_ea.dtype == np.bool_
                or not np.issubdtype(raw_ea.dtype, np.number)
                or np.iscomplexobj(raw_ea)
            ):
                raise ValueError(f"edge_attr must contain real numeric values (got dtype={raw_ea.dtype})")
            ea = raw_ea.astype(np.float32, copy=False)
            if ea.ndim != 2 or ea.shape != (ei.shape[1], self.model.edge_dim) or (not np.isfinite(ea).all()):
                raise ValueError(f"Invalid edge_attr shape/values {tuple(ea.shape)}")

            x_t = torch.tensor(nf, dtype=torch.float32, device=self.device)
            ei_t = torch.tensor(ei, dtype=torch.long, device=self.device)
            ea_t = torch.tensor(ea, dtype=torch.float32, device=self.device)
            m_t = torch.tensor(infer_mask, dtype=torch.bool, device=self.device)

            with torch.no_grad():
                logits, _, _, h_next = self.model.forward(
                    x_t, ei_t, ea_t, m_t, self.hidden, residual_scale=self.residual_alpha
                )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            logits_np = logits.cpu().numpy()

            # Tier 2 Watchdog: Latency budget or numerical fault -> Physics Prior
            if (not np.isfinite(logits_np).all()) or (latency_ms > self.max_latency_ms):
                raise RuntimeError(f"AI guard triggered (latency={latency_ms:.2f}ms)")

            self.hidden = h_next
            actions = np.argmax(logits_np, axis=-1).tolist()

        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self.hidden = None
            mode = "FALLBACK_PRIOR"
            reasons.append(str(exc))
            clean_feats = np.nan_to_num(nf, nan=0.0, posinf=0.0, neginf=0.0)
            actions = self._prior_fallback(clean_feats, mask)

        # Explicit safe-hold for any junction with no valid safe phases
        if empty_nodes:
            for idx in empty_nodes:
                actions[idx] = -1
            mode = "FALLBACK_SAFE_HOLD"
            self.hidden = None
            reasons.append(f"Empty safe action mask at junctions {empty_nodes} -> safe-hold advisory")

        # Mask-checked emergency target-phase advisory (rejects bools and invalid indices)
        emg_applied = []
        emg_rejected = []
        if emg_items:
            for j_idx, target_phase in emg_items:
                if (
                    _is_strict_int(j_idx)
                    and _is_strict_int(target_phase)
                    and 0 <= int(j_idx) < n_nodes
                    and 0 <= int(target_phase) < MAX_GREEN_PHASES
                    and bool(mask[int(j_idx), int(target_phase)])
                ):
                    actions[int(j_idx)] = int(target_phase)
                    emg_applied.append(int(j_idx))
                else:
                    emg_rejected.append(int(j_idx) if _is_strict_int(j_idx) else -999)
            if emg_rejected:
                reasons.append(f"Emergency target-phase advisory rejected at junctions {emg_rejected}")

        decision = EdgeDecision(
            schema_version=AUDIT_SCHEMA_VERSION,
            timestamp=now,
            mode=mode,
            shadow_mode=self.shadow_mode,
            actuate_relays=False,  # Unconditionally False in every decision of this advisory prototype
            latency_ms=round(latency_ms, 3),
            actions=actions,
            emergency_advisories=emg_applied,
            rejected_emergency_advisories=emg_rejected,
            watchdog_reason="; ".join(reasons) if reasons else None,
        )
        self._write_audit(decision)
        return decision

    def to_plc_payload(self, decision: EdgeDecision) -> str:
        """Serializes advisory decision into a versioned JSON contract payload (no physical relay I/O)."""
        return json.dumps(asdict(decision))
