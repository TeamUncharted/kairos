import argparse
import math
import os
import time

import numpy as np

try:
    import cv2
except ImportError:  # opencv-python is optional for the non-camera tests
    cv2 = None


def _require_cv2():
    if cv2 is None:
        raise RuntimeError(
            "opencv-python is required for the CCTV adapter. Install it with: pip install opencv-python"
        )

from src.edge.runtime import KairosEdgeController
from src.env.graph_builder import MAX_GREEN_PHASES
from src.env.sumo_env import NODE_FEATURE_DIM, PHASE_FEAT_DIM, TWO_PHASE_OCC_COEF

COCO_NAMES = {2: "CAR", 3: "BIKE", 5: "BUS", 7: "TRUCK"}


class LaneVisionExtractor:
    """Per-approach N/S/E/W counts, queues, speed and occupancy from a single camera."""

    def __init__(self, width: int, height: int, roi_preset: str = "overhead", use_yolo: bool = True, yolo_weights: str = "yolov8n.pt"):
        _require_cv2()
        self.w = width
        self.h = height
        self.rois = self._build_rois(width, height, roi_preset)
        self.prev_centers = []
        self.yolo = None
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=35, detectShadows=False)

        if use_yolo:
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(yolo_weights)
            except Exception as exc:
                print(f"[CCTV] YOLO unavailable ({exc}); using background subtraction.")

    @staticmethod
    def _build_rois(w: int, h: int, preset: str):
        if preset == "angled":
            return {
                "N": np.array([[int(0.35*w), int(0.05*h)], [int(0.65*w), int(0.05*h)], [int(0.60*w), int(0.42*h)], [int(0.40*w), int(0.42*h)]], np.int32),
                "S": np.array([[int(0.32*w), int(0.58*h)], [int(0.68*w), int(0.58*h)], [int(0.75*w), int(0.96*h)], [int(0.25*w), int(0.96*h)]], np.int32),
                "W": np.array([[int(0.02*w), int(0.40*h)], [int(0.38*w), int(0.40*h)], [int(0.35*w), int(0.62*h)], [int(0.02*w), int(0.68*h)]], np.int32),
                "E": np.array([[int(0.62*w), int(0.40*h)], [int(0.98*w), int(0.40*h)], [int(0.98*w), int(0.68*h)], [int(0.65*w), int(0.62*h)]], np.int32),
            }
        return {
            "N": np.array([[int(0.36*w), int(0.04*h)], [int(0.64*w), int(0.04*h)], [int(0.64*w), int(0.37*h)], [int(0.36*w), int(0.37*h)]], np.int32),
            "S": np.array([[int(0.36*w), int(0.63*h)], [int(0.64*w), int(0.63*h)], [int(0.64*w), int(0.96*h)], [int(0.36*w), int(0.96*h)]], np.int32),
            "W": np.array([[int(0.04*w), int(0.37*h)], [int(0.36*w), int(0.37*h)], [int(0.36*w), int(0.63*h)], [int(0.04*w), int(0.63*h)]], np.int32),
            "E": np.array([[int(0.64*w), int(0.37*h)], [int(0.96*w), int(0.37*h)], [int(0.96*w), int(0.63*h)], [int(0.64*w), int(0.63*h)]], np.int32),
        }

    def _detect_boxes(self, frame: np.ndarray):
        boxes = []
        if self.yolo is not None:
            res = self.yolo.predict(frame, imgsz=640, conf=0.25, verbose=False)[0]
            for b in res.boxes:
                cls_id = int(b.cls.item())
                if cls_id in COCO_NAMES:
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    boxes.append((x1, y1, x2, y2, cls_id, float(b.conf.item())))
            return boxes

        fg = self.bg_sub.apply(frame)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < 220:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if bw > self.w * 0.30 or bh > self.h * 0.30:
                continue
            boxes.append((x, y, x + bw, y + bh, 2, 0.80))
        return boxes

    def process_frame(self, frame: np.ndarray, fps: float = 25.0, meters_per_px: float = 0.08):
        boxes = self._detect_boxes(frame)
        centers = [((x1 + x2) * 0.5, (y1 + y2) * 0.5) for x1, y1, x2, y2, _, _ in boxes]

        stats = {k: {"veh": 0, "halt": 0, "moving": 0, "occ": 0.0, "spd": 10.0, "_spds": []} for k in self.rois}
        roi_areas = {k: max(1.0, cv2.contourArea(poly)) for k, poly in self.rois.items()}

        for idx, b in enumerate(boxes):
            cx, cy = centers[idx]
            min_disp = min((math.hypot(cx - px, cy - py) for px, py in self.prev_centers), default=0.0)
            halted = (len(self.prev_centers) > 0) and (min_disp < 3.5)
            if not self.prev_centers:
                est_spd_mps = 10.0
            elif halted:
                est_spd_mps = 0.0
            else:
                est_spd_mps = min(15.0, min_disp * meters_per_px * fps)
            area = max(1, (b[2] - b[0]) * (b[3] - b[1]))

            for name, poly in self.rois.items():
                if cv2.pointPolygonTest(poly, (cx, cy), False) >= 0:
                    stats[name]["veh"] += 1
                    if halted:
                        stats[name]["halt"] += 1
                    else:
                        stats[name]["moving"] += 1
                    stats[name]["occ"] += area / roi_areas[name]
                    stats[name]["_spds"].append(est_spd_mps)
                    break

        for name in stats:
            stats[name]["occ"] = float(min(1.0, stats[name]["occ"]))
            spds = stats[name].pop("_spds")
            stats[name]["spd"] = float(np.mean(spds)) if spds else 10.0

        self.prev_centers = centers
        return stats, boxes


def build_edge_features_from_cctv(
    stats: dict,
    curr_phase: int,
    green_elapsed_s: float,
    phase_since_green: np.ndarray,
    has_emergency: bool = False,
):
    """Builds the 82-dim feature vector expected by UnifiedTrafficActorCritic from camera stats."""
    num_g = 2
    approaches = ["N", "S", "E", "W"]

    in_halt = sum(stats[a]["halt"] for a in approaches)
    in_moving = sum(stats[a].get("moving", max(0, stats[a]["veh"] - stats[a]["halt"])) for a in approaches)
    in_spd = float(np.mean([stats[a].get("spd", 10.0) for a in approaches]))
    in_occ = float(np.mean([stats[a]["occ"] for a in approaches]))
    max_in_q = max(stats[a]["halt"] for a in approaches)

    # single camera, so downstream exit state is unknown
    out_halt = 0.0
    max_out_occ = 0.0

    feat = np.zeros((1, NODE_FEATURE_DIM), dtype=np.float32)
    feat[0, :10] = [
        min(in_halt / 30.0, 5.0),
        min(in_moving / 30.0, 5.0),
        min(in_spd / 15.0, 2.0),
        min(in_occ, 1.0),
        min(max_in_q / 20.0, 5.0),
        min(out_halt / 30.0, 5.0),
        min(max_out_occ, 1.0),
        float(curr_phase) / float(num_g),
        min(float(green_elapsed_s) / 60.0, 2.0),
        1.0 if has_emergency else 0.0,
    ]

    p_feats = np.zeros((MAX_GREEN_PHASES, PHASE_FEAT_DIM), dtype=np.float32)
    phase_groups = [("N", "S"), ("E", "W")]
    for a_idx, grp in enumerate(phase_groups):
        up_halt_raw = float(sum(stats[a]["halt"] for a in grp))
        up_mov_sum = float(sum(stats[a].get("moving", max(0, stats[a]["veh"] - stats[a]["halt"])) for a in grp))
        down_halt_raw = 0.0
        max_down_occ = 0.0
        is_curr = 1.0 if a_idx == int(curr_phase) else 0.0
        starve_norm = 0.0 if is_curr > 0.5 else min(float(phase_since_green[a_idx]) / 90.0, 2.0)

        pressure = (1.0 * up_halt_raw - 1.0 * down_halt_raw - TWO_PHASE_OCC_COEF * (max_down_occ ** 3)) / 25.0
        if is_curr > 0.5:
            pressure += 0.02

        p_feats[a_idx] = [
            float(np.clip(pressure, -5.0, 5.0)),
            min(up_halt_raw / 25.0, 5.0),
            min(up_mov_sum / 25.0, 5.0),
            min(max_down_occ, 1.0),
            starve_norm,
            is_curr,
        ]

    feat[0, 10:] = p_feats.reshape(-1)
    edge_index = np.array([[0], [0]], dtype=np.int64)
    edge_attr = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    mask = np.zeros((1, MAX_GREEN_PHASES), dtype=bool)
    mask[0, :num_g] = True
    return feat, edge_index, edge_attr, mask


def run_cctv_pipeline(args):
    _require_cv2()
    if args.camera == (args.video is not None):
        raise ValueError("Choose exactly one video source: --camera or --video.")
    if not math.isfinite(args.decision_interval) or args.decision_interval <= 0:
        raise ValueError("decision_interval must be a positive finite number.")
    if not math.isfinite(args.max_seconds) or args.max_seconds < 0:
        raise ValueError("max_seconds must be a finite non-negative number.")

    source = 0 if args.camera else args.video
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video source: {source}")

    writer = None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w <= 0 or h <= 0:
            raise RuntimeError("Video source returned invalid frame dimensions.")

        if args.save_debug_video:
            out_dir = os.path.dirname(args.save_debug_video)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            writer = cv2.VideoWriter(
                args.save_debug_video,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (w, h),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not open debug video writer: {args.save_debug_video}")

        extractor = LaneVisionExtractor(
            w, h, roi_preset=args.roi_preset, use_yolo=not args.no_yolo
        )
        ctrl = KairosEdgeController(
            checkpoint_path=args.model,
            residual_alpha=args.residual_alpha,
            shadow_mode=True,
            audit_log_path=args.audit_log,
        )

        curr_phase = 0
        green_elapsed = 0.0
        phase_since_green = np.zeros(MAX_GREEN_PHASES, dtype=np.float32)
        last_decision = None
        step_frames = max(1, int(round(fps * args.decision_interval)))
        max_frames = int(fps * args.max_seconds) if args.max_seconds > 0 else 10**9
        frame_idx = 0

        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            stats, _ = extractor.process_frame(frame, fps=fps)

            if (frame_idx % step_frames == 0) or last_decision is None:
                feats, ei, ea, mask = build_edge_features_from_cctv(
                    stats, curr_phase, green_elapsed, phase_since_green
                )
                last_decision = ctrl.step(
                    feats, ei, ea, mask, sensor_timestamp=time.time()
                )
                new_phase = last_decision.actions[0]
                if 0 <= new_phase < 2:
                    if new_phase != curr_phase:
                        curr_phase = new_phase
                        green_elapsed = 0.0
                    else:
                        green_elapsed += args.decision_interval
                else:
                    green_elapsed += args.decision_interval

                phase_since_green[:2] += args.decision_interval
                phase_since_green[curr_phase] = 0.0

            if writer is not None:
                overlay = frame.copy()
                for name, poly in extractor.rois.items():
                    is_green = (curr_phase == 0 and name in ("N", "S")) or (
                        curr_phase == 1 and name in ("E", "W")
                    )
                    col = (60, 210, 90) if is_green else (55, 65, 225)
                    cv2.polylines(overlay, [poly], True, col, 2, cv2.LINE_AA)
                writer.write(overlay)

            frame_idx += 1

        print(
            f"[CCTV] Processed {frame_idx} frames "
            f"(video_saved={bool(args.save_debug_video)}) | Audit -> {args.audit_log}"
        )
    finally:
        cap.release()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=str)
    source.add_argument("--camera", action="store_true")
    p.add_argument("--roi-preset", type=str, default="overhead", choices=["overhead", "angled"])
    p.add_argument("--model", type=str, default="models/policy_s42.pt")
    p.add_argument("--residual-alpha", type=float, default=0.5)
    p.add_argument("--decision-interval", type=float, default=4.0)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--no-yolo", action="store_true")
    p.add_argument("--save-debug-video", type=str, default=None, help="write annotated debug clip")
    p.add_argument("--audit-log", type=str, default="final_eval/cctv_shadow_audit.jsonl")
    run_cctv_pipeline(p.parse_args())