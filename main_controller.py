"""Real-time MediaPipe ObjectDetector controller & closed-loop ESP32 dispatcher.

Features:
  - Centralized config (`config.py`) for the target classes & exact forces
  - MediaPipe Tasks API (`ObjectDetector` in VIDEO mode) on USB webcam frames
  - Live HUD: bounding boxes, class name, confidence score, center (cx, cy),
    target force (N), live FPS, and live closed-loop FSR force telemetry
  - 5-frame stability gate at >= 0.75 confidence + stationary anti-repeat latch
  - Sends `<CLASS,TARGET_FORCE_N>` (or JSON) over 115200 baud UART to ESP32
  - Supports closed-loop HOLD -> `[R]` RELEASE workflow + `[S]/[L]/[D]/[F]`
    telemetry logging to `experiment_results.csv`
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import serial
import serial.tools.list_ports
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config import (
    BASE_DIR,
    CONFIDENCE_THRESHOLD,
    DEFAULT_MODEL_PATH,
    DISPLAY_CONFIDENCE_THRESHOLD,
    FALLBACK_MODEL_PATH,
    OBJECT_ABSENCE_RESET_FRAMES,
    OBJECT_SPECS,
    REQUIRED_STABLE_FRAMES,
    SERIAL_BAUD_RATE,
    STATIONARY_RETRIGGER_SHIFT_PX,
    canonicalize_label,
)
from dataset_helper import open_usb_webcam
from evaluate_grasping import (
    DEFAULT_RESULTS_CSV,
    GraspTelemetryLogger,
    PendingTrial,
    summarize_experiment_csv,
)


@dataclass
class DetectionItem:
    """Normalized single detection returned by MediaPipe ObjectDetector."""

    cls_name: str
    display_name: str
    compliance: str
    target_force_n: float
    confidence: float
    bbox: Tuple[int, int, int, int]    # xmin, ymin, xmax, ymax
    center: Tuple[int, int]            # (cx, cy) pixel coordinates
    bgr_color: Tuple[int, int, int]


def resolve_model_path(explicit: Optional[Path]) -> Path:
    """Finds grip_force_detector.tflite or falls back to existing gripper_model.tflite."""
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Model file not found: {explicit}")
        return explicit
    if DEFAULT_MODEL_PATH.exists():
        return DEFAULT_MODEL_PATH
    if FALLBACK_MODEL_PATH.exists():
        print(f"[INFO] {DEFAULT_MODEL_PATH.name} not found; falling back to {FALLBACK_MODEL_PATH.name}")
        return FALLBACK_MODEL_PATH
    raise FileNotFoundError(
        f"No .tflite model found ({DEFAULT_MODEL_PATH.name} or {FALLBACK_MODEL_PATH.name})."
    )


def find_esp32_port(port_arg: str) -> Optional[str]:
    """Finds the ESP32 USB-UART port automatically or returns explicit COM port."""
    if port_arg.upper() != "AUTO":
        return port_arg
    keywords = ("cp210", "ch340", "ch910", "ftdi", "uart", "usb serial", "esp32", "silicon labs")
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        desc = f"{p.description} {p.manufacturer or ''}".lower()
        if any(kw in desc for kw in keywords):
            return p.device
    return ports[0].device if len(ports) == 1 else None


def parse_kv_telemetry(line: str) -> Dict[str, str]:
    """Parses `ACK,class=...,target_n=...,measured_n=...` telemetry lines."""
    fields: Dict[str, str] = {}
    for part in line.split(",")[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            fields[k.strip()] = v.strip()
    return fields


class Esp32Bridge:
    """Non-blocking serial client for ESP32 closed-loop 6-servo gripper firmware."""

    def __init__(self, port: Optional[str], baud: int = SERIAL_BAUD_RATE, simulate: bool = False) -> None:
        self.simulate = simulate
        self.port = port
        self.baud = baud
        self.ser: Optional[serial.Serial] = None
        self.busy = False
        self.holding = False
        self.live_force_n: Optional[float] = None
        self.live_adc: Optional[int] = None
        self.last_status = "SIMULATION" if simulate else "DISCONNECTED"

        if not simulate and port:
            self.ser = serial.Serial(port, baud, timeout=0.05)
            time.sleep(1.5)  # Allow ESP32 auto-reset after USB serial open
            self.ser.reset_input_buffer()
            self.send_raw("PING")
            self.last_status = f"CONNECTED ({port})"

    def close(self) -> None:
        if self.ser is not None and self.ser.is_open:
            self.ser.close()

    def send_raw(self, cmd: str) -> None:
        if self.simulate:
            self.last_status = f"SIM_TX: {cmd}"
            if cmd.upper() in ("RELEASE", "PLACE", "HOME", "OPEN"):
                self.holding = False
                self.busy = False
            return
        if self.ser is not None and self.ser.is_open:
            self.ser.write((cmd.strip() + "\n").encode("utf-8"))
            self.ser.flush()

    def read_lines(self) -> List[str]:
        if self.simulate or self.ser is None or not self.ser.is_open:
            return []
        lines: List[str] = []
        while self.ser.in_waiting > 0:
            raw = self.ser.readline().decode("utf-8", errors="ignore").strip()
            if raw:
                lines.append(raw)
        return lines

    def dispatch_grasp(
        self,
        cls_name: str,
        target_force_n: float,
        packet_format: str = "bracket",
        ack_timeout_s: float = 2.5,
    ) -> Tuple[float, Dict[str, str]]:
        """Sends `<CLASS,TARGET_FORCE_N>` or JSON and awaits immediate ESP32 ACK."""
        payload = (
            json.dumps({"class": cls_name, "force_n": round(target_force_n, 2)})
            if packet_format == "json"
            else f"<{cls_name},{target_force_n:.2f}>"
        )

        t_send = time.perf_counter()
        if self.simulate:
            time.sleep(0.012)
            latency_ms = (time.perf_counter() - t_send) * 1000.0
            self.holding = True
            self.live_force_n = target_force_n
            self.live_adc = 1400
            self.last_status = f"SIM HOLDING {cls_name} ({target_force_n:.2f}N)"
            return latency_ms, {
                "class": cls_name,
                "target_n": f"{target_force_n:.2f}",
                "measured_n": f"{target_force_n:.2f}",
                "pwm_us": "1150",
                "angle": "30",
                "adc": "1400",
                "mode": "SIMULATION",
            }

        if self.ser is None or not self.ser.is_open:
            raise RuntimeError("ESP32 serial connection is not open.")

        self.send_raw(payload)
        self.busy = True
        deadline = time.perf_counter() + ack_timeout_s
        while time.perf_counter() < deadline:
            for line in self.read_lines():
                self.last_status = line
                if line.startswith("ACK,"):
                    latency_ms = (time.perf_counter() - t_send) * 1000.0
                    return latency_ms, parse_kv_telemetry(line)
                if line.startswith("ERROR:"):
                    self.busy = False
                    raise RuntimeError(line)
            time.sleep(0.002)

        self.busy = False
        raise TimeoutError(f"ESP32 ACK timeout after {ack_timeout_s:.1f}s for {payload}")


def parse_detections(result, frame_w: int, frame_h: int) -> List[DetectionItem]:
    """Converts MediaPipe ObjectDetectorResult into canonicalized DetectionItem objects."""
    items: List[DetectionItem] = []
    for det in result.detections:
        if not det.categories:
            continue
        cat = det.categories[0]
        cls_name = canonicalize_label(cat.category_name or "")
        spec = OBJECT_SPECS.get(cls_name or "")
        if spec is None:
            continue
        bb = det.bounding_box
        x1 = max(0, int(bb.origin_x))
        y1 = max(0, int(bb.origin_y))
        x2 = min(frame_w - 1, int(bb.origin_x + bb.width))
        y2 = min(frame_h - 1, int(bb.origin_y + bb.height))
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        items.append(
            DetectionItem(
                cls_name=spec.canonical_name,
                display_name=spec.display_name,
                compliance=spec.compliance,
                target_force_n=spec.target_force_n,
                confidence=float(cat.score),
                bbox=(x1, y1, x2, y2),
                center=(cx, cy),
                bgr_color=spec.bgr_color,
            )
        )
    items.sort(key=lambda d: d.confidence, reverse=True)
    return items


def is_same_stationary_object(
    det: DetectionItem,
    last_gripped: Optional[Tuple[str, int, int]],
) -> bool:
    """Returns True if detection matches the already-gripped object at roughly the same center."""
    if last_gripped is None:
        return False
    prev_cls, prev_cx, prev_cy = last_gripped
    if det.cls_name != prev_cls:
        return False
    dist = math.hypot(det.center[0] - prev_cx, det.center[1] - prev_cy)
    return dist < STATIONARY_RETRIGGER_SHIFT_PX


def draw_hud(
    frame,
    detections: List[DetectionItem],
    fps: float,
    infer_ms: float,
    stable_cls: Optional[str],
    stable_count: int,
    required_frames: int,
    scene_type: str,
    paused: bool,
    armed: bool,
    bridge: Esp32Bridge,
    latched_same_object: bool,
    pending_trial: Optional[PendingTrial],
) -> None:
    """Renders bounding boxes, center coords, target/measured force, and controls."""
    h, w = frame.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        cx, cy = det.center
        cv2.rectangle(frame, (x1, y1), (x2, y2), det.bgr_color, 2)
        cv2.drawMarker(frame, (cx, cy), det.bgr_color, cv2.MARKER_CROSS, 14, 2)
        tag = (
            f"{det.display_name} ({det.confidence:.2f}) | ({cx},{cy}) | "
            f"{det.compliance} {det.target_force_n:.1f}N"
        )
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), det.bgr_color, -1)
        cv2.putText(frame, tag, (x1 + 4, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 15, 15), 2)

    cv2.rectangle(frame, (0, 0), (w, 84), (20, 22, 26), -1)
    lock_txt = "ARMED" if armed else "SAFE-LOCK"
    mode_txt = "PAUSED" if paused else ("HOLDING" if bridge.holding else "AUTO")
    stab_txt = "LATCHED" if latched_same_object else f"{stable_cls or '-'} ({stable_count}/{required_frames})"
    top_line = (
        f"FPS: {fps:.1f} ({infer_ms:.1f}ms) | Gate: {stab_txt} | "
        f"Scene: {scene_type.upper()} | {lock_txt}/{mode_txt}"
    )
    cv2.putText(frame, top_line, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 240, 240), 1)

    fsr_txt = (
        f"FSR Force: {bridge.live_force_n:.3f} N (ADC={bridge.live_adc})"
        if bridge.live_force_n is not None
        else "FSR Force: waiting for contact"
    )
    cv2.putText(frame, f"{fsr_txt} | ESP32: {bridge.last_status[:64]}", (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 230, 255), 1)

    if latched_same_object:
        cv2.putText(
            frame,
            "Anti-Repeat Latch Active: remove object or press [N] for next item",
            (12, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 210, 255),
            1,
        )

    cv2.rectangle(frame, (0, h - 48), (w, h), (20, 22, 26), -1)
    if bridge.holding:
        prompt = "OBJECT HELD (Closed-Loop FSR): Press [R] to Release & Place | [!] E-Stop"
        cv2.putText(frame, prompt, (12, h - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 160), 2)
    elif pending_trial is not None:
        prompt = (
            f"LOG TRIAL [{pending_trial.object_class} @ {pending_trial.target_force_n:.1f}N, "
            f"Lat {pending_trial.detection_to_actuation_latency_ms:.1f}ms]: "
            "[S] Success  [L] Slip  [D] Damage  [F] Fail"
        )
        cv2.putText(frame, prompt, (12, h - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
    else:
        keys = "[A] Arm/Lock  [R] Release  [N] Next  [M] Scene  [H] Home  [O] Open  [SPACE] Pause  [!] E-Stop  [Q] Quit"
        cv2.putText(frame, keys, (12, h - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1)


def run_controller(args: argparse.Namespace) -> None:
    """Main real-time webcam inference, serial dispatch, and telemetry loop."""
    model_path = resolve_model_path(args.model)
    logger = GraspTelemetryLogger(args.results_csv)

    port = None if args.simulate else find_esp32_port(args.port)
    bridge = Esp32Bridge(port=port, baud=args.baud, simulate=args.simulate)

    try:
        cap, _active_cam, _cam_indices = open_usb_webcam(args.camera, allow_builtin=args.allow_builtin)
    except Exception:
        bridge.close()
        raise

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    detector_options = mp_vision.ObjectDetectorOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        score_threshold=args.display_conf,
        max_results=6,
    )

    stable_cls: Optional[str] = None
    stable_count = 0
    absent_frames = 0
    last_gripped_signature: Optional[Tuple[str, int, int]] = None
    last_dispatch_time = 0.0
    pending_trial: Optional[PendingTrial] = None
    scene_type = args.scene
    paused = False
    armed = args.arm_on_start
    if armed:
        bridge.send_raw("UNLOCK_AUTO")

    fps_ema = 0.0
    last_ts_ms = 0

    try:
        with mp_vision.ObjectDetector.create_from_options(detector_options) as detector:
            while True:
                t_frame = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    continue

                for line in bridge.read_lines():
                    bridge.last_status = line
                    if line.startswith("FORCE,"):
                        kv = parse_kv_telemetry(line)
                        if "measured_n" in kv:
                            try:
                                val = float(kv["measured_n"])
                                if val >= 0:
                                    bridge.live_force_n = val
                                    if pending_trial is not None:
                                        pending_trial.measured_force_n = val
                            except ValueError:
                                pass
                        if "adc" in kv:
                            try:
                                bridge.live_adc = int(kv["adc"])
                                if pending_trial is not None:
                                    pending_trial.fsr_adc = bridge.live_adc
                            except ValueError:
                                pass
                        if kv.get("stage") == "HOLDING":
                            bridge.holding = True
                            bridge.busy = False
                    elif line.startswith("DONE,"):
                        bridge.busy = False
                        bridge.holding = False
                        kv = parse_kv_telemetry(line)
                        if pending_trial is not None and "measured_n" in kv:
                            try:
                                val = float(kv["measured_n"])
                                if val >= 0:
                                    pending_trial.measured_force_n = val
                            except ValueError:
                                pass

                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                ts_ms = int(time.perf_counter() * 1000)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                t0 = time.perf_counter()
                result = detector.detect_for_video(mp_image, ts_ms)
                infer_ms = (time.perf_counter() - t0) * 1000.0

                detections = parse_detections(result, w, h)
                top = detections[0] if detections else None

                if top is None:
                    absent_frames += 1
                    if absent_frames >= OBJECT_ABSENCE_RESET_FRAMES:
                        last_gripped_signature = None
                else:
                    absent_frames = 0

                latched_same_object = top is not None and is_same_stationary_object(top, last_gripped_signature)

                if top is not None and top.confidence >= args.conf and not latched_same_object:
                    if top.cls_name == stable_cls:
                        stable_count += 1
                    else:
                        stable_cls = top.cls_name
                        stable_count = 1
                else:
                    stable_cls = None
                    stable_count = 0

                ready_to_dispatch = (
                    not paused
                    and armed
                    and not bridge.busy
                    and not bridge.holding
                    and pending_trial is None
                    and top is not None
                    and not latched_same_object
                    and stable_count >= args.stable_frames
                    and (time.perf_counter() - last_dispatch_time) >= args.cooldown
                )

                if ready_to_dispatch and top is not None:
                    try:
                        latency_ms, ack_fields = bridge.dispatch_grasp(
                            top.cls_name,
                            top.target_force_n,
                            packet_format=args.packet_format,
                        )
                        last_dispatch_time = time.perf_counter()
                        last_gripped_signature = (top.cls_name, top.center[0], top.center[1])
                        stable_count = 0
                        measured_n = float(ack_fields["measured_n"]) if "measured_n" in ack_fields else None
                        if measured_n is not None and measured_n < 0:
                            measured_n = None
                        pending_trial = PendingTrial(
                            object_class=top.cls_name,
                            compliance=top.compliance,
                            confidence=top.confidence,
                            target_force_n=top.target_force_n,
                            detection_to_actuation_latency_ms=latency_ms,
                            scene_type=scene_type,
                            measured_force_n=measured_n,
                            servo_angle_deg=int(ack_fields["angle"]) if "angle" in ack_fields else None,
                            pwm_us=int(ack_fields["pwm_us"]) if "pwm_us" in ack_fields else None,
                            fsr_adc=int(ack_fields["adc"]) if "adc" in ack_fields else None,
                        )
                    except Exception as exc:
                        bridge.last_status = f"TX ERR: {exc}"
                        last_dispatch_time = time.perf_counter()

                loop_dt = max(1e-4, time.perf_counter() - t_frame)
                fps_inst = 1.0 / loop_dt
                fps_ema = fps_inst if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * fps_inst)

                draw_hud(
                    frame,
                    detections,
                    fps_ema,
                    infer_ms,
                    stable_cls,
                    stable_count,
                    args.stable_frames,
                    scene_type,
                    paused,
                    armed,
                    bridge,
                    latched_same_object,
                    pending_trial,
                )
                cv2.imshow("MediaPipe Grip-Force Controller", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord(" "):
                    paused = not paused
                elif key == ord("n"):
                    last_gripped_signature = None
                    stable_count = 0
                elif key == ord("m"):
                    scene_type = "multi" if scene_type == "single" else "single"
                elif key == ord("a"):
                    armed = not armed
                    bridge.send_raw("UNLOCK_AUTO" if armed else "LOCK_AUTO")
                elif key == ord("r"):
                    bridge.send_raw("RELEASE")
                    bridge.holding = False
                elif key == ord("h"):
                    bridge.busy = False
                    bridge.holding = False
                    bridge.send_raw("HOME")
                elif key == ord("o"):
                    bridge.holding = False
                    bridge.send_raw("OPEN")
                elif key == ord("!"):
                    bridge.busy = False
                    bridge.holding = False
                    bridge.send_raw("!")
                elif not bridge.holding and pending_trial is not None and key in (ord("s"), ord("l"), ord("d"), ord("f")):
                    outcome_map = {ord("s"): "SUCCESS", ord("l"): "SLIP", ord("d"): "DAMAGE", ord("f"): "FAIL"}
                    row = logger.log_trial(pending_trial, outcome_map[key])
                    bridge.last_status = f"Logged #{row['trial_id']}: {row['object_class']} -> {row['outcome']}"
                    pending_trial = None
    finally:
        cap.release()
        cv2.destroyAllWindows()
        bridge.close()
        if args.results_csv.exists():
            summarize_experiment_csv(args.results_csv, BASE_DIR / "experiment_summary.csv")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MediaPipe real-time grip-force controller.")
    parser.add_argument("--model", type=Path, default=None, help="Path to .tflite detector model.")
    parser.add_argument("--camera", default="AUTO", help="Webcam index or AUTO (prefers external USB webcam).")
    parser.add_argument("--allow-builtin", action="store_true", help="Allow built-in camera fallback.")
    parser.add_argument("--port", default="AUTO", help="ESP32 serial port (e.g. COM5) or AUTO.")
    parser.add_argument("--baud", type=int, default=SERIAL_BAUD_RATE)
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD, help="Trigger confidence threshold.")
    parser.add_argument("--display-conf", type=float, default=DISPLAY_CONFIDENCE_THRESHOLD)
    parser.add_argument("--stable-frames", type=int, default=REQUIRED_STABLE_FRAMES)
    parser.add_argument("--cooldown", type=float, default=2.5, help="Cooldown seconds between triggers.")
    parser.add_argument("--scene", choices=("single", "multi"), default="single")
    parser.add_argument("--packet-format", choices=("bracket", "json"), default="bracket")
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--arm-on-start", action="store_true", help="Unlock ESP32 auto-actuation immediately.")
    parser.add_argument("--simulate", action="store_true", help="Run without ESP32 hardware connected.")
    return parser


if __name__ == "__main__":
    run_controller(build_parser().parse_args())
