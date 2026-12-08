"""Real-time grasping telemetry logger and RRL Section 6 metrics evaluator.

Logs per-trial physical grasping results to `experiment_results.csv` and
computes aggregate experimental metrics matching Section 6 of the RRL:
  1. Detection-to-Actuation Latency (ms)
  2. Grasp Success Rate (%) - overall, per class, and single/multi-object scenes
  3. Grip-Force Error (N): |Target force - Measured force|
  4. Slip Rate (%)
  5. Object Damage Rate (%)
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import BASE_DIR, CLASS_FORCE_MAP, TARGET_CLASSES, canonicalize_label

DEFAULT_RESULTS_CSV = BASE_DIR / "experiment_results.csv"

CSV_COLUMNS: List[str] = [
    "trial_id",
    "timestamp_iso",
    "scene_type",
    "object_class",
    "compliance",
    "confidence",
    "target_force_n",
    "measured_force_n",
    "grip_force_error_n",
    "detection_to_actuation_latency_ms",
    "outcome",
    "held_5s",
    "slip_observed",
    "damage_observed",
    "servo_angle_deg",
    "pwm_us",
    "fsr_adc",
    "notes",
]

VALID_OUTCOMES = {"SUCCESS", "SLIP", "DAMAGE", "FAIL"}


@dataclass
class PendingTrial:
    """In-flight grasp trial awaiting operator outcome verification ([S]/[L]/[D]/[F])."""

    object_class: str
    compliance: str
    confidence: float
    target_force_n: float
    detection_to_actuation_latency_ms: float
    scene_type: str = "single"
    measured_force_n: Optional[float] = None
    servo_angle_deg: Optional[int] = None
    pwm_us: Optional[int] = None
    fsr_adc: Optional[int] = None


class GraspTelemetryLogger:
    """Appends physical grasping trial telemetry to CSV and summarizes RRL metrics."""

    def __init__(self, csv_path: Path = DEFAULT_RESULTS_CSV) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._next_trial_id = self._initialize_csv()

    def _initialize_csv(self) -> int:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_COLUMNS)
            return 1

        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return 1
        try:
            return max(int(r["trial_id"]) for r in rows if r.get("trial_id")) + 1
        except ValueError:
            return len(rows) + 1

    def log_trial(
        self,
        pending: PendingTrial,
        outcome: str,
        measured_force_override_n: Optional[float] = None,
        notes: str = "",
    ) -> Dict[str, object]:
        """Writes one completed grasp trial to the CSV file."""
        norm_outcome = outcome.strip().upper()
        if norm_outcome not in VALID_OUTCOMES:
            raise ValueError(f"Unsupported outcome '{outcome}'; expected one of {VALID_OUTCOMES}")

        cls_name = canonicalize_label(pending.object_class) or pending.object_class
        compliance, default_force = CLASS_FORCE_MAP.get(cls_name, (pending.compliance, pending.target_force_n))
        target_n = pending.target_force_n if pending.target_force_n > 0 else default_force

        measured_n = measured_force_override_n if measured_force_override_n is not None else pending.measured_force_n
        force_err_n = abs(target_n - measured_n) if measured_n is not None and measured_n >= 0 else np.nan

        held_5s = 1 if norm_outcome == "SUCCESS" else 0
        slip_observed = 1 if norm_outcome == "SLIP" else 0
        damage_observed = 1 if norm_outcome == "DAMAGE" else 0

        row = {
            "trial_id": self._next_trial_id,
            "timestamp_iso": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scene_type": pending.scene_type,
            "object_class": cls_name,
            "compliance": compliance,
            "confidence": round(float(pending.confidence), 4),
            "target_force_n": round(float(target_n), 3),
            "measured_force_n": "" if measured_n is None or measured_n < 0 else round(float(measured_n), 3),
            "grip_force_error_n": "" if np.isnan(force_err_n) else round(float(force_err_n), 3),
            "detection_to_actuation_latency_ms": round(float(pending.detection_to_actuation_latency_ms), 2),
            "outcome": norm_outcome,
            "held_5s": held_5s,
            "slip_observed": slip_observed,
            "damage_observed": damage_observed,
            "servo_angle_deg": "" if pending.servo_angle_deg is None else int(pending.servo_angle_deg),
            "pwm_us": "" if pending.pwm_us is None else int(pending.pwm_us),
            "fsr_adc": "" if pending.fsr_adc is None else int(pending.fsr_adc),
            "notes": notes,
        }

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writerow(row)

        self._next_trial_id += 1
        return row


def compute_metrics_for_slice(df: pd.DataFrame) -> Dict[str, object]:
    """Computes RRL Section 6 metrics for an arbitrary DataFrame slice."""
    total = int(len(df))
    if total == 0:
        return {
            "attempts": 0,
            "grasp_success_rate_pct": 0.0,
            "slip_rate_pct": 0.0,
            "object_damage_rate_pct": 0.0,
            "mean_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "mean_force_error_n": None,
            "max_force_error_n": None,
        }

    lat = pd.to_numeric(df["detection_to_actuation_latency_ms"], errors="coerce").dropna()
    err = pd.to_numeric(df["grip_force_error_n"], errors="coerce").dropna()
    held = pd.to_numeric(df["held_5s"], errors="coerce").fillna(0)
    slip = pd.to_numeric(df["slip_observed"], errors="coerce").fillna(0)
    dmg = pd.to_numeric(df["damage_observed"], errors="coerce").fillna(0)

    return {
        "attempts": total,
        "grasp_success_rate_pct": round(float((held.sum() / total) * 100.0), 2),
        "slip_rate_pct": round(float((slip.sum() / total) * 100.0), 2),
        "object_damage_rate_pct": round(float((dmg.sum() / total) * 100.0), 2),
        "mean_latency_ms": round(float(lat.mean()), 2) if len(lat) else 0.0,
        "p95_latency_ms": round(float(np.percentile(lat, 95)), 2) if len(lat) else 0.0,
        "mean_force_error_n": round(float(err.mean()), 4) if len(err) else None,
        "max_force_error_n": round(float(err.max()), 4) if len(err) else None,
    }


def summarize_experiment_csv(csv_path: Path, summary_out: Optional[Path] = None) -> pd.DataFrame:
    """Loads experiment_results.csv, prints RRL Section 6 report, and saves summary CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Telemetry CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        print(f"No trials logged yet in {csv_path}.")
        return pd.DataFrame()

    rows: List[Dict[str, object]] = []
    overall = compute_metrics_for_slice(df)
    rows.append({"group": "OVERALL", "segment": "ALL", **overall})

    for scene in ("single", "multi"):
        sub = df[df["scene_type"].astype(str).str.lower() == scene]
        if not sub.empty:
            rows.append({"group": "SCENE", "segment": scene, **compute_metrics_for_slice(sub)})

    for cls_name in TARGET_CLASSES:
        sub = df[df["object_class"].astype(str) == cls_name]
        if not sub.empty:
            rows.append({"group": "CLASS", "segment": cls_name, **compute_metrics_for_slice(sub)})

    summary_df = pd.DataFrame(rows)
    print("\n=== RRL Section 6 Grasping & Latency Evaluation ===")
    print(summary_df.to_string(index=False))

    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(summary_out, index=False)
        print(f"\nExported summary CSV to: {summary_out}")
    return summary_df


def interactive_manual_entry(csv_path: Path) -> None:
    """Prompts operator to record a trial manually (useful for FSR calibration tests)."""
    logger = GraspTelemetryLogger(csv_path)
    print("Manual Trial Logger (Ctrl+C to stop)")
    print(f"Classes: {', '.join(TARGET_CLASSES)}")
    while True:
        try:
            raw_cls = input("Object class: ").strip()
            cls_name = canonicalize_label(raw_cls)
            if cls_name is None:
                print(f"Unknown class '{raw_cls}'. Choose from {TARGET_CLASSES}.")
                continue
            compliance, target_n = CLASS_FORCE_MAP[cls_name]
            scene = input("Scene type [single/multi] (default single): ").strip().lower() or "single"
            measured_raw = input(f"Measured FSR/calibration force in N (target {target_n:.2f} N, Enter to skip): ").strip()
            measured_n = float(measured_raw) if measured_raw else None
            latency_raw = input("Detection-to-actuation latency ms (default 0): ").strip()
            latency_ms = float(latency_raw) if latency_raw else 0.0
            outcome = input("Outcome [SUCCESS/SLIP/DAMAGE/FAIL]: ").strip().upper()
            notes = input("Notes (optional): ").strip()

            trial = PendingTrial(
                object_class=cls_name,
                compliance=compliance,
                confidence=1.0,
                target_force_n=target_n,
                detection_to_actuation_latency_ms=latency_ms,
                scene_type=scene,
                measured_force_n=measured_n,
            )
            logged = logger.log_trial(trial, outcome, notes=notes)
            print(f"Logged trial #{logged['trial_id']}: {logged['object_class']} -> {logged['outcome']}\n")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting manual logger.")
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate grasping telemetry CSV (RRL Section 6).")
    parser.add_argument("--csv", type=Path, default=DEFAULT_RESULTS_CSV, help="Path to experiment_results.csv")
    parser.add_argument("--summary-out", type=Path, default=BASE_DIR / "experiment_summary.csv")
    parser.add_argument("--manual", action="store_true", help="Enter trials interactively via terminal.")
    args = parser.parse_args()

    if args.manual:
        interactive_manual_entry(args.csv)
    summarize_experiment_csv(args.csv, args.summary_out)


if __name__ == "__main__":
    main()
