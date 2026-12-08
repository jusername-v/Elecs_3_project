"""Centralized configuration for MediaPipe grip-force robotic gripping.

Single source of truth for the 6 object classes, compliance categories,
exact target grip forces (Newtons), vision gating parameters, serial UART
settings, and reference FSR calibration points.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ObjectForceSpec:
    """Specification for one target object class and its required grip force."""

    canonical_name: str
    display_name: str
    compliance: str        # "SOFT" or "HARD"
    target_force_n: float  # Newtons (do not alter specified values)
    bgr_color: Tuple[int, int, int]


# Exact 4 active classes & specified target forces
OBJECT_SPECS: Dict[str, ObjectForceSpec] = {
    "sponge":    ObjectForceSpec("sponge",    "Sponge",    "SOFT", 0.3, (0, 210, 60)),
    "calamansi": ObjectForceSpec("calamansi", "Calamansi", "SOFT", 0.5, (0, 210, 60)),
    "sharpener": ObjectForceSpec("sharpener", "Sharpener", "HARD", 0.5, (0, 145, 255)),
    "eraser":    ObjectForceSpec("eraser",    "Eraser",    "HARD", 0.5, (0, 145, 255)),
}

TARGET_CLASSES: Tuple[str, ...] = tuple(OBJECT_SPECS.keys())

# Backward-compatible map: class_name -> (compliance, target_force_n)
CLASS_FORCE_MAP: Dict[str, Tuple[str, float]] = {
    k: (v.compliance, v.target_force_n) for k, v in OBJECT_SPECS.items()
}

LABEL_ALIASES: Dict[str, str] = {
    "sponge": "sponge",
    "calamansi": "calamansi",
    "kalamansi": "calamansi",
    "sharpener": "sharpener",
    "eraser": "eraser",
}

# Vision & Real-Time Detection Defaults (Section 5)
DEFAULT_MODEL_PATH = BASE_DIR / "grip_force_detector.tflite"
FALLBACK_MODEL_PATH = BASE_DIR / "gripper_model.tflite"
BUILTIN_CAMERA_KEYWORDS: Tuple[str, ...] = (
    "acer hd user facing",
    "integrated camera",
    "integrated webcam",
    "user facing",
    "truevision",
    "facetime",
)
CONFIDENCE_THRESHOLD = 0.75
DISPLAY_CONFIDENCE_THRESHOLD = 0.45
REQUIRED_STABLE_FRAMES = 5
STATIONARY_RETRIGGER_SHIFT_PX = 45   # Object center must shift or leave view before re-gripping
OBJECT_ABSENCE_RESET_FRAMES = 10     # Consecutive frames without object resets anti-repeat latch

# Serial & Hardware Defaults (Section 2 & 6)
SERIAL_BAUD_RATE = 115200
FORCE_TOLERANCE_N = 0.04             # Closed-loop deadband (+/- 0.04 N around target)
FSR_REFERENCE_FORCES_N: Tuple[float, ...] = (0.0, 0.2, 0.3, 0.5, 0.8)

# Dataset & Training Defaults (Section 4)
TRAIN_VAL_TEST_SPLIT: Tuple[float, float, float] = (0.80, 0.10, 0.10)
DEFAULT_EPOCHS = 100
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def canonicalize_label(raw_label: str) -> Optional[str]:
    """Normalizes label variants (e.g., 'kalamansi' -> 'calamansi') to canonical keys."""
    cleaned = " ".join(raw_label.strip().lower().replace("_", " ").split())
    return LABEL_ALIASES.get(cleaned) or LABEL_ALIASES.get(raw_label.strip().lower())
