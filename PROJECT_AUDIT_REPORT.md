# Project Audit Report
**Project:** Development and Design of MediaPipe for Grip-Force Selection in Robotic Gripping  
**Directory Audited:** `C:\Users\MANZANO\OneDrive\Documents\Elecs_3_project`  
**Audit Date:** 2026-12-08  

---

## 1. Requirement Status Matrix

| Requirement Area | Status | Evidence & Notes |
|---|---|---|
| **1. Hardware & Serial Architecture** (Host PC + Webcam + ESP32 + 6 Servos @ 115200 baud) | **PARTIALLY COMPLETE** | Both `main_controller.py` and `main_gripper.py` implement USB webcam + `pyserial` @ 115200 baud; `esp32_gripper_firmware.ino` and `esp32_arm/esp32_arm.ino` drive 6 servos (`GPIO 13, 14, 25, 26, 27, 33`). Live ESP32 hardware actuation not yet bench-verified. |
| **2. Six Object Classes & Target Forces** (Centralized Config) | **PARTIALLY COMPLETE** | Forces are duplicated across `dataset_helper.py` (`CLASS_FORCE_MAP`), `main_gripper.py` (`OBJECT_PROFILES`, where `calamansi` says `"0.5-1.5 N"` instead of `0.5 N`), `esp32_arm.ino`, and `esp32_gripper_firmware.ino`. **Missing a single centralized configuration file.** |
| **3. MediaPipe Training & 80/10/10 Dataset** (100 epochs, augmentations, `grip_force_detector.tflite`) | **PARTIALLY COMPLETE** | `dataset_helper.py` and `train_mediapipe.py` exist, and `gripper_model.tflite` exists from an earlier run. **Gaps:** no rotation augmentation in `dataset_helper.py`, no F1-score or confusion matrix in `train_mediapipe.py`, `mediapipe-model-maker` is not installable in the Windows `.venv`, `grip_force_detector.tflite` has not been exported, and `dataset/` has only 5–10 raw images per class. |
| **4. MediaPipe Tasks Real-Time Webcam Detection** (`>=0.75`, 5 frames, center coords, FPS, anti-repeat) | **PARTIALLY COMPLETE** | `main_controller.py` implements MediaPipe `ObjectDetector` (`VIDEO` mode), `0.75` threshold, `5` consecutive frames, target force, and live FPS. **Missing:** object center coordinates `(cx, cy)` on HUD and stationary-object re-trigger prevention after a cycle completes. |
| **5. ESP32 + 6 Servos + Calibrated Nonlinear FSR** (Voltage divider, filtering, 0.2/0.3/0.5 N calibration, safety, E-stop) | **PARTIALLY COMPLETE** | `esp32_arm.ino` defaults to `FORCE_MODE_NONE` (angle-only). `esp32_gripper_firmware.ino` reads `GPIO 34` with 4-sample averaging and a single linear scalar (`FSR_SCALE_N_PER_ADC`), which does **not** model FSR nonlinearity, hysteresis, or ADC attenuation, and lacks a multipoint `0.2 N / 0.3 N / 0.5 N` calibration curve. |
| **6. Closed-Loop Force-Feedback Gripping Control** (Grip -> Regulate/Hold -> Release) | **MISSING** | `esp32_gripper_firmware.ino` only checks FSR while closing and immediately proceeds to fixed release poses. True closed-loop hold regulation (deadband comparison, slip/overshoot correction, maintaining grip until explicit release) is not implemented. |
| **7. Physical Bench Calibration & End-to-End Hardware Verification** | **NEEDS VERIFICATION** | Requires live ESP32, 6 servos powered by external 5V–6V PSU, and physical FSR calibration with known `0.2 N`, `0.3 N`, `0.5 N` reference weights. |

---

## 2. Existing Implementations Inspected

### Python Scripts & Environment
- **`.venv` (`Python 3.11.0`):** Contains `mediapipe==0.10.35`, `numpy==1.26.4`, `opencv-python==4.11.0.86`, `pandas==3.0.6`, `pyserial==3.5`. Does **not** contain `tensorflow` or `mediapipe-model-maker` (consistent with Windows runtime `requirements.txt`).
- **[requirements.txt](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/requirements.txt):** Runtime-only dependencies (`mediapipe>=0.10.18,<0.11.0`, `opencv-python>=4.9.0.80`, `numpy>=1.26.4,<2.0.0`, `pandas>=2.2.2`, `pyserial==3.5`).
- **[main_gripper.py](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/main_gripper.py) (921 lines, legacy):** Uses MediaPipe `ObjectDetector` (`IMAGE` mode) with `gripper_model.tflite`, ROI filtering (`PICK_ROI_NORM`), `1.2 s` dwell timer at `0.50` confidence, interactive `--calibrate` CLI, and `PICKEX:<item>:...` protocol. Missing FPS display, `(cx, cy)` readout, `0.75`/5-frame gating, and CSV telemetry.
- **[auto_label.py](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/auto_label.py) (308 lines, legacy):** Reads `dataset/<class>/`, generates 80/20 `train`/`valid` splits in `dataset_ready/` and `gripper_dataset.zip`. Flaws: flattens `.jpg`/`.xml` in split folders, augments `valid`, omits `test` split, omits rotation/partial-occlusion augmentations, and auto-boxes inaccurately on complex backgrounds (notably `teddy_bear`).
- **[dataset_helper.py](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/dataset_helper.py):** Implements `capture`, `verify`, and `prepare` (80/10/10 stratified split, brightness/dim-light, random scale-crop, horizontal flip, partial occlusion). Missing rotation augmentation and centralized config import.
- **[train_mediapipe.py](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/train_mediapipe.py):** Implements 100-epoch `mediapipe_model_maker.object_detector` training, `.tflite` export, COCO eval, and TFLite test benchmarking (`Precision`, `Recall`, `mAP50`, `mAP50_95`, `Object ID Accuracy`, `ms`, `FPS`). Missing **F1-score**, **Confusion Matrix**, and Windows-compatible training fallback / clear Colab training workflow.
- **[main_controller.py](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/main_controller.py):** Uses MediaPipe `ObjectDetector` (`VIDEO` mode), `0.75` threshold, `5` consecutive frames, `<CLASS,FORCE>` / JSON serial dispatch, ACK latency timing, simulation mode, and telemetry logging. Missing **center coordinates `(cx, cy)`** display, centralized config import, **stationary-object anti-repeat latch**, and **closed-loop HOLD/RELEASE** controls.
- **[evaluate_grasping.py](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/evaluate_grasping.py):** Logs per-trial outcomes to `experiment_results.csv` and summarizes RRL Section 6 metrics to `experiment_summary.csv`.
- **[run.bat](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/run.bat):** Launches `.venv\Scripts\python.exe main_gripper.py` (points to legacy script rather than `main_controller.py`).

### ESP32 Firmware
- **[esp32_arm/esp32_arm.ino](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/esp32_arm/esp32_arm.ino) (685 lines, legacy):** Defines `ESP32Servo` on GPIOs `13, 14, 25, 26, 27, 33`, safe joint limits, `SERVO_CALIBRATION_CONFIRMED = 0`, `FORCE_MODE_NONE` default, and `PICKEX` command. No active FSR feedback or closed-loop regulation.
- **[esp32_gripper_firmware.ino](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/esp32_gripper_firmware.ino):** Adds synchronized 6-servo interpolation (`moveArmSynchronized`), optional PCA9685 switch, `<CLASS,FORCE>` + JSON parser, and `FSR_ENABLED = 1` on `GPIO 34`. Still lacks nonlinear FSR calibration curve, median+EMA filtering, ADC attenuation configuration, closed-loop hold regulation, and separate `RELEASE` control.

### Models & Dataset Measured Baseline
- **[gripper_model.tflite](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/gripper_model.tflite) (10.9 MB):** Verified functional in `.venv` (`mediapipe==0.10.35`, XNNPACK delegate). Embedded `labels.txt`: `background, calamansi, eraser, sharpener, small ball, sponge, teddy bear`.
- **Measured Baseline on `dataset_ready/valid` (96 images, `score_threshold=0.25`):**
  - Precision@50: `0.896` | Recall@50: `0.896` | mAP@50: `0.878` | mAP@50–95: `0.695` | Object ID Accuracy: `89.58%` | Mean Latency: `27.78 ms` (`35.99 FPS`).
  - **Weakest Class:** `teddy_bear` (`P=0.500`, `R=0.500`, `AP@50=0.423`, `AP@50–95=0.076`), followed by `calamansi` (`AP@50–95=0.549`).
- **Raw Dataset (`dataset/`):** `calamansi` (10), `eraser` (10), `teddy_bear` (10), `sharpener` (5), `small_ball` (5), `sponge` (5) — **45 raw images total** (too small for a clean 80/10/10 split without further data collection).

---

## 3. Errors & Compatibility Issues Identified

1. **Windows Training Dependency Conflict:** `mediapipe-model-maker` (and its `tensorflow-text` / `scann` dependencies) does not install cleanly on native Windows Python 3.11; `.venv` therefore has runtime-only MediaPipe (`0.10.35`). Training must be split into a dedicated training requirements file (e.g., `requirements-train.txt` for Linux/WSL2/Colab) or support a local TensorFlow/PyTorch/TFLite-compatible fallback if TF is unavailable.
2. **Hardcoded / Scattered Target Forces & Labels:** Target forces and class names are duplicated across 4 files, and `main_gripper.py` / `esp32_arm.ino` specify `"0.5-1.5 N"` for `calamansi` instead of the required `0.5 N`.
3. **FSR Physics & Nonlinearity Ignored:** Current firmware converts ADC counts using `net * 0.0012f` without `analogSetPinAttenuation(34, ADC_11db)`, median+EMA filtering, or piecewise-linear / power-law calibration against `0.2 N`, `0.3 N`, `0.5 N` reference weights, and assumes single-pad contact equals full clamp force.
4. **Open-Loop Hold & Premature Release:** `executeGraspSequence` closes once and immediately runs transfer/place/release poses without holding or regulating force on the object.
5. **Stationary Object Re-Gripping Risk:** `main_controller.py` only enforces a 2.5 s cooldown and pending-trial flag; once logged, if the same object remains inside the camera view, it would re-trigger immediately unless an object-departure / position-change latch is enforced.
6. **Missing Evaluation Outputs:** `train_mediapipe.py` omits **F1-score** and **Confusion Matrix**; `dataset_helper.py` omits **rotation** augmentation.
7. **Arduino IDE Folder Convention:** `esp32_gripper_firmware.ino` at the repository root must reside in a folder named `esp32_gripper_firmware/esp32_gripper_firmware.ino` for Arduino IDE to open and compile it without prompting to move the file.

---

## 4. Files That Can Be Reused

| File | Reuse Decision |
|---|---|
| `dataset/`, `dataset_ready/`, `gripper_dataset.zip` | **Reuse** as seed images/annotations (recommend capturing 30–50 more raw images per class + fixing `teddy_bear` boxes). |
| `gripper_model.tflite` | **Reuse** as interim runtime baseline until `grip_force_detector.tflite` is trained and verified. |
| `dataset_helper.py`, `train_mediapipe.py`, `evaluate_grasping.py` | **Reuse & Upgrade** (wire to centralized config, add rotation augmentation, F1-score, confusion matrix). |
| `main_controller.py`, `esp32_gripper_firmware.ino` | **Reuse & Upgrade** (wire to centralized config, add `(cx, cy)` display, anti-repeat latch, nonlinear FSR calibration, closed-loop grip regulation + `RELEASE` workflow). |
| `main_gripper.py`, `auto_label.py`, `esp32_arm/esp32_arm.ino` | **Archive / Keep Read-Only Reference** (superseded by the upgraded modular pipeline; keep GPIO pinout & joint limits from `esp32_arm.ino`). |

---

## 5. Recommended Improvement Plan

1. **Create Centralized Configuration (`config.py`):** Single source of truth for the 6 canonical classes, aliases, compliance categories, exact target forces (`teddy_bear: 0.3 N`, `sponge: 0.3 N`, `calamansi: 0.5 N`, `sharpener: 0.5 N`, `eraser: 0.5 N`, `small_ball: 0.2 N`), vision thresholds (`0.75` conf, `5` frames), and serial/FSR parameters.
2. **Upgrade Dataset & Training Pipeline (`dataset_helper.py`, `train_mediapipe.py`, `requirements-train.txt`):** Add angle-aware **rotation augmentation**, **F1-score**, **confusion matrix** export (`models/confusion_matrix.csv`), and verify `grip_force_detector.tflite` (or `.tflite` model compatibility) with MediaPipe Tasks `ObjectDetector`.
3. **Upgrade Real-Time Controller (`main_controller.py` & `run.bat`):** Display `(cx, cy)` center coordinates, add stationary-object anti-repeat latch (must leave ROI/shift significantly or be manually re-armed after cycle completion), add `[R]` Release command + live FSR force trace, and update `run.bat` to launch `main_controller.py`.
4. **Upgrade ESP32 Closed-Loop FSR Firmware (`esp32_gripper_firmware/esp32_gripper_firmware.ino`):**
   - Configure `analogReadResolution(12)` + `analogSetPinAttenuation(PIN_FSR_ADC, ADC_11db)`.
   - Apply median-of-5 spike rejection + exponential moving average (EMA) filter.
   - Implement **multipoint piecewise-linear FSR calibration** anchored at `0.0 N`, `0.2 N`, `0.3 N`, `0.5 N`, `0.8 N` with explicit contact-pad vs. total-clamp-force documentation (`CLAMP_FORCE_FACTOR`) and hysteresis deadband.
   - Implement true **closed-loop force-feedback state machine**: `IDLE -> CLOSING (feedback loop) -> HOLDING (active deadband regulation) -> RELEASING -> OPEN`, plus `CALIBRATE_FSR` / `FSR_STREAM` serial diagnostic commands and `STOP`/`ESTOP`/`!` safety interlock.
