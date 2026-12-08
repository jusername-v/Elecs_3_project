# MediaPipe Grip-Force Selection in Robotic Gripping

End-to-end prototype combining **MediaPipe Object Detection** (`.tflite`) on a Host PC with an **ESP32 6-servo robotic gripper** and **closed-loop FSR force feedback** over **115200 baud USB UART**.

---

## 1. System Architecture & Files

```text
USB Webcam ──▶ main_controller.py (MediaPipe ObjectDetector, VIDEO mode)
                    │  5 frames @ >= 0.75 conf + anti-repeat latch
                    ▼  <CLASS,TARGET_FORCE_N> @ 115200 baud
               ESP32 (esp32_gripper_firmware/esp32_gripper_firmware.ino)
                    ├──▶ 6-Servo Arm & Gripper (ESP32Servo or PCA9685)
                    └──◀ Closed-Loop FSR Sensor (GPIO 34 ADC1_CH6)
                    │  ACK / FORCE (HOLDING) / DONE + measured Newtons
                    ▼
               evaluate_grasping.py ──▶ experiment_results.csv & experiment_summary.csv
```

| File | Purpose |
| :--- | :--- |
| [PROJECT_AUDIT_REPORT.md](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/PROJECT_AUDIT_REPORT.md) | Detailed audit of legacy implementations, measured baseline, compatibility gaps, and reuse plan |
| [config.py](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/config.py) | Centralized single source of truth for the 4 active classes, exact target forces, thresholds, and serial/FSR defaults |
| [requirements.txt](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/requirements.txt) | Windows runtime dependencies (`mediapipe`, `opencv-python`, `numpy`, `pandas`, `pyserial`) |
| [requirements-train.txt](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/requirements-train.txt) | Linux/WSL2/Colab training dependencies (`mediapipe-model-maker`, `tensorflow`) |
| [dataset_helper.py](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/dataset_helper.py) | Webcam capture (`capture`), XML/COCO validation (`verify`), and 80/10/10 split + augmentations incl. rotation & occlusion (`prepare`) |
| [train_mediapipe.py](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/train_mediapipe.py) | 100-epoch `mediapipe-model-maker` training, `grip_force_detector.tflite` export, Precision/Recall/F1/mAP/Confusion Matrix & `--eval-only` |
| [esp32_gripper_firmware.ino](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/esp32_gripper_firmware/esp32_gripper_firmware.ino) | ESP32 6-servo synchronized trajectory controller + multipoint nonlinear FSR closed-loop grip/hold/release control |
| [main_controller.py](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/main_controller.py) | Real-time webcam inference HUD (boxes, `(cx,cy)`, force, FPS), anti-repeat latch, closed-loop `[R]` Release, and outcome logging |
| [evaluate_grasping.py](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/evaluate_grasping.py) | Real-time CSV logger & RRL Section 6 metrics aggregator |

---

## 2. Target Object Classes & Forces (`config.py`)

| Object Class | Display Name | Category | Target Force |
| :--- | :--- | :---: | :---: |
| `sponge` | Sponge | `SOFT` | **0.3 N** |
| `calamansi` | Calamansi | `SOFT` | **0.5 N** |
| `sharpener` | Sharpener | `HARD` | **0.5 N** |
| `eraser` | Eraser | `HARD` | **0.5 N** |

---

## 3. Hardware Wiring Pinout (ESP32 + 6 Servos + External PSU + FSR)

### A. 6-Servo Connections (`USE_PCA9685 = 0`, Default `ESP32Servo`)
- Servo 1 (Base): `GPIO 13` (`15°–165°`)
- Servo 2 (Shoulder): `GPIO 14` (`30°–120°`)
- Servo 3 (Elbow): `GPIO 25` (`25°–155°`)
- Servo 4 (Wrist Pitch): `GPIO 26` (`25°–155°`)
- Servo 5 (Wrist Roll): `GPIO 27` (`15°–165°`)
- Servo 6 (Gripper Jaw): `GPIO 33` (`20°–60°`)

> Power all 6 servos from an external **5V–6V DC regulated PSU (≥ 5A)** with **common GND** to the ESP32. Never power servos from the ESP32 `5V` or `3.3V` pins.

### B. FSR Voltage Divider (`GPIO 34`, Input-Only `ADC1_CH6`)
```text
3.3V (ESP32) ──▶ [ FSR Pad ] ──┬──▶ GPIO 34 (ESP32 ADC1_CH6)
                               └──▶ [ 10 kΩ Resistor ] ──▶ GND
```

---

## 4. Multipoint FSR Calibration (`0.2 N`, `0.3 N`, `0.5 N`)

Raw ADC counts are nonlinear and cannot be treated directly as Newtons. The FSR also measures **local contact force at the instrumented jaw pad** (not automatically total force across both sides) and exhibits viscoelastic hysteresis.

1. Open [esp32_gripper_firmware.ino](file:///C:/Users/MANZANO/OneDrive/Documents/Elecs_3_project/esp32_gripper_firmware/esp32_gripper_firmware.ino) in Arduino IDE and upload at `115200` baud.
2. In Serial Monitor (`115200` baud), send `FSR_READ` with:
   - No load (`0.0 N`)
   - Reference weight `20.4 g` (`0.20 N`) on the FSR pad
   - Reference weight `30.6 g` (`0.30 N`) on the FSR pad
   - Reference weight `51.0 g` (`0.50 N`) on the FSR pad
   - Reference weight `81.5 g` (`0.80 N`) on the FSR pad
3. Update `FSR_CAL_TABLE[]` in `esp32_gripper_firmware.ino` with your measured ADC averages and re-upload.
4. Verify jaw open/close direction (`OPEN`, `GRIP:34`, `GRIP:22`) and set `GRIP_CLOSE_INCREASES_ANGLE` (`0` or `1`) and `SERVO_CALIBRATION_CONFIRMED 1`.

---

## 5. Step-by-Step Execution Guide

### Step 1: Verify Runtime Environment (Windows `.venv`)
```powershell
.\.venv\Scripts\python.exe train_mediapipe.py --eval-only gripper_model.tflite --dataset dataset_ready
```

### Step 2: Prepare 80/10/10 Dataset with Augmentations
```powershell
.\.venv\Scripts\python.exe dataset_helper.py prepare --source dataset --output dataset_prepared --aug-per-image 5 --clean
.\.venv\Scripts\python.exe dataset_helper.py verify --dataset dataset_prepared --preview-dir label_previews
```

### Step 3: Train 100 Epochs & Export `grip_force_detector.tflite` (Linux / WSL2 / Colab)
```bash
pip install -r requirements-train.txt
python train_mediapipe.py --dataset dataset_prepared --epochs 100 --batch-size 8 --model mobilenet_v2 --quantize int8
```
Outputs `grip_force_detector.tflite`, `models/vision_evaluation_report.csv` (Precision, Recall, F1, mAP@50, mAP@50–95), `models/confusion_matrix.csv`, and `models/training_metrics.json`.

### Step 4: Run Real-Time Controller & Closed-Loop Gripping
```powershell
# Simulation dry-run (no ESP32 required)
.\.venv\Scripts\python.exe main_controller.py --simulate --arm-on-start

# Hardware run (or double-click run.bat)
.\.venv\Scripts\python.exe main_controller.py --conf 0.75 --stable-frames 5
```
**Hotkeys:** `[A]` Arm/Lock | `[R]` Release & Place | `[N]` Clear anti-repeat latch | `[S]` Success | `[L]` Slip | `[D]` Damage | `[F]` Fail | `[H]` Home | `[O]` Open | `[!]` E-Stop | `[Q]` Quit.
