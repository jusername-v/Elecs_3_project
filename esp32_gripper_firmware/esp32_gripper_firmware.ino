/*
 * ESP32 6-Servo Closed-Loop Force-Feedback Gripper Firmware
 * -----------------------------------------------------------------------
 * Communicates with Host PC (`main_controller.py`) over USB UART @ 115200 baud.
 *
 * Actuation Drivers:
 *   - USE_PCA9685 == 0 (default): `ESP32Servo` on GPIOs 13, 14, 25, 26, 27, 33
 *   - USE_PCA9685 == 1: 16-ch PCA9685 (`Adafruit_PWMServoDriver`, SDA=21, SCL=22)
 *
 * FSR Force Sensor (GPIO 34 / ADC1_CH6):
 *   - Requires voltage divider (3.3V -> FSR -> GPIO34 -> 10k pull-down -> GND).
 *   - Uses 12-bit ADC + ADC_11db attenuation + median-of-5 spike rejection + EMA filter.
 *   - Converts filtered ADC to Newtons via multipoint piecewise-linear calibration
 *     anchored at reference weights (0.0 N, 0.2 N, 0.3 N, 0.5 N, 0.8 N) to model
 *     FSR nonlinearity.
 *   - Measures local contact force at the instrumented pad (NOT automatically total
 *     two-sided clamp force unless calibrated as total force).
 *
 * Closed-Loop Workflow:
 *   <CLASS,TARGET_FORCE_N> or {"class":...,"force_n":...}
 *     -> ACK -> Approach -> Close under continuous FSR feedback until target band
 *     -> Lift -> Active HOLD regulation (deadband + hysteresis) -> wait for
 *        `RELEASE` or `PLACE` -> Open & Return Home -> DONE.
 */

#include <Arduino.h>

#define USE_PCA9685 0
#if USE_PCA9685
  #include <Wire.h>
  #include <Adafruit_PWMServoDriver.h>
#else
  #include <ESP32Servo.h>
#endif

// ---------------- SAFETY & HARDWARE CONFIGURATION ----------------
// Calibrated poses verified; set 0 during raw mechanical bench testing.
#define SERVO_CALIBRATION_CONFIRMED 1

// Set to 1 when FSR voltage divider is installed on GPIO 34.
// Set to 0 ONLY for hardware-free servo direction bench tests (blocks closed-loop claim).
#define FSR_ENABLED 1

// Increasing angle (20 -> 40..60) closes the gripper jaw; 20 is open.
#define GRIP_CLOSE_INCREASES_ANGLE 1

// Automatically transfer, place at Soft/Hard drop pose, and return home after lift.
#define AUTO_PLACE_AFTER_LIFT 1

const int SERVO_PINS[6] = { 13, 14, 25, 26, 27, 33 }; // Base, Shoulder, Elbow, WristP, WristR, Gripper
const int PIN_FSR_ADC   = 34;                         // Input-only ADC1_CH6

const int SERVO_MIN_US = 500;
const int SERVO_MAX_US = 2500;

struct JointLimits {
  int minAngle;
  int maxAngle;
};

const JointLimits SERVO_LIMITS[6] = {
  { 15, 165 }, // Servo 1: Base
  { 30, 120 }, // Servo 2: Shoulder
  { 25, 155 }, // Servo 3: Elbow
  { 25, 155 }, // Servo 4: Wrist Pitch
  { 15, 165 }, // Servo 5: Wrist Roll
  { 20,  60 }, // Servo 6: Gripper Jaw mechanical safety bounds
};

const int NEUTRAL_ANGLE        = 90;
const int GRIPPER_OPEN_ANGLE   = 20;
const int HARD_OBJECT_GRIP_ANGLE = 60;
const int ARM_STEP_DELAY_MS    = 16;
const int GRIP_STEP_DELAY_MS   = 24;

// ---------------- MULTIPOINT FSR CALIBRATION & FILTERING ----------------
// Replace ADC values below after placing known reference weights (0g, ~20g=0.2N,
// ~31g=0.3N, ~51g=0.5N, ~82g=0.8N) on the gripper FSR pad and running `FSR_READ`.
struct FsrCalPoint {
  int   adc;
  float forceN;
};

const FsrCalPoint FSR_CAL_TABLE[] = {
  {   80, 0.00f }, // No-load noise floor
  {  520, 0.20f }, // Lower interpolation anchor: 0.20 N
  {  890, 0.30f }, // Reference calibration weight: 0.30 N (Sponge target)
  { 1520, 0.50f }, // Reference calibration weight: 0.50 N (Calamansi / Sharpener / Eraser target)
  { 2350, 0.80f }, // Upper calibration point (overload margin)
};
const int NUM_FSR_CAL_POINTS = sizeof(FSR_CAL_TABLE) / sizeof(FSR_CAL_TABLE[0]);

// Local pad-to-jaw scaling factor (1.0 = calibrated directly at pad contact force).
const float FSR_LOCAL_CONTACT_SCALE = 1.00f;

// Closed-loop regulation tolerances (models FSR hysteresis & repeatability)
const float FORCE_DEADBAND_N      = 0.03f; // Hold steady within +/- 0.03 N of target
const float FORCE_OVERSHOOT_N     = 0.05f; // Back off 1 deg if force exceeds target + 0.05 N
const float FORCE_MAX_SAFE_N      = 0.85f; // Hard force overload limit -> immediate back-off
const float EMA_ALPHA             = 0.35f; // Low-pass smoothing factor (0..1)
const unsigned long HOLD_REG_MS   = 45;    // Closed-loop sampling interval during HOLD
const unsigned long ADJUST_MIN_MS = 180;   // Minimum interval between 1-deg hold adjustments
const unsigned long TELEM_MS      = 250;   // Periodic FORCE telemetry interval during HOLD

// ---------------- TRAJECTORY POSES ----------------
struct ArmPose {
  int j[6];
};

const ArmPose POSE_NEUTRAL       = { {  90, 30, 25,  25,  90, GRIPPER_OPEN_ANGLE } };
const ArmPose POSE_HOME          = { {  90, 30, 25,  25,  90, GRIPPER_OPEN_ANGLE } };
const ArmPose POSE_PICK_ABOVE    = { {  60, 90, 25,  40, 125, GRIPPER_OPEN_ANGLE } };
const ArmPose POSE_PICK_GRAB     = { {  60, 90, 25,  45, 125, GRIPPER_OPEN_ANGLE } };
const ArmPose POSE_PICK_LIFT     = { {  60, 40, 40, 120, 125, GRIPPER_OPEN_ANGLE } };

const ArmPose POSE_SOFT_TRANSFER = { { 120, 40, 40, 120, 125, GRIPPER_OPEN_ANGLE } };
const ArmPose POSE_SOFT_PLACE    = { { 120, 90, 25,  45, 125, GRIPPER_OPEN_ANGLE } };
const ArmPose POSE_HARD_TRANSFER = { { 140, 40, 40, 120, 125, GRIPPER_OPEN_ANGLE } };
const ArmPose POSE_HARD_PLACE    = { { 140, 90, 25,  45, 125, GRIPPER_OPEN_ANGLE } };

// ---------------- 4-CLASS COMPLIANCE & TARGET FORCE TABLE ----------------
struct ObjectClassSpec {
  const char* canonicalName;
  const char* aliasName;
  bool isSoft;
  float targetForceN;
};

const ObjectClassSpec OBJECT_SPECS[] = {
  { "sponge",     "sponge",     true,  0.30f },
  { "calamansi",  "kalamansi",  true,  0.50f },
  { "sharpener",  "sharpener",  false, 0.50f },
  { "eraser",     "eraser",     false, 0.50f },
};
const int NUM_OBJECT_SPECS = sizeof(OBJECT_SPECS) / sizeof(OBJECT_SPECS[0]);

// ---------------- STATE MACHINE & GLOBALS ----------------
enum GripState {
  GRIP_IDLE = 0,
  GRIP_CLOSING,
  GRIP_HOLDING,
  GRIP_RELEASING,
  GRIP_ESTOP
};

#if USE_PCA9685
Adafruit_PWMServoDriver pwmDriver = Adafruit_PWMServoDriver(0x40);
#else
Servo servos[6];
#endif

ArmPose currentPose = POSE_NEUTRAL;
volatile bool emergencyStopped = false;
bool autoPickUnlocked = (SERVO_CALIBRATION_CONFIRMED == 1);

GripState gripState = GRIP_IDLE;
const ObjectClassSpec* activeSpec = nullptr;
float activeTargetForceN = 0.0f;
float peakGripForceN = -1.0f;
int peakGripAdc = -1;
int lockedGripAngle = GRIPPER_OPEN_ANGLE;
float filteredAdc = 0.0f;
bool emaInitialized = false;
unsigned long lastHoldSampleMs = 0;
unsigned long lastAdjustMs = 0;
unsigned long lastTelemMs = 0;

char serialBuf[192];
size_t serialIdx = 0;

// ---------------- LOW-LEVEL JOINT HELPERS ----------------
int clampJointAngle(int idx, int angle) {
  if (idx < 0 || idx >= 6) return NEUTRAL_ANGLE;
  if (angle < SERVO_LIMITS[idx].minAngle) return SERVO_LIMITS[idx].minAngle;
  if (angle > SERVO_LIMITS[idx].maxAngle) return SERVO_LIMITS[idx].maxAngle;
  return angle;
}

ArmPose clampPose(ArmPose p) {
  for (int i = 0; i < 6; i++) p.j[i] = clampJointAngle(i, p.j[i]);
  return p;
}

int angleToPulseUs(int angle) {
  return map(constrain(angle, 0, 180), 0, 180, SERVO_MIN_US, SERVO_MAX_US);
}

void writeJointServo(int idx, int angle) {
  int safeAngle = clampJointAngle(idx, angle);
  currentPose.j[idx] = safeAngle;
#if USE_PCA9685
  uint16_t ticks = (uint16_t)((angleToPulseUs(safeAngle) * 4096L) / 20000L);
  pwmDriver.setPWM(idx, 0, ticks);
#else
  servos[idx].writeMicroseconds(angleToPulseUs(safeAngle));
#endif
}

void writePoseImmediate(const ArmPose& raw) {
  ArmPose p = clampPose(raw);
  for (int i = 0; i < 6; i++) writeJointServo(i, p.j[i]);
}

int gripperCloseLimitAngle() {
  return GRIP_CLOSE_INCREASES_ANGLE ? SERVO_LIMITS[5].maxAngle : SERVO_LIMITS[5].minAngle;
}

int gripperStepTowardClose(int currentAngle) {
  int dir = GRIP_CLOSE_INCREASES_ANGLE ? 1 : -1;
  return clampJointAngle(5, currentAngle + dir);
}

int gripperStepTowardOpen(int currentAngle) {
  int dir = GRIP_CLOSE_INCREASES_ANGLE ? -1 : 1;
  return clampJointAngle(5, currentAngle + dir);
}

// ---------------- FSR FILTERING & PIECEWISE NONLINEAR CONVERSION ----------------
int readMedian5Adc() {
  int v[5];
  for (int i = 0; i < 5; i++) {
    v[i] = analogRead(PIN_FSR_ADC);
    delayMicroseconds(250);
  }
  // Insertion sort 5 elements
  for (int i = 1; i < 5; i++) {
    int key = v[i];
    int j = i - 1;
    while (j >= 0 && v[j] > key) {
      v[j + 1] = v[j];
      j--;
    }
    v[j + 1] = key;
  }
  return v[2];
}

float sampleFilteredAdc() {
#if FSR_ENABLED
  int med = readMedian5Adc();
  if (!emaInitialized) {
    filteredAdc = (float)med;
    emaInitialized = true;
  } else {
    filteredAdc = EMA_ALPHA * (float)med + (1.0f - EMA_ALPHA) * filteredAdc;
  }
  return filteredAdc;
#else
  return -1.0f;
#endif
}

float adcToForceNewtons(float adcVal) {
  if (adcVal < 0.0f) return -1.0f;
  if (adcVal <= (float)FSR_CAL_TABLE[0].adc) return 0.0f;

  for (int i = 0; i < NUM_FSR_CAL_POINTS - 1; i++) {
    int a0 = FSR_CAL_TABLE[i].adc;
    int a1 = FSR_CAL_TABLE[i + 1].adc;
    if (adcVal <= (float)a1) {
      float t = (adcVal - (float)a0) / max(1.0f, (float)(a1 - a0));
      float f = FSR_CAL_TABLE[i].forceN + t * (FSR_CAL_TABLE[i + 1].forceN - FSR_CAL_TABLE[i].forceN);
      return f * FSR_LOCAL_CONTACT_SCALE;
    }
  }
  // Extrapolate carefully above highest cal point
  int last = NUM_FSR_CAL_POINTS - 1;
  float slope = (FSR_CAL_TABLE[last].forceN - FSR_CAL_TABLE[last - 1].forceN) /
                max(1.0f, (float)(FSR_CAL_TABLE[last].adc - FSR_CAL_TABLE[last - 1].adc));
  float f = FSR_CAL_TABLE[last].forceN + (adcVal - (float)FSR_CAL_TABLE[last].adc) * slope;
  return f * FSR_LOCAL_CONTACT_SCALE;
}

float readCalibratedForceN(int* outAdc = nullptr) {
#if FSR_ENABLED
  float fAdc = sampleFilteredAdc();
  if (outAdc) *outAdc = (int)roundf(fAdc);
  return adcToForceNewtons(fAdc);
#else
  if (outAdc) *outAdc = -1;
  return -1.0f;
#endif
}

// ---------------- EMERGENCY STOP & SAFE TIMING ----------------
bool checkEmergencyStop() {
  if (emergencyStopped) return true;
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '!') {
      emergencyStopped = true;
      gripState = GRIP_ESTOP;
      serialIdx = 0;
      Serial.println("ESTOP: Triggered (!)");
      return true;
    }
    if (c == '\n') {
      serialBuf[serialIdx] = '\0';
      serialIdx = 0;
      if (strcasecmp(serialBuf, "ESTOP") == 0 || strcasecmp(serialBuf, "STOP") == 0) {
        emergencyStopped = true;
        gripState = GRIP_ESTOP;
        Serial.println("ESTOP: Activated. Send RESET or HOME.");
        return true;
      }
    } else if (c != '\r' && serialIdx < sizeof(serialBuf) - 1) {
      serialBuf[serialIdx++] = c;
    }
  }
  return emergencyStopped;
}

bool safeDelay(int ms) {
  int elapsed = 0;
  while (elapsed < ms) {
    if (checkEmergencyStop()) return false;
    int chunk = min(10, ms - elapsed);
    delay(chunk);
    elapsed += chunk;
  }
  return !checkEmergencyStop();
}

// ---------------- SYNCHRONIZED 6-SERVO TRAJECTORIES ----------------
void updateClosedLoopHold();

bool moveArmSynchronized(ArmPose target, bool preserveGripper = true, int stepDelayMs = ARM_STEP_DELAY_MS) {
  int jointLimit = preserveGripper ? 5 : 6;
  if (preserveGripper) target.j[5] = currentPose.j[5];
  target = clampPose(target);

  ArmPose startPose = currentPose;
  int maxDelta = 0;
  for (int i = 0; i < jointLimit; i++) maxDelta = max(maxDelta, abs(target.j[i] - startPose.j[i]));
  if (maxDelta == 0) return true;

  for (int step = 1; step <= maxDelta; step++) {
    if (checkEmergencyStop()) return false;
    float t = (float)step / (float)maxDelta;
    for (int i = 0; i < jointLimit; i++) {
      int interp = (int)roundf(startPose.j[i] + t * (target.j[i] - startPose.j[i]));
      writeJointServo(i, interp);
    }
    if (preserveGripper && gripState == GRIP_HOLDING) {
      updateClosedLoopHold();
    }
    if (!safeDelay(stepDelayMs)) return false;
  }
  return true;
}

bool moveSingleServoSmooth(int servoId1To6, int targetAngle, int stepDelayMs = ARM_STEP_DELAY_MS) {
  int idx = servoId1To6 - 1;
  if (idx < 0 || idx >= 6) return false;
  targetAngle = clampJointAngle(idx, targetAngle);
  int cur = currentPose.j[idx];
  while (cur != targetAngle) {
    if (checkEmergencyStop()) return false;
    cur += (cur < targetAngle) ? 1 : -1;
    writeJointServo(idx, cur);
    if (!safeDelay(stepDelayMs)) return false;
  }
  return true;
}

const ObjectClassSpec* findObjectSpec(const char* rawName) {
  if (!rawName || !rawName[0]) return nullptr;
  for (int i = 0; i < NUM_OBJECT_SPECS; i++) {
    if (strcasecmp(rawName, OBJECT_SPECS[i].canonicalName) == 0 ||
        strcasecmp(rawName, OBJECT_SPECS[i].aliasName) == 0) {
      return &OBJECT_SPECS[i];
    }
  }
  return nullptr;
}

void emitForceTelemetry(const char* stageTag, const char* clsName, float targetN, float measuredN, int adc) {
  Serial.print("FORCE,stage=");
  Serial.print(stageTag);
  Serial.print(",class=");
  Serial.print(clsName ? clsName : "none");
  Serial.print(",target_n=");
  Serial.print(targetN, 2);
  Serial.print(",measured_n=");
  Serial.print(measuredN, 3);
  Serial.print(",pwm_us=");
  Serial.print(angleToPulseUs(currentPose.j[5]));
  Serial.print(",angle=");
  Serial.print(currentPose.j[5]);
  Serial.print(",adc=");
  Serial.println(adc);
}

void printStatus() {
  int adc = -1;
  float forceN = readCalibratedForceN(&adc);
  Serial.print("READY POSE=");
  for (int i = 0; i < 6; i++) {
    Serial.print(currentPose.j[i]);
    if (i < 5) Serial.print(",");
  }
  Serial.print(" CALIBRATED=");
  Serial.print(autoPickUnlocked ? 1 : 0);
  Serial.print(" ESTOP=");
  Serial.print(emergencyStopped ? 1 : 0);
  Serial.print(" STATE=");
  Serial.print((int)gripState);
  Serial.print(" MODE=");
  Serial.print(FSR_ENABLED ? "FSR_CLOSED_LOOP" : "FSR_DISABLED");
  Serial.print(" FORCE_N=");
  Serial.print(forceN, 3);
  Serial.print(" ADC=");
  Serial.println(adc);
}

// ---------------- CLOSED-LOOP GRIP, HOLD, & RELEASE WORKFLOW ----------------
bool closeGripUntilTargetForce(const ObjectClassSpec* spec, float targetForceN, float* outForceN, int* outAdc) {
  gripState = GRIP_CLOSING;
  int safetyLimitAngle = gripperCloseLimitAngle();
  int stepDelay = spec->isSoft ? (GRIP_STEP_DELAY_MS + 10) : GRIP_STEP_DELAY_MS;

  // Prime EMA filter before closing
  for (int k = 0; k < 4; k++) readCalibratedForceN();

  float measuredN = -1.0f;
  int adc = -1;
  bool targetReached = false;

  if (!spec->isSoft) {
    // HARD objects (sharpener, eraser): always close smoothly to HARD_OBJECT_GRIP_ANGLE (60 deg)
    int hardTargetAngle = clampJointAngle(5, HARD_OBJECT_GRIP_ANGLE);
    while (currentPose.j[5] != hardTargetAngle) {
      if (checkEmergencyStop()) return false;

      measuredN = readCalibratedForceN(&adc);
      int nextAngle = (currentPose.j[5] < hardTargetAngle)
        ? min(hardTargetAngle, currentPose.j[5] + 1)
        : max(hardTargetAngle, currentPose.j[5] - 1);
      if (nextAngle == currentPose.j[5]) break;
      writeJointServo(5, nextAngle);
      if (!safeDelay(stepDelay)) return false;
    }

    measuredN = readCalibratedForceN(&adc);
    targetReached = (currentPose.j[5] == hardTargetAngle);
    if (measuredN >= FORCE_MAX_SAFE_N) {
      Serial.print("WARN,reason=HIGH_FORCE_ON_HARD_GRIP,angle=");
      Serial.print(currentPose.j[5]);
      Serial.print(",measured_n=");
      Serial.print(measuredN, 3);
      Serial.print(",adc=");
      Serial.println(adc);
    }
  } else {
    // SOFT objects (sponge, calamansi): closed-loop FSR feedback stopping at targetForceN
    while (currentPose.j[5] != safetyLimitAngle) {
      if (checkEmergencyStop()) return false;

      measuredN = readCalibratedForceN(&adc);
      if (measuredN >= 0.0f) {
        if (measuredN >= (targetForceN - FORCE_DEADBAND_N)) {
          targetReached = true;
          break;
        }
      }

      int nextAngle = gripperStepTowardClose(currentPose.j[5]);
      if (nextAngle == currentPose.j[5]) break;
      writeJointServo(5, nextAngle);
      if (!safeDelay(stepDelay)) return false;
    }

    measuredN = readCalibratedForceN(&adc);
    if (measuredN >= FORCE_MAX_SAFE_N) {
      int backOff = gripperStepTowardOpen(currentPose.j[5]);
      writeJointServo(5, backOff);
      safeDelay(60);
      measuredN = readCalibratedForceN(&adc);
    }

    if (!targetReached) {
      Serial.print("WARN,reason=SAFETY_LIMIT_BEFORE_TARGET_FORCE,target_n=");
      Serial.print(targetForceN, 2);
      Serial.print(",measured_n=");
      Serial.print(measuredN, 3);
      Serial.print(",adc=");
      Serial.println(adc);
    }
  }

  if (outForceN) *outForceN = measuredN;
  if (outAdc) *outAdc = adc;
  return true;
}

void releaseAndReturnHome() {
  if (emergencyStopped) {
    Serial.println("ERROR: ESTOP active. Send RESET or HOME.");
    return;
  }

  if (activeSpec) {
    const ArmPose& transferPose = activeSpec->isSoft ? POSE_SOFT_TRANSFER : POSE_HARD_TRANSFER;
    const ArmPose& placePose = activeSpec->isSoft ? POSE_SOFT_PLACE : POSE_HARD_PLACE;
    if (!moveArmSynchronized(transferPose, true)) return;
    if (!moveArmSynchronized(placePose, true)) return;
  }

  gripState = GRIP_RELEASING;
  int adc = -1;
  float preReleaseN = readCalibratedForceN(&adc);
  if (preReleaseN > peakGripForceN) {
    peakGripForceN = preReleaseN;
    peakGripAdc = adc;
  }
  int reportAngle = (lockedGripAngle != GRIPPER_OPEN_ANGLE) ? lockedGripAngle : currentPose.j[5];
  float reportForceN = (peakGripForceN >= 0.0f) ? peakGripForceN : preReleaseN;
  int reportAdc = (peakGripAdc >= 0) ? peakGripAdc : adc;

  if (!moveSingleServoSmooth(6, GRIPPER_OPEN_ANGLE, GRIP_STEP_DELAY_MS)) return;
  if (!safeDelay(150)) return;
  if (activeSpec) {
    const ArmPose& transferPose = activeSpec->isSoft ? POSE_SOFT_TRANSFER : POSE_HARD_TRANSFER;
    if (!moveArmSynchronized(transferPose, true)) return;
  }
  if (!moveArmSynchronized(POSE_HOME, false)) return;

  Serial.print("DONE,class=");
  Serial.print(activeSpec ? activeSpec->canonicalName : "none");
  Serial.print(",target_n=");
  Serial.print(activeTargetForceN, 2);
  Serial.print(",measured_n=");
  Serial.print(reportForceN, 3);
  Serial.print(",pwm_us=");
  Serial.print(angleToPulseUs(reportAngle));
  Serial.print(",angle=");
  Serial.print(reportAngle);
  Serial.print(",adc=");
  Serial.println(reportAdc);

  activeSpec = nullptr;
  activeTargetForceN = 0.0f;
  peakGripForceN = -1.0f;
  peakGripAdc = -1;
  lockedGripAngle = GRIPPER_OPEN_ANGLE;
  gripState = GRIP_IDLE;
}

void executeClosedLoopGrasp(const ObjectClassSpec* spec, float targetForceN) {
  if (emergencyStopped) {
    Serial.println("ERROR: ESTOP active. Send RESET or HOME.");
    return;
  }
  if (!autoPickUnlocked) {
    Serial.println("ERROR: Calibration lock active. Verify servos and send UNLOCK_AUTO.");
    return;
  }
#if !FSR_ENABLED
  Serial.println("ERROR: FSR_ENABLED is 0. Enable FSR voltage divider on GPIO 34 for force-feedback grasping.");
  return;
#endif

  activeSpec = spec;
  activeTargetForceN = targetForceN;
  peakGripForceN = -1.0f;
  peakGripAdc = -1;
  lockedGripAngle = GRIPPER_OPEN_ANGLE;
  int preAdc = -1;
  float preForceN = readCalibratedForceN(&preAdc);

  // Immediate ACK for Host PC Detection-to-Actuation Latency measurement
  Serial.print("ACK,class=");
  Serial.print(spec->canonicalName);
  Serial.print(",target_n=");
  Serial.print(targetForceN, 2);
  Serial.print(",measured_n=");
  Serial.print(preForceN, 3);
  Serial.print(",pwm_us=");
  Serial.print(angleToPulseUs(currentPose.j[5]));
  Serial.print(",angle=");
  Serial.print(currentPose.j[5]);
  Serial.print(",adc=");
  Serial.print(preAdc);
  Serial.println(",mode=FSR_CLOSED_LOOP");

  if (!moveSingleServoSmooth(6, GRIPPER_OPEN_ANGLE, GRIP_STEP_DELAY_MS)) return;
  if (!moveArmSynchronized(POSE_PICK_ABOVE, true)) return;
  if (!moveArmSynchronized(POSE_PICK_GRAB, true)) return;
  if (!safeDelay(120)) return;

  float gripForceN = -1.0f;
  int gripAdc = -1;
  if (!closeGripUntilTargetForce(spec, targetForceN, &gripForceN, &gripAdc)) return;
  lockedGripAngle = currentPose.j[5];
  peakGripForceN = gripForceN;
  peakGripAdc = gripAdc;
  if (!safeDelay(150)) return;  // Let pad contact & servo torque settle before lift
  emitForceTelemetry("GRIP_LOCKED", spec->canonicalName, targetForceN, gripForceN, gripAdc);

  gripState = GRIP_HOLDING;
  lastHoldSampleMs = millis();
  lastAdjustMs = millis();
  lastTelemMs = millis();
  emitForceTelemetry("HOLDING", spec->canonicalName, targetForceN, gripForceN, gripAdc);

  // Lift smoothly with gentler step delay to reduce slip on light/smooth objects
  if (!moveArmSynchronized(POSE_PICK_LIFT, true, ARM_STEP_DELAY_MS + 6)) return;

#if AUTO_PLACE_AFTER_LIFT
  unsigned long holdStart = millis();
  while (millis() - holdStart < 400) {
    if (checkEmergencyStop()) return;
    updateClosedLoopHold();
    delay(10);
  }
  releaseAndReturnHome();
#endif
}

// Active closed-loop regulation during GRIP_HOLDING
void updateClosedLoopHold() {
  if (gripState != GRIP_HOLDING || emergencyStopped || !activeSpec) return;

  unsigned long now = millis();
  if (now - lastHoldSampleMs < HOLD_REG_MS) return;
  lastHoldSampleMs = now;

  int adc = -1;
  float measuredN = readCalibratedForceN(&adc);
  if (measuredN < 0.0f) return;
  if (measuredN > peakGripForceN) {
    peakGripForceN = measuredN;
    peakGripAdc = adc;
  }

  if (activeSpec->isSoft && (now - lastAdjustMs >= ADJUST_MIN_MS)) {
    if (measuredN >= FORCE_MAX_SAFE_N || measuredN > (activeTargetForceN + FORCE_OVERSHOOT_N)) {
      int openStep = gripperStepTowardOpen(currentPose.j[5]);
      if (openStep != currentPose.j[5] && openStep != GRIPPER_OPEN_ANGLE) {
        writeJointServo(5, openStep);
        lastAdjustMs = now;
      }
    } else if (measuredN < (activeTargetForceN - FORCE_DEADBAND_N)) {
      int closeStep = gripperStepTowardClose(currentPose.j[5]);
      if (closeStep != currentPose.j[5]) {
        writeJointServo(5, closeStep);
        lastAdjustMs = now;
      }
    }
  } else if (!activeSpec->isSoft) {
    // Keep HARD objects firmly gripped at HARD_OBJECT_GRIP_ANGLE (60 deg)
    int hardTargetAngle = clampJointAngle(5, HARD_OBJECT_GRIP_ANGLE);
    if (currentPose.j[5] != hardTargetAngle) {
      writeJointServo(5, hardTargetAngle);
    }
  }

  if (now - lastTelemMs >= TELEM_MS) {
    lastTelemMs = now;
    emitForceTelemetry("HOLDING", activeSpec->canonicalName, activeTargetForceN, measuredN, adc);
  }
}

// ---------------- SERIAL PARSERS ----------------
bool tryParseBracketPacket(const char* cmd, char* outClass, size_t outSize, float* outForce) {
  int len = strlen(cmd);
  if (len < 5 || cmd[0] != '<' || cmd[len - 1] != '>') return false;
  char inner[160];
  int copyLen = min((int)sizeof(inner) - 1, len - 2);
  strncpy(inner, cmd + 1, copyLen);
  inner[copyLen] = '\0';

  char* comma = strchr(inner, ',');
  if (!comma) return false;
  *comma = '\0';
  char* clsPart = inner;
  char* forcePart = comma + 1;
  while (*clsPart == ' ') clsPart++;
  while (*forcePart == ' ') forcePart++;

  strncpy(outClass, clsPart, outSize - 1);
  outClass[outSize - 1] = '\0';
  *outForce = atof(forcePart);
  return true;
}

bool tryParseJsonPacket(const char* cmd, char* outClass, size_t outSize, float* outForce) {
  if (cmd[0] != '{') return false;
  const char* clsKey = strstr(cmd, "\"class\"");
  if (!clsKey) return false;
  const char* colon = strchr(clsKey, ':');
  const char* q1 = colon ? strchr(colon, '"') : nullptr;
  const char* q2 = q1 ? strchr(q1 + 1, '"') : nullptr;
  if (!q2) return false;

  size_t len = min(outSize - 1, (size_t)(q2 - (q1 + 1)));
  strncpy(outClass, q1 + 1, len);
  outClass[len] = '\0';

  *outForce = -1.0f;
  const char* forceKey = strstr(cmd, "\"force_n\"");
  if (forceKey) {
    const char* fColon = strchr(forceKey, ':');
    if (fColon) *outForce = atof(fColon + 1);
  }
  return true;
}

void handleCommand(char* cmd) {
  while (*cmd == ' ' || *cmd == '\t') cmd++;
  int len = strlen(cmd);
  while (len > 0 && (cmd[len - 1] == ' ' || cmd[len - 1] == '\r' || cmd[len - 1] == '\n')) cmd[--len] = '\0';
  if (len == 0) return;

  if (strcasecmp(cmd, "ESTOP") == 0 || strcasecmp(cmd, "STOP") == 0 || strcmp(cmd, "!") == 0) {
    emergencyStopped = true;
    gripState = GRIP_ESTOP;
    Serial.println("ESTOP: Activated. Send RESET or HOME.");
    return;
  }
  if (strcasecmp(cmd, "RESET") == 0) {
    emergencyStopped = false;
    gripState = GRIP_IDLE;
    activeSpec = nullptr;
    printStatus();
    return;
  }
  if (strcasecmp(cmd, "PING") == 0 || strcasecmp(cmd, "STATUS") == 0) {
    printStatus();
    return;
  }
  if (strcasecmp(cmd, "FSR_READ") == 0) {
    int adc = -1;
    float f = readCalibratedForceN(&adc);
    Serial.print("FSR_CAL,adc=");
    Serial.print(adc);
    Serial.print(",force_n=");
    Serial.println(f, 3);
    return;
  }
  if (strcasecmp(cmd, "UNLOCK_AUTO") == 0) {
    autoPickUnlocked = true;
    printStatus();
    return;
  }
  if (strcasecmp(cmd, "LOCK_AUTO") == 0) {
    autoPickUnlocked = false;
    printStatus();
    return;
  }
  if (strcasecmp(cmd, "RELEASE") == 0 || strcasecmp(cmd, "PLACE") == 0) {
    releaseAndReturnHome();
    return;
  }
  if (strcasecmp(cmd, "HOME") == 0) {
    emergencyStopped = false;
    gripState = GRIP_IDLE;
    activeSpec = nullptr;
    if (moveArmSynchronized(autoPickUnlocked ? POSE_HOME : POSE_NEUTRAL, false)) {
      Serial.println("DONE,action=HOME");
    }
    return;
  }
  if (strcasecmp(cmd, "OPEN") == 0) {
    gripState = GRIP_IDLE;
    activeSpec = nullptr;
    if (moveSingleServoSmooth(6, GRIPPER_OPEN_ANGLE, GRIP_STEP_DELAY_MS)) {
      Serial.print("DONE,action=OPEN,angle=");
      Serial.println(currentPose.j[5]);
    }
    return;
  }

  char clsName[48] = { 0 };
  float targetForceN = -1.0f;
  if (tryParseBracketPacket(cmd, clsName, sizeof(clsName), &targetForceN) ||
      tryParseJsonPacket(cmd, clsName, sizeof(clsName), &targetForceN)) {
    const ObjectClassSpec* spec = findObjectSpec(clsName);
    if (!spec) {
      Serial.print("ERROR: Unknown class -> ");
      Serial.println(clsName);
      return;
    }
    float effectiveForce = (targetForceN > 0.05f) ? targetForceN : spec->targetForceN;
    executeClosedLoopGrasp(spec, effectiveForce);
    return;
  }

  if (strncasecmp(cmd, "GRIP:", 5) == 0) {
    int angle = atoi(cmd + 5);
    if (moveSingleServoSmooth(6, angle, GRIP_STEP_DELAY_MS)) {
      Serial.print("DONE,action=GRIP,angle=");
      Serial.println(currentPose.j[5]);
    }
  } else if (strncasecmp(cmd, "SERVO:", 6) == 0) {
    int id = 0, angle = 0;
    if (sscanf(cmd + 6, "%d:%d", &id, &angle) == 2 && id >= 1 && id <= 6) {
      if (moveSingleServoSmooth(id, angle)) {
        Serial.print("DONE,servo=");
        Serial.print(id);
        Serial.print(",angle=");
        Serial.println(currentPose.j[id - 1]);
      }
    } else {
      Serial.println("ERROR: Expected SERVO:<1-6>:<angle>");
    }
  } else if (strncasecmp(cmd, "POSE:", 5) == 0) {
    int a[6];
    if (sscanf(cmd + 5, "%d,%d,%d,%d,%d,%d", &a[0], &a[1], &a[2], &a[3], &a[4], &a[5]) == 6) {
      ArmPose p = { { a[0], a[1], a[2], a[3], a[4], a[5] } };
      if (moveArmSynchronized(p, false)) Serial.println("DONE,action=POSE");
    } else {
      Serial.println("ERROR: Expected POSE:a1,a2,a3,a4,a5,a6");
    }
  } else {
    Serial.print("ERROR: Unknown command -> ");
    Serial.println(cmd);
  }
}

void setup() {
  Serial.begin(115200);
  delay(250);

#if USE_PCA9685
  Wire.begin();
  pwmDriver.begin();
  pwmDriver.setPWMFreq(50);
#else
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);
  for (int i = 0; i < 6; i++) {
    servos[i].setPeriodHertz(50);
    servos[i].attach(SERVO_PINS[i], SERVO_MIN_US, SERVO_MAX_US);
  }
#endif

#if FSR_ENABLED
  pinMode(PIN_FSR_ADC, INPUT);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_FSR_ADC, ADC_11db);
  for (int i = 0; i < 6; i++) sampleFilteredAdc();
#endif

  currentPose = autoPickUnlocked ? clampPose(POSE_HOME) : clampPose(POSE_NEUTRAL);
  writePoseImmediate(currentPose);

  delay(400);
  printStatus();
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '!') {
      emergencyStopped = true;
      gripState = GRIP_ESTOP;
      serialIdx = 0;
      Serial.println("ESTOP: Triggered (!)");
      continue;
    }
    if (c == '\n') {
      serialBuf[serialIdx] = '\0';
      handleCommand(serialBuf);
      serialIdx = 0;
    } else if (c != '\r' && serialIdx < sizeof(serialBuf) - 1) {
      serialBuf[serialIdx++] = c;
    }
  }

  updateClosedLoopHold();
}
