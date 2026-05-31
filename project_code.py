import time
import cv2
import RPi.GPIO as GPIO
from picamera2 import Picamera2
from ultralytics import YOLO

# ---------------- CONFIGURATION ----------------
ACTUATOR_PIN = 17             # GPIO17 - actuator relay (ACTIVE-LOW)
MOTOR_PIN = 23                # GPIO23 - motor relay
PROXIMITY_PIN = 22            # GPIO22 - proximity sensor input

PROXIMITY_PAUSE_SECONDS = 10  # Motor OFF time when proximity is triggered
DETECT_HOLD_SECONDS = 1.0     # Detection stability time for rotten detection
CONFIDENCE_THRESHOLD = 0.3

ACTUATOR_ON_DURATION = 5.0    # seconds to keep actuator ON when rotten is detected

# Relay polarity: set False if your relay module is active-LOW (common on many boards)
MOTOR_ACTIVE_HIGH = False

TARGET_LABELS_ROTTEN = {"rotten tomato", "rotten_tomato", "rottentomato"}
TARGET_LABELS_FRESH  = {"fresh tomato", "fresh_tomato", "freshtomato", "fresh"}
# ------------------------------------------------

# GPIO Setup
GPIO.setmode(GPIO.BCM)

# Actuator relay is ACTIVE-LOW â†’ HIGH = OFF at startup
GPIO.setup(ACTUATOR_PIN, GPIO.OUT, initial=GPIO.HIGH)

# set an initial output level consistent with MOTOR_ACTIVE_HIGH to avoid hiccup
GPIO.setup(MOTOR_PIN, GPIO.OUT, initial=(GPIO.HIGH if MOTOR_ACTIVE_HIGH else GPIO.LOW))
GPIO.setup(PROXIMITY_PIN, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)  # change pull if needed

# Camera + model setup
picam2 = Picamera2()
picam2.preview_configuration.main.size = (1280, 1280)
picam2.preview_configuration.main.format = "RGB888"
picam2.preview_configuration.align()
picam2.configure("preview")
picam2.start()
model = YOLO("best_ncnn_model")  # adjust model path if required

# Helper functions
def set_motor(on: bool):
    """Set motor output. Honors MOTOR_ACTIVE_HIGH flag."""
    if MOTOR_ACTIVE_HIGH:
        GPIO.output(MOTOR_PIN, GPIO.HIGH if on else GPIO.LOW)
    else:
        GPIO.output(MOTOR_PIN, GPIO.LOW if on else GPIO.HIGH)

def set_actuator(on: bool):
    """Set actuator output (ACTIVE-LOW relay)."""
    # ON  â†’ GPIO LOW
    # OFF â†’ GPIO HIGH
    GPIO.output(ACTUATOR_PIN, GPIO.LOW if on else GPIO.HIGH)
    print(f"Actuator {'ON' if on else 'OFF'} (GPIO{ACTUATOR_PIN})")

# Print model names for debug
try:
    print("Model class names:", model.names)
except Exception:
    print("Could not read model.names; continuing...")

# Initial states
motor_state = True      # logical state: True => motor should be ON
actuator_state = False  # logical: True => actuator ON
set_motor(motor_state)
set_actuator(actuator_state)

# Detection timers/state (actuator only)
rotten_start = None
fresh_start = None

# Actuator pulse control
actuator_timer_start = None   # when actuator was turned ON
rotten_pulsed = False         # ensure only one 5s pulse per continuous rotten presence

# Proximity pause state (motor only)
pause_active = False
pause_start = 0.0

try:
    while True:
        frame = picam2.capture_array()
        results = model(frame)
        annotated = results[0].plot()
        now = time.time()

        # ---------------- Proximity (motor only) ----------------
        prox = GPIO.input(PROXIMITY_PIN) == 1  # adjust if your sensor is active-LOW
        if not pause_active:
            if prox:
                # start pause
                pause_active = True
                pause_start = now
                set_motor(False)
                motor_state = False
                # reset detection timers so actuator decisions restart cleanly after pause
                rotten_start = None
                fresh_start = None
                rotten_pulsed = False
                cv2.putText(annotated,
                            f"PROXIMITY DETECTED - MOTOR PAUSED {PROXIMITY_PAUSE_SECONDS:.0f}s",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            elapsed = now - pause_start
            remaining = max(0, int(PROXIMITY_PAUSE_SECONDS - elapsed))
            cv2.putText(annotated, f"PROXIMITY PAUSE - Motor resumes in {remaining}s",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if elapsed >= PROXIMITY_PAUSE_SECONDS:
                pause_active = False
                set_motor(True)
                motor_state = True
                # timers already reset when pause started; keep them reset
                cv2.putText(annotated, "PROXIMITY PAUSE ENDED - MOTOR RESUMING",
                            (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # ---------------- YOLO detection (rotten/fresh) ----------------
        rotten_found = False
        fresh_found = False
        try:
            if hasattr(results[0].boxes, "cls") and hasattr(results[0].boxes, "conf"):
                class_indices = results[0].boxes.cls.cpu().numpy()
                confidences = results[0].boxes.conf.cpu().numpy()
                names = model.names if hasattr(model, "names") else {}
                for idx, conf in zip(class_indices, confidences):
                    name = names.get(int(idx), str(idx)).lower()
                    norm = name.replace(" ", "").replace("-", "_").replace("/", "_")
                    if (name in TARGET_LABELS_ROTTEN or norm in TARGET_LABELS_ROTTEN) and float(conf) >= CONFIDENCE_THRESHOLD:
                        rotten_found = True
                    if (name in TARGET_LABELS_FRESH or norm in TARGET_LABELS_FRESH) and float(conf) >= CONFIDENCE_THRESHOLD:
                        fresh_found = True
            else:
                for box in results[0].boxes:
                    name = str(getattr(box, "cls", "")).lower()
                    conf = getattr(box, "conf", 0)
                    norm = name.replace(" ", "").replace("-", "_").replace("/", "_")
                    if (name in TARGET_LABELS_ROTTEN or norm in TARGET_LABELS_ROTTEN) and float(conf) >= CONFIDENCE_THRESHOLD:
                        rotten_found = True
                    if (name in TARGET_LABELS_FRESH or norm in TARGET_LABELS_FRESH) and float(conf) >= CONFIDENCE_THRESHOLD:
                        fresh_found = True
        except Exception:
            rotten_found = False
            fresh_found = False

        # Manage detection timers
        if rotten_found:
            if rotten_start is None:
                rotten_start = now
        else:
            rotten_start = None
            rotten_pulsed = False  # allow a new pulse next time rotten appears

        if fresh_found:
            if fresh_start is None:
                fresh_start = now
        else:
            fresh_start = None

        rotten_elapsed = (now - rotten_start) if rotten_start is not None else 0.0
        # fresh_elapsed is currently unused but kept if you want to show messages later
        # fresh_elapsed = (now - fresh_start) if fresh_start is not None else 0.0

        # ----- Actuator logic: Rotten triggers ON for 5 seconds -----
        # Step 1: check for stable rotten and start 5s pulse ONCE per event
        if (
            rotten_start is not None and
            rotten_elapsed >= DETECT_HOLD_SECONDS and
            not rotten_pulsed and
            actuator_timer_start is None
        ):
            actuator_timer_start = now
            set_actuator(True)       # ON
            actuator_state = True
            rotten_pulsed = True
            print("Actuator ON (rotten detected, 5s pulse)")

        # Step 2: if timer running, check if 5 seconds are over
        if actuator_timer_start is not None:
            if now - actuator_timer_start >= ACTUATOR_ON_DURATION:
                set_actuator(False)   # OFF
                actuator_state = False
                actuator_timer_start = None
                print("Actuator OFF (5s completed)")

        # ---------------- Display status ----------------
        # Text about current detection state
        if rotten_start is not None:
            cv2.putText(annotated, "ROTTEN DETECTED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        elif fresh_start is not None:
            cv2.putText(annotated, "FRESH DETECTED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(annotated, "NO TOMATO / UNKNOWN", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Status line
        status = f"Motor: {'ON' if motor_state else 'OFF'} | Actuator: {'ON' if actuator_state else 'OFF'}"
        cv2.putText(annotated, status, (10, annotated.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow("Camera", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    pass

finally:
    # Reset to safe defaults
    set_motor(True)
    set_actuator(False)   # OFF (GPIO HIGH on active-LOW relay)
    GPIO.cleanup()
    cv2.destroyAllWindows()
