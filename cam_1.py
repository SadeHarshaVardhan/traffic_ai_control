import cv2
import time
import threading
from flask import Flask, Response, render_template_string
from ultralytics import YOLO

try:
    import serial
except ImportError:
    serial = None


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "yolo26x.pt"

CAMERA_INDEX = 1
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 480

CONFIDENCE = 0.45
IMAGE_SIZE = 320

# COCO vehicle classes
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

ROAD_NUM = 1

# Traffic timing
MIN_GREEN_TIME = 30
MAX_GREEN_TIME = 150
PER_VEHICLE_SEC = 3

# ------------------------------------------------------------
# STABILITY SETTINGS
# ------------------------------------------------------------

# Camera warm-up before starting detection decision
CAMERA_WARMUP_TIME = 3.0

# Vehicle count must remain stable for this many seconds
STABLE_TIME = 2.0

# Allow small detection fluctuations
# Example:
# 8 -> 9 -> 8 is considered stable
COUNT_TOLERANCE = 1

# ------------------------------------------------------------
# Arduino
# ------------------------------------------------------------

SERIAL_PORT = "COM3"
SERIAL_BAUDRATE = 9600


# ============================================================
# FLASK
# ============================================================

app = Flask(__name__)


# ============================================================
# GLOBAL VARIABLES
# ============================================================

model = YOLO(MODEL_PATH)

camera = None
arduino = None

running = True

lock = threading.Lock()

latest_frame = None
latest_jpeg = None

# Current frame detection count
latest_live_count = 0

# Accepted/frozen vehicle count
latest_final_count = 0

# Current green time
latest_green = MIN_GREEN_TIME

# Detection FPS
detection_fps = 0.0

# Arduino status
serial_status = "Not connected"

# Current traffic state
traffic_status = "Starting..."

# Time remaining for current green signal
remaining_green_time = 0


# ============================================================
# GREEN TIME CALCULATION
# ============================================================

def calculate_green_time(count):

    if count <= 0:
        return MIN_GREEN_TIME

    return min(
        MAX_GREEN_TIME,
        MIN_GREEN_TIME + count * PER_VEHICLE_SEC
    )


# ============================================================
# CAMERA FRAME READING
# ============================================================

def read_stereo_frame():

    ok, frame = camera.read()

    if not ok or frame is None:
        return None

    height, width = frame.shape[:2]

    # --------------------------------------------------------
    # Stereo camera gives:
    #
    # LEFT VIEW | RIGHT VIEW
    #
    # We only use LEFT VIEW.
    # --------------------------------------------------------

    if width >= 2 * height:

        mid = width // 2

        frame = frame[:, :mid]

    # Resize for processing
    frame = cv2.resize(frame, (640, 480))

    return frame


# ============================================================
# CAMERA CAPTURE THREAD
# ============================================================

def capture_loop():

    global latest_frame

    while running:

        frame = read_stereo_frame()

        if frame is not None:

            with lock:
                latest_frame = frame

        else:

            time.sleep(0.01)


# ============================================================
# DETECTION THREAD
# ============================================================

def detection_loop():

    global latest_jpeg
    global latest_live_count
    global latest_final_count
    global latest_green
    global detection_fps
    global traffic_status
    global remaining_green_time
    global serial_status

    # --------------------------------------------------------
    # Camera warm-up
    # --------------------------------------------------------

    warmup_start = time.perf_counter()

    while running:

        warmup_elapsed = (
            time.perf_counter() - warmup_start
        )

        if warmup_elapsed >= CAMERA_WARMUP_TIME:
            break

        with lock:

            frame = (
                latest_frame.copy()
                if latest_frame is not None
                else None
            )

        if frame is None:

            time.sleep(0.01)
            continue

        # Display warm-up status
        output = frame.copy()

        remaining = max(
            0,
            CAMERA_WARMUP_TIME - warmup_elapsed
        )

        cv2.putText(
            output,
            f"Camera stabilizing... {remaining:.1f}s",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        ok, buffer = cv2.imencode(
            ".jpg",
            output,
            [cv2.IMWRITE_JPEG_QUALITY, 65]
        )

        if ok:

            with lock:
                latest_jpeg = buffer.tobytes()

        time.sleep(0.03)

    # --------------------------------------------------------
    # Detection state variables
    # --------------------------------------------------------

    stable_count = None

    stable_start_time = None

    final_count = None

    green_start_time = None

    current_green_time = None

    previous_time = time.perf_counter()

    # ========================================================
    # MAIN TRAFFIC LOOP
    # ========================================================

    while running:

        # ----------------------------------------------------
        # Get latest frame
        # ----------------------------------------------------

        with lock:

            frame = (
                latest_frame.copy()
                if latest_frame is not None
                else None
            )

        if frame is None:

            time.sleep(0.01)
            continue

        # ----------------------------------------------------
        # YOLO DETECTION
        # ----------------------------------------------------

        result = model.predict(
            source=frame,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False
        )[0]

        # ----------------------------------------------------
        # Count vehicles
        # ----------------------------------------------------

        counts = {
            name: 0
            for name in VEHICLE_CLASSES.values()
        }

        for box in result.boxes:

            class_id = int(box.cls[0])

            name = VEHICLE_CLASSES.get(class_id)

            if name:

                counts[name] += 1

        current_count = sum(counts.values())

        with lock:
            latest_live_count = current_count

        # ====================================================
        # CHECK WHETHER CURRENT COUNT IS STABLE
        # ====================================================

        # If no stable reference exists
        if stable_count is None:

            stable_count = current_count

            stable_start_time = time.perf_counter()

        else:

            # Difference from previous stable count
            difference = abs(
                current_count - stable_count
            )

            if difference <= COUNT_TOLERANCE:

                # Count is stable
                pass

            else:

                # Significant count change
                stable_count = current_count

                stable_start_time = time.perf_counter()

                traffic_status = "Count changed - stabilizing"

        # ----------------------------------------------------
        # How long has count remained stable?
        # ----------------------------------------------------

        stable_duration = (
            time.perf_counter() - stable_start_time
        )

        # ====================================================
        # ACCEPT FINAL COUNT
        # ====================================================

        if final_count is None:

            if stable_duration >= STABLE_TIME:

                final_count = stable_count

                current_green_time = calculate_green_time(
                    final_count
                )

                green_start_time = time.perf_counter()

                with lock:

                    latest_final_count = final_count
                    latest_green = current_green_time

                traffic_status = "GREEN SIGNAL ACTIVE"

                print()
                print("===================================")
                print("STABLE VEHICLE COUNT")
                print("Vehicles :", final_count)
                print("Green    :", current_green_time, "seconds")
                print("===================================")
                print()

                # ------------------------------------------------
                # SEND TO ARDUINO
                # ------------------------------------------------

                if arduino is not None:

                    command = (
                        f"{ROAD_NUM},{current_green_time}\n"
                    )

                    try:

                        arduino.write(
                            command.encode("ascii")
                        )

                        serial_status = (
                            f"Sent: {command.strip()}"
                        )

                        print(
                            "Arduino Command:",
                            command.strip()
                        )

                    except Exception as exc:

                        serial_status = "Arduino error"

                        print(
                            "Arduino error:",
                            exc
                        )

        # ====================================================
        # GREEN SIGNAL TIMER
        # ====================================================

        if final_count is not None:

            elapsed_green = (
                time.perf_counter()
                - green_start_time
            )

            remaining_green_time = max(
                0,
                current_green_time - elapsed_green
            )

            # ------------------------------------------------
            # GREEN TIME COMPLETED
            # ------------------------------------------------

            if elapsed_green >= current_green_time:

                print()
                print("===================================")
                print("GREEN TIME COMPLETED")
                print("Starting new vehicle count...")
                print("===================================")
                print()

                # Reset everything
                final_count = None

                current_green_time = None

                green_start_time = None

                stable_count = current_count

                stable_start_time = (
                    time.perf_counter()
                )

                remaining_green_time = 0

                traffic_status = (
                    "Counting vehicles..."
                )

        # ====================================================
        # FPS
        # ====================================================

        now = time.perf_counter()

        elapsed = now - previous_time

        previous_time = now

        if elapsed > 0:

            detection_fps = 1.0 / elapsed

        # ====================================================
        # DRAW YOLO BOXES
        # ====================================================

        output = result.plot()

        # ====================================================
        # DISPLAY INFORMATION
        # ====================================================

        # Live count
        cv2.putText(
            output,
            f"Live Count: {current_count}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        # ----------------------------------------------------
        # If signal is active
        # ----------------------------------------------------

        if final_count is not None:

            cv2.putText(
                output,
                f"FINAL COUNT: {final_count}",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.putText(
                output,
                f"GREEN TIME: {current_green_time}s",
                (10, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.putText(
                output,
                f"REMAINING: {remaining_green_time:.0f}s",
                (10, 109),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.putText(
                output,
                "STATUS: GREEN ACTIVE",
                (10, 136),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # ----------------------------------------------------
        # Still stabilizing
        # ----------------------------------------------------

        else:

            remaining_stability = max(
                0,
                STABLE_TIME - stable_duration
            )

            cv2.putText(
                output,
                f"Stable Count: {stable_count}",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 200, 0),
                2
            )

            cv2.putText(
                output,
                f"Stabilizing: {remaining_stability:.1f}s",
                (10, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 200, 0),
                2
            )

            cv2.putText(
                output,
                "STATUS: COUNTING",
                (10, 109),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 200, 0),
                2
            )

        # ----------------------------------------------------
        # FPS
        # ----------------------------------------------------

        cv2.putText(
            output,
            f"Detection FPS: {detection_fps:.1f}",
            (10, 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        # ----------------------------------------------------
        # Road number
        # ----------------------------------------------------

        cv2.putText(
            output,
            f"ROAD {ROAD_NUM}",
            (500, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # ====================================================
        # ENCODE FRAME
        # ====================================================

        ok, buffer = cv2.imencode(
            ".jpg",
            output,
            [cv2.IMWRITE_JPEG_QUALITY, 65]
        )

        if ok:

            with lock:
                latest_jpeg = buffer.tobytes()


# ============================================================
# FLASK VIDEO STREAM
# ============================================================

def generate_stream():

    while running:

        with lock:

            data = latest_jpeg

        if data is None:

            time.sleep(0.02)
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + data
            + b"\r\n"
        )

        time.sleep(0.01)


# ============================================================
# WEB PAGE
# ============================================================

PAGE = """
<!DOCTYPE html>

<html>

<head>

<meta charset="utf-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1">

<title>Traffic Control AI</title>

<style>

body {
    background:#111827;
    color:white;
    text-align:center;
    font-family:Arial,sans-serif;
    margin:20px;
}

h2 {
    margin-bottom:5px;
}

p {
    color:#9ca3af;
}

img {
    width:100%;
    max-width:900px;
    height:auto;
    border:2px solid #374151;
    border-radius:8px;
}

</style>

</head>

<body>

<h2>Traffic Control AI</h2>

<p>
Stereo Camera |
Vehicle Detection |
Stable Vehicle Counting |
Adaptive Traffic Signal
</p>

<img
    src="/video_feed"
    alt="Live vehicle detection"
>

</body>

</html>
"""


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/")
def home():

    return render_template_string(PAGE)


@app.route("/video_feed")
def video_feed():

    return Response(
        generate_stream(),
        mimetype=(
            "multipart/x-mixed-replace; boundary=frame"
        )
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    try:

        # ----------------------------------------------------
        # CAMERA
        # ----------------------------------------------------

        camera = cv2.VideoCapture(
            CAMERA_INDEX,
            cv2.CAP_DSHOW
        )

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            CAMERA_WIDTH
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            CAMERA_HEIGHT
        )

        camera.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1
        )

        if not camera.isOpened():

            raise RuntimeError(
                "Cannot open stereo camera."
            )

        print()
        print("===================================")
        print("Traffic Control AI")
        print("Camera connected")
        print("===================================")

        # ----------------------------------------------------
        # ARDUINO
        # ----------------------------------------------------

        if serial is not None:

            try:

                arduino = serial.Serial(
                    SERIAL_PORT,
                    SERIAL_BAUDRATE,
                    timeout=0.1
                )

                time.sleep(2)

                serial_status = (
                    f"Connected: {SERIAL_PORT}"
                )

                print(
                    "Arduino connected:",
                    SERIAL_PORT
                )

            except Exception as exc:

                serial_status = "Arduino unavailable"

                print(
                    "Arduino unavailable:",
                    exc
                )

        else:

            print(
                "pyserial is not installed."
            )

        # ----------------------------------------------------
        # START THREADS
        # ----------------------------------------------------

        threading.Thread(
            target=capture_loop,
            daemon=True
        ).start()

        threading.Thread(
            target=detection_loop,
            daemon=True
        ).start()

        print()
        print(
            "Open: http://127.0.0.1:5000"
        )
        print()

        # ----------------------------------------------------
        # START FLASK
        # ----------------------------------------------------

        app.run(
            host="127.0.0.1",
            port=5000,
            debug=False,
            threaded=True,
            use_reloader=False
        )

    except KeyboardInterrupt:

        print(
            "\nStopping Traffic Control AI..."
        )

    finally:

        running = False

        if camera is not None:

            camera.release()

        if arduino is not None:

            arduino.close()

        print("System stopped.")