import cv2
import time
import requests
import threading
import numpy as np
import os

from flask import Flask, Response, render_template_string
from ultralytics import YOLO


# ============================================================
# SETTINGS
# ============================================================

ESP32_URL = "http://10.230.124.189/stream"

MODEL_PATH = "yolo26x.pt"

CONFIDENCE = 0.40

# YOLO processing size
YOLO_IMAGE_SIZE = 320

# Telegram
BOT_TOKEN = "8673772751:AAFXfQ_13gLKYwTy0bUeH6hL__wfHxiC5c0"
CHAT_ID = "6354062733"

# Minimum time between Telegram alerts
TELEGRAM_DELAY = 10


# ============================================================
# FRAME SAVE FOLDER
# ============================================================

SAVE_FOLDER = "captured_frames"

os.makedirs(
    SAVE_FOLDER,
    exist_ok=True
)


# ============================================================
# FLASK
# ============================================================

app = Flask(__name__)


# ============================================================
# YOLO
# ============================================================

print()
print("==========================================")
print("Loading YOLO26X...")
print("==========================================")

model = YOLO(MODEL_PATH)

print("YOLO26X loaded")


# ============================================================
# SHARED VARIABLES
# ============================================================

latest_camera_frame = None
latest_processed_frame = None

frame_lock = threading.Lock()

frame_number = 0

last_telegram_time = 0


# ============================================================
# TELEGRAM
# ============================================================

def send_telegram(frame, frame_name):

    global last_telegram_time

    current_time = time.time()

    # ----------------------------------------
    # 10 SECOND COOLDOWN
    # ----------------------------------------

    if current_time - last_telegram_time < TELEGRAM_DELAY:

        print(
            "Telegram cooldown active..."
        )

        return

    try:

        print()
        print("==========================================")
        print("OBJECT DETECTED")
        print("Sending frame:", frame_name)
        print("==========================================")

        url = (
            f"https://api.telegram.org/bot"
            f"{BOT_TOKEN}/sendPhoto"
        )

        caption = (
            "🚨 OBJECT DETECTED\n\n"
            "AgriShield AI"
        )

        # ----------------------------------------
        # SEND THE SAME CAPTURED FRAME
        # ----------------------------------------

        with open(frame_name, "rb") as photo:

            response = requests.post(
                url,

                data={
                    "chat_id": CHAT_ID,
                    "caption": caption
                },

                files={
                    "photo": photo
                },

                timeout=15
            )

        if response.ok:

            print(
                "Telegram image sent successfully"
            )

            last_telegram_time = current_time

        else:

            print(
                "Telegram error:"
            )

            print(
                response.text
            )

    except Exception as e:

        print(
            "Telegram exception:"
        )

        print(e)


# ============================================================
# ESP32 CAMERA READER
# ============================================================

def camera_worker():

    global latest_camera_frame
    global frame_number

    while True:

        response = None

        print()
        print("==========================================")
        print("Connecting to ESP32-CAM...")
        print("URL:", ESP32_URL)
        print("==========================================")

        try:

            response = requests.get(
                ESP32_URL,
                stream=True,
                timeout=(10, 60)
            )

            print(
                "HTTP STATUS:",
                response.status_code
            )

            print(
                "CONTENT TYPE:",
                response.headers.get(
                    "Content-Type"
                )
            )

            if response.status_code != 200:

                print(
                    "ESP32 connection failed"
                )

                time.sleep(2)

                continue

            print(
                "ESP32-CAM CONNECTED!"
            )

            print(
                "Receiving frames..."
            )

            buffer = b""

            for chunk in response.iter_content(
                chunk_size=8192
            ):

                if not chunk:

                    continue

                buffer += chunk

                # ========================================
                # FIND JPEG
                # ========================================

                while True:

                    start = buffer.find(
                        b"\xff\xd8"
                    )

                    if start == -1:

                        break

                    end = buffer.find(
                        b"\xff\xd9",
                        start + 2
                    )

                    if end == -1:

                        break

                    jpg = buffer[
                        start:end + 2
                    ]

                    buffer = buffer[
                        end + 2:
                    ]

                    # ====================================
                    # JPEG → OpenCV
                    # ====================================

                    frame = cv2.imdecode(
                        np.frombuffer(
                            jpg,
                            dtype=np.uint8
                        ),
                        cv2.IMREAD_COLOR
                    )

                    if frame is None:

                        continue

                    # ====================================
                    # FRAME NUMBER
                    # ====================================

                    frame_number += 1

                    # ====================================
                    # SAVE FRAME
                    # ====================================

                    frame_path = os.path.join(
                        SAVE_FOLDER,
                        f"frame_{frame_number:06d}.jpg"
                    )

                    cv2.imwrite(
                        frame_path,
                        frame
                    )

                    print(
                        f"[FRAME {frame_number}] "
                        f"Saved: {frame_path}"
                    )

                    # ====================================
                    # UPDATE CAMERA FRAME
                    # ====================================

                    with frame_lock:

                        latest_camera_frame = (
                            frame.copy()
                        )

        except Exception as e:

            print()
            print(
                "CAMERA ERROR:"
            )

            print(e)

        finally:

            if response is not None:

                try:

                    response.close()

                except:

                    pass

        print()
        print(
            "ESP32 stream ended."
        )

        print(
            "Reconnecting in 2 seconds..."
        )

        time.sleep(2)


# ============================================================
# YOLO WORKER
# ============================================================

def ai_worker():

    global latest_processed_frame

    processed_frame_number = 0

    while True:

        # ================================================
        # GET LATEST FRAME
        # ================================================

        with frame_lock:

            if latest_camera_frame is None:

                frame = None

            else:

                frame = (
                    latest_camera_frame.copy()
                )

        if frame is None:

            time.sleep(0.01)

            continue

        # ================================================
        # YOLO
        # ================================================

        results = model(
            frame,
            conf=CONFIDENCE,
            imgsz=YOLO_IMAGE_SIZE,
            verbose=False
        )

        # ================================================
        # CHECK ANY OBJECT
        # ================================================

        object_detected = False

        best_box = None
        best_confidence = 0

        for result in results:

            if result.boxes is None:

                continue

            for box in result.boxes:

                conf = float(
                    box.conf[0]
                )

                if conf > best_confidence:

                    best_confidence = conf

                    best_box = box

                    object_detected = True

        # ================================================
        # DISPLAY FRAME
        # ================================================

        display = frame.copy()

        # ================================================
        # DRAW ALL DETECTIONS
        # ================================================

        for result in results:

            if result.boxes is None:

                continue

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                conf = float(
                    box.conf[0]
                )

                cls_id = int(
                    box.cls[0]
                )

                name = model.names[
                    cls_id
                ]

                label = (
                    f"{name} "
                    f"{conf:.2f}"
                )

                cv2.rectangle(
                    display,

                    (x1, y1),

                    (x2, y2),

                    (0, 255, 0),

                    2
                )

                cv2.putText(
                    display,

                    label,

                    (
                        x1,
                        max(
                            y1 - 10,
                            25
                        )
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.6,

                    (0, 255, 0),

                    2
                )

        # ================================================
        # OBJECT DETECTED
        # ================================================

        if object_detected:

            cv2.putText(
                display,

                "OBJECT DETECTED",

                (10, 30),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (0, 0, 255),

                2
            )

            print(
                f"[FRAME {frame_number}] "
                f"OBJECT DETECTED "
                f"CONF={best_confidence:.2f}"
            )

            # --------------------------------------------
            # SEND THE SAVED FRAME
            # --------------------------------------------

            detected_frame_path = os.path.join(
                SAVE_FOLDER,
                f"frame_{frame_number:06d}.jpg"
            )

            if os.path.exists(
                detected_frame_path
            ):

                send_telegram(
                    display,
                    detected_frame_path
                )

        else:

            cv2.putText(
                display,

                "NO OBJECT",

                (10, 30),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (0, 255, 255),

                2
            )

        # ================================================
        # UPDATE FLASK FRAME
        # ================================================

        with frame_lock:

            latest_processed_frame = (
                display.copy()
            )

        # ================================================
        # SMALL DELAY
        # ================================================

        time.sleep(0.01)


# ============================================================
# FLASK VIDEO
# ============================================================

def generate_video():

    while True:

        with frame_lock:

            if latest_processed_frame is None:

                frame = None

            else:

                frame = (
                    latest_processed_frame.copy()
                )

        if frame is None:

            time.sleep(0.03)

            continue

        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                85
            ]
        )

        if not success:

            continue

        yield (

            b"--frame\r\n"

            b"Content-Type: image/jpeg\r\n"

            b"Cache-Control: no-cache\r\n"

            b"\r\n"

            + encoded.tobytes()

            + b"\r\n"
        )


# ============================================================
# FLASK PAGE
# ============================================================

HTML = """

<!DOCTYPE html>

<html>

<head>

<title>AgriShield AI</title>

<meta
    name="viewport"
    content="width=device-width, initial-scale=1"
>

<style>

body {

    background: #111;

    color: white;

    font-family: Arial;

    text-align: center;

    margin: 0;

    padding: 20px;
}

h1 {

    margin-bottom: 5px;
}

.video {

    width: 800px;

    max-width: 95%;

    height: auto;

    border: 3px solid white;

    border-radius: 10px;
}

.info {

    margin-top: 15px;

    font-size: 18px;
}

</style>

</head>

<body>

<h1>🛡️ AgriShield AI</h1>

<p>
ESP32-CAM → Frame Capture → YOLO26X → Telegram
</p>

<img
    class="video"
    src="/video_feed"
>

<div class="info">

ESP32-CAM:
10.230.124.189

<br><br>

YOLO26X:
Laptop

<br><br>

Telegram:
10 second cooldown

</div>

</body>

</html>

"""


# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def index():

    return render_template_string(
        HTML
    )


@app.route("/video_feed")
def video_feed():

    return Response(

        generate_video(),

        mimetype=(
            "multipart/x-mixed-replace;"
            "boundary=frame"
        )
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print()
    print("==========================================")
    print("          AGRISHIELD AI")
    print("==========================================")

    print()
    print(
        "ESP32:",
        ESP32_URL
    )

    print(
        "MODEL:",
        MODEL_PATH
    )

    print(
        "SAVE FOLDER:",
        SAVE_FOLDER
    )

    print(
        "TELEGRAM DELAY:",
        TELEGRAM_DELAY,
        "seconds"
    )

    print()
    print(
        "Open:"
    )

    print(
        "http://127.0.0.1:5000"
    )

    print()
    print("==========================================")


    # ==============================================
    # CAMERA THREAD
    # ==============================================

    camera_thread = threading.Thread(
        target=camera_worker,
        daemon=True
    )

    camera_thread.start()


    # ==============================================
    # AI THREAD
    # ==============================================

    ai_thread = threading.Thread(
        target=ai_worker,
        daemon=True
    )

    ai_thread.start()


    # ==============================================
    # FLASK
    # ==============================================

    app.run(
        host="0.0.0.0",
        port=5000,
        threaded=True,
        debug=False,
        use_reloader=False
    )