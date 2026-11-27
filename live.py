import cv2
import time
import requests
import threading
import numpy as np

from flask import Flask, Response, render_template_string
from ultralytics import YOLO


# ============================================================
# SETTINGS
# ============================================================

ESP32_URL = "http://10.230.124.189/stream"

MODEL_PATH = "yolo26x.pt"

CONFIDENCE = 0.40

# YOLO input size
# 320 = faster
YOLO_IMAGE_SIZE = 320

# Telegram
BOT_TOKEN = "8673772751:AAFXfQ_13gLKYwTy0bUeH6hL__wfHxiC5c0"
CHAT_ID = "6354062733"

TELEGRAM_DELAY = 10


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

print("✅ YOLO26X loaded")


# ============================================================
# ANIMALS
# ============================================================

ANIMALS = {
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe"
}


# ============================================================
# SHARED DATA
# ============================================================

latest_camera_frame = None
latest_processed_frame = None

latest_detection = "WAITING..."
latest_confidence = 0.0

last_telegram_time = 0

frame_lock = threading.Lock()


# ============================================================
# TELEGRAM
# ============================================================

def send_telegram(frame, detection_type, confidence):

    global last_telegram_time

    current_time = time.time()

    # 10 second cooldown
    if current_time - last_telegram_time < TELEGRAM_DELAY:
        return

    last_telegram_time = current_time

    print()
    print("================================")
    print("🚨 TELEGRAM ALERT")
    print("TYPE:", detection_type)
    print("CONFIDENCE:", round(confidence, 2))
    print("================================")

    try:

        filename = "detection.jpg"

        cv2.imwrite(filename, frame)

        url = (
            f"https://api.telegram.org/bot"
            f"{BOT_TOKEN}/sendPhoto"
        )

        caption = (
            f"🚨 {detection_type} DETECTED\n\n"
            f"Confidence: {confidence:.2f}\n"
            f"AgriShield AI"
        )

        with open(filename, "rb") as photo:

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

            print("✅ Telegram alert sent")

        else:

            print("❌ Telegram error:")
            print(response.text)

    except Exception as e:

        print("❌ Telegram exception:")
        print(e)


# ============================================================
# ESP32 CAMERA THREAD
# ============================================================

def camera_worker():

    global latest_camera_frame

    while True:

        response = None

        print()
        print("======================================")
        print("Connecting to ESP32-CAM...")
        print("URL:", ESP32_URL)
        print("======================================")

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
                response.headers.get("Content-Type")
            )

            if response.status_code != 200:

                print("❌ ESP32 connection failed")

                time.sleep(2)

                continue

            print("✅ ESP32-CAM CONNECTED!")
            print("Reading camera feed...")

            buffer = b""

            for chunk in response.iter_content(
                chunk_size=8192
            ):

                if not chunk:
                    continue

                buffer += chunk

                # ==========================================
                # EXTRACT JPEG FRAME
                # ==========================================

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

                    # ======================================
                    # JPEG → OpenCV IMAGE
                    # ======================================

                    frame = cv2.imdecode(
                        np.frombuffer(
                            jpg,
                            dtype=np.uint8
                        ),
                        cv2.IMREAD_COLOR
                    )

                    if frame is None:
                        continue

                    # ======================================
                    # IMPORTANT
                    # ONLY STORE LATEST FRAME
                    # ======================================

                    with frame_lock:

                        latest_camera_frame = frame.copy()

            print("⚠️ ESP32 stream ended.")

        except Exception as e:

            print()
            print("❌ CAMERA ERROR:")
            print(e)

        finally:

            if response is not None:

                try:
                    response.close()
                except:
                    pass

        print()
        print("Reconnecting in 2 seconds...")

        time.sleep(2)


# ============================================================
# YOLO AI THREAD
# ============================================================

def ai_worker():

    global latest_processed_frame
    global latest_detection
    global latest_confidence

    last_processed_frame = None

    while True:

        # ==============================================
        # GET LATEST CAMERA FRAME
        # ==============================================

        with frame_lock:

            if latest_camera_frame is None:

                frame = None

            else:

                frame = latest_camera_frame.copy()

        if frame is None:

            time.sleep(0.01)

            continue

        # ==============================================
        # RUN YOLO
        # ==============================================

        results = model(
            frame,
            conf=CONFIDENCE,
            imgsz=YOLO_IMAGE_SIZE,
            verbose=False
        )

        # ==============================================
        # DEFAULT
        # ==============================================

        detection_type = "NO DETECTION"

        best_confidence = 0.0

        best_box = None

        best_name = None

        # ==============================================
        # PROCESS DETECTIONS
        # ==============================================

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                cls_id = int(
                    box.cls[0]
                )

                conf = float(
                    box.conf[0]
                )

                name = model.names[
                    cls_id
                ].lower()

                # --------------------------------------
                # PERSON
                # --------------------------------------

                if name == "person":

                    if conf > best_confidence:

                        detection_type = "PERSON"

                        best_confidence = conf

                        best_box = box

                        best_name = name

                # --------------------------------------
                # ANIMAL
                # --------------------------------------

                elif name in ANIMALS:

                    if conf > best_confidence:

                        detection_type = "ANIMAL"

                        best_confidence = conf

                        best_box = box

                        best_name = name

        # ==============================================
        # CREATE DISPLAY FRAME
        # ==============================================

        display = frame.copy()

        # ==============================================
        # DRAW DETECTION
        # ==============================================

        if best_box is not None:

            x1, y1, x2, y2 = map(
                int,
                best_box.xyxy[0]
            )

            # Bounding box

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Detection label

            label = (
                f"{detection_type} "
                f"{best_confidence:.2f}"
            )

            cv2.putText(
                display,
                label,
                (
                    x1,
                    max(y1 - 10, 25)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # ==========================================
            # TELEGRAM
            # ==========================================

            send_telegram(
                display,
                detection_type,
                best_confidence
            )

        # ==============================================
        # STATUS
        # ==============================================

        cv2.putText(
            display,
            f"AgriShield AI | {detection_type}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        # ==============================================
        # UPDATE FLASK FRAME
        # ==============================================

        with frame_lock:

            latest_processed_frame = display.copy()

            latest_detection = detection_type

            latest_confidence = best_confidence


# ============================================================
# FLASK VIDEO GENERATOR
# ============================================================

def generate_video():

    while True:

        # ==============================================
        # GET LATEST PROCESSED FRAME
        # ==============================================

        with frame_lock:

            if latest_processed_frame is None:

                frame = None

            else:

                frame = latest_processed_frame.copy()

        # ==============================================
        # NO FRAME YET
        # ==============================================

        if frame is None:

            time.sleep(0.03)

            continue

        # ==============================================
        # ENCODE JPEG
        # ==============================================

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

        # ==============================================
        # SEND TO BROWSER
        # ==============================================

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Cache-Control: no-cache\r\n"
            b"\r\n"
            + encoded.tobytes()
            + b"\r\n"
        )


# ============================================================
# FLASK WEB PAGE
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


.subtitle {

    font-size: 20px;

    margin-bottom: 15px;

}


.video {

    width: 800px;

    max-width: 95%;

    height: auto;

    border: 3px solid white;

    border-radius: 10px;

}


.info {

    font-size: 18px;

    margin-top: 15px;

}


.ai {

    margin-top: 10px;

    font-size: 18px;

}

</style>

</head>


<body>


<h1>🛡️ AgriShield AI</h1>


<div class="subtitle">

PERSON / ANIMAL DETECTION

</div>


<img
    class="video"
    src="/video_feed"
>


<div class="info">

ESP32-CAM: 10.230.124.189

<br><br>

YOLO26X LOCAL AI

</div>


<div class="ai">

Camera → ESP32-CAM → YOLO26X → Telegram

</div>


</body>

</html>
"""


# ============================================================
# FLASK HOME
# ============================================================

@app.route("/")
def index():

    return render_template_string(
        HTML
    )


# ============================================================
# FLASK VIDEO
# ============================================================

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_video(),

        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        )
    )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    print()
    print("==========================================")
    print("           AGRISHIELD AI")
    print("==========================================")

    print()

    print("ESP32-CAM:")
    print(ESP32_URL)

    print()

    print("YOLO:")
    print(MODEL_PATH)

    print()

    print("YOLO IMAGE SIZE:")
    print(YOLO_IMAGE_SIZE)

    print()

    print("CONFIDENCE:")
    print(CONFIDENCE)

    print()

    print("Telegram delay:")
    print(f"{TELEGRAM_DELAY} seconds")

    print()

    print("==========================================")
    print("Starting camera thread...")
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


    print()
    print("==========================================")
    print("Flask server starting...")
    print("==========================================")

    print()

    print("Open in Chrome:")

    print(
        "http://127.0.0.1:5000"
    )

    print()

    print("==========================================")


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