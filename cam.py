
import cv2
import time
import threading
from flask import Flask, Response, render_template_string
from ultralytics import YOLO

app = Flask(__name__)

# Lightweight model
model = YOLO("yolo26x.pt")

# Open one camera (Windows)
camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camera.isOpened():
    raise RuntimeError("Camera not available")

lock = threading.Lock()
latest_frame = None
latest_jpeg = None
running = True

fps = 0.0
vehicle_classes = [2, 3, 5, 7]


def capture_loop():
    global latest_frame

    while running:
        ok, frame = camera.read()

        if ok and frame is not None:
            with lock:
                latest_frame = frame
        else:
            time.sleep(0.01)


def detection_loop():
    global latest_jpeg, fps

    previous_time = time.perf_counter()

    while running:
        with lock:
            frame = latest_frame

        if frame is None:
            time.sleep(0.01)
            continue

        # Work on the newest available frame
        frame = frame.copy()

        # Smaller inference size reduces processing cost
        result = model.predict(
            frame,
            imgsz=320,
            conf=0.45,
            classes=vehicle_classes,
            verbose=False
        )[0]

        output = result.plot()

        now = time.perf_counter()
        elapsed = now - previous_time
        previous_time = now

        if elapsed > 0:
            fps = 1.0 / elapsed

        cv2.putText(
            output,
            f"Detection FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # JPEG encoding
        ok, buffer = cv2.imencode(
            ".jpg",
            output,
            [cv2.IMWRITE_JPEG_QUALITY, 60]
        )

        if ok:
            with lock:
                latest_jpeg = buffer.tobytes()


def generate_stream():
    last_sent = None

    while running:
        with lock:
            data = latest_jpeg

        if data is None:
            time.sleep(0.02)
            continue

        # Send only new frames
        if data != last_sent:
            last_sent = data

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + data + b"\r\n"
            )
        else:
            time.sleep(0.005)


PAGE = """
<!DOCTYPE html>
<html>
<head>
<title>Live Vehicle Detection</title>
<style>
body {
    background: #111;
    color: white;
    text-align: center;
    font-family: Arial;
}
img {
    width: 90%;
    max-width: 850px;
    height: auto;
}
</style>
</head>
<body>
<h2>Live Stereo Camera - Vehicle Detection</h2>
<img src="/video_feed">
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    threading.Thread(target=capture_loop, daemon=True).start()
    threading.Thread(target=detection_loop, daemon=True).start()

    try:
        app.run(
            host="127.0.0.1",
            port=5000,
            debug=False,
            threaded=True,
            use_reloader=False
        )
    finally:
        running = False
        camera.release()
