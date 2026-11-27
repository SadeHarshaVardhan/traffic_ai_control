import cv2
import requests
import numpy as np
from ultralytics import YOLO

# =========================================================
# SETTINGS
# =========================================================

# CHANGE THIS to your YOLOv26 model
MODEL_PATH = r"yolov8n.pt"

# CHANGE THIS to the IP shown by ESP32-CAM Serial Monitor
ESP32_IP = "192.168.1.100"

STREAM_URL = f"http://{ESP32_IP}/stream"

CONFIDENCE = 0.40


# =========================================================
# LOAD YOLOv26 MODEL
# =========================================================

print("Loading YOLOv26 model...")

model = YOLO(MODEL_PATH)

print("Model loaded.")
print("Classes:")
print(model.names)


# =========================================================
# CONNECT TO ESP32-CAM
# =========================================================

print("\nConnecting to ESP32-CAM...")
print(STREAM_URL)

response = requests.get(
    STREAM_URL,
    stream=True,
    timeout=10
)

response.raise_for_status()

print("ESP32-CAM stream connected.")


# =========================================================
# READ MJPEG STREAM
# =========================================================

buffer = b""

for chunk in response.iter_content(chunk_size=4096):

    if not chunk:
        continue

    buffer += chunk

    # JPEG START
    start = buffer.find(b"\xff\xd8")

    # JPEG END
    end = buffer.find(b"\xff\xd9", start + 2)

    if start == -1 or end == -1:
        continue

    # Extract one JPEG frame
    jpg = buffer[start:end + 2]

    # Remove processed data
    buffer = buffer[end + 2:]

    # Convert JPEG → OpenCV image
    frame = cv2.imdecode(
        np.frombuffer(jpg, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if frame is None:
        continue


    # =====================================================
    # YOLOv26 DETECTION
    # =====================================================

    results = model.predict(
        source=frame,
        conf=CONFIDENCE,
        verbose=False
    )


    # =====================================================
    # DRAW DETECTIONS
    # =====================================================

    annotated_frame = results[0].plot()


    # =====================================================
    # DISPLAY
    # =====================================================

    cv2.imshow(
        "AgriShield AI - ESP32-CAM + YOLOv26",
        annotated_frame
    )


    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# =========================================================
# CLEANUP
# =========================================================

response.close()
cv2.destroyAllWindows()

print("Program stopped.")