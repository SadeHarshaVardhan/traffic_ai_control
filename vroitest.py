import cv2
import numpy as np
from ultralytics import YOLO

# =========================================================
# SETTINGS
# =========================================================
VIDEO_PATH = r"D:\Traffic Ai\output_video\video501.mp4"
MODEL_PATH = r"D:\Traffic Ai\yolov8m.pt"
CONFIDENCE = 0.30

VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

# =========================================================
# LOAD VIDEO
# =========================================================
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(f"Cannot open video:\n{VIDEO_PATH}")

# Original video FPS
VIDEO_FPS = cap.get(cv2.CAP_PROP_FPS)
if VIDEO_FPS <= 0:
    VIDEO_FPS = 5.5

FRAME_DELAY = max(1, int(1000 / VIDEO_FPS))

ret, first_frame = cap.read()

if not ret:
    raise ValueError("Could not read first frame.")

# =========================================================
# ROI SELECTION
# =========================================================
points = []

def mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))

cv2.namedWindow("Select ROI")
cv2.setMouseCallback("Select ROI", mouse)

print("\nClick 4 ROI points.")
print("S = Start")
print("R = Reset")
print("ESC = Exit")

while True:

    display = first_frame.copy()

    for i, p in enumerate(points):
        cv2.circle(display, p, 6, (0,255,0), -1)
        cv2.putText(display, str(i+1), (p[0]+8,p[1]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    if len(points) >= 2:
        for i in range(len(points)-1):
            cv2.line(display, points[i], points[i+1], (0,255,0), 2)

    if len(points) == 4:
        cv2.line(display, points[3], points[0], (0,255,0), 2)

        overlay = display.copy()
        cv2.fillPoly(overlay, [np.array(points,np.int32)], (0,255,0))
        display = cv2.addWeighted(overlay, 0.2, display, 0.8, 0)

    cv2.imshow("Select ROI", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("r"):
        points.clear()

    elif key == ord("s") and len(points) == 4:
        break

    elif key == 27:
        cap.release()
        cv2.destroyAllWindows()
        exit()

polygon = np.array(points, np.int32)

cv2.destroyWindow("Select ROI")

# Restart video
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# =========================================================
# LOAD MODEL
# =========================================================
print("Loading YOLO...")
model = YOLO(MODEL_PATH)
print("YOLO Loaded.")

# =========================================================
# PROCESS VIDEO
# =========================================================
frame_count = 0
start_tick = cv2.getTickCount()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    # ROI MASK
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    roi_frame = cv2.bitwise_and(frame, frame, mask=mask)

    # YOLO
    results = model(
        roi_frame,
        conf=CONFIDENCE,
        imgsz=640,
        verbose=False
    )

    counts = {
        "car":0,
        "motorcycle":0,
        "bus":0,
        "truck":0
    }

    total = 0

    cv2.polylines(frame, [polygon], True, (0,255,255), 3)

    for result in results:

        for box in result.boxes:

            cls = int(box.cls[0])

            if cls not in VEHICLE_CLASSES:
                continue

            x1,y1,x2,y2 = map(int, box.xyxy[0])

            cx = (x1+x2)//2
            cy = (y1+y2)//2

            # Center point inside ROI
            if cv2.pointPolygonTest(polygon, (float(cx),float(cy)), False) < 0:
                continue

            total += 1

            name = VEHICLE_CLASSES[cls]
            counts[name] += 1

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.circle(frame, (cx,cy), 4, (0,0,255), -1)

            cv2.putText(
                frame,
                name,
                (x1,y1-8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0,255,0),
                2
            )

    # Processing FPS
    elapsed = (cv2.getTickCount()-start_tick)/cv2.getTickFrequency()
    processing_fps = frame_count/elapsed if elapsed>0 else 0

    # Dashboard
    cv2.rectangle(frame, (10,10), (300,190), (0,0,0), -1)

    cv2.putText(frame, f"Frame: {frame_count}", (20,35),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

    cv2.putText(frame, f"Video FPS: {VIDEO_FPS:.1f}", (20,60),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

    cv2.putText(frame, f"YOLO FPS: {processing_fps:.1f}", (20,85),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

    cv2.putText(frame, f"TOTAL: {total}", (20,110),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

    y = 135

    for vehicle,count in counts.items():
        cv2.putText(frame, f"{vehicle}: {count}",
                    (20,y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255,255,255),
                    2)
        y += 22

    cv2.imshow("Traffic AI - ROI Test", frame)

    key = cv2.waitKey(FRAME_DELAY) & 0xFF

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()

print("\nVideo Test Completed.")