import cv2
from ultralytics import YOLO

# =========================================================
# SETTINGS
# =========================================================
INPUT_VIDEO = r"D:\Traffic Ai\output_video\video501.mp4"
OUTPUT_VIDEO = r"D:\Traffic Ai\output_video\video501_detected.mp4"
MODEL_PATH = r"D:\Traffic Ai\yolov8m.pt"

CONFIDENCE = 0.30

VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

# =========================================================
# LOAD MODEL
# =========================================================
print("Loading YOLO...")
model = YOLO(MODEL_PATH)
print("YOLO Loaded.")

# =========================================================
# OPEN VIDEO
# =========================================================
cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    raise FileNotFoundError(f"Cannot open:\n{INPUT_VIDEO}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)          # Original FPS
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

duration = total_frames / fps

print(f"Input FPS      : {fps:.2f}")
print(f"Total Frames   : {total_frames}")
print(f"Duration       : {duration:.2f} sec")

# =========================================================
# VIDEO WRITER (Same FPS = Same Duration)
# =========================================================
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)

frame_no = 0

# =========================================================
# PROCESS VIDEO
# =========================================================
while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_no += 1

    results = model(
        frame,
        conf=CONFIDENCE,
        imgsz=640,
        verbose=False
    )

    vehicle_count = 0

    for result in results:
        for box in result.boxes:

            cls = int(box.cls[0])

            if cls not in VEHICLE_CLASSES:
                continue

            vehicle_count += 1

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            label = f"{VEHICLE_CLASSES[cls]} {conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.putText(
                frame,
                label,
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    # Info overlay
    cv2.rectangle(frame, (10, 10), (280, 80), (0, 0, 0), -1)

    cv2.putText(
        frame,
        f"Frame: {frame_no}/{total_frames}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Vehicles: {vehicle_count}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    writer.write(frame)

    if frame_no % 100 == 0 or frame_no == total_frames:
        print(f"Processed {frame_no}/{total_frames}")

# =========================================================
# FINISH
# =========================================================
cap.release()
writer.release()

print("\nDone!")
print(f"Saved to: {OUTPUT_VIDEO}")
print(f"Output FPS      : {fps:.2f}")
print(f"Output Duration : {duration:.2f} sec")