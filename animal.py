from ultralytics import YOLO
import cv2

# Your YOLOv26 model
MODEL_PATH = r"yolov8n.pt"

# Single test image
IMAGE_PATH = r"D:\dataset\animalperson\women\2.jpg"

# Load model
model = YOLO(MODEL_PATH)

# Detect
results = model.predict(
    source=IMAGE_PATH,
    conf=0.40,
    verbose=False
)

# Draw detections
output = results[0].plot()

# Show image
cv2.imshow("Animal Detection", output)

cv2.waitKey(0)
cv2.destroyAllWindows()