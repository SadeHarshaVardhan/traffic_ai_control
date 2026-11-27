import cv2
import os
import re
from glob import glob

# ===== SETTINGS =====
frame_folder = r"D:\Traffic Ai\video1\video1_100x"
output_folder = "output_video"
output_video = os.path.join(output_folder, "video501.mp4")

VIDEO_DURATION = 100   # seconds
# ====================

os.makedirs(output_folder, exist_ok=True)

# Collect images
images = []
for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
    images.extend(glob(os.path.join(frame_folder, ext)))

if not images:
    raise FileNotFoundError(f"No images found in '{frame_folder}'.")

# Sort by the leading frame number only
def frame_key(path):
    name = os.path.basename(path)
    m = re.match(r"(\d+)", name)
    return int(m.group(1)) if m else float("inf")

images.sort(key=frame_key)

# Read first image
first = cv2.imread(images[0])
if first is None:
    raise ValueError("Could not read the first image.")

height, width = first.shape[:2]

# Calculate FPS
fps = len(images) / VIDEO_DURATION

# Create video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# Write frames
for i, img_path in enumerate(images, start=1):
    frame = cv2.imread(img_path)
    if frame is None:
        continue

    if frame.shape[:2] != (height, width):
        frame = cv2.resize(frame, (width, height))

    video.write(frame)

    if i % 500 == 0 or i == len(images):
        print(f"Written {i}/{len(images)} frames")

video.release()

print("\nVideo created successfully!")
print(f"Saved to: {output_video}")
print(f"Total frames: {len(images)}")
print(f"Duration: {VIDEO_DURATION} seconds")
print(f"FPS: {fps:.2f}")
