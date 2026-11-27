import os
import shutil

SOURCE = r"D:\Traffic Ai\video1"
OUTPUT = os.path.join(SOURCE, "video1_100x")

COPY_COUNT = 100

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

os.makedirs(OUTPUT, exist_ok=True)

images = sorted(
    f for f in os.listdir(SOURCE)
    if f.lower().endswith(EXTS)
)

print(f"Original frames: {len(images)}")

counter = 1
digits = len(str(len(images) * (COPY_COUNT + 1)))

# Pass 0: Originals -> 1,2,3...
for img in images:
    src = os.path.join(SOURCE, img)
    ext = os.path.splitext(img)[1]
    dst = os.path.join(OUTPUT, f"{counter:0{digits}d}{ext}")
    shutil.copy2(src, dst)
    counter += 1

# Pass 1...COPY_COUNT -> 6_1,7_2...
for copy_no in range(1, COPY_COUNT + 1):
    for original_index, img in enumerate(images, start=1):
        src = os.path.join(SOURCE, img)
        ext = os.path.splitext(img)[1]
        dst = os.path.join(
            OUTPUT,
            f"{counter:0{digits}d}_{original_index}{ext}"
        )
        shutil.copy2(src, dst)
        counter += 1

print(f"Generated frames: {counter - 1}")
print(f"Saved to: {OUTPUT}")