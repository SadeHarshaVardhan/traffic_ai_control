"""
Traffic AI - Flask Web Interface
Python 3.10 | Flask | YOLOv8m | SSE + Arduino Serial
Run: tai\Scripts\activate  →  python traffic_web_app.py
Open: http://127.0.0.1:5000
"""

import cv2
import json
import os
import time
import threading
import base64
import queue
import numpy as np
from flask import Flask, Response, render_template_string, jsonify
from ultralytics import YOLO
try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    print("[WARN] pyserial not installed. Run: pip install pyserial")


# ─────────────────────────────────────────
#  SETTINGS  (mirrors test1allset.py)
# ─────────────────────────────────────────
DATASET_PATH = r"D:\Traffic control AI\split_dataset\dataset1"
MODEL_PATH   = "yolo26x.pt"
ROI_FOLDER   = os.path.join(DATASET_PATH, "roi")
CONFIDENCE   = 0.30

ROADS            = ["road1", "road2", "road3", "road4"]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VEHICLE_CLASSES  = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
ROAD_COLORS      = {
    "road1": (0,  200, 255),
    "road2": (0,  255, 128),
    "road3": (255, 100,   0),
    "road4": (180,   0, 255),
}

# ─────────────────────────────────────────
#  SMART TIMER FORMULA
#  effective_time = MIN_GREEN + (vehicle_count × PER_VEHICLE)
#  capped at MAX_GREEN (2 min 30 sec)
#  0 vehicles → MIN_GREEN (default)
# ─────────────────────────────────────────
MIN_GREEN_TIME  = 30    # seconds — baseline / 0-vehicle default
MAX_GREEN_TIME  = 150   # seconds — hard cap (2:30)
PER_VEHICLE_SEC = 3     # extra seconds per detected vehicle
YELLOW_TIME     = 10    # seconds — next road turns YELLOW during final 10s of current GREEN

# ─────────────────────────────────────────
#  ARDUINO SERIAL CONFIG
#  Change SERIAL_PORT to match your system (e.g. "COM3", "COM7")
# ─────────────────────────────────────────
SERIAL_PORT     = "COM3"   # ← change this if your port differs
SERIAL_BAUDRATE = 9600
SERIAL_TIMEOUT  = 2        # seconds


# ─────────────────────────────────────────
#  FLASK APP
# ─────────────────────────────────────────
app = Flask(__name__)


# ─────────────────────────────────────────
#  SHARED STATE
# ─────────────────────────────────────────
class TrafficState:
    def __init__(self):
        self.lock      = threading.Lock()
        self.road_data = {
            road: {
                "image_b64":      "",
                "counts":         {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0},
                "total":          0,
                "signal":         "RED",
                "timer":          0.0,
                "image_name":     "",
                "effective_time": MIN_GREEN_TIME,
                "is_default":     True,
                "is_capped":      False,
                "formula_str":    f"{MIN_GREEN_TIME}s (default)",
            }
            for road in ROADS
        }
        self.active_road       = ""
        self.status_msg        = "Initialising..."
        self.running           = False
        self.arduino_connected = False
        self.arduino_port      = ""
        self.serial_status     = "Not connected"

state      = TrafficState()
sse_queues = []
sse_lock   = threading.Lock()


def broadcast(data: dict):
    msg = "data: " + json.dumps(data) + "\n\n"
    with sse_lock:
        for q in list(sse_queues):
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass


# ─────────────────────────────────────────
#  ARDUINO SERIAL HELPERS
# ─────────────────────────────────────────
def connect_arduino():
    """Open serial port. Returns serial.Serial object or None."""
    if not SERIAL_AVAILABLE:
        with state.lock:
            state.serial_status = "pyserial not installed"
        return None
    try:
        ser = serial.Serial(SERIAL_PORT, SERIAL_BAUDRATE, timeout=SERIAL_TIMEOUT)
        time.sleep(2)           # wait for Arduino to reset after connection
        ser.reset_input_buffer()
        # read READY handshake
        ready = ser.readline().decode(errors="ignore").strip()
        with state.lock:
            state.arduino_connected = True
            state.arduino_port      = SERIAL_PORT
            state.serial_status     = f"Connected on {SERIAL_PORT}"
        print(f"[ARDUINO] Connected on {SERIAL_PORT} | Handshake: {ready}")
        return ser
    except Exception as e:
        with state.lock:
            state.arduino_connected = False
            state.serial_status     = f"Offline ({e})"
        print(f"[ARDUINO] Serial failed on {SERIAL_PORT}: {e} — running without hardware")
        return None


def send_signal(ser, road_num: int, green_time: int):
    """Send R<n>,<t>\\n to Arduino. Silently skips if ser is None."""
    if ser is None:
        return
    try:
        cmd = f"R{road_num},{green_time}\n".encode()
        ser.write(cmd)
        ser.flush()
        ack = ser.readline().decode(errors="ignore").strip()
        print(f"[ARDUINO] → {cmd.strip().decode()} | ← {ack}")
    except Exception as e:
        print(f"[ARDUINO] Send error: {e}")


def send_yellow(ser, road_num: int):
    """Tell Arduino that this road is in the 10-second YELLOW phase.

    Arduino firmware must support the Y<n> command, e.g. Y2 for Road 2.
    """
    if ser is None:
        return
    try:
        cmd = f"Y{road_num}\\n".encode()
        ser.write(cmd)
        ser.flush()
        ack = ser.readline().decode(errors="ignore").strip()
        print(f"[ARDUINO] → {cmd.strip().decode()} | ← {ack}")
    except Exception as e:
        print(f"[ARDUINO] Yellow send error: {e}")


def send_all_red(ser):
    """Tell Arduino to set all roads RED."""
    if ser is None:
        return
    try:
        ser.write(b"ALL_RED\n")
        ser.flush()
        ack = ser.readline().decode(errors="ignore").strip()
        print(f"[ARDUINO] → ALL_RED | ← {ack}")
    except Exception as e:
        print(f"[ARDUINO] ALL_RED error: {e}")


# ─────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────
def get_images(folder):
    imgs = [f for f in os.listdir(folder)
            if f.lower().endswith(IMAGE_EXTENSIONS)]
    def key(fn):
        d = "".join(filter(str.isdigit, os.path.splitext(fn)[0]))
        return int(d) if d else 0
    imgs.sort(key=key)
    return imgs


def load_roi(road_name):
    fp = os.path.join(ROI_FOLDER, f"{road_name}_roi.json")
    if not os.path.exists(fp):
        return None
    with open(fp) as f:
        return json.load(f)["points"]


def detect_vehicles(image, points):
    polygon   = np.array(points, dtype=np.int32)
    # Detect on full image for full context and maximum YOLO accuracy
    results   = model(image, conf=CONFIDENCE, verbose=False)
    counts    = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
    total     = 0
    boxes_out = []

    for result in results:
        for box in result.boxes:
            cid = int(box.cls[0])
            if cid not in VEHICLE_CLASSES:
                continue
            vname = VEHICLE_CLASSES[cid]
            conf  = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # Check if vehicle center point is inside ROI polygon
            if cv2.pointPolygonTest(polygon, (float(cx), float(cy)), False) >= 0:
                total += 1
                counts[vname] += 1
                boxes_out.append({
                    "mark_num": total,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "cx": cx, "cy": cy,
                    "class": vname,
                    "conf": conf
                })
    return total, counts, boxes_out


def annotate(image, points, boxes, road, total, counts, signal, timer):
    out     = image.copy()
    polygon = np.array(points, dtype=np.int32)
    color   = ROAD_COLORS.get(road, (0, 255, 0))

    # Semi-transparent ROI polygon overlay
    ov = out.copy()
    cv2.fillPoly(ov, [polygon], color)
    cv2.addWeighted(ov, 0.15, out, 0.85, 0, out)
    cv2.polylines(out, [polygon], True, color, 2)

    BOX_COLORS = {
        "car":        (0, 232, 122),   # Vibrant green
        "motorcycle": (245, 158, 11),  # Amber / Yellow
        "bus":        (239, 68, 68),   # Red
        "truck":      (168, 85, 247),  # Purple
    }

    # Draw each vehicle bounding box, mark number (#1, #2...), badge, and center dot
    for b in boxes:
        mn   = b["mark_num"]
        lbl  = b["class"]
        conf = b["conf"]
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        cx, cy         = b["cx"], b["cy"]
        bc             = BOX_COLORS.get(lbl, (255, 255, 255))

        # Bounding Box
        cv2.rectangle(out, (x1, y1), (x2, y2), bc, 2)

        # Center dot (point inside polygon)
        cv2.circle(out, (cx, cy), 5, bc, -1)
        cv2.circle(out, (cx, cy), 6, (0, 0, 0), 1)

        # Label text: "#1 CAR 92%"
        text = f"#{mn} {lbl.upper()} {int(conf * 100)}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)

        # Smart label position: if near top edge of image, place badge inside box
        if y1 - th - 8 < 5:
            ty1 = y1 + 2
        else:
            ty1 = y1 - th - 8

        # Dark background badge behind label
        cv2.rectangle(out, (x1, ty1), (x1 + tw + 8, ty1 + th + 6), (12, 16, 24), -1)
        cv2.rectangle(out, (x1, ty1), (x1 + tw + 8, ty1 + th + 6), bc, 1)
        cv2.putText(out, text, (x1 + 4, ty1 + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 242, 248), 1, cv2.LINE_AA)

    return out


def to_b64(frame, max_w=1280):
    h, w = frame.shape[:2]
    if w > max_w:
        frame = cv2.resize(frame, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return base64.b64encode(buf).decode() if ok else ""


# ─────────────────────────────────────────
#  DETECTION BACKGROUND THREAD
# ─────────────────────────────────────────
model = None

def detection_thread():
    global model

    # ── Connect to Arduino (non-fatal if missing) ──────────────
    ser = connect_arduino()

    with state.lock:
        state.status_msg = "Loading YOLOv8m model..."
    model = YOLO(MODEL_PATH)

    road_images, road_rois = {}, {}
    for road in ROADS:
        folder = os.path.join(DATASET_PATH, road)
        if not os.path.exists(folder):
            with state.lock:
                state.status_msg = f"ERROR: {folder} not found"
            return
        imgs = get_images(folder)
        if not imgs:
            with state.lock:
                state.status_msg = f"ERROR: No images in {road}"
            return
        road_images[road] = imgs
        roi = load_roi(road)
        if roi is None:
            with state.lock:
                state.status_msg = f"ERROR: ROI missing for {road} — run test1allset.py first"
            return
        road_rois[road] = roi

    with state.lock:
        state.status_msg = "System ready — starting signal loop..."
        state.running    = True

    image_index    = 0
    maximum_images = max(len(road_images[r]) for r in ROADS)

    while image_index < maximum_images:
        # 1. Run detection & update initial frames/counts for ALL 4 ROADS simultaneously
        step_detections = {}
        for r in ROADS:
            r_imgs = road_images[r]
            r_idx  = min(image_index, len(r_imgs) - 1)
            r_name = r_imgs[r_idx]
            r_path = os.path.join(DATASET_PATH, r, r_name)
            r_img  = cv2.imread(r_path)
            if r_img is not None:
                tot, cnts, bxs = detect_vehicles(r_img, road_rois[r])
                step_detections[r] = {
                    "image": r_img, "name": r_name,
                    "total": tot, "counts": cnts, "boxes": bxs
                }

        # Update initial annotated frames and totals for all 4 roads
        with state.lock:
            for r in ROADS:
                if r in step_detections:
                    sd = step_detections[r]
                    ann_frame = annotate(sd["image"], road_rois[r], sd["boxes"],
                                         r, sd["total"], sd["counts"],
                                         state.road_data[r]["signal"], 0.0)
                    b64 = to_b64(ann_frame)
                    state.road_data[r].update(
                        counts=sd["counts"], total=sd["total"],
                        image_name=sd["name"], image_b64=b64
                    )

        # 2. Cycle green signal sequentially through each road
        for road in ROADS:
            if road not in step_detections:
                continue

            sd       = step_detections[road]
            image    = sd["image"]
            img_name = sd["name"]
            total    = sd["total"]
            counts   = sd["counts"]
            boxes    = sd["boxes"]

            sig_start = time.time()
            road_num  = int(road[-1])

            # set GREEN for this road, RED for all others.
            # During the final 10 seconds, the NEXT road becomes YELLOW
            # while the current road remains GREEN.
            next_idx = (ROADS.index(road) + 1) % len(ROADS)
            next_road = ROADS[next_idx]
            next_road_num = int(next_road[-1])

            with state.lock:
                state.active_road = road
                for r in ROADS:
                    state.road_data[r]["signal"] = "GREEN" if r == road else "RED"
                    state.road_data[r]["timer"] = 0.0

            # ── Smart Timer Formula ────────────────────────────
            if total == 0:
                effective_time = MIN_GREEN_TIME
                is_default     = True
                is_capped      = False
                formula_str    = f"{MIN_GREEN_TIME}s (default — no vehicles)"
            else:
                raw_time       = MIN_GREEN_TIME + total * PER_VEHICLE_SEC
                effective_time = min(MAX_GREEN_TIME, raw_time)
                is_default     = False
                is_capped      = (raw_time > MAX_GREEN_TIME)
                formula_str    = (
                    f"{MIN_GREEN_TIME}+({total}×{PER_VEHICLE_SEC})={raw_time}s"
                    + (f" → capped {MAX_GREEN_TIME}s" if is_capped else "")
                )

            with state.lock:
                state.status_msg = (
                    f"RD{road_num} GREEN | RD{next_road_num} YELLOW in final "
                    f"{YELLOW_TIME}s | {total} vehicles | {formula_str} | {img_name}"
                )

            # ── Send GREEN command to Arduino ──────────────────
            send_signal(ser, road_num, effective_time)

            # Annotate active road frame
            ann = annotate(image, road_rois[road], boxes,
                           road, total, counts, "GREEN", effective_time)
            b64 = to_b64(ann)
            with state.lock:
                state.road_data[road].update(
                    counts=counts, total=total,
                    image_name=img_name, image_b64=b64,
                    effective_time=effective_time,
                    is_default=is_default,
                    is_capped=is_capped,
                    formula_str=formula_str,
                )
                state.road_data[next_road]["timer"] = 0.0
                state.road_data[next_road]["effective_time"] = YELLOW_TIME
                state.road_data[next_road]["formula_str"] = "10s YELLOW transition"
                state.road_data[next_road]["is_default"] = False
                state.road_data[next_road]["is_capped"] = False

            yellow_sent = False

            # ── Countdown loop ─────────────────────────────────
            while True:
                elapsed   = time.time() - sig_start
                remaining = max(0.0, effective_time - elapsed)

                # Start the next road's YELLOW exactly when the current
                # road enters its final 10 seconds.
                if (not yellow_sent) and remaining <= YELLOW_TIME and remaining > 0:
                    with state.lock:
                        for r in ROADS:
                            if r == road:
                                state.road_data[r]["signal"] = "GREEN"
                            elif r == next_road:
                                state.road_data[r]["signal"] = "YELLOW"
                            else:
                                state.road_data[r]["signal"] = "RED"

                    send_yellow(ser, next_road_num)
                    yellow_sent = True

                with state.lock:
                    state.road_data[road]["timer"] = remaining
                    state.road_data[next_road]["timer"] = min(YELLOW_TIME, remaining) if yellow_sent else 0.0

                # build SSE snapshot of ALL 4 roads
                snap = {}
                with state.lock:
                    for r in ROADS:
                        d = state.road_data[r]
                        snap[r] = {
                            "signal":         d["signal"],
                            "timer":          round(d["timer"], 1),
                            "total":          d["total"],
                            "counts":         d["counts"],
                            "image_b64":      d["image_b64"],
                            "image_name":     d["image_name"],
                            "effective_time": d["effective_time"],
                            "is_default":     d["is_default"],
                            "is_capped":      d["is_capped"],
                            "formula_str":    d["formula_str"],
                        }
                    snap["active_road"]       = state.active_road
                    snap["status_msg"]        = state.status_msg
                    snap["serial_status"]     = state.serial_status
                    snap["arduino_connected"] = state.arduino_connected
                broadcast(snap)

                if remaining <= 0:
                    break
                time.sleep(0.25)

            # ── Current road RED; next road immediately becomes GREEN ──
            red_ann = annotate(image, road_rois[road], boxes,
                               road, total, counts, "RED", 0.0)
            with state.lock:
                state.road_data[road]["signal"]    = "RED"
                state.road_data[road]["timer"]     = 0.0
                state.road_data[road]["image_b64"] = to_b64(red_ann)
                state.road_data[next_road]["signal"] = "GREEN"
                state.road_data[next_road]["timer"] = 0.0

        image_index += 1

    # ── All images done ────────────────────────────────────────
    send_all_red(ser)
    with state.lock:
        state.running    = False
        state.status_msg = "All images processed — Traffic AI finished."
    snap = {}
    with state.lock:
        for r in ROADS:
            d = state.road_data[r]
            snap[r] = {
                "signal": d["signal"], "timer": 0,
                "total": d["total"], "counts": d["counts"],
                "image_b64": d["image_b64"], "image_name": d["image_name"],
                "effective_time": d["effective_time"],
                "is_default": d["is_default"],
                "is_capped": d["is_capped"],
                "formula_str": d["formula_str"],
            }
        snap["active_road"]       = ""
        snap["status_msg"]        = state.status_msg
        snap["serial_status"]     = state.serial_status
        snap["arduino_connected"] = state.arduino_connected
    broadcast(snap)


# ─────────────────────────────────────────
#  FLASK ROUTES
# ─────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/state")
def api_state():
    with state.lock:
        data = {
            "active_road":       state.active_road,
            "status_msg":        state.status_msg,
            "running":           state.running,
            "arduino_connected": state.arduino_connected,
            "serial_status":     state.serial_status,
        }
        for road in ROADS:
            d = state.road_data[road]
            data[road] = {
                "signal":         d["signal"],
                "timer":          round(d["timer"], 1),
                "total":          d["total"],
                "counts":         d["counts"],
                "image_b64":      d["image_b64"],
                "image_name":     d["image_name"],
                "effective_time": d["effective_time"],
                "is_default":     d["is_default"],
                "is_capped":      d["is_capped"],
                "formula_str":    d["formula_str"],
            }
    return jsonify(data)


@app.route("/stream")
def stream():
    q = queue.Queue(maxsize=20)
    with sse_lock:
        sse_queues.append(q)

    def generate():
        try:
            with state.lock:
                init = {
                    "active_road":       state.active_road,
                    "status_msg":        state.status_msg,
                    "serial_status":     state.serial_status,
                    "arduino_connected": state.arduino_connected,
                }
                for road in ROADS:
                    d = state.road_data[road]
                    init[road] = {
                        "signal":         d["signal"],
                        "timer":          round(d["timer"], 1),
                        "total":          d["total"],
                        "counts":         d["counts"],
                        "image_b64":      d["image_b64"],
                        "image_name":     d["image_name"],
                        "effective_time": d["effective_time"],
                        "is_default":     d["is_default"],
                        "is_capped":      d["is_capped"],
                        "formula_str":    d["formula_str"],
                    }
            yield "data: " + json.dumps(init) + "\n\n"
            while True:
                try:
                    yield q.get(timeout=30)
                except queue.Empty:
                    yield ": keep-alive\n\n"
        finally:
            with sse_lock:
                try:
                    sse_queues.remove(q)
                except ValueError:
                    pass

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no"})


# ─────────────────────────────────────────
#  HTML TEMPLATE
# ─────────────────────────────────────────
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Traffic AI – Signal Control Dashboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap" rel="stylesheet"/>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0d0f14;--panel:#12151d;--card:#181c27;--card2:#1e2332;--border:#252b3b;
  --green:#22c55e;--green-dim:rgba(34,197,94,.15);--green-glow:rgba(34,197,94,.4);
  --red:#ef4444;--red-dim:rgba(239,68,68,.15);--red-glow:rgba(239,68,68,.4);
  --amber:#f59e0b;--amber-dim:rgba(245,158,11,.15);
  --cyan:#06b6d4;--blue:#3b82f6;
  --t1:#e8eaf0;--t2:#8892a4;--t3:#3d4558;
  --r1:#f59e0b;--r2:#22c55e;--r3:#3b82f6;--r4:#a855f7;
  --fm:'Inter',sans-serif;--fc:'JetBrains Mono',monospace;
  --rad:8px;
}
html,body{height:100%;overflow:hidden}
body{font-family:var(--fm);background:var(--bg);color:var(--t1);
     display:flex;flex-direction:column;height:100vh}

/* ── NAV ─────────────────────────────────────────────────────── */
nav{
  display:flex;align-items:center;gap:10px;
  padding:0 18px;height:52px;flex-shrink:0;
  background:var(--panel);
  border-bottom:1px solid var(--border);
}
.nav-brand{display:flex;align-items:center;gap:10px}
.nav-icon{
  width:32px;height:32px;border-radius:7px;
  background:linear-gradient(135deg,#22c55e,#06b6d4);
  display:flex;align-items:center;justify-content:center;
  font-size:16px;box-shadow:0 0 14px rgba(34,197,94,.3)}
.nav-title{font-size:1rem;font-weight:700;color:var(--t1);letter-spacing:.3px}
.nav-sub{font-size:.6rem;color:var(--t2);font-weight:400;margin-left:6px;
  background:var(--card2);border:1px solid var(--border);
  border-radius:4px;padding:2px 7px}

/* Arduino chip */
.hw-chip{
  display:flex;align-items:center;gap:5px;
  padding:3px 10px;border-radius:5px;
  font-size:.67rem;font-weight:600;letter-spacing:.3px;
  border:1px solid var(--border);background:var(--card2);color:var(--t2);
  white-space:nowrap;transition:all .3s}
.hw-chip.ok{background:var(--green-dim);border-color:rgba(34,197,94,.35);color:var(--green)}
.hw-chip.err{background:var(--red-dim);border-color:rgba(239,68,68,.25);color:var(--red)}
.hw-dot{width:6px;height:6px;border-radius:50%;background:currentColor;flex-shrink:0}
.hw-chip.ok .hw-dot{animation:blink 1.4s infinite}

/* SSE pill */
.sse-pill{
  margin-left:auto;display:flex;align-items:center;gap:6px;
  padding:3px 12px;border-radius:5px;
  border:1px solid var(--border);background:var(--card2);
  font-size:.67rem;color:var(--t2);
  max-width:400px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.sse-dot{width:6px;height:6px;border-radius:50%;background:var(--green);flex-shrink:0;
  animation:blink 1.4s infinite}
.sse-pill.idle .sse-dot{background:var(--t3);animation:none}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}

/* ── MAIN LAYOUT ─────────────────────────────────────────────── */
.wrap{display:flex;flex:1 1 0;overflow:hidden;min-height:0}

/* ── LEFT: 4 CAMERA FEEDS ────────────────────────────────────── */
.cams{
  flex:1 1 0;display:grid;
  grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;
  gap:3px;background:#06080f;padding:3px;overflow:hidden}

.cam{
  position:relative;overflow:hidden;
  background:var(--panel);border-radius:5px;
  display:flex;align-items:center;justify-content:center;
  transition:box-shadow .3s}
.cam img{width:100%;height:100%;object-fit:contain;background:#080a10;display:none}
.cam-ph{color:var(--t3);font-size:.7rem;display:flex;flex-direction:column;
  align-items:center;gap:5px;text-align:center}
.cam-ph span{font-size:1.6rem}

/* road label top-left */
.cam-lbl{
  position:absolute;top:7px;left:7px;
  padding:2px 8px;border-radius:4px;
  font-size:.58rem;font-weight:700;letter-spacing:1px;text-transform:uppercase;
  background:rgba(0,0,0,.75);border:1px solid rgba(255,255,255,.08)}
/* filename badge bottom-right */
.cam-fn{
  position:absolute;bottom:6px;right:6px;
  font-size:.55rem;font-family:var(--fc);color:var(--t2);
  background:rgba(0,0,0,.7);border-radius:3px;padding:2px 5px}
/* active GREEN ring */
.cam-ring{display:none;position:absolute;inset:0;border-radius:5px;pointer-events:none}
.cam.active .cam-ring{display:block}

.cam[data-r="road1"] .cam-lbl{color:var(--r1);border-color:rgba(245,158,11,.35)}
.cam[data-r="road2"] .cam-lbl{color:var(--r2);border-color:rgba(34,197,94,.35)}
.cam[data-r="road3"] .cam-lbl{color:var(--r3);border-color:rgba(59,130,246,.35)}
.cam[data-r="road4"] .cam-lbl{color:var(--r4);border-color:rgba(168,85,247,.35)}

.cam[data-r="road1"].active{box-shadow:inset 0 0 0 2px var(--r1),0 0 20px rgba(245,158,11,.2)}
.cam[data-r="road2"].active{box-shadow:inset 0 0 0 2px var(--r2),0 0 20px rgba(34,197,94,.2)}
.cam[data-r="road3"].active{box-shadow:inset 0 0 0 2px var(--r3),0 0 20px rgba(59,130,246,.2)}
.cam[data-r="road4"].active{box-shadow:inset 0 0 0 2px var(--r4),0 0 20px rgba(168,85,247,.2)}

.cam[data-r="road1"].active .cam-ring{animation:rg1 1.2s infinite}
.cam[data-r="road2"].active .cam-ring{animation:rg2 1.2s infinite}
.cam[data-r="road3"].active .cam-ring{animation:rg3 1.2s infinite}
.cam[data-r="road4"].active .cam-ring{animation:rg4 1.2s infinite}
@keyframes rg1{0%,100%{box-shadow:inset 0 0 0 2px rgba(245,158,11,.9)}50%{box-shadow:inset 0 0 0 2px rgba(245,158,11,.1)}}
@keyframes rg2{0%,100%{box-shadow:inset 0 0 0 2px rgba(34,197,94,.9)}50%{box-shadow:inset 0 0 0 2px rgba(34,197,94,.1)}}
@keyframes rg3{0%,100%{box-shadow:inset 0 0 0 2px rgba(59,130,246,.9)}50%{box-shadow:inset 0 0 0 2px rgba(59,130,246,.1)}}
@keyframes rg4{0%,100%{box-shadow:inset 0 0 0 2px rgba(168,85,247,.9)}50%{box-shadow:inset 0 0 0 2px rgba(168,85,247,.1)}}

/* ── RIGHT PANEL ─────────────────────────────────────────────── */
.right{
  width:310px;flex-shrink:0;
  background:var(--panel);border-left:1px solid var(--border);
  display:flex;flex-direction:column;overflow-y:auto;
  padding:10px;gap:8px}
.right-hdr{
  font-size:.62rem;font-weight:700;letter-spacing:1.8px;text-transform:uppercase;
  color:var(--t3);padding-bottom:6px;border-bottom:1px solid var(--border)}

/* ── SIGNAL CARD ─────────────────────────────────────────────── */
.sc{
  background:var(--card);border:1px solid var(--border);border-radius:var(--rad);
  overflow:hidden;transition:border-color .3s,box-shadow .3s;position:relative}
/* top accent stripe */
.sc::before{content:'';position:absolute;top:0;left:0;right:0;height:2px}
.sc[data-r="road1"]::before{background:var(--r1)}
.sc[data-r="road2"]::before{background:var(--r2)}
.sc[data-r="road3"]::before{background:var(--r3)}
.sc[data-r="road4"]::before{background:var(--r4)}
.sc.active-card{border-color:rgba(34,197,94,.3);box-shadow:0 0 18px rgba(34,197,94,.08)}

/* card header row */
.sc-head{
  display:flex;align-items:center;gap:8px;
  padding:9px 11px 7px;border-bottom:1px solid var(--border)}

/* traffic light housing */
.tl-house{
  width:22px;display:flex;flex-direction:column;align-items:center;
  gap:4px;padding:5px 0;flex-shrink:0}
.tl-led{
  width:14px;height:14px;border-radius:50%;
  background:var(--t3);transition:background .3s,box-shadow .3s}
.tl-led.on-red{background:var(--red);box-shadow:0 0 8px var(--red-glow)}
.tl-led.on-yellow{background:var(--amber);box-shadow:0 0 8px rgba(245,158,11,.5)}
.tl-led.on-green{background:var(--green);box-shadow:0 0 8px var(--green-glow)}

/* road label + badge */
.sc-label{flex:1;min-width:0}
.sc-road{font-size:.88rem;font-weight:700}
.sc[data-r="road1"] .sc-road{color:var(--r1)}
.sc[data-r="road2"] .sc-road{color:var(--r2)}
.sc[data-r="road3"] .sc-road{color:var(--r3)}
.sc[data-r="road4"] .sc-road{color:var(--r4)}
.sc-formula{font-size:.57rem;color:var(--t3);margin-top:2px;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sc-formula.def{color:var(--amber)}
.sc-formula.cap{color:var(--amber)}

.sig-badge{
  font-size:.6rem;font-weight:700;letter-spacing:.8px;
  padding:3px 9px;border-radius:4px;text-transform:uppercase;flex-shrink:0}
.sig-badge.green{background:var(--green-dim);color:var(--green);
  border:1px solid rgba(34,197,94,.4)}
.sig-badge.yellow{background:var(--amber-dim);color:var(--amber);
  border:1px solid rgba(245,158,11,.4)}
.sig-badge.red{background:var(--red-dim);color:var(--red);
  border:1px solid rgba(239,68,68,.3)}

/* timer section */
.sc-timer{
  display:flex;align-items:center;gap:10px;
  padding:8px 11px 6px}
.timer-num{
  font-family:var(--fc);font-size:2.1rem;font-weight:700;
  color:var(--t1);min-width:90px;letter-spacing:1px;
  transition:color .3s}
.timer-num.green{color:var(--green)}
.timer-num.yellow{color:var(--amber)}
.timer-label{font-size:.6rem;color:var(--t3);line-height:1.5}
.timer-label strong{display:block;color:var(--t2);font-size:.68rem}

/* progress bar */
.prog-wrap{padding:0 11px 8px}
.prog-track{height:4px;background:rgba(255,255,255,.05);border-radius:999px;overflow:hidden}
.prog-fill{height:100%;border-radius:999px;transition:width .25s linear}
.sc[data-r="road1"] .prog-fill{background:var(--r1)}
.sc[data-r="road2"] .prog-fill{background:var(--r2)}
.sc[data-r="road3"] .prog-fill{background:var(--r3)}
.sc[data-r="road4"] .prog-fill{background:var(--r4)}

/* vehicle count grid */
.vc-grid{
  display:grid;grid-template-columns:1fr 1fr;gap:4px;
  padding:0 11px 7px}
.vc-box{
  background:var(--card2);border:1px solid var(--border);border-radius:5px;
  padding:5px 7px;display:flex;align-items:center;gap:5px}
.vc-ico{font-size:.8rem;flex-shrink:0}
.vc-info{}
.vc-lbl{font-size:.52rem;color:var(--t3);font-weight:600;
  letter-spacing:.5px;text-transform:uppercase}
.vc-num{font-family:var(--fc);font-size:.92rem;font-weight:700;color:var(--t1);line-height:1}

/* total row */
.vc-total{
  display:flex;align-items:center;justify-content:space-between;
  margin:0 11px 9px;padding:5px 9px;
  background:rgba(255,255,255,.03);border:1px solid var(--border);border-radius:5px}
.vc-total-lbl{font-size:.57rem;color:var(--t2);font-weight:600;
  letter-spacing:.8px;text-transform:uppercase}
.vc-total-num{font-family:var(--fc);font-size:1rem;font-weight:700}
.sc[data-r="road1"] .vc-total-num{color:var(--r1)}
.sc[data-r="road2"] .vc-total-num{color:var(--r2)}
.sc[data-r="road3"] .vc-total-num{color:var(--r3)}
.sc[data-r="road4"] .vc-total-num{color:var(--r4)}

::-webkit-scrollbar{width:4px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:999px}
</style>
</head>
<body>

<!-- NAV -->
<nav>
  <div class="nav-brand">
    <div class="nav-icon">&#128678;</div>
    <span class="nav-title">Traffic AI</span>
    <span class="nav-sub">Signal Control Dashboard</span>
  </div>
  <div class="hw-chip err" id="hwChip">
    <div class="hw-dot"></div>
    <span id="hwTxt">&#128268; No hardware</span>
  </div>
  <div class="sse-pill idle" id="ssePill">
    <div class="sse-dot"></div>
    <span id="sseTxt">Connecting...</span>
  </div>
</nav>

<div class="wrap">

  <!-- LEFT: 4 camera feeds -->
  <div class="cams">

    <div class="cam" data-r="road1" id="cam-road1">
      <div class="cam-ring"></div>
      <span class="cam-lbl">Road 1</span>
      <span class="cam-fn" id="fn-road1">—</span>
      <img id="img-road1" alt="Road 1"/>
      <div class="cam-ph" id="ph-road1"><span>&#127909;</span>Waiting for feed...</div>
    </div>

    <div class="cam" data-r="road2" id="cam-road2">
      <div class="cam-ring"></div>
      <span class="cam-lbl">Road 2</span>
      <span class="cam-fn" id="fn-road2">—</span>
      <img id="img-road2" alt="Road 2"/>
      <div class="cam-ph" id="ph-road2"><span>&#127909;</span>Waiting for feed...</div>
    </div>

    <div class="cam" data-r="road3" id="cam-road3">
      <div class="cam-ring"></div>
      <span class="cam-lbl">Road 3</span>
      <span class="cam-fn" id="fn-road3">—</span>
      <img id="img-road3" alt="Road 3"/>
      <div class="cam-ph" id="ph-road3"><span>&#127909;</span>Waiting for feed...</div>
    </div>

    <div class="cam" data-r="road4" id="cam-road4">
      <div class="cam-ring"></div>
      <span class="cam-lbl">Road 4</span>
      <span class="cam-fn" id="fn-road4">—</span>
      <img id="img-road4" alt="Road 4"/>
      <div class="cam-ph" id="ph-road4"><span>&#127909;</span>Waiting for feed...</div>
    </div>

  </div>

  <!-- RIGHT: Signal panel -->
  <div class="right">
    <div class="right-hdr">&#9685; Signal Timers</div>

    <!-- Road 1 -->
    <div class="sc" data-r="road1" id="sc-road1">
      <div class="sc-head">
        <div class="tl-house">
          <div class="tl-led on-red" id="led-r-road1" data-role="r"></div>
          <div class="tl-led" id="led-y-road1" data-role="y"></div>
          <div class="tl-led" id="led-g-road1" data-role="g"></div>
        </div>
        <div class="sc-label">
          <div class="sc-road">Road 1</div>
          <div class="sc-formula def" id="fml-road1">30s (default)</div>
        </div>
        <div class="sig-badge red" id="sb-road1">RED</div>
      </div>
      <div class="sc-timer">
        <div class="timer-num" id="tv-road1">0:30</div>
        <div class="timer-label"><strong>Countdown</strong>sec remaining</div>
      </div>
      <div class="prog-wrap">
        <div class="prog-track"><div class="prog-fill" id="pf-road1" style="width:100%"></div></div>
      </div>
      <div class="vc-grid">
        <div class="vc-box"><span class="vc-ico">&#128663;</span><div class="vc-info"><div class="vc-lbl">Cars</div><div class="vc-num" id="vc-car-road1">0</div></div></div>
        <div class="vc-box"><span class="vc-ico">&#128693;</span><div class="vc-info"><div class="vc-lbl">Bikes</div><div class="vc-num" id="vc-motorcycle-road1">0</div></div></div>
        <div class="vc-box"><span class="vc-ico">&#128652;</span><div class="vc-info"><div class="vc-lbl">Buses</div><div class="vc-num" id="vc-bus-road1">0</div></div></div>
        <div class="vc-box"><span class="vc-ico">&#128666;</span><div class="vc-info"><div class="vc-lbl">Trucks</div><div class="vc-num" id="vc-truck-road1">0</div></div></div>
      </div>
      <div class="vc-total"><span class="vc-total-lbl">Total Vehicles</span><span class="vc-total-num" id="tot-road1">0</span></div>
    </div>

    <!-- Road 2 -->
    <div class="sc" data-r="road2" id="sc-road2">
      <div class="sc-head">
        <div class="tl-house">
          <div class="tl-led on-red" id="led-r-road2" data-role="r"></div>
          <div class="tl-led" id="led-y-road2" data-role="y"></div>
          <div class="tl-led" id="led-g-road2" data-role="g"></div>
        </div>
        <div class="sc-label">
          <div class="sc-road">Road 2</div>
          <div class="sc-formula def" id="fml-road2">30s (default)</div>
        </div>
        <div class="sig-badge red" id="sb-road2">RED</div>
      </div>
      <div class="sc-timer">
        <div class="timer-num" id="tv-road2">0:30</div>
        <div class="timer-label"><strong>Countdown</strong>sec remaining</div>
      </div>
      <div class="prog-wrap">
        <div class="prog-track"><div class="prog-fill" id="pf-road2" style="width:100%"></div></div>
      </div>
      <div class="vc-grid">
        <div class="vc-box"><span class="vc-ico">&#128663;</span><div class="vc-info"><div class="vc-lbl">Cars</div><div class="vc-num" id="vc-car-road2">0</div></div></div>
        <div class="vc-box"><span class="vc-ico">&#128693;</span><div class="vc-info"><div class="vc-lbl">Bikes</div><div class="vc-num" id="vc-motorcycle-road2">0</div></div></div>
        <div class="vc-box"><span class="vc-ico">&#128652;</span><div class="vc-info"><div class="vc-lbl">Buses</div><div class="vc-num" id="vc-bus-road2">0</div></div></div>
        <div class="vc-box"><span class="vc-ico">&#128666;</span><div class="vc-info"><div class="vc-lbl">Trucks</div><div class="vc-num" id="vc-truck-road2">0</div></div></div>
      </div>
      <div class="vc-total"><span class="vc-total-lbl">Total Vehicles</span><span class="vc-total-num" id="tot-road2">0</span></div>
    </div>

    <!-- Road 3 -->
    <div class="sc" data-r="road3" id="sc-road3">
      <div class="sc-head">
        <div class="tl-house">
          <div class="tl-led on-red" id="led-r-road3" data-role="r"></div>
          <div class="tl-led" id="led-y-road3" data-role="y"></div>
          <div class="tl-led" id="led-g-road3" data-role="g"></div>
        </div>
        <div class="sc-label">
          <div class="sc-road">Road 3</div>
          <div class="sc-formula def" id="fml-road3">30s (default)</div>
        </div>
        <div class="sig-badge red" id="sb-road3">RED</div>
      </div>
      <div class="sc-timer">
        <div class="timer-num" id="tv-road3">0:30</div>
        <div class="timer-label"><strong>Countdown</strong>sec remaining</div>
      </div>
      <div class="prog-wrap">
        <div class="prog-track"><div class="prog-fill" id="pf-road3" style="width:100%"></div></div>
      </div>
      <div class="vc-grid">
        <div class="vc-box"><span class="vc-ico">&#128663;</span><div class="vc-info"><div class="vc-lbl">Cars</div><div class="vc-num" id="vc-car-road3">0</div></div></div>
        <div class="vc-box"><span class="vc-ico">&#128693;</span><div class="vc-info"><div class="vc-lbl">Bikes</div><div class="vc-num" id="vc-motorcycle-road3">0</div></div></div>
        <div class="vc-box"><span class="vc-ico">&#128652;</span><div class="vc-info"><div class="vc-lbl">Buses</div><div class="vc-num" id="vc-bus-road3">0</div></div></div>
        <div class="vc-box"><span class="vc-ico">&#128666;</span><div class="vc-info"><div class="vc-lbl">Trucks</div><div class="vc-num" id="vc-truck-road3">0</div></div></div>
      </div>
      <div class="vc-total"><span class="vc-total-lbl">Total Vehicles</span><span class="vc-total-num" id="tot-road3">0</span></div>
    </div>

    <!-- Road 4 -->
    <div class="sc" data-r="road4" id="sc-road4">
      <div class="sc-head">
        <div class="tl-house">
          <div class="tl-led on-red" id="led-r-road4" data-role="r"></div>
          <div class="tl-led" id="led-y-road4" data-role="y"></div>
          <div class="tl-led" id="led-g-road4" data-role="g"></div>
        </div>
        <div class="sc-label">
          <div class="sc-road">Road 4</div>
          <div class="sc-formula def" id="fml-road4">30s (default)</div>
        </div>
        <div class="sig-badge red" id="sb-road4">RED</div>
      </div>
      <div class="sc-timer">
        <div class="timer-num" id="tv-road4">0:30</div>
        <div class="timer-label"><strong>Countdown</strong>sec remaining</div>
      </div>
      <div class="prog-wrap">
        <div class="prog-track"><div class="prog-fill" id="pf-road4" style="width:100%"></div></div>
      </div>
      <div class="vc-grid">
        <div class="vc-box"><span class="vc-ico">&#128663;</span><div class="vc-info"><div class="vc-lbl">Cars</div><div class="vc-num" id="vc-car-road4">0</div></div></div>
        <div class="vc-box"><span class="vc-ico">&#128693;</span><div class="vc-info"><div class="vc-lbl">Bikes</div><div class="vc-num" id="vc-motorcycle-road4">0</div></div></div>
        <div class="vc-box"><span class="vc-ico">&#128652;</span><div class="vc-info"><div class="vc-lbl">Buses</div><div class="vc-num" id="vc-bus-road4">0</div></div></div>
        <div class="vc-box"><span class="vc-ico">&#128666;</span><div class="vc-info"><div class="vc-lbl">Trucks</div><div class="vc-num" id="vc-truck-road4">0</div></div></div>
      </div>
      <div class="vc-total"><span class="vc-total-lbl">Total Vehicles</span><span class="vc-total-num" id="tot-road4">0</span></div>
    </div>

  </div>
</div>

<script>
const ROADS = ['road1','road2','road3','road4'];
const MAX_T = 150;  // max green time cap
const g = id => document.getElementById(id);

// Format seconds as M:SS
function fmtTime(s){
  s = Math.max(0, Math.floor(s));
  const m   = Math.floor(s / 60);
  const sec = s % 60;
  return m + ':' + String(sec).padStart(2,'0');
}

function updateRoad(r, d){
  const {signal, timer, total, counts,
         image_b64, image_name,
         effective_time, is_default, is_capped, formula_str} = d;
  const mx = effective_time || 30;

  // ── Camera feed ──────────────────────────────────────────────
  const img = g('img-'+r), ph = g('ph-'+r);
  if(image_b64){
    img.src = 'data:image/jpeg;base64,' + image_b64;
    img.style.display = 'block'; ph.style.display = 'none';
  } else {
    img.style.display = 'none'; ph.style.display = 'flex';
  }
  g('fn-'+r).textContent = image_name || '—';

  // ── Camera active glow ───────────────────────────────────────
  const cam = g('cam-'+r);
  signal === 'GREEN' ? cam.classList.add('active') : cam.classList.remove('active');

  // ── Traffic light LEDs: RED → YELLOW → GREEN ────────────────
  const ledG = g('led-g-'+r), ledY = g('led-y-'+r), ledR = g('led-r-'+r);
  ledR.className = 'tl-led' + (signal === 'RED' ? ' on-red' : '');
  ledY.className = 'tl-led' + (signal === 'YELLOW' ? ' on-yellow' : '');
  ledG.className = 'tl-led' + (signal === 'GREEN' ? ' on-green' : '');

  // ── Signal badge ─────────────────────────────────────────────
  const sb = g('sb-'+r);
  sb.textContent = signal;
  sb.className   = 'sig-badge ' +
    (signal === 'GREEN' ? 'green' : signal === 'YELLOW' ? 'yellow' : 'red');

  // ── Card active glow ─────────────────────────────────────────
  const sc = g('sc-'+r);
  signal === 'GREEN' || signal === 'YELLOW'
    ? sc.classList.add('active-card') : sc.classList.remove('active-card');

  // ── Timer (MM:SS) ────────────────────────────────────────────
  const tv = g('tv-'+r);
  tv.textContent = fmtTime(timer);
  tv.className = 'timer-num' +
    (signal === 'GREEN' ? ' green' : signal === 'YELLOW' ? ' yellow' : '');

  // ── Progress bar ─────────────────────────────────────────────
  const pct = mx > 0 ? Math.max(0, Math.min(100, (timer / mx) * 100)) : 0;
  g('pf-'+r).style.width = pct + '%';

  // ── Formula subtitle ─────────────────────────────────────────
  const fml = g('fml-'+r);
  if(fml){
    fml.textContent = formula_str || (mx + 's');
    fml.className = 'sc-formula' + (is_default ? ' def' : '') + (is_capped ? ' cap' : '');
  }

  // ── Vehicle counts ───────────────────────────────────────────
  ['car','motorcycle','bus','truck'].forEach(v => {
    const el = g('vc-'+v+'-'+r);
    if(el) el.textContent = (counts && counts[v] != null) ? counts[v] : 0;
  });
  g('tot-'+r).textContent = total || 0;
}

function updateHardware(data){
  const chip = g('hwChip'), txt = g('hwTxt');
  if(!chip) return;
  const ok = data.arduino_connected;
  chip.className = 'hw-chip ' + (ok ? 'ok' : 'err');
  txt.innerHTML  = ok
    ? '&#128268; ' + (data.serial_status || 'Connected')
    : '&#128268; No hardware';
}

function apply(data){
  const msg = data.status_msg || '';
  g('sseTxt').textContent = msg;
  const pill = g('ssePill');
  (msg.includes('ERROR') || msg.includes('finished'))
    ? pill.classList.add('idle') : pill.classList.remove('idle');
  updateHardware(data);
  ROADS.forEach(r => { if(data[r]) updateRoad(r, data[r]); });
}

// ── SSE ──────────────────────────────────────────────────────────
let es;
function connect(){
  if(es) es.close();
  es = new EventSource('/stream');
  es.onopen = () => {
    g('sseTxt').textContent = 'Connected — waiting for detection...';
    g('ssePill').classList.remove('idle');
  };
  es.onmessage = e => { try{ apply(JSON.parse(e.data)); }catch{} };
  es.onerror   = () => {
    g('sseTxt').textContent = 'Connection lost — reconnecting...';
    g('ssePill').classList.add('idle');
    setTimeout(connect, 3000);
  };
}

fetch('/api/state').then(r=>r.json()).then(d=>{ apply(d); connect(); }).catch(()=>connect());
</script>
</body>
</html>"""


# ─────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(ROI_FOLDER, exist_ok=True)
    t = threading.Thread(target=detection_thread, daemon=True)
    t.start()
    print("\n" + "="*50)
    print("  TRAFFIC AI — WEB DASHBOARD")
    print("  http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(host="127.0.0.1", port=5000,
            debug=False, threaded=True, use_reloader=False)
