
"""Frozen violation chain from 07_violations_clean. Usage: import violation_pipeline as vp; vp.configure(ROOT, pr)"""
import os, json, glob, pickle
from collections import Counter
import numpy as np, cv2
from ultralytics import YOLO

ROOT = VIOL = VDIR = CACHE = PLATE_W = None
pr = None
KM, V2 = None, None
CAR2_W, VEH_CLASSES = "yolov8s.pt", [2, 5, 7]
SETTINGS_V2 = {"car_model": CAR2_W, "car_classes": VEH_CLASSES, "car_conf": 0.35, "car_imgsz": 960,
               "plate_conf": 0.25, "plate_imgsz": 1280, "plate_mode": "predict_per_frame"}

def configure(root, plate_reader):
    global ROOT, VIOL, VDIR, CACHE, PLATE_W, pr, KM, V2
    ROOT = root; VIOL = f"{root}/test_videos/violation"; VDIR = f"{VIOL}/videos"; CACHE = f"{VIOL}/cache"
    PLATE_W = f"{root}/models/plates_v2_r4/weights/best.pt"; pr = plate_reader
    V2 = json.load(open(f"{VIOL}/kalman_v2_config_frozen.json"))["params"]; KM = V2["kalman"]
    os.makedirs(CACHE, exist_ok=True)
    return V2

def list_videos():
    return sorted(p for p in glob.glob(f"{VDIR}/*") if p.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm", ".asf")))
def vid_id(p):
    return os.path.splitext(os.path.basename(p))[0]
def path_of(v):
    return [p for p in list_videos() if vid_id(p) == v][0]

# ---------- tracking (v2) ----------
def _boxes(r):
    if r.boxes is None or r.boxes.id is None:
        return []
    return [(int(t), *map(float, b), float(c)) for t, b, c in zip(r.boxes.id.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]

def track_video_v2(v):
    cp = f"{CACHE}/{v}_tracks_v2.pkl"
    if os.path.exists(cp):
        res = pickle.load(open(cp, "rb"))
        if res.get("settings") == SETTINGS_V2:
            return res
    car_m, plate_m = YOLO(CAR2_W), YOLO(PLATE_W)
    cap = cv2.VideoCapture(path_of(v)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cars, plates, i = {}, {}, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        rc = car_m.track(f, persist=True, conf=SETTINGS_V2["car_conf"], imgsz=SETTINGS_V2["car_imgsz"],
                         classes=VEH_CLASSES, tracker="bytetrack.yaml", verbose=False)[0]
        rp = plate_m.predict(f, conf=SETTINGS_V2["plate_conf"], imgsz=SETTINGS_V2["plate_imgsz"], verbose=False)[0]
        cars[i] = _boxes(rc)
        plates[i] = [(*map(float, b), float(c)) for b, c in zip(rp.boxes.xyxy.tolist(), rp.boxes.conf.tolist())]
        i += 1
    cap.release()
    res = {"fps": fps, "n": i, "cars": cars, "plates": plates, "settings": SETTINGS_V2}
    pickle.dump(res, open(cp, "wb"))
    return res

# ---------- plates ----------
def car_plates_v2(v):
    t2 = track_video_v2(v); per_car = {}
    for fi in range(t2["n"]):
        cars = t2["cars"].get(fi, [])
        for (x1, y1, x2, y2, c) in t2["plates"].get(fi, []):
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            inside = [((b[3] - b[1]) * (b[4] - b[2]), b[0]) for b in cars if b[1] <= cx <= b[3] and b[2] <= cy <= b[4]]
            if inside:
                per_car.setdefault(min(inside)[1], []).append((x2 - x1, fi, (x1, y1, x2, y2)))
    return per_car

def read_cars_v2(v):
    cp = f"{CACHE}/{v}_car_reads_v2u.json"
    if os.path.exists(cp):
        return json.load(open(cp))
    per_car = car_plates_v2(v)
    cap = cv2.VideoCapture(path_of(v)); Wf = cap.get(cv2.CAP_PROP_FRAME_WIDTH); out = {}
    for car, lst in per_car.items():
        boxes = sorted([x for x in lst if pr.CFG["min_w"] <= x[0] <= pr.CFG["max_w_frac"] * Wf], key=lambda x: -x[0])
        items = []
        for w, fi, b in boxes[:pr.CFG["pool"]]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, f = cap.read()
            c = pr.crops_from_box(f, b) if ok else None
            if c:
                items.append(c)
        if items:
            out[str(car)] = {**pr.read_track(items), "n_crops": len(items), "plate_frames": len(lst),
                             "crop_frames": [fi for _, fi, _ in boxes[:pr.CFG["pool"]]]}
    cap.release()
    json.dump(out, open(cp, "w"), indent=1, ensure_ascii=False)
    return out

SOURCE_RANK = {"text": 2, "format": 1, "none": 0}
def build_vehicles_v2(v):
    reads = read_cars_v2(v)
    car_plate = {int(c): r["plate"] for c, r in reads.items() if r["accepted"]}
    car_country = {}
    for c, r in reads.items():
        if r["accepted"]:
            car_country[int(c)] = (r["country"], r.get("country_source", "none"))
    vehicles = {}
    for car, pl in car_plate.items():
        vh = vehicles.setdefault(pl, {"plate": pl, "cars": [], "country": Counter()})
        vh["cars"].append(car)
        if reads[str(car)]["country"] != "unknown":
            vh["country"][reads[str(car)]["country"]] += 1
    for vh in vehicles.values():
        vh["country"] = vh["country"].most_common(1)[0][0] if vh["country"] else "unknown"
    return {"car_plate": car_plate, "car_country": car_country, "vehicles": list(vehicles.values())}

# ---------- Kalman throw tracks ----------
def make_kf(x, y):
    k = cv2.KalmanFilter(4, 2)
    k.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    k.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    k.processNoiseCov = np.eye(4, dtype=np.float32) * 0.5
    k.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
    k.errorCovPost = np.eye(4, dtype=np.float32) * 10
    k.statePost = np.array([[x], [y], [0], [0]], np.float32)
    return k

def near_car(pt, cars, m):
    hit = [c for c in cars if c[1] - m * (c[3] - c[1]) <= pt[0] <= c[3] + m * (c[3] - c[1])
                          and c[2] - m * (c[4] - c[2]) <= pt[1] <= c[4] + m * (c[4] - c[2])]
    return min(hit, key=lambda c: (c[3] - c[1]) * (c[4] - c[2])) if hit else None

def kalman_tracks(v, warmup_s):
    t2 = track_video_v2(v)
    cap = cv2.VideoCapture(path_of(v)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    s = KM["width"] / cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    warm = int(warmup_s * fps); live, done, fi = [], [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, None, fx=s, fy=s)
        fg = ((bg.apply(f) > 200) * 255).astype(np.uint8)
        if fi < warm:
            fi += 1; continue
        fg = cv2.dilate(cv2.morphologyEx(fg, cv2.MORPH_OPEN, ker), ker, iterations=2)
        cars = [(c[0], *[x * s for x in c[1:5]]) for c in t2["cars"].get(fi, [])]
        for c in cars:
            w, h = c[3] - c[1], c[4] - c[2]; q = KM["inner_shrink"]
            cv2.rectangle(fg, (int(c[1] + q * w), int(c[2] + q * h)), (int(c[3] - q * w), int(c[4] - q * h)), 0, -1)
        n, _, st, cen = cv2.connectedComponentsWithStats(fg)
        dets = sorted([(float(cen[j][0]), float(cen[j][1]), int(st[j][4])) for j in range(1, n)
                       if KM["min_area"] <= st[j][4] <= KM["max_area"]], key=lambda d: -d[2])[:KM["max_dets"]]
        preds = [tr["kf"].predict()[:2].ravel() for tr in live]
        pairs = sorted((np.hypot(p[0] - d[0], p[1] - d[1]), i, j) for i, p in enumerate(preds) for j, d in enumerate(dets))
        ut, ud = set(), set()
        for dist, i, j in pairs:
            if dist > KM["gate_px"] or i in ut or j in ud:
                continue
            ut.add(i); ud.add(j)
            live[i]["kf"].correct(np.array([[dets[j][0]], [dets[j][1]]], np.float32))
            live[i]["pts"].append((fi, *dets[j])); live[i]["miss"] = 0
        for i, tr in enumerate(live):
            if i not in ut:
                tr["miss"] += 1
        for j, d in enumerate(dets):
            if j not in ud:
                live.append({"kf": make_kf(d[0], d[1]), "pts": [(fi, *d)], "miss": 0, "car0": near_car(d[:2], cars, KM["start_margin"])})
        done += [tr for tr in live if tr["miss"] > KM["max_miss"]]
        live = [tr for tr in live if tr["miss"] <= KM["max_miss"]]
        fi += 1
    cap.release()
    done += live
    for tr in done:
        tr.pop("kf", None)
    return {"fps": fps, "scale": s, "n": fi, "tracks": done, "t2": t2, "first": warm}

def throw_track(tr, kt):
    pts, fps, s = tr["pts"], kt["fps"], kt["scale"]
    if len(pts) < KM["min_len"] or tr["car0"] is None:
        return None
    tail = [p for p in pts if p[0] >= pts[-1][0] - KM["settle_s"] * fps]
    if tail[-1][0] - tail[0][0] < 0.7 * KM["settle_s"] * fps or max(np.hypot(p[1] - tail[-1][1], p[2] - tail[-1][2]) for p in tail) > KM["settle_px"]:
        return None
    f_settle = tail[0][0]
    look = min(KM["lookback_s"] * fps, f_settle - kt["first"])
    if f_settle - pts[0][0] > look:
        return None
    c0 = tr["car0"]
    b = next(([x * s for x in c[1:5]] for c in kt["t2"]["cars"].get(pts[-1][0], []) if c[0] == c0[0]), None) or list(c0[1:5])
    if b[0] <= pts[-1][1] <= b[2] and b[1] <= pts[-1][2] <= b[3]:
        return None
    return {"car": c0[0], "f_settle": f_settle, "xy": (pts[-1][1], pts[-1][2]), "pts": pts}

# ---------- confidence score ----------
def settle_points(kt):
    fps, out = kt["fps"], []
    for tr in kt["tracks"]:
        pts = tr["pts"]
        if len(pts) < KM["min_len"]:
            continue
        tail = [p for p in pts if p[0] >= pts[-1][0] - KM["settle_s"] * fps]
        if tail[-1][0] - tail[0][0] >= 0.7 * KM["settle_s"] * fps and \
           max(np.hypot(p[1] - tail[-1][1], p[2] - tail[-1][2]) for p in tail) <= KM["settle_px"]:
            out.append((tail[0][0], pts[-1][1], pts[-1][2]))
    return np.array(out) if out else np.zeros((0, 3))

def road_mask(kt, shape):
    m = np.zeros(shape, np.uint8); s = kt["scale"]; rm = V2["road_margin"]
    for cs in kt["t2"]["cars"].values():
        for c in cs:
            x1, y1, x2, y2 = [z * s for z in c[1:5]]; w, h = x2 - x1, y2 - y1
            cv2.rectangle(m, (int(x1 - rm * w), int(y1 + 0.5 * h)), (int(x2 + rm * w), int(y2 + rm * h)), 255, -1)
    return m

def event_score(e, kt, sp, road):
    h = e["hits"][0]; pts, fps = h["pts"], kt["fps"]; x, y = h["xy"]
    tail = [p for p in pts if p[0] >= pts[-1][0] - KM["settle_s"] * fps]
    move = max(np.hypot(p[1] - tail[-1][1], p[2] - tail[-1][2]) for p in tail)
    c = [z for z in kt["t2"]["cars"].get(pts[0][0], []) if z[0] == e["car"]]
    if c:
        bx1, by1, bx2, by2 = [z * kt["scale"] for z in c[0][1:5]]
        dx = max(bx1 - pts[0][1], 0, pts[0][1] - bx2); dy = max(by1 - pts[0][2], 0, pts[0][2] - by2)
        d_rel = np.hypot(dx, dy) / np.hypot(bx2 - bx1, by2 - by1)
    else:
        d_rel = 0.5
    qr = V2["quiet_r"]
    quiet = int(((np.hypot(sp[:, 1] - x, sp[:, 2] - y) <= qr) & (np.abs(sp[:, 0] - h["f_settle"]) > 2 * fps)).sum()) if len(sp) else 0
    on_road = road[min(int(y), road.shape[0] - 1), min(int(x), road.shape[1] - 1)] > 0
    cues = {"length": min(1, len(pts) / 10), "still": 1 - min(1, move / KM["settle_px"]), "near_car": 1 - min(1, d_rel / 0.5),
            "quiet_spot": 1 / (1 + quiet), "on_road": float(on_road), "stays": min(1, (pts[-1][0] - h["f_settle"]) / (2 * fps)),
            "support": min(1, len(e["hits"]) / 3)}
    return float(np.mean(list(cues.values()))), cues

def throw_events(v, live=False):
    # all Kalman events of a video (same car within 2 s = one event) with their confidence; kept = score >= frozen threshold
    kt = kalman_tracks(v, KM["live_warmup_s"] if live else KM["clip_warmup_s"]); fps = kt["fps"]
    hits = sorted([h for h in (throw_track(tr, kt) for tr in kt["tracks"]) if h], key=lambda h: h["f_settle"])
    events = []
    for h in hits:
        e = next((e for e in events if e["car"] == h["car"] and h["f_settle"] - e["hits"][-1]["f_settle"] <= 2 * fps), None)
        (e["hits"].append(h) if e else events.append({"car": h["car"], "hits": [h]}))
    cap = cv2.VideoCapture(path_of(v)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * kt["scale"]); cap.release()
    sp, road = settle_points(kt), road_mask(kt, (H + 1, KM["width"] + 1))
    out = []
    for e in events:
        sc, cues = event_score(e, kt, sp, road)
        h = e["hits"][0]
        out.append({"t": round(h["f_settle"] / fps, 2), "car": e["car"], "score": round(sc, 3), "kept": sc >= V2["threshold"],
                    "f_settle": h["f_settle"], "xy": h["xy"], "pts": h["pts"], "cues": cues})
    return out, kt
