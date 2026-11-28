
import cv2, numpy as np

PARAMS = dict(GAP=2, THR=25, MIN_AREA=80, MAX_AREA_FRAC=0.25, MAX_DIST_FRAC=0.15,
              MIN_LEN=4, MIN_NET_FRAC=0.25, MIN_STRAIGHT=0.6, MIN_DOWN_SHARE=0.2,
              MIN_SPEED=0.6, DUP_PIX=10, DUP_FRAC=0.0005, WIDTH=640)

def load_frames(path, width=640):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]
        frames.append(cv2.resize(f, (width, int(h * width / w))))
    cap.release()
    return frames, fps

def dedupe(frames, pix=10, frac=0.0005):
    keep, idx = [frames[0]], [0]
    prev = cv2.GaussianBlur(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY), (5, 5), 0)
    for i in range(1, len(frames)):
        g = cv2.GaussianBlur(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY), (5, 5), 0)
        changed = (cv2.absdiff(g, prev) > pix).mean()
        if changed >= frac:
            keep.append(frames[i]); idx.append(i)
        prev = g
    return keep, idx

def track_metrics(pts, H):
    xy = np.array([[p[1], p[2]] for p in pts])
    dx, dy = xy[-1] - xy[0]
    net = float(np.hypot(dx, dy))
    path = float(np.sum(np.hypot(*np.diff(xy, axis=0).T))) if len(xy) > 1 else 0.0
    return {"net": net, "net_frac": net / H, "straight": net / path if path > 0 else 0.0,
            "down_share": float(dy) / net if net > 0 else 0.0, "dx": float(dx), "dy": float(dy)}

def detect_throws(path, **kw):
    P = {**PARAMS, **kw}
    raw, fps = load_frames(path, P["WIDTH"])
    if len(raw) <= P["GAP"]:
        return {"fps": fps, "n": len(raw), "n_kept": len(raw), "H": 0, "tracks": [], "events": []}
    frames, idx = dedupe(raw, P["DUP_PIX"], P["DUP_FRAC"])
    H, W = frames[0].shape[:2]
    gray = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0) for f in frames]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    max_area, max_dist = P["MAX_AREA_FRAC"] * H * W, P["MAX_DIST_FRAC"] * W
    tracks, nid = [], 0
    for t in range(P["GAP"], len(frames)):
        d = cv2.absdiff(gray[t], gray[t - P["GAP"]])
        _, m = cv2.threshold(d, P["THR"], 255, cv2.THRESH_BINARY)
        m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), k, iterations=2)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in cnts:
            a = cv2.contourArea(c)
            if P["MIN_AREA"] <= a <= max_area:
                x, y, bw, bh = cv2.boundingRect(c)
                dets.append((x + bw / 2, y + bh / 2, a))
        active = [tr for tr in tracks if tr["last"] >= t - 2]
        pairs = []
        for tr in active:
            p = tr["pts"]
            gap = t - p[-1][0]
            if len(p) >= 2:
                vx = (p[-1][1] - p[-2][1]) / max(1, p[-1][0] - p[-2][0])
                vy = (p[-1][2] - p[-2][2]) / max(1, p[-1][0] - p[-2][0])
            else:
                vx = vy = 0.0
            px, py = p[-1][1] + vx * gap, p[-1][2] + vy * gap
            for i, (cx, cy, a) in enumerate(dets):
                dist = np.hypot(cx - px, cy - py)
                if dist < max_dist:
                    pairs.append((dist, i, tr["id"]))
        pairs.sort()
        by_id = {tr["id"]: tr for tr in tracks}; ud, ut = set(), set()
        for dist, i, tid in pairs:
            if i in ud or tid in ut: continue
            by_id[tid]["pts"].append((t, *dets[i])); by_id[tid]["last"] = t; ud.add(i); ut.add(tid)
        for i, det in enumerate(dets):
            if i not in ud:
                tracks.append({"id": nid, "pts": [(t, *det)], "last": t}); nid += 1
    out = []
    for tr in tracks:
        if len(tr["pts"]) < P["MIN_LEN"]: continue
        mt = track_metrics(tr["pts"], H)
        f0, f1 = idx[tr["pts"][0][0]], idx[tr["pts"][-1][0]]
        dur = max((f1 - f0) / fps, 1.0 / fps)
        speed = mt["net_frac"] / dur
        shape_ok = (mt["net_frac"] >= P["MIN_NET_FRAC"] and mt["straight"] >= P["MIN_STRAIGHT"]
                    and mt["down_share"] >= P["MIN_DOWN_SHARE"])
        ev = shape_ok and speed >= P["MIN_SPEED"]
        out.append({"id": tr["id"], "f0": f0, "f1": f1, "len": len(tr["pts"]), **mt,
                    "dur": dur, "speed": speed, "shape_ok": shape_ok, "event": ev,
                    "p0": (float(tr["pts"][0][1]), float(tr["pts"][0][2])),
                    "p1": (float(tr["pts"][-1][1]), float(tr["pts"][-1][2]))})
    return {"fps": fps, "n": len(raw), "n_kept": len(frames), "H": H, "W": W,
            "tracks": out, "events": [o for o in out if o["event"]]}
