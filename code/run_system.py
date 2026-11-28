
"""Run the whole system on one video. Usage: import run_system as rs; rs.setup(ROOT, con, pr, vp, tdb); rs.run(path, camera, location)"""
import os, json, subprocess
import numpy as np, cv2
from ultralytics import YOLO

ROOT = EVID = None; con = pr = vp = tdb = None; pm = None
POT_CFG = {"model": "potholes_v2", "imgsz": 640, "conf": 0.25, "step_s": 1.0, "dedup_iou": 0.3, "dedup_s": 2.0}
EXTRA = {}

def setup(root, connection, plate_reader, pipeline, dbmod):
    global ROOT, EVID, con, pr, vp, tdb, pm
    ROOT, con, pr, vp, tdb = root, connection, plate_reader, pipeline, dbmod
    EVID = f"{root}/db/evidence"
    for d in ["potholes", "violations", "videos"]:
        os.makedirs(f"{EVID}/{d}", exist_ok=True)
    pm = YOLO(f"{root}/models/potholes_v2/weights/best.pt")
    orig = vp.path_of
    vp.path_of = lambda v: EXTRA[v] if v in EXTRA else orig(v)      # lets the frozen pipeline open videos outside test_videos

def fix_fps(path):
    # .asf files can report a fake fps; re-encode frame-for-frame at the real fps (ffprobe frames / duration)
    cap = cv2.VideoCapture(path); cv_fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                                   "stream=nb_read_frames:format=duration", "-of", "json", path], capture_output=True, text=True).stdout)
    n = int(j["streams"][0]["nb_read_frames"]); real = round(n / float(j["format"]["duration"]), 3)
    if abs(cv_fps - real) / real <= 0.10:
        return path
    dst = f"{EVID}/videos/{os.path.splitext(os.path.basename(path))[0]}_fixed.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", path, "-vf", f"setpts=N/({real}*TB)", "-r", str(real), "-vsync", "cfr",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-an", dst], check=True)
    print(f"   fps fixed: opencv {cv_fps:.1f} -> real {real} fps")
    return dst

def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0

def run_potholes(v, path, cam):
    run = tdb.start_run(con, cam, v, config=POT_CFG, notes="potholes from video")
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    recent, k = [], 0
    for fi in range(0, n, max(1, int(POT_CFG["step_s"] * fps))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, f = cap.read()
        if not ok:
            break
        res = pm.predict(f, conf=POT_CFG["conf"], imgsz=POT_CFG["imgsz"], verbose=False)[0]
        for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
            if any(fi - f0 <= POT_CFG["dedup_s"] * fps and _iou(b, b0) >= POT_CFG["dedup_iou"] for f0, b0 in recent):
                continue
            recent.append((fi, b)); ev = f.copy(); x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(ev, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(ev, f"pothole {c:.2f}", (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            p = f"{EVID}/potholes/run{run}_{v}_t{fi / fps:.1f}_{k}.jpg"; cv2.imwrite(p, ev); k += 1
            tdb.add_road_issue(con, run, round(fi / fps, 2), b, score=round(float(c), 3), evidence_img=p, occurred_at=f"{v} +{fi / fps:.1f}s")
    cap.release(); tdb.finish_run(con, run)
    return run, k

def run_violations(v, path, cam, live=False):
    events, kt = vp.throw_events(v, live=live)
    vh = vp.build_vehicles_v2(v)
    run = tdb.start_run(con, cam, v, config=vp.V2, notes="violations (kalman v2 + score)")
    s = kt["scale"]; n = 0
    for e in [e for e in events if e["kept"]]:
        plate = vh["car_plate"].get(e["car"]); country, src = vh["car_country"].get(e["car"], ("unknown", "none"))
        cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_POS_FRAMES, e["f_settle"]); ok, f = cap.read(); cap.release()
        car = next((c for c in kt["t2"]["cars"].get(e["f_settle"], []) if c[0] == e["car"]), None)
        if car:
            x1, y1, x2, y2 = map(int, car[1:5])
            cv2.rectangle(f, (x1, y1), (x2, y2), (0, 255, 255), 3)
            cv2.putText(f, f"car {e['car']} {plate or 'no plate'} {country}", (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        P = np.array([(p[1] / s, p[2] / s) for p in e["pts"]], np.int32)
        cv2.polylines(f, [P], False, (0, 255, 0), 3); cv2.circle(f, tuple(P[-1]), 12, (0, 255, 0), 3)
        cv2.putText(f, f"score {e['score']:.2f}  t {e['t']:.1f}s  PENDING REVIEW", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        base = f"{EVID}/violations/run{run}_{v}_t{e['t']:.2f}_car{e['car']}"
        cv2.imwrite(base + ".jpg", f)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, e['t'] - 3.0):.2f}", "-i", path, "-t", "6", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "23", "-an", base + ".mp4"], capture_output=True)
        tdb.add_violation(con, run, e["t"], plate=plate, country=country, country_source=src, score=e["score"], car_track=int(e["car"]),
                          evidence_img=base + ".jpg", evidence_clip=base + ".mp4" if os.path.exists(base + ".mp4") else None,
                          occurred_at=f"{v} +{e['t']:.2f}s")
        n += 1
    tdb.finish_run(con, run)
    return run, len(events), n

def run(path, camera, location, live=False, potholes=True, violations=True, force=False):
    v = os.path.splitext(os.path.basename(path))[0]
    if os.path.dirname(os.path.abspath(path)) != os.path.abspath(vp.VDIR):
        v = f"x_{v}"; path = fix_fps(path); EXTRA[v] = path       # new video: own id + own cache, never mixed with test videos
    if not force and con.execute("SELECT 1 FROM runs WHERE video=?", (v,)).fetchone():
        print(f"{v} is already in the database - skipped (force=True to run again)"); return None
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
    cam = tdb.add_camera(con, camera, location=location, fps=fps)
    out = {"video": v}
    if potholes:
        out["pothole_run"], out["potholes"] = run_potholes(v, path, cam)
    if violations:
        out["violation_run"], out["events"], out["violations"] = run_violations(v, path, cam, live)
    print(f"{v}: potholes {out.get('potholes', '-')} | throw events {out.get('events', '-')} -> violations (pending_review) {out.get('violations', '-')}")
    return out
