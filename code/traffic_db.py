
"""Smart Traffic database (SQLite). Usage: import traffic_db as tdb; con = tdb.connect(path)"""
import sqlite3, json, datetime

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS cameras (
    camera_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL UNIQUE,
    location   TEXT,
    fixed      INTEGER NOT NULL DEFAULT 1,
    fps        REAL,
    created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id   INTEGER NOT NULL REFERENCES cameras(camera_id),
    video       TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    config_json TEXT,
    notes       TEXT);
CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    plate          TEXT NOT NULL UNIQUE,
    country        TEXT NOT NULL DEFAULT 'unknown',
    country_source TEXT NOT NULL DEFAULT 'none' CHECK (country_source IN ('text', 'format', 'none')),
    first_seen     TEXT NOT NULL,
    last_seen      TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS violations (
    violation_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        INTEGER NOT NULL REFERENCES runs(run_id),
    vehicle_id    INTEGER REFERENCES vehicles(vehicle_id),
    plate         TEXT,
    type          TEXT NOT NULL DEFAULT 'littering',
    t_video       REAL NOT NULL,
    occurred_at   TEXT,
    score         REAL,
    car_track     INTEGER,
    evidence_img  TEXT,
    evidence_clip TEXT,
    status        TEXT NOT NULL DEFAULT 'pending_review' CHECK (status IN ('pending_review', 'confirmed', 'rejected')),
    reviewed_by   TEXT,
    reviewed_at   TEXT,
    review_note   TEXT,
    created_at    TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS road_issues (
    issue_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       INTEGER NOT NULL REFERENCES runs(run_id),
    type         TEXT NOT NULL DEFAULT 'pothole',
    t_video      REAL NOT NULL,
    occurred_at  TEXT,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    score        REAL,
    evidence_img TEXT,
    status       TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'fixed', 'rejected')),
    created_at   TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ix_viol_status  ON violations(status);
CREATE INDEX IF NOT EXISTS ix_viol_vehicle ON violations(vehicle_id);
CREATE INDEX IF NOT EXISTS ix_road_run     ON road_issues(run_id);
"""
SOURCE_RANK = {"text": 2, "format": 1, "none": 0}

def now():
    return datetime.datetime.now().isoformat(timespec="seconds")

def connect(path):
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con

def add_camera(con, name, location=None, fixed=True, fps=None):
    con.execute("INSERT OR IGNORE INTO cameras(name, location, fixed, fps, created_at) VALUES (?,?,?,?,?)",
                (name, location, int(fixed), fps, now()))
    con.commit()
    return con.execute("SELECT camera_id FROM cameras WHERE name=?", (name,)).fetchone()[0]

def start_run(con, camera_id, video, config=None, notes=None):
    cur = con.execute("INSERT INTO runs(camera_id, video, started_at, config_json, notes) VALUES (?,?,?,?,?)",
                      (camera_id, video, now(), json.dumps(config, default=str) if config is not None else None, notes))
    con.commit()
    return cur.lastrowid

def finish_run(con, run_id):
    con.execute("UPDATE runs SET finished_at=? WHERE run_id=?", (now(), run_id)); con.commit()

def upsert_vehicle(con, plate, country="unknown", country_source="none", seen_at=None):
    # one row per plate; keeps the country from the strongest source seen so far (text > format > none)
    seen_at = seen_at or now()
    row = con.execute("SELECT vehicle_id, country_source FROM vehicles WHERE plate=?", (plate,)).fetchone()
    if row is None:
        cur = con.execute("INSERT INTO vehicles(plate, country, country_source, first_seen, last_seen) VALUES (?,?,?,?,?)",
                          (plate, country, country_source, seen_at, seen_at))
        con.commit(); return cur.lastrowid
    if SOURCE_RANK[country_source] > SOURCE_RANK[row["country_source"]]:
        con.execute("UPDATE vehicles SET country=?, country_source=? WHERE vehicle_id=?", (country, country_source, row["vehicle_id"]))
    con.execute("UPDATE vehicles SET last_seen=? WHERE vehicle_id=?", (seen_at, row["vehicle_id"]))
    con.commit()
    return row["vehicle_id"]

def add_violation(con, run_id, t_video, plate=None, country="unknown", country_source="none", score=None,
                  car_track=None, evidence_img=None, evidence_clip=None, occurred_at=None, vtype="littering"):
    # always stored as pending_review; a violation without a readable plate is kept (vehicle_id NULL)
    vid = upsert_vehicle(con, plate, country, country_source, occurred_at) if plate else None
    cur = con.execute("""INSERT INTO violations(run_id, vehicle_id, plate, type, t_video, occurred_at, score, car_track,
                         evidence_img, evidence_clip, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                      (run_id, vid, plate, vtype, t_video, occurred_at, score, car_track, evidence_img, evidence_clip, now()))
    con.commit()
    return cur.lastrowid

def review_violation(con, violation_id, status, reviewer, note=None):
    assert status in ("confirmed", "rejected"), "status must be confirmed or rejected"
    con.execute("UPDATE violations SET status=?, reviewed_by=?, reviewed_at=?, review_note=? WHERE violation_id=?",
                (status, reviewer, now(), note, violation_id))
    con.commit()

def add_road_issue(con, run_id, t_video, box, score=None, evidence_img=None, occurred_at=None, itype="pothole"):
    x1, y1, x2, y2 = map(float, box)
    cur = con.execute("""INSERT INTO road_issues(run_id, type, t_video, occurred_at, x1, y1, x2, y2, score, evidence_img, created_at)
                         VALUES (?,?,?,?,?,?,?,?,?,?,?)""", (run_id, itype, t_video, occurred_at, x1, y1, x2, y2, score, evidence_img, now()))
    con.commit()
    return cur.lastrowid

def summary(con):
    q = lambda s: con.execute(s).fetchone()[0]
    return {"cameras": q("SELECT COUNT(*) FROM cameras"), "runs": q("SELECT COUNT(*) FROM runs"),
            "vehicles": q("SELECT COUNT(*) FROM vehicles"), "violations": q("SELECT COUNT(*) FROM violations"),
            "pending_review": q("SELECT COUNT(*) FROM violations WHERE status='pending_review'"),
            "road_issues": q("SELECT COUNT(*) FROM road_issues")}
