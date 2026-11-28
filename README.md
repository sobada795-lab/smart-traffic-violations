# Smart Traffic Violations

An automatic system that turns street-camera video into **littering violations** (with the car's plate number and plate country) and **pothole reports**, stored in a database and confirmed by a human reviewer.

Built for Jordanian streets as a proof of concept on Google Colab, aimed at traffic departments and municipalities.

Author: **Obada Sabbah**

---

## What it produces

| Output | Contents |
|---|---|
| Littering violation | plate number, plate country, time, camera, evidence image, 6-second evidence clip |
| Pothole | position in the frame, camera location, evidence image |

Every violation is stored as `pending_review`. It becomes final only after a reviewer marks it `confirmed` or `rejected`.

## How it works

```mermaid
flowchart TD
    A[Street camera video<br/>recorded or live] --> B[run_system.py<br/>fix the real fps]
    B --> C[Cars: YOLOv8s COCO + ByteTrack]
    B --> P[Potholes: YOLOv8n potholes_v2]
    C --> D[Plates: YOLOv8n plates_v2_r4]
    D --> E[Plate digits: PaddleOCR + Rule B<br/>5 of the 10 widest crops must agree]
    E --> F[Country: EasyOCR exact word<br/>else Jordanian number format]
    C --> G[Throw: MOG2 motion + Kalman tracking<br/>trajectory rules + confidence >= 0.6]
    F --> H[(SQLite database<br/>+ evidence)]
    G --> H
    P --> H
    H --> R{Human review}
    R -->|accept| OK[confirmed violation]
    R -->|reject| NO[rejected]
```

### Models and methods

| Task | Model / method | Notes |
|---|---|---|
| Cars | YOLOv8s (COCO, pretrained) + ByteTrack | classes car, bus, truck; one fixed id per car |
| Plate detection | YOLOv8n `plates_v2_r4` | trained in 5 semi-automatic annotation rounds; imgsz 1280 on every frame |
| Plate digits | PaddleOCR + Rule B + union rule | a read is accepted only if the 5 widest crops agree; otherwise the plate stays empty |
| Plate country | EasyOCR (Arabic + English) + Jordanian format | exact country word (100%), else 1-2 digits + 3-5 digits = Jordan |
| Throw moment | MOG2 background subtraction + Kalman tracking + 7-cue confidence score | object starts near a car, leaves it, and settles on the road; kept if score >= 0.6 |
| Potholes | YOLOv8n `potholes_v2` | one class; trained with 129 hard negative street frames, split by camera group |

## Results

All numbers are on data the system was not tuned on.

| Part | Result |
|---|---|
| Plate detection (locked, hand-labelled test set) | P 0.914 · R 0.876 · mAP50 0.943 |
| Plate reading | 0 wrong plates on all dev and test videos |
| Plate country | 35 / 37 Jordan, 2 unknown, 0 wrong |
| Potholes `potholes_v2` | P 0.825 · R 0.778 · mAP50 0.804 · 0 false sites on unseen street cameras |
| Throw moment (street test videos, 6 throws) | object found 2 / 6, full chain 1 / 6; false events reduced from 78 to 50 |

The throw moment is the hardest part: the thrown object is only 3-35 px at 8-12 fps. This is why no violation is issued without human review.

## Repository structure

```
notebooks/   research, training, integration, demo (01-10)
code/        frozen modules used by the running system
scripts/     helpers used by the data and training notebooks
docs/        technical document (Arabic), models per notebook, presentation
requirements.txt
```

| Notebook | Content |
|---|---|
| `01_plates` | plate detector (annotation rounds, locked test set), plate reading, country experiments |
| `02_trash` | trash-on-road detector (not part of the final system) |
| `03_cars` | trained car model `cars_v1` (replaced by COCO YOLOv8s) |
| `04_potholes` | pothole dataset, `potholes_v1`, street-camera check, `potholes_v2` |
| `05_tracking` | first tracking and plate-to-car linking design |
| `06_littering` | early throw-detection research (not part of the final system) |
| `07_violations` | street cameras: dev/test split, plate chain, country, throw detection, one-time test evaluation |
| `08_integration` | builds and checks `code/`, writes potholes and violations to the database |
| `09_demo` | runs the system, shows the database, reviews violations |
| `10_company_test` | one-cell run on a new video, from upload to accept / reject |

| Module | Content |
|---|---|
| `code/run_system.py` | one call per video: fps fix, potholes, violations, database |
| `code/violation_pipeline.py` | tracking, plate linking and reading, Kalman throw events, confidence score |
| `code/plate_reader.py` | Rule B, union rule, country |
| `code/traffic_db.py` | SQLite schema (`cameras`, `runs`, `vehicles`, `violations`, `road_issues`) and helpers |
| `code/motion_throw.py` | motion helper imported by notebook `07` |

Every code cell starts with a `#To ...` comment. Cells starting with `# #To` were run **once** (labelling, training, one-time evaluations) and are kept commented.

**Privacy:** the videos come from real streets, so this public version has no cell outputs (no camera frames) and real plate numbers in comments are masked (`5XXXXXX`). Videos, frames, models and the database stay private.

## Running it

Model weights, videos, datasets and the database are **not in this repository** (size). They live in Google Drive:

```
MyDrive/SmartTraffic_Project/
├── code/                      (this repo's code/)
├── models/plates_v2_r4/weights/best.pt
├── models/potholes_v2/weights/best.pt
├── test_videos/violation/     (videos, cache, frozen JSON configs)
├── ocr_video/                 (frozen plate threshold JSON)
└── db/smart_traffic.db
```

1. Open `notebooks/10_company_test.ipynb` (or `09_demo.ipynb`) in Google Colab with a **T4 GPU**.
2. Run cell 1 (install).
3. Set `VIDEO_NAME` in cell 2 and run it: the system runs, shows the potholes, then opens the review screen with **Accept / Reject / Skip** for each violation.
4. Run cell 3 before closing, so every decision is saved to Drive.

```python
out = rs.run(VIDEO, "cam_01", "location name", live=False)   # potholes + violations -> database
```

## Limitations and next steps

- The thrown object is very small on high street cameras; many motion events are false, so human review is required.
- Evaluated on a small number of videos.
- Next: use reviewer decisions as training data for the confidence score, cameras with higher resolution and fps, move from Colab to a server with live streams, a central database and a web review screen.
