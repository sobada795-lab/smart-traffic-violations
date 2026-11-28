
import os
ROOT = "/content/drive/MyDrive/SmartTraffic_Project"
P = f"{ROOT}/data/plates_v2"
VIDEOS = f"{ROOT}/test_videos"
MODELS = f"{ROOT}/models"

def iou(a, b):
    # IoU of two boxes in normalized xyxy format
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def read_gt(path):
    # YOLO txt (class cx cy w h) -> list of normalized xyxy boxes
    boxes = []
    if os.path.exists(path):
        for line in open(path).read().strip().splitlines():
            p = line.split()
            if len(p) >= 5:
                cx, cy, w, h = map(float, p[1:5]); boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return boxes
