"""
auto_label_cars.py
--------------------
يعمل Auto-Labeling لصور السيارات باستخدام موديل YOLO مدرّب مسبقًا (COCO).
موديل الـ COCO أصلاً بيعرف يكتشف كلاس "car"، فمنستخدمه مباشرة بدل ما نرسم
Bounding Boxes يدوي.

الناتج: ملف .txt لكل صورة بصيغة YOLO القياسية:
    class_id x_center y_center width height   (كل القيم normalized 0-1)

بما إنه عندنا كلاس واحد بس بمشروعنا (car)، رح نحفظه دائمًا كـ class_id = 0
بغض النظر عن رقم الكلاس الأصلي بـ COCO.

ملاحظة: الموديل ممكن يكتشف أكتر من سيارة بنفس الصورة — هذا طبيعي ومطلوب،
كل سيارة رح تاخد سطر خاص فيها بملف الـ label.

الاستخدام على Google Colab:
---------------------------
!pip install ultralytics -q

from google.colab import drive
drive.mount('/content/drive')

import sys
sys.path.append('/content/drive/MyDrive/SmartTraffic_Project/scripts')
from auto_label_cars import auto_label_cars

ROOT = "/content/drive/MyDrive/SmartTraffic_Project"

auto_label_cars(
    images_dir=f"{ROOT}/data/processed/cars/images",
    labels_dir=f"{ROOT}/data/processed/cars/labels",
    confidence_threshold=0.35,
)
"""

import os


# رقم كلاس "car" داخل COCO dataset (اللي مدرّب عليه YOLO الجاهز)
COCO_CAR_CLASS_ID = 2

# ممكن كمان تضيف truck (7) أو bus (5) إذا بدك تعتبرهم "سيارة" بمشروعك.
# افتراضياً هون مقتصرين على car فقط عشان الدقة.
COCO_TARGET_CLASSES = {COCO_CAR_CLASS_ID}

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def auto_label_cars(
    images_dir: str,
    labels_dir: str,
    confidence_threshold: float = 0.35,
    model_name: str = "yolov8n.pt",
):
    """
    images_dir: مجلد صور السيارات (بعد ما مرّت بسكربت organize_dataset.py)
    labels_dir: المجلد اللي رح نحفظ فيه ملفات .txt الناتجة
    confidence_threshold: أقل ثقة نقبلها للكشف (0.35 نقطة بداية معقولة)
    model_name: وزنات YOLO الجاهزة (yolov8n = الأخف والأسرع، مناسب لـ Colab المجاني)
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("شغّل هذا السطر أول: !pip install ultralytics -q")

    os.makedirs(labels_dir, exist_ok=True)

    print(f"🔄 يحمّل موديل YOLO ({model_name}) ...")
    model = YOLO(model_name)

    image_files = sorted([
        f for f in os.listdir(images_dir)
        if os.path.splitext(f)[1].lower() in VALID_EXTENSIONS
    ])

    print(f"📸 لقينا {len(image_files)} صورة بمجلد {images_dir}")
    print(f"🎯 عتبة الثقة (confidence): {confidence_threshold}")
    print("=" * 60)

    stats = {
        "total_images": len(image_files),
        "images_with_detections": 0,
        "images_without_detections": [],
        "total_boxes": 0,
    }

    for i, fname in enumerate(image_files, 1):
        img_path = os.path.join(images_dir, fname)
        results = model.predict(img_path, verbose=False, conf=confidence_threshold)

        yolo_lines = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls[0])
                if cls_id not in COCO_TARGET_CLASSES:
                    continue

                # الإحداثيات already normalized من ultralytics (xywhn)
                x_center, y_center, w, h = box.xywhn[0].tolist()
                yolo_lines.append(f"0 {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")

        label_name = os.path.splitext(fname)[0] + ".txt"
        label_path = os.path.join(labels_dir, label_name)

        with open(label_path, "w") as f:
            f.write("\n".join(yolo_lines))

        if yolo_lines:
            stats["images_with_detections"] += 1
            stats["total_boxes"] += len(yolo_lines)
        else:
            stats["images_without_detections"].append(fname)

        if i % 50 == 0 or i == len(image_files):
            print(f"   ... {i}/{len(image_files)} صورة معالجة")

    print("=" * 60)
    print("✅ خلص الـ Auto-Labeling")
    print(f"   صور فيها كشف ناجح: {stats['images_with_detections']} / {stats['total_images']}")
    print(f"   صور بدون أي كشف:   {len(stats['images_without_detections'])}")
    print(f"   إجمالي الـ Boxes:   {stats['total_boxes']}")

    if stats["images_without_detections"]:
        review_path = os.path.join(labels_dir, "_needs_manual_review.txt")
        with open(review_path, "w") as f:
            f.write("\n".join(stats["images_without_detections"]))
        print(f"\n⚠️  الصور يلي ما انكشف فيها أي سيارة محفوظة بـ: {review_path}")
        print("   راجعهم يدوياً — يمكن الصورة زاوية غريبة أو السيارة مش واضحة،")
        print("   أو ممكن فعلاً ما في سيارة بالصورة أصلاً.")

    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Auto-label car images using pretrained YOLO")
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--labels_dir", required=True)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--model", default="yolov8n.pt")
    args = parser.parse_args()

    auto_label_cars(args.images_dir, args.labels_dir, args.conf, args.model)
