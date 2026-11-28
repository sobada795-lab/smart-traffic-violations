"""
visualize_labels.py
---------------------
يرسم الـ Bounding Boxes (من ملفات .txt بصيغة YOLO) فوق نسخة من الصور،
عشان تتأكد بعينك إن الكشف/التعليم صح قبل ما تكمل بالمشروع.

مهم: هذا السكربت ما بيلمس الصور الأصلية إطلاقاً — بيحفظ نسخ جديدة
بمجلد منفصل (visualized/) وفيها البوكسز مرسومة.

الاستخدام على Google Colab:
---------------------------
import sys
sys.path.append(f"{ROOT}/scripts")
from visualize_labels import visualize_sample

visualize_sample(
    images_dir=f"{ROOT}/data/processed/cars/images",
    labels_dir=f"{ROOT}/data/processed/cars/labels",
    output_dir=f"{ROOT}/data/processed/cars/visualized",
    class_names=["car"],
    n_samples=15,   # كم صورة عشوائية بدك تعاين
)
"""

import os
import random

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    raise ImportError("شغّل: !pip install pillow -q")

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ألوان مختلفة لكل كلاس (لو أكتر من كلاس واحد لاحقاً)
BOX_COLORS = ["#00FF00", "#FF0000", "#00BFFF", "#FFD700", "#FF69B4"]


def draw_boxes_on_image(image_path, label_path, class_names, output_path):
    """يرسم البوكسز من ملف label واحد فوق صورة واحدة، ويحفظ النتيجة."""
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    if not os.path.exists(label_path):
        img.save(output_path)
        return 0

    with open(label_path, "r") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]

    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue
        cls_id, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:])

        # تحويل من normalized (0-1) لإحداثيات بيكسل فعلية
        x1 = (xc - bw / 2) * w
        y1 = (yc - bh / 2) * h
        x2 = (xc + bw / 2) * w
        y2 = (yc + bh / 2) * h

        color = BOX_COLORS[cls_id % len(BOX_COLORS)]
        label_text = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)

        draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
        draw.text((x1 + 4, max(0, y1 - 20)), label_text, fill=color)

    img.save(output_path)
    return len(lines)


def visualize_sample(images_dir, labels_dir, output_dir, class_names, n_samples=15, seed=42):
    """
    images_dir: مجلد الصور
    labels_dir: مجلد ملفات .txt
    output_dir: وين بدنا نحفظ النسخ المرسومة
    class_names: أسماء الكلاسات بترتيب أرقامها (مثلاً ["car"] لو كلاس 0 = car)
    n_samples: عدد الصور العشوائية يلي بدنا نعاينها
    """
    os.makedirs(output_dir, exist_ok=True)

    image_files = sorted([
        f for f in os.listdir(images_dir)
        if os.path.splitext(f)[1].lower() in VALID_EXTENSIONS
    ])

    random.seed(seed)
    sample = random.sample(image_files, min(n_samples, len(image_files)))

    print(f"🎨 يرسم البوكسز على {len(sample)} صورة عشوائية ...")

    total_boxes = 0
    for fname in sample:
        img_path = os.path.join(images_dir, fname)
        label_path = os.path.join(labels_dir, os.path.splitext(fname)[0] + ".txt")
        out_path = os.path.join(output_dir, fname)

        n_boxes = draw_boxes_on_image(img_path, label_path, class_names, out_path)
        total_boxes += n_boxes
        print(f"   {fname}: {n_boxes} box")

    print(f"\n✅ خلص! الصور المرسومة محفوظة في: {output_dir}")
    print(f"   افتح المجلد من Google Drive وشوفهم مباشرة كصور عادية.")
    print(f"   إجمالي البوكسز المرسومة: {total_boxes}")

    return output_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualize YOLO label boxes on images")
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--labels_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--classes", nargs="+", default=["object"])
    parser.add_argument("--n_samples", type=int, default=15)
    args = parser.parse_args()

    visualize_sample(args.images_dir, args.labels_dir, args.output_dir, args.classes, args.n_samples)
