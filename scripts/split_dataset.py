"""
split_dataset.py
------------------
يقسم الداتا المنظّمة (processed) إلى Train / Val / Test
بشكل جاهز مباشرة لتدريب YOLO (Ultralytics).

ملاحظة مهمة:
- هاد السكربت بيتوقع إنه فيه labels موجودة فعلاً (بعد ما تخلص مرحلة الـ Annotation)
- إذا الـ labels لسا فاضية (زي حالتنا الحالية)، بس بدك تجرب الهيكلية،
  فيه خيار copy_labels_if_missing=False يخليه يقسم الصور بس بدون لبيلز.

الاستخدام على Google Colab:
---------------------------
from google.colab import drive
drive.mount('/content/drive')

import sys
sys.path.append('/content/drive/MyDrive/SmartTraffic_Project/scripts')
from split_dataset import split_dataset

split_dataset(
    dataset_name="cars",
    processed_root="/content/drive/MyDrive/SmartTraffic_Project/data/processed",
    splits_root="/content/drive/MyDrive/SmartTraffic_Project/data/splits",
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    seed=42,
)
"""

import os
import shutil
import random

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_dataset(
    dataset_name: str,
    processed_root: str,
    splits_root: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "النسب لازم تجمع 1.0"

    images_dir = os.path.join(processed_root, dataset_name, "images")
    labels_dir = os.path.join(processed_root, dataset_name, "labels")

    if not os.path.isdir(images_dir):
        print(f"❌ مجلد الصور غير موجود: {images_dir}")
        return

    image_files = sorted([
        f for f in os.listdir(images_dir)
        if os.path.splitext(f)[1].lower() in VALID_EXTENSIONS
    ])

    random.seed(seed)
    random.shuffle(image_files)

    n = len(image_files)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    split_map = {
        "train": image_files[:n_train],
        "val": image_files[n_train:n_train + n_val],
        "test": image_files[n_train + n_val:],
    }

    labels_exist = os.path.isdir(labels_dir) and len(os.listdir(labels_dir)) > 0

    for split_name, files in split_map.items():
        img_out = os.path.join(splits_root, dataset_name, split_name, "images")
        lbl_out = os.path.join(splits_root, dataset_name, split_name, "labels")
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        for fname in files:
            shutil.copy2(os.path.join(images_dir, fname), os.path.join(img_out, fname))

            if labels_exist:
                label_name = os.path.splitext(fname)[0] + ".txt"
                label_src = os.path.join(labels_dir, label_name)
                if os.path.exists(label_src):
                    shutil.copy2(label_src, os.path.join(lbl_out, label_name))

    print(f"✅ {dataset_name} — إجمالي {n} صورة:")
    print(f"   Train: {len(split_map['train'])}")
    print(f"   Val:   {len(split_map['val'])}")
    print(f"   Test:  {len(split_map['test'])}")
    if not labels_exist:
        print("   ⚠️  ملاحظة: ما في labels لسا (طبيعي إذا لسا ما خلصنا الـ Annotation)."
              " انسخت الصور بس، وبعد ما تخلص الـ annotation رجّع شغّل السكربت من جديد.")

    # كتابة ملف data.yaml أساسي جاهز لـ YOLO (لازم تعدّل عليه أسماء الكلاسات لاحقاً)
    yaml_path = os.path.join(splits_root, dataset_name, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"train: {os.path.join(splits_root, dataset_name, 'train', 'images')}\n")
        f.write(f"val: {os.path.join(splits_root, dataset_name, 'val', 'images')}\n")
        f.write(f"test: {os.path.join(splits_root, dataset_name, 'test', 'images')}\n")
        f.write("nc: 1  # TODO: عدّل عدد الكلاسات الصحيح\n")
        f.write(f"names: ['{dataset_name}']  # TODO: عدّل أسماء الكلاسات الصحيحة\n")

    print(f"📄 data.yaml (أساسي) انحفظ في: {yaml_path} — لازم تعدّل عليه لاحقاً حسب الكلاسات الفعلية")

    return split_map


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Split organized dataset into train/val/test")
    parser.add_argument("--name", required=True)
    parser.add_argument("--processed_root", required=True)
    parser.add_argument("--splits_root", required=True)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_dataset(
        args.name, args.processed_root, args.splits_root,
        args.train_ratio, args.val_ratio, args.test_ratio, args.seed,
    )
