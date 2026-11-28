"""
organize_dataset.py
---------------------
يأخذ الداتا الخام (raw dump) وينظمها بشكل موحّد جاهز للـ Annotation:
- ينسخ الصور (ما ينقلها، عشان نضل محتفظين بنسخة الـ raw الأصلية)
- يعيد تسميتها بشكل موحّد: <dataset>_000001.jpg, <dataset>_000002.jpg ...
- ينشئ مجلد labels/ فاضي جنب images/ جاهز لما نبدأ الـ Annotation
- يحفظ ملف mapping.csv فيه: الاسم الأصلي -> الاسم الجديد (مهم جداً للرجوع لاحقاً)

الاستخدام على Google Colab:
---------------------------
from google.colab import drive
drive.mount('/content/drive')

import sys
sys.path.append('/content/drive/MyDrive/SmartTraffic_Project/scripts')
from organize_dataset import organize_dataset

organize_dataset(
    dataset_name="cars",
    raw_folder="/content/drive/MyDrive/SmartTraffic_Project/data/raw/cars",
    processed_root="/content/drive/MyDrive/SmartTraffic_Project/data/processed",
)

# كرر نفس الشي لباقي الداتاسيتس: plates, trash, potholes, ocr_synthetic
"""

import os
import csv
import shutil

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def organize_dataset(dataset_name: str, raw_folder: str, processed_root: str, start_index: int = 1):
    """
    dataset_name: اسم الداتاسيت (cars, plates, trash, potholes, ocr_synthetic)
    raw_folder: مسار الداتا الخام
    processed_root: المسار الأب لمجلد processed/
    start_index: رقم البداية للترقيم (افتراضياً 1)
    """
    if not os.path.isdir(raw_folder):
        print(f"❌ المجلد غير موجود: {raw_folder}")
        return

    images_out = os.path.join(processed_root, dataset_name, "images")
    labels_out = os.path.join(processed_root, dataset_name, "labels")
    os.makedirs(images_out, exist_ok=True)
    os.makedirs(labels_out, exist_ok=True)

    mapping_path = os.path.join(processed_root, dataset_name, "mapping.csv")

    # نجمع كل مسارات الصور الصالحة (نمشي بالمجلدات الفرعية أيضاً)
    all_files = []
    for root, _, files in os.walk(raw_folder):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in VALID_EXTENSIONS:
                all_files.append(os.path.join(root, fname))

    all_files.sort()  # ترتيب ثابت عشان يكون التنظيم قابل لإعادة الإنتاج

    print(f"📁 {dataset_name}: لقينا {len(all_files)} صورة صالحة، بدنا ننسخهم وننظمهم...")

    rows = []
    idx = start_index
    for src_path in all_files:
        ext = os.path.splitext(src_path)[1].lower()
        new_name = f"{dataset_name}_{idx:06d}{ext}"
        dst_path = os.path.join(images_out, new_name)

        shutil.copy2(src_path, dst_path)
        rows.append({"original_path": src_path, "new_name": new_name})
        idx += 1

    with open(mapping_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["original_path", "new_name"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ {dataset_name}: انسخت {len(rows)} صورة إلى {images_out}")
    print(f"📄 mapping.csv انحفظ في: {mapping_path}")
    print(f"📂 مجلد labels فاضي جاهز للـ annotation في: {labels_out}")

    return {
        "dataset_name": dataset_name,
        "count": len(rows),
        "images_out": images_out,
        "labels_out": labels_out,
        "mapping_path": mapping_path,
    }


def organize_all(datasets: dict, processed_root: str):
    """
    datasets: dict بالشكل {"اسم_الداتاسيت": "مسار_المجلد_الخام"}
    """
    summary = {}
    for name, raw_path in datasets.items():
        print("\n" + "=" * 60)
        summary[name] = organize_dataset(name, raw_path, processed_root)
    print("\n" + "=" * 60)
    print("🎉 خلص تنظيم كل الداتاسيتس")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Organize raw dataset into standardized structure")
    parser.add_argument("--name", required=True, help="اسم الداتاسيت")
    parser.add_argument("--raw", required=True, help="مسار الداتا الخام")
    parser.add_argument("--processed_root", required=True, help="المسار الأب لمجلد processed/")
    args = parser.parse_args()

    organize_dataset(args.name, args.raw, args.processed_root)
