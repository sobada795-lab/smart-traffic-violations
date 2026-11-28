"""
inspect_dataset.py
-------------------
يفحص مجلدات الداتا الخام (raw) قبل أي تنظيم، ويطلع تقرير يوضح:
- عدد الصور بكل مجلد
- الامتدادات المستخدمة (jpg/png/...)
- الصور التالفة (ما يقدر يفتحها PIL)
- الصور المكررة (بناءً على hash المحتوى)
- إحصائيات الدقة (resolution): min / max / avg width & height

الاستخدام على Google Colab:
---------------------------
from google.colab import drive
drive.mount('/content/drive')

import sys
sys.path.append('/content/drive/MyDrive/SmartTraffic_Project/scripts')
from inspect_dataset import inspect_all

datasets = {
    "cars":          "/content/drive/MyDrive/SmartTraffic_Project/data/raw/cars",
    "plates":        "/content/drive/MyDrive/SmartTraffic_Project/data/raw/plates",
    "ocr_synthetic": "/content/drive/MyDrive/SmartTraffic_Project/data/raw/ocr_synthetic",
    "trash":         "/content/drive/MyDrive/SmartTraffic_Project/data/raw/trash",
    "potholes":      "/content/drive/MyDrive/SmartTraffic_Project/data/raw/potholes",
}

report = inspect_all(datasets, save_path="/content/drive/MyDrive/SmartTraffic_Project/reports/inspection_report.json")
"""

import os
import json
import hashlib
from collections import defaultdict

try:
    from PIL import Image
except ImportError:
    raise ImportError("PIL is required. Install with: pip install pillow")

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _file_hash(filepath, block_size=65536):
    """يحسب md5 hash لمحتوى الملف عشان نكتشف التكرار."""
    hasher = hashlib.md5()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(block_size), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    except Exception:
        return None


def inspect_folder(folder_path, dataset_name):
    """يفحص مجلد واحد ويرجع dict فيه كل الإحصائيات."""
    result = {
        "dataset_name": dataset_name,
        "folder_path": folder_path,
        "total_files_found": 0,
        "valid_images": 0,
        "corrupted_images": [],
        "unsupported_extensions": defaultdict(int),
        "extension_counts": defaultdict(int),
        "duplicate_groups": [],
        "resolution_stats": {},
    }

    if not os.path.isdir(folder_path):
        result["error"] = f"المجلد غير موجود: {folder_path}"
        return result

    widths, heights = [], []
    hash_map = defaultdict(list)

    # نمشي بكل المجلدات الفرعية أيضاً (احتياط لو فيه تصنيف داخلي)
    for root, _, files in os.walk(folder_path):
        for fname in files:
            fpath = os.path.join(root, fname)
            ext = os.path.splitext(fname)[1].lower()
            result["total_files_found"] += 1

            if ext not in VALID_EXTENSIONS:
                result["unsupported_extensions"][ext] += 1
                continue

            result["extension_counts"][ext] += 1

            # فحص إذا الصورة صالحة
            try:
                with Image.open(fpath) as img:
                    img.verify()
                with Image.open(fpath) as img:
                    w, h = img.size
                    widths.append(w)
                    heights.append(h)
                result["valid_images"] += 1

                # حساب hash للتحقق من التكرار
                fhash = _file_hash(fpath)
                if fhash:
                    hash_map[fhash].append(fpath)

            except Exception as e:
                result["corrupted_images"].append({"path": fpath, "error": str(e)})

    # تجميع المكررات
    for fhash, paths in hash_map.items():
        if len(paths) > 1:
            result["duplicate_groups"].append(paths)

    if widths and heights:
        result["resolution_stats"] = {
            "min_width": min(widths),
            "max_width": max(widths),
            "avg_width": round(sum(widths) / len(widths), 1),
            "min_height": min(heights),
            "max_height": max(heights),
            "avg_height": round(sum(heights) / len(heights), 1),
        }

    # تحويل defaultdict لـ dict عادي عشان JSON
    result["unsupported_extensions"] = dict(result["unsupported_extensions"])
    result["extension_counts"] = dict(result["extension_counts"])

    return result


def inspect_all(datasets: dict, save_path: str = None):
    """
    datasets: dict بالشكل {"اسم_الداتاسيت": "مسار_المجلد"}
    save_path: إذا انحدد، بيحفظ التقرير الكامل كـ JSON
    """
    full_report = {}
    print("=" * 70)
    print("📊 تقرير فحص الداتا")
    print("=" * 70)

    for name, path in datasets.items():
        print(f"\n🔍 يفحص: {name} ...")
        r = inspect_folder(path, name)
        full_report[name] = r

        if "error" in r:
            print(f"   ❌ {r['error']}")
            continue

        print(f"   عدد الملفات الكلي:      {r['total_files_found']}")
        print(f"   صور صالحة:              {r['valid_images']}")
        print(f"   صور تالفة:              {len(r['corrupted_images'])}")
        print(f"   مجموعات مكررة:          {len(r['duplicate_groups'])}")
        print(f"   الامتدادات:             {r['extension_counts']}")
        if r["unsupported_extensions"]:
            print(f"   ⚠️  امتدادات غير مدعومة: {r['unsupported_extensions']}")
        if r["resolution_stats"]:
            rs = r["resolution_stats"]
            print(f"   الدقة (عرض):            min={rs['min_width']} max={rs['max_width']} avg={rs['avg_width']}")
            print(f"   الدقة (ارتفاع):          min={rs['min_height']} max={rs['max_height']} avg={rs['avg_height']}")

    total_valid = sum(r.get("valid_images", 0) for r in full_report.values())
    print("\n" + "=" * 70)
    print(f"✅ إجمالي الصور الصالحة عبر كل الداتاسيتس: {total_valid}")
    print("=" * 70)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(full_report, f, ensure_ascii=False, indent=2)
        print(f"\n💾 التقرير الكامل انحفظ في: {save_path}")

    return full_report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect raw dataset folders")
    parser.add_argument("--root", required=True, help="المجلد الأب اللي فيه كل الداتاسيتس الفرعية")
    parser.add_argument("--save", default=None, help="مسار حفظ التقرير كـ JSON")
    args = parser.parse_args()

    # يفترض إن كل مجلد فرعي داخل root هو داتاسيت مستقل
    datasets = {
        name: os.path.join(args.root, name)
        for name in os.listdir(args.root)
        if os.path.isdir(os.path.join(args.root, name))
    }
    inspect_all(datasets, save_path=args.save)
