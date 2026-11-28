"""
train_yolo.py
---------------
يدرّب نموذج YOLO باستخدام Transfer Learning (يبلش من وزنات مدرّبة مسبقًا
على COCO بدل الصفر) — مصمم يكون reusable لأي داتاسيت بالمشروع
(cars, plates, trash, potholes).

الاستخدام على Google Colab:
---------------------------
import sys
sys.path.append(f"{ROOT}/scripts")
from train_yolo import train_model

results = train_model(
    data_yaml=f"{ROOT}/data/splits/cars/data.yaml",
    project_dir=f"{ROOT}/models",
    run_name="cars_v1",
    epochs=50,
    imgsz=640,
    batch=16,
)
"""

import os


def train_model(
    data_yaml: str,
    project_dir: str,
    run_name: str,
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    base_model: str = "yolov8n.pt",
    patience: int = 15,
):
    """
    data_yaml: مسار ملف data.yaml (من مخرجات split_dataset.py)
    project_dir: المجلد اللي رح تنحفظ فيه نتائج كل التجارب (models/)
    run_name: اسم مميز لهاي التجربة (مثلاً "cars_v1") — بيصير اسم المجلد الفرعي
    epochs: عدد دورات التدريب. 50 نقطة بداية معقولة لداتا صغيرة مع Transfer Learning
    imgsz: حجم الصورة اللي يدخل عالنموذج (640 قياسي لـ YOLO)
    batch: حجم الـ batch — قلّلها لو طلع خطأ Out of Memory على الـ GPU
    base_model: وزنات البداية (yolov8n = الأخف والأسرع، مناسب لـ Colab المجاني)
    patience: يوقف التدريب مبكراً (Early Stopping) لو ما تحسّنت النتيجة لهيك عدد Epochs متتالية
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("شغّل: !pip install ultralytics -q")

    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"data.yaml مش موجود: {data_yaml}")

    print(f"🚀 يبلش تدريب: {run_name}")
    print(f"   📄 data.yaml: {data_yaml}")
    print(f"   🎯 Base model: {base_model} (Transfer Learning)")
    print(f"   🔁 Epochs: {epochs} | Batch: {batch} | Image size: {imgsz}")
    print("=" * 60)

    # تحميل الأوزان الجاهزة (مدرّبة على COCO) — هذا هو جوهر الـ Transfer Learning
    model = YOLO(base_model)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        project=project_dir,
        name=run_name,
        exist_ok=True,
    )

    best_weights = os.path.join(project_dir, run_name, "weights", "best.pt")

    print("=" * 60)
    print("✅ خلص التدريب")
    print(f"   أفضل وزنات محفوظة في: {best_weights}")
    print(f"   كل النتائج والرسومات (curves, confusion matrix..) في: {os.path.join(project_dir, run_name)}")

    return {
        "run_name": run_name,
        "best_weights": best_weights,
        "results_dir": os.path.join(project_dir, run_name),
    }


def evaluate_model(weights_path: str, data_yaml: str):
    """
    يقيّم نموذج مدرّب على الـ Test set ويطبع المقاييس الأساسية
    (mAP50, mAP50-95, Precision, Recall).
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("شغّل: !pip install ultralytics -q")

    model = YOLO(weights_path)
    metrics = model.val(data=data_yaml, split="test")

    print("📊 نتائج التقييم على Test set:")
    print(f"   mAP50:    {metrics.box.map50:.3f}")
    print(f"   mAP50-95: {metrics.box.map:.3f}")
    print(f"   Precision: {metrics.box.mp:.3f}")
    print(f"   Recall:    {metrics.box.mr:.3f}")

    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train a YOLO model with transfer learning")
    parser.add_argument("--data_yaml", required=True)
    parser.add_argument("--project_dir", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--base_model", default="yolov8n.pt")
    args = parser.parse_args()

    train_model(
        args.data_yaml, args.project_dir, args.run_name,
        args.epochs, args.imgsz, args.batch, args.base_model,
    )
