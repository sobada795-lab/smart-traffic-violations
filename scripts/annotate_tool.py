"""
annotate_tool.py
------------------
أداة تعليم Bounding Boxes تفاعلية تشتغل بالكامل جوا خلية Colab،
بدون أي أداة خارجية (بدون Roboflow / CVAT).

كيف تشتغل:
- بترسم صندوق بالماوس: اضغط بنقطة، اسحب، ارفع الإصبع/الماوس
- كل صورة ممكن يكون فيها أكتر من صندوق (مثلاً كذا لوحة بنفس الصورة)
- أزرار: Undo (يمسح آخر صندوق) / Clear (يمسح كل صناديق الصورة الحالية)
         Skip (يتخطى الصورة بدون حفظ) / Save & Next (يحفظ ويروح للي بعدها)
- بيحفظ تلقائيًا بصيغة YOLO (.txt) بنفس اسم الصورة
- بيتخطى تلقائيًا الصور يلي أصلاً معلّمة (فيها label file مش فاضي) —
  يعني تقدر توقف وترجع تكمل بأي وقت بدون ما تخسر شغلك

الاستخدام على Google Colab:
---------------------------
!pip install ipycanvas ipywidgets -q

import sys
sys.path.append(f"{ROOT}/scripts")
from annotate_tool import BBoxAnnotator

annotator = BBoxAnnotator(
    images_dir=f"{ROOT}/data/processed/plates/images",
    labels_dir=f"{ROOT}/data/processed/plates/labels",
    class_name="license_plate",
)
annotator.start()
"""

import os

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class BBoxAnnotator:
    def __init__(self, images_dir, labels_dir, class_name, canvas_width=800, canvas_height=600):
        try:
            from ipycanvas import MultiCanvas
            import ipywidgets as widgets
            from PIL import Image
            import numpy as np
        except ImportError:
            raise ImportError("شغّل هذا السطر أول: !pip install ipycanvas ipywidgets numpy -q")

        self._widgets = widgets
        self._Image = Image
        self._np = np

        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.class_name = class_name
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height

        os.makedirs(labels_dir, exist_ok=True)

        all_files = sorted([
            f for f in os.listdir(images_dir)
            if os.path.splitext(f)[1].lower() in VALID_EXTENSIONS
        ])

        # نتخطى الصور يلي أصلاً معلّمة (label file موجود وفيه محتوى)
        self.pending = []
        self.done_count = 0
        for f in all_files:
            label_path = os.path.join(labels_dir, os.path.splitext(f)[0] + ".txt")
            if os.path.exists(label_path) and os.path.getsize(label_path) > 0:
                self.done_count += 1
            else:
                self.pending.append(f)

        self.total_files = len(all_files)
        self.current_index = 0
        self.current_boxes = []  # [(x1, y1, x2, y2) بمقاييس الكانفس]
        self.drawing = False
        self.start_x = 0
        self.start_y = 0
        self.orig_w = 0
        self.orig_h = 0

        # MultiCanvas: طبقة 0 للصورة (ثابتة)، طبقة 1 للصناديق (بتتحدث بشكل متكرر)
        self.multi_canvas = MultiCanvas(2, width=canvas_width, height=canvas_height)
        self.bg_canvas = self.multi_canvas[0]
        self.box_canvas = self.multi_canvas[1]

        self.status_label = widgets.HTML()
        self.btn_undo = widgets.Button(description="↩️ Undo آخر صندوق")
        self.btn_clear = widgets.Button(description="🗑️ Clear كل الصناديق")
        self.btn_skip = widgets.Button(description="⏭️ Skip (بدون حفظ)")
        self.btn_save_next = widgets.Button(description="✅ Save & Next", button_style="success")

        self.btn_undo.on_click(self._on_undo)
        self.btn_clear.on_click(self._on_clear)
        self.btn_skip.on_click(self._on_skip)
        self.btn_save_next.on_click(self._on_save_next)

        self.box_canvas.on_mouse_down(self._on_mouse_down)
        self.box_canvas.on_mouse_move(self._on_mouse_move)
        self.box_canvas.on_mouse_up(self._on_mouse_up)

    def start(self):
        from IPython.display import display
        buttons = self._widgets.HBox([self.btn_undo, self.btn_clear, self.btn_skip, self.btn_save_next])
        display(self.status_label, self.multi_canvas, buttons)
        self._load_current_image()

    def _load_current_image(self):
        if self.current_index >= len(self.pending):
            self.status_label.value = (
                f"<h3>🎉 خلصت كل الصور المعلّقة! "
                f"({self.done_count + len(self.pending)}/{self.total_files} إجمالي)</h3>"
            )
            self.bg_canvas.clear()
            self.box_canvas.clear()
            return

        fname = self.pending[self.current_index]
        img_path = os.path.join(self.images_dir, fname)

        img = self._Image.open(img_path).convert("RGB")
        self.orig_w, self.orig_h = img.size
        img_resized = img.resize((self.canvas_width, self.canvas_height))

        # نحوّل الصورة لمصفوفة بيانات خام (numpy array) ونكتبها مباشرة
        # بالكانفس بـ put_image_data — هذا متزامن (synchronous) وما بيعتمد
        # على تحميل الصورة بالمتصفح، فبيضمن ظهورها فوراً بدون مشاكل توقيت
        img_array = self._np.array(img_resized)  # shape: (H, W, 3), dtype uint8

        self.bg_canvas.clear()
        self.bg_canvas.put_image_data(img_array, 0, 0)
        self.box_canvas.clear()
        self.current_boxes = []

        done_now = self.done_count + self.current_index
        self.status_label.value = (
            f"<b>الصورة:</b> {fname} &nbsp;|&nbsp; "
            f"<b>التقدم:</b> {done_now}/{self.total_files} &nbsp;|&nbsp; "
            f"<b>الكلاس:</b> {self.class_name}"
        )

    def _redraw_boxes(self):
        self.box_canvas.clear()
        self.box_canvas.stroke_style = "#00FF00"
        self.box_canvas.line_width = 3
        for (x1, y1, x2, y2) in self.current_boxes:
            self.box_canvas.stroke_rect(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))

    def _on_mouse_down(self, x, y):
        self.drawing = True
        self.start_x, self.start_y = x, y

    def _on_mouse_move(self, x, y):
        if not self.drawing:
            return
        self._redraw_boxes()
        self.box_canvas.stroke_style = "#FF0000"
        self.box_canvas.line_width = 2
        self.box_canvas.stroke_rect(
            min(self.start_x, x), min(self.start_y, y),
            abs(x - self.start_x), abs(y - self.start_y),
        )

    def _on_mouse_up(self, x, y):
        if not self.drawing:
            return
        self.drawing = False
        # نتجاهل صناديق صغيرة جداً (نقرة غير مقصودة)
        if abs(x - self.start_x) > 5 and abs(y - self.start_y) > 5:
            self.current_boxes.append((self.start_x, self.start_y, x, y))
        self._redraw_boxes()

    def _on_undo(self, _):
        if self.current_boxes:
            self.current_boxes.pop()
            self._redraw_boxes()

    def _on_clear(self, _):
        self.current_boxes = []
        self._redraw_boxes()

    def _on_skip(self, _):
        self.current_index += 1
        self._load_current_image()

    def _on_save_next(self, _):
        fname = self.pending[self.current_index]
        label_path = os.path.join(self.labels_dir, os.path.splitext(fname)[0] + ".txt")

        lines = []
        for (x1, y1, x2, y2) in self.current_boxes:
            cx = (min(x1, x2) + max(x1, x2)) / 2 / self.canvas_width
            cy = (min(y1, y2) + max(y1, y2)) / 2 / self.canvas_height
            bw = abs(x2 - x1) / self.canvas_width
            bh = abs(y2 - y1) / self.canvas_height
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        with open(label_path, "w") as f:
            f.write("\n".join(lines))

        self.current_index += 1
        self._load_current_image()
