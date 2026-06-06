"""
YOLOv8 Object Detector — Open Images V7 (600 classes) with tracking & accuracy filters.
"""

from ultralytics import YOLO
import cv2
import numpy as np
from collections import defaultdict, deque
import os
import time

# Best available models (first match wins)
MODEL_PRIORITY = [
    "yolov8m-oiv7.pt",   # 600 classes — best accuracy (use if downloaded)
    "yolov8s-oiv7.pt",   # 600 classes — faster
    "yolov8n-oiv7.pt",
    "yolov8s.pt",
]

# Short English names for on-screen labels (OpenCV cannot render Arabic)
DISPLAY_SHORT = {
    "mobile phone": "Phone", "cell phone": "Phone", "human face": "Face",
    "computer keyboard": "Keyboard", "computer mouse": "Mouse",
    "remote control": "Remote", "traffic light": "Traffic light",
    "stop sign": "Stop sign", "fire hydrant": "Hydrant",
    "dining table": "Table", "sofa bed": "Sofa", "armchair": "Chair",
    "motorcycle": "Motorcycle", "bicycle": "Bicycle", "wheelchair": "Wheelchair",
    "refrigerator": "Fridge", "microwave oven": "Microwave", "microwave": "Microwave",
}

# Only raise threshold for classes that cause frequent false positives
CLASS_MIN_CONF_STRICT = {
    "toothbrush": 0.45, "pen": 0.42, "pencil": 0.42, "marker": 0.42,
}

# Applied only in strict mode (not full coverage)
CONFUSION_PAIRS_STRICT = [
    ("toothbrush", "pen", 0.50),
    ("toothbrush", "marker", 0.50),
]

# Priority for blind-navigation (expanded for OIV7 + COCO names)
CRITICAL_OBJECTS = {
    "person", "man", "woman", "boy", "girl", "human face",
    "car", "truck", "bus", "van", "motorcycle", "bicycle", "scooter",
    "traffic light", "stop sign", "fire hydrant", "bench",
    "chair", "armchair", "stool", "couch", "bed", "dining table", "table",
    "door", "stairs", "step", "pole", "fence", "wall", "pillar",
    "toilet", "sink", "refrigerator", "oven", "microwave",
    "dog", "cat", "horse", "backpack", "suitcase", "wheelchair",
    "pothole", "obstacle", "barrier", "curb", "manhole",
}

# Arabic labels for speech (COCO + common Open Images V7)
LABEL_AR = {
    "person": "شخص", "man": "رجل", "woman": "امرأة", "boy": "ولد", "girl": "بنت",
    "human face": "وجه", "car": "سيارة", "truck": "شاحنة", "bus": "حافلة",
    "van": "فان", "motorcycle": "دراجة نارية", "bicycle": "دراجة",
    "scooter": "سكوتر", "traffic light": "إشارة مرور", "stop sign": "قف",
    "chair": "كرسي", "armchair": "كرسي", "stool": "مقعد", "couch": "أريكة",
    "bed": "سرير", "table": "طاولة", "dining table": "طاولة طعام",
    "door": "باب", "stairs": "درج", "step": "درجة",
    "bottle": "زجاجة", "cup": "كوب", "mug": "كوب", "bowl": "وعاء",
    "mobile phone": "جوال", "cell phone": "جوال", "laptop": "لابتوب",
    "book": "كتاب", "tv": "تلفاز", "television": "تلفاز",
    "backpack": "حقيبة ظهر", "handbag": "حقيبة يد", "suitcase": "حقيبة سفر",
    "dog": "كلب", "cat": "قطة", "knife": "سكين", "scissors": "مقص",
    "toothbrush": "فرشاة أسنان", "pen": "قلم", "pencil": "قلم",
    "refrigerator": "ثلاجة", "microwave": "ميكروويف", "oven": "فرن",
    "sink": "مغسلة", "toilet": "مرحاض", "wheelchair": "كرسي متحرك",
    "pole": "عمود", "fence": "سياج", "tree": "شجرة", "plant": "نبات",
    "glasses": "نظارات", "umbrella": "مظلة", "clock": "ساعة",
    "keyboard": "لوحة مفاتيح", "computer keyboard": "لوحة مفاتيح",
    "mouse": "فأرة", "computer mouse": "فأرة", "remote control": "ريموت",
    "banana": "موز", "apple": "تفاحة", "orange": "برتقالة",
    "pizza": "بيتزا", "sandwich": "ساندويتش", "cake": "كعكة",
}


class DetectionTrack:
    __slots__ = ("track_id", "label_history", "conf_history", "bbox_history", "last_seen")

    def __init__(self, track_id):
        self.track_id = track_id
        self.label_history = deque(maxlen=8)
        self.conf_history = deque(maxlen=8)
        self.bbox_history = deque(maxlen=8)
        self.last_seen = 0


class YOLODetector:
    def __init__(
        self,
        model=None,
        conf_threshold=0.30,
        iou_threshold=0.45,
        imgsz=832,
        use_clahe=True,
        detect_every=1,
        infer_width=960,
        coverage_mode=True,
        max_detections=100,
    ):
        print("\nInitializing Object Detector...")
        self.coverage_mode = coverage_mode
        self.conf_threshold = conf_threshold if coverage_mode else max(conf_threshold, 0.38)
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz if coverage_mode else min(imgsz, 640)
        self.use_clahe = use_clahe
        self.detect_every = 1 if coverage_mode else max(1, detect_every)
        self.infer_width = infer_width if coverage_mode else min(infer_width, 640)
        self.min_box_area_ratio = 0.00035 if coverage_mode else 0.001
        self.max_detections = max_detections if coverage_mode else min(max_detections, 30)
        self.apply_confusion_filter = not coverage_mode

        model_path, model_name = self._load_best_model(model)
        self.model = YOLO(model_path)
        self.model_name = model_name
        self.class_names = self.model.names
        self.num_classes = len(self.class_names)

        self.use_half = False
        try:
            import torch
            if torch.cuda.is_available():
                self.use_half = True
                print("  GPU detected — using half precision")
        except Exception:
            pass

        print(f"  Model: {model_name}")
        print(f"  Classes: {self.num_classes}")
        mode_txt = "full coverage" if coverage_mode else "fast"
        print(f"  Mode: {mode_txt} | imgsz={self.imgsz} | max_obj={self.max_detections}")
        print(f"  conf={self.conf_threshold} | detect every {self.detect_every} frame(s)")

        self.tracks = {}
        self.next_track_id = 0
        self.frame_index = 0
        self.track_max_age = 6
        self.inference_times = deque(maxlen=30)
        self._frame_count = 0
        self._last_detections = []

        print("Object detector ready.\n")

    def _resolve_path(self, model):
        if model and os.path.exists(model):
            return model
        base = os.path.dirname(os.path.abspath(__file__))
        for candidate in [
            os.path.join(base, model) if model else None,
            os.path.join(base, "..", model) if model else None,
            os.path.join(base, "..", "..", model) if model else None,
        ]:
            if candidate and os.path.exists(candidate):
                return candidate
        return model

    def _load_best_model(self, preferred):
        if preferred:
            path = self._resolve_path(preferred)
            if path and (os.path.exists(path) or str(path).endswith(".pt")):
                return path, os.path.basename(str(path))

        for name in MODEL_PRIORITY:
            path = self._resolve_path(name)
            if path and os.path.exists(path):
                return path, name

        name = MODEL_PRIORITY[0]
        print(f"  Model file not local — will download {name} on first run...")
        return name, name

    def _preprocess_frame(self, frame):
        if not self.use_clahe:
            return frame
        mean_brightness = np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if mean_brightness > 90:
            return frame
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    def _class_min_confidence(self, label):
        if self.coverage_mode:
            return CLASS_MIN_CONF_STRICT.get(label.lower(), self.conf_threshold)
        return CLASS_MIN_CONF_STRICT.get(
            label.lower(), max(self.conf_threshold, 0.38)
        )

    @staticmethod
    def _iou(box_a, box_b):
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b
        ax2, ay2 = ax + aw, ay + ah
        bx2, by2 = bx + bw, by + bh
        inter_x1 = max(ax, bx)
        inter_y1 = max(ay, by)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    def _passes_confusion_filter(self, label, confidence, present_labels):
        if not self.apply_confusion_filter:
            return True
        label_l = label.lower()
        for a, b, min_conf in CONFUSION_PAIRS_STRICT:
            if label_l == a and b in present_labels and confidence < min_conf:
                return False
            if label_l == b and a in present_labels and confidence < min_conf:
                return False
        return True

    def _aspect_ratio_sane(self, label, w, h):
        if h <= 0 or w <= 0:
            return False
        ratio = w / h
        label_l = label.lower()
        if label_l in ("person", "man", "woman", "boy", "girl"):
            return 0.25 < ratio < 1.8
        if label_l in ("bottle", "cup", "mug", "pen", "toothbrush", "pencil"):
            return 0.15 < ratio < 3.5
        if label_l in ("car", "truck", "bus", "van"):
            return 0.5 < ratio < 4.0
        return 0.1 < ratio < 10.0

    def _merge_duplicate_boxes(self, raw):
        """Remove only near-identical boxes (same class, high IoU)."""
        if len(raw) < 2:
            return raw
        raw.sort(key=lambda d: -d["confidence"])
        iou_cut = 0.72 if self.coverage_mode else 0.55
        kept = []
        for det in raw:
            duplicate = False
            for k in kept:
                if det["label"].lower() == k["label"].lower():
                    if self._iou(det["rect"], k["rect"]) > iou_cut:
                        duplicate = True
                        break
            if not duplicate:
                kept.append(det)
        return kept

    def _match_tracks(self, detections):
        self.frame_index += 1
        matched = {}
        used_tracks = set()

        for det in detections:
            best_tid, best_iou = None, 0.35
            for tid, track in self.tracks.items():
                if tid in used_tracks or not track.bbox_history:
                    continue
                last_bbox = track.bbox_history[-1]
                iou = self._iou(det["rect"], last_bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is not None:
                track = self.tracks[best_tid]
                used_tracks.add(best_tid)
            else:
                best_tid = self.next_track_id
                self.next_track_id += 1
                track = DetectionTrack(best_tid)
                self.tracks[best_tid] = track

            track.label_history.append(det["label"])
            track.conf_history.append(det["confidence"])
            track.bbox_history.append(det["rect"])
            track.last_seen = self.frame_index

            labels = list(track.label_history)
            stable_label = max(set(labels), key=labels.count)
            if labels.count(stable_label) < max(2, len(labels) // 2):
                stable_label = det["label"]

            stable_conf = float(np.mean(track.conf_history))
            matched[best_tid] = {**det, "label": stable_label, "confidence": stable_conf, "track_id": best_tid}

        stale = [
            tid for tid, t in self.tracks.items()
            if self.frame_index - t.last_seen > self.track_max_age
        ]
        for tid in stale:
            del self.tracks[tid]

        return list(matched.values())

    def estimate_distance(self, bbox, label, frame_shape):
        x, y, w, h = bbox
        frame_h, frame_w = frame_shape[:2]
        relative_height = h / frame_h
        relative_area = (w * h) / (frame_w * frame_h)

        typical_heights = {
            "person": 0.65, "man": 0.65, "woman": 0.65, "human face": 0.25,
            "car": 0.42, "truck": 0.50, "bus": 0.55, "bicycle": 0.48,
            "motorcycle": 0.48, "chair": 0.28, "armchair": 0.30, "stool": 0.22,
            "couch": 0.32, "door": 0.55, "stairs": 0.45, "step": 0.15,
            "bottle": 0.18, "cup": 0.14, "mug": 0.14, "mobile phone": 0.10,
            "laptop": 0.28, "book": 0.16, "dog": 0.30, "cat": 0.20,
            "backpack": 0.35, "pole": 0.50, "tree": 0.60,
        }

        expected = typical_heights.get(label.lower(), 0.30)
        size_factor = relative_height / max(expected, 0.05)

        if size_factor > 0.90 or relative_area > 0.20:
            return "CLOSE"
        if size_factor > 0.40 or relative_area > 0.07:
            return "MEDIUM"
        return "FAR"

    def get_position_zone(self, center_x, frame_width):
        if center_x < frame_width * 0.33:
            return "LEFT"
        if center_x < frame_width * 0.67:
            return "CENTER"
        return "RIGHT"

    def get_display_label(self, label):
        """English label for OpenCV overlay (Arabic shows as ????)."""
        key = label.lower().strip()
        if key in DISPLAY_SHORT:
            return DISPLAY_SHORT[key]
        text = label.replace("_", " ").title()
        return text[:22] + ".." if len(text) > 24 else text

    def detect(self, frame, force=False):
        self._frame_count += 1
        if (
            not force
            and self._last_detections
            and self._frame_count % self.detect_every != 0
        ):
            return self._last_detections

        t0 = time.time()
        orig_h, orig_w = frame.shape[:2]
        scale_back = 1.0
        infer_frame = frame

        max_w = self.infer_width
        if self.coverage_mode:
            max_w = max(self.infer_width, 960)

        if orig_w > max_w:
            scale_back = orig_w / max_w
            infer_h = int(orig_h / scale_back)
            infer_frame = cv2.resize(frame, (max_w, infer_h))

        processed = self._preprocess_frame(infer_frame)

        results = self.model(
            processed,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
            imgsz=self.imgsz,
            max_det=self.max_detections,
            agnostic_nms=self.coverage_mode,
            half=self.use_half,
        )[0]

        self.inference_times.append(time.time() - t0)
        frame_area = infer_frame.shape[0] * infer_frame.shape[1]
        raw = []

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x, y = int(x1 * scale_back), int(y1 * scale_back)
            w, h = int((x2 - x1) * scale_back), int((y2 - y1) * scale_back)

            if w * h < orig_h * orig_w * self.min_box_area_ratio:
                continue

            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            label = self.class_names[class_id]

            if confidence < self._class_min_confidence(label):
                continue
            if not self.coverage_mode and not self._aspect_ratio_sane(label, w, h):
                continue

            raw.append({"label": label, "confidence": confidence, "rect": (x, y, w, h)})

        present = {d["label"].lower() for d in raw}
        raw = [d for d in raw if self._passes_confusion_filter(d["label"], d["confidence"], present)]
        raw = self._merge_duplicate_boxes(raw)
        tracked = self._match_tracks(raw)

        detections = []
        for det in tracked:
            x, y, w, h = det["rect"]
            center_x = x + w // 2
            center_y = y + h // 2
            label = det["label"]
            distance = self.estimate_distance((x, y, w, h), label, frame.shape)
            zone = self.get_position_zone(center_x, frame.shape[1])

            detections.append({
                "label": label,
                "confidence": det["confidence"],
                "rect": (x, y, w, h),
                "center": (center_x, center_y),
                "distance": distance,
                "zone": zone,
                "is_critical": label.lower() in CRITICAL_OBJECTS,
                "track_id": det.get("track_id"),
            })

        detections.sort(key=lambda d: (
            not d["is_critical"],
            d["distance"] != "CLOSE",
            -d["confidence"],
        ))
        self._last_detections = detections
        return detections

    def get_arabic_label(self, label):
        return LABEL_AR.get(label.lower(), label)

    def get_warning_message(self, detection):
        label = detection["label"]
        distance = detection["distance"]
        zone = detection["zone"]
        zone_ar = {"LEFT": "اليسار", "CENTER": "الوسط", "RIGHT": "اليمين"}
        label_display = self.get_arabic_label(label)

        if detection["is_critical"] and distance == "CLOSE":
            if zone == "CENTER":
                return f"خطر! {label_display} مباشرة أمامك"
            return f"انتبه! {label_display} على {zone_ar[zone]}"
        if distance == "CLOSE":
            return f"{label_display} قريب — {zone_ar[zone]}"
        if distance == "MEDIUM":
            return f"{label_display} على بُعد متوسط"
        return f"{label_display} بعيد"

    def get_stats(self):
        avg_ms = (sum(self.inference_times) / len(self.inference_times) * 1000) if self.inference_times else 0
        return {
            "model": self.model_name,
            "classes": self.num_classes,
            "avg_inference_ms": round(avg_ms, 1),
            "active_tracks": len(self.tracks),
        }


def main():
    print("Enhanced YOLO Detector Test — press Q to quit, +/- for confidence")
    detector = YOLODetector()
    print(detector.get_stats())

    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        dets = detector.detect(frame)
        for det in dets:
            x, y, w, h = det["rect"]
            color = (0, 0, 255) if det["is_critical"] and det["distance"] == "CLOSE" else (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            txt = f"{det['label']} {det['confidence']:.0%}"
            cv2.putText(frame, txt, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        stats = detector.get_stats()
        cv2.putText(frame, f"{stats['model']} | {stats['classes']} cls | {stats['avg_inference_ms']}ms",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("SeeAssist Detection", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("+"):
            detector.conf_threshold = min(0.85, detector.conf_threshold + 0.03)
        elif k == ord("-"):
            detector.conf_threshold = max(0.15, detector.conf_threshold - 0.03)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
