# =========================================================================
#  SeeAssist — Smart Visual Assistance System
# =========================================================================

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")

import cv2
import pyttsx3
import threading
import time
from collections import deque
import queue
import numpy as np

from config import (
    CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS,
    PERFORMANCE_PROFILE, PROFILES,
    MAX_BOXES_DRAWN, MAX_SIDEBAR_ITEMS, SHOW_OBJECT_SIDEBAR, SHOW_STATS,
    SPEECH_RATE, SPEAK_INTERVAL_OBJECTS, SPEAK_INTERVAL_FACES,
    OCR_LOW_LIGHT_THRESHOLD,
)
from modules.yolo_detector import YOLODetector
from modules.text_reader import TextReader
from modules.face_recognizer import FaceRecognizer
from modules import ui_theme as ui


class SeeAssistApp:
    def __init__(self):
        print("\n" + "=" * 60)
        print("  SeeAssist — Smart Visual Assistance")
        print("=" * 60)

        profile = PROFILES.get(PERFORMANCE_PROFILE, PROFILES["balanced"])
        print(f"  Profile: {PERFORMANCE_PROFILE}")

        self.speech_queue = queue.Queue()
        self.speech_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self.speech_thread.start()
        self.last_announcement = {}
        self._last_detections_list = []

        self.speak("تهيئة نظام المساعدة البصرية")

        base_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(base_dir, "..", "models")
        encodings_path = os.path.join(models_dir, "face_encodings.pickle")

        print("\nLoading AI modules...")
        self.detector = YOLODetector(
            model=profile["yolo_model"],
            conf_threshold=profile["yolo_conf"],
            iou_threshold=0.45,
            imgsz=profile["yolo_imgsz"],
            infer_width=profile["yolo_infer_width"],
            coverage_mode=profile["yolo_coverage"],
            max_detections=profile["yolo_max_det"],
            detect_every=profile["yolo_detect_every"],
        )
        self.reader = TextReader()
        self.recognizer = FaceRecognizer(encodings_path=encodings_path)
        self.recognizer.temporal_frames_required = 1

        self.mode = "OBSTACLE"
        self.running = True
        self.flip_camera = False
        self.read_mode_start_time = 0.0
        self.ocr_result_text = None
        self.ocr_result_until = 0.0
        self.scan_anim_start = 0.0
        self.is_scanning = False

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.frame_times = deque(maxlen=10)
        self.fps_history = deque(maxlen=60)

        self.speak("النظام جاهز")
        print(f"  Objects model: {self.detector.model_name} ({self.detector.num_classes} classes)")
        print(f"  Faces enrolled: {', '.join(self.recognizer.get_enrolled_names()) or 'none'}")
        print("SeeAssist ready.\n")

    def _speech_worker(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", SPEECH_RATE)
        engine.setProperty("volume", 1.0)
        arabic_voice = None
        english_voice = None
        for voice in engine.getProperty("voices"):
            name = voice.name.lower()
            if "arabic" in name or "ar-" in name or "saudi" in name:
                arabic_voice = voice.id
            if "english" in name and english_voice is None:
                english_voice = voice.id
        if arabic_voice:
            engine.setProperty("voice", arabic_voice)
        elif english_voice:
            engine.setProperty("voice", english_voice)

        while True:
            text = self.speech_queue.get()
            if text is None:
                break
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print(f"Speech error: {e}")
            self.speech_queue.task_done()

    def speak(self, text):
        if text and text.strip():
            self.speech_queue.put(text.strip())

    def should_announce(self, key, interval):
        now = time.time()
        last = self.last_announcement.get(key)
        if last is None or now - last > interval:
            self.last_announcement[key] = now
            return True
        return False

    def _apply_frame_transform(self, frame):
        if self.flip_camera:
            return cv2.flip(frame, 1)
        return frame

    def _adapt_detection_speed(self, fps):
        if fps < 10 and self.detector.detect_every < 3:
            self.detector.detect_every = 3
        elif fps < 14 and self.detector.detect_every < 2:
            self.detector.detect_every = 2
        elif fps > 20 and self.detector.detect_every > 1:
            self.detector.detect_every = 1

    def _distance_color(self, det):
        if det["is_critical"] and det["distance"] == "CLOSE":
            return ui.COLORS["danger"], 3
        return {
            "CLOSE": ui.COLORS["danger"],
            "MEDIUM": ui.COLORS["warning"],
            "FAR": ui.COLORS["success"],
        }.get(det["distance"], ui.COLORS["success"]), 2

    def _prioritize_detections(self, detections):
        critical_close = [d for d in detections if d["is_critical"] and d["distance"] == "CLOSE"]
        rest = [d for d in detections if d not in critical_close]
        rest.sort(key=lambda d: -d["confidence"])
        combined = critical_close + rest
        return combined[:MAX_BOXES_DRAWN], combined

    def process_obstacle_mode(self, frame):
        all_dets = self.detector.detect(frame)
        draw_list, full_list = self._prioritize_detections(all_dets)
        self._last_detections_list = full_list

        for res in draw_list:
            x, y, w, h = res["rect"]
            color, thick = self._distance_color(res)
            ui.draw_corner_box(frame, x, y, w, h, color, thickness=thick)
            name = self.detector.get_display_label(res["label"])
            ui.draw_label_chip(
                frame, x, y,
                f"{name} {int(res['confidence'] * 100)}%",
                color,
                subtext=f"{res['distance']} | {res['zone']}",
            )
            if res["distance"] == "CLOSE" and self.should_announce(
                f"obj_{res['label']}", SPEAK_INTERVAL_OBJECTS
            ):
                self.speak(self.detector.get_warning_message(res))

        if SHOW_OBJECT_SIDEBAR and full_list:
            ui.draw_object_sidebar(frame, full_list, self.detector, MAX_SIDEBAR_ITEMS)

        return full_list

    def process_read_mode(self, frame, current_time):
        if current_time - self.read_mode_start_time < 8.0:
            ui.draw_center_message(
                frame,
                "Reading Mode",
                "Press S to scan | Arabic + English OCR",
                ui.COLORS["accent_read"],
            )

    def process_face_mode(self, frame):
        results = self.recognizer.recognize(frame)
        found = []
        for (name, (top, right, bottom, left)) in results:
            unknown = "Unknown" in name
            color = ui.COLORS["danger"] if unknown else ui.COLORS["accent_face"]
            w, h = right - left, bottom - top
            ui.draw_corner_box(frame, left, top, w, h, color, thickness=2)
            display = name.split("[")[0].strip()
            ui.draw_label_chip(frame, left, top, display, color)
            if not unknown:
                found.append(display.split("(")[0].strip())

        if found and self.should_announce("face_" + "_".join(found), SPEAK_INTERVAL_FACES):
            self.speak("أرى " + " و ".join(found))
        return results

    def _run_ocr_scan(self, frame):
        self.is_scanning = True
        self.scan_anim_start = time.time()
        self.speak("جاري مسح النص")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mode = "low_light" if np.mean(gray) < OCR_LOW_LIGHT_THRESHOLD else "auto"
        text = self.reader.read_text(frame, mode=mode, save_debug=False)
        self.is_scanning = False

        if text and text.strip():
            self.ocr_result_text = text.strip()
            self.ocr_result_until = time.time() + 6.0
            print(f"OCR: {self.ocr_result_text}")
            self.speak(self.ocr_result_text)
        else:
            print("OCR: no text")
            self.speak("لم يتم العثور على نص")

    def _capture_new_face(self):
        self.speak("أدخل الاسم في الكونسول")
        print("\n--- Add face ---")
        name = input("Name: ").strip()
        if not name:
            self.speak("تم الإلغاء")
            return

        self.speak("انظر للكاميرا")
        frames = []
        total = 90
        for i in range(total):
            ret, img = self.cap.read()
            if not ret:
                continue
            img = self._apply_frame_transform(img)
            if self.recognizer._detect_faces_for_enrollment(img):
                frames.append(img.copy())
            progress = img.copy()
            ok = len(frames) > 0
            ui.draw_center_message(
                progress,
                "Register Face",
                f"Samples {len(frames)}/{total} — move head slowly",
                ui.COLORS["accent_face"],
                progress=len(frames) / total,
            )
            cv2.imshow("SeeAssist", progress)
            cv2.waitKey(25)

        if len(frames) < 12:
            self.speak("لم يُلتقط وجه كافٍ")
            return

        if self.recognizer.train_new_face(frames, name):
            enrolled = self.recognizer.get_enrolled_names()
            self.recognizer._reset_recognition_state()
            print(f"Enrolled: {enrolled}")
            self.speak(f"تم تسجيل {name}")
        else:
            self.speak("فشل التسجيل")

    def run(self):
        cv2.namedWindow("SeeAssist", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("SeeAssist", 1280, 720)

        while self.running:
            t0 = time.time()
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = self._apply_frame_transform(frame)
            display = frame.copy()
            now = time.time()
            count = 0

            if self.mode == "OBSTACLE":
                dets = self.process_obstacle_mode(display)
                count = len(dets)
            elif self.mode == "READ":
                self.process_read_mode(display, now)
            elif self.mode == "FACE":
                count = len(self.process_face_mode(display))

            self.frame_times.append(time.time() - t0)
            fps = 1.0 / max(1e-6, sum(self.frame_times) / len(self.frame_times))
            self.fps_history.append(fps)
            if self.mode == "OBSTACLE":
                self._adapt_detection_speed(fps)

            ui.draw_top_bar(display, self.mode, fps)
            hints = {
                "OBSTACLE": "[1] Objects  [2] Read  [3] Face  [F] Flip  [Q] Quit",
                "READ": "[2] Read  [S] Scan  [1] Objects  [3] Face  [Q] Quit",
                "FACE": "[3] Face  [A] Add  [1] Objects  [2] Read  [Q] Quit",
            }
            ui.draw_bottom_bar(display, [hints.get(self.mode, hints["OBSTACLE"])])

            if SHOW_STATS:
                extra = []
                if self.mode == "OBSTACLE":
                    extra.append(f"Found {count}")
                    st = self.detector.get_stats()
                    extra.append(f"{st['avg_inference_ms']:.0f}ms infer")
                    extra.append(f"every {self.detector.detect_every} fr")
                elif self.mode == "FACE":
                    extra.append(f"People {count}")
                    extra.append(", ".join(self.recognizer.get_enrolled_names())[:40])
                ui.draw_stats_card(display, fps, self.mode, count, extra_lines=extra or None)

            if self.is_scanning:
                ui.draw_scan_animation(display, self.scan_anim_start)
            if self.ocr_result_text and now < self.ocr_result_until:
                ui.draw_text_result_panel(display, self.ocr_result_text, self.ocr_result_until)
            elif self.ocr_result_text:
                self.ocr_result_text = None

            cv2.imshow("SeeAssist", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                self.running = False
            elif key == ord("1"):
                self.mode = "OBSTACLE"
                self.speak("وضع الأشياء")
            elif key == ord("2"):
                self.mode = "READ"
                self.read_mode_start_time = now
                self.speak("وضع القراءة")
            elif key == ord("3"):
                self.mode = "FACE"
                self.speak("وضع الوجوه")
            elif key in (ord("f"), ord("F")):
                self.flip_camera = not self.flip_camera
            elif key == ord("s") and self.mode == "READ" and not self.is_scanning:
                threading.Thread(
                    target=self._run_ocr_scan, args=(frame.copy(),), daemon=True
                ).start()
            elif key == ord("a") and self.mode == "FACE":
                self._capture_new_face()

        self.cap.release()
        cv2.destroyAllWindows()
        self.speech_queue.put(None)
        if self.fps_history:
            print(f"Avg FPS: {sum(self.fps_history) / len(self.fps_history):.1f}")
        self.speak("إيقاف التشغيل")


if __name__ == "__main__":
    try:
        SeeAssistApp().run()
    except KeyboardInterrupt:
        print("\nStopped")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
