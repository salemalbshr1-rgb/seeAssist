import cv2
import pickle
import os
import numpy as np
from collections import defaultdict, deque, Counter
import time
import random
import tempfile
import shutil


# ------------------------------------------------------------------ #
# Unicode path helpers
# ------------------------------------------------------------------ #
def _needs_ascii_bridge(path):
    try:
        os.fspath(path).encode("ascii")
        return False
    except (UnicodeEncodeError, AttributeError):
        return True


def _opencv_bridge_dir():
    bridge = os.path.join(
        os.environ.get("LOCALAPPDATA", tempfile.gettempdir()),
        "SeeAssist", "opencv_bridge",
    )
    os.makedirs(bridge, exist_ok=True)
    return bridge


def cv2_imread_unicode(path, flags=cv2.IMREAD_COLOR):
    path = os.path.abspath(os.path.normpath(path))
    if not _needs_ascii_bridge(path):
        return cv2.imread(path, flags)
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def cv2_imwrite_unicode(path, image):
    path = os.path.abspath(os.path.normpath(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not _needs_ascii_bridge(path):
        return cv2.imwrite(path, image)
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, image)
    if ok:
        buf.tofile(path)
    return bool(ok)


def lbph_write(recognizer, target_path):
    target_path = os.path.abspath(os.path.normpath(target_path))
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    bridge = os.path.join(_opencv_bridge_dir(), "face_trained.yml")
    recognizer.write(bridge)
    shutil.copy2(bridge, target_path)


def lbph_read(recognizer, source_path):
    source_path = os.path.abspath(os.path.normpath(source_path))
    if not os.path.isfile(source_path):
        return False
    bridge = os.path.join(_opencv_bridge_dir(), "face_trained_read.yml")
    shutil.copy2(source_path, bridge)
    recognizer.read(bridge)
    return True


# ------------------------------------------------------------------ #
# FaceRecognizer — InsightFace (ArcFace) + LBPH fallback
# ------------------------------------------------------------------ #
class FaceRecognizer:
    """Face recognition using InsightFace ArcFace model with LBPH fallback."""

    MAX_IMAGES_PER_PERSON = 150
    FACE_SIZE = 160
    MIN_FACE_PX = 50
    MIN_BLUR_VAR = 18.0

    # ArcFace cosine similarity thresholds (higher = stricter)
    # cosine similarity range: 0.0 (different) → 1.0 (same person)
    ARCFACE_ACCEPT = 0.55      # minimum similarity to accept a match (55%)
    ARCFACE_REJECT = 0.30      # below this = definitely unknown
    ARCFACE_MARGIN = 0.08      # gap between best and second match

    # LBPH thresholds (fallback)
    STRANGER_LBPH_MIN = 74.0

    def __init__(self, encodings_path=None):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.models_dir = os.path.abspath(os.path.join(base_dir, "..", "..", "models"))
        self.dataset_dir = os.path.join(self.models_dir, "dataset")
        os.makedirs(self.dataset_dir, exist_ok=True)

        self.lbph_model_path = os.path.join(self.models_dir, "face_trained.yml")
        self.labels_path = os.path.join(self.models_dir, "face_labels.pickle")
        self.encodings_path = encodings_path or os.path.join(
            self.models_dir, "face_encodings_arcface.pickle"
        )

        # Temporal confirmation
        self.recognition_history = defaultdict(lambda: deque(maxlen=10))
        self.consecutive_match = {}
        self._unknown_streak = {}
        self.temporal_frames_required = 3

        # Person data
        self.person_all_encodings: dict = {}  # name -> list[np.ndarray]
        self._recently_trained = set()

        # Emotion
        smile_xml = cv2.data.haarcascades + "haarcascade_smile.xml"
        self.smile_cascade = cv2.CascadeClassifier(smile_xml) if os.path.exists(smile_xml) else None

        # Haar cascade — always needed for enrollment fallback detection
        haar_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(haar_xml)

        # Try InsightFace (ArcFace)
        self.use_insightface = False
        self.app = None
        self._try_load_insightface()

        # LBPH fallback setup
        if not self.use_insightface:
            self._init_lbph()

    # ------------------------------------------------------------------ #
    # InsightFace initialisation
    # ------------------------------------------------------------------ #
    def _try_load_insightface(self):
        try:
            from insightface.app import FaceAnalysis
            self.app = FaceAnalysis(
                name="buffalo_sc",       # lightweight but accurate ArcFace model
                providers=["CPUExecutionProvider"]
            )
            self.app.prepare(ctx_id=0, det_size=(320, 320))
            self.use_insightface = True
            print("[OK] InsightFace ArcFace loaded (buffalo_sc model)")
            self.load_arcface_encodings()
        except Exception as e:
            print(f"[WARN] InsightFace unavailable ({e}) → using LBPH fallback")
            self.use_insightface = False

    # ------------------------------------------------------------------ #
    # LBPH fallback initialisation
    # ------------------------------------------------------------------ #
    def _init_lbph(self):
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=2, neighbors=8, grid_x=8, grid_y=8
        )
        self.labels = {}
        self.reverse_labels = {}
        self.current_id = 0
        self.person_prototypes = {}
        self.person_thresholds = {}
        self.global_lbph_max = 58.0
        self.min_prototype_margin = 12.0
        self.load_lbph_model()

    # ------------------------------------------------------------------ #
    # ArcFace: save / load encodings
    # ------------------------------------------------------------------ #
    def load_arcface_encodings(self):
        if os.path.exists(self.encodings_path):
            try:
                with open(self.encodings_path, "rb") as f:
                    data = pickle.load(f)
                self.person_all_encodings = data.get("person_all_encodings", {})
                n_people = len(self.person_all_encodings)
                n_enc = sum(len(v) for v in self.person_all_encodings.values())
                print(f"[OK] Loaded {n_enc} ArcFace embeddings for {n_people} people")
            except Exception as e:
                print(f"[WARN] ArcFace encodings load failed: {e}")
                self.person_all_encodings = {}
        else:
            self.person_all_encodings = {}

    def save_arcface_encodings(self):
        with open(self.encodings_path, "wb") as f:
            pickle.dump({"person_all_encodings": self.person_all_encodings}, f)
        print(f"[OK] Saved ArcFace encodings for {len(self.person_all_encodings)} people")

    # ------------------------------------------------------------------ #
    # ArcFace: face detection + embedding
    # ------------------------------------------------------------------ #
    def _get_arcface_embedding(self, bgr_frame):
        """Returns list of (bbox_tuple, normed_embedding) from InsightFace."""
        results = []
        if self.app is None:
            return results
        try:
            faces = self.app.get(bgr_frame)
            for face in faces:
                box = face.bbox.astype(int)
                x1, y1, x2, y2 = box
                h, w = bgr_frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                emb = face.normed_embedding  # already L2-normalised
                # Convert bbox to (top, right, bottom, left) for consistency
                results.append(((y1, x2, y2, x1), emb))
        except Exception as e:
            print(f"[WARN] ArcFace embedding error: {e}")
        return results

    def _cosine_similarity(self, emb_a, emb_b):
        """Cosine similarity between two L2-normalised embeddings."""
        return float(np.dot(emb_a, emb_b))

    def _match_arcface(self, query_emb):
        """
        Match a query embedding against all stored embeddings.
        Returns (name | None, best_similarity, margin)
        """
        if not self.person_all_encodings:
            return None, 0.0, 0.0

        person_scores = {}
        for name, encs in self.person_all_encodings.items():
            if not encs:
                continue
            sims = [self._cosine_similarity(query_emb, e) for e in encs]
            # Use median + top-vote approach
            median_sim = float(np.median(sims))
            top_sim = float(np.max(sims))
            # Combined score: favour consistent high similarity
            person_scores[name] = 0.6 * median_sim + 0.4 * top_sim

        if not person_scores:
            return None, 0.0, 0.0

        ranked = sorted(person_scores.items(), key=lambda x: -x[1])
        best_name, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = best_score - second_score

        return best_name, best_score, margin

    # ------------------------------------------------------------------ #
    # Training — ArcFace
    # ------------------------------------------------------------------ #
    def train_new_face_arcface(self, frames, name):
        """Extract ArcFace embeddings from frames and save for a person."""
        if not self.use_insightface:
            return self.train_new_face_lbph(frames, name)

        embeddings = []
        for frame in frames:
            face_data = self._get_arcface_embedding(frame)
            if face_data:
                # Pick the largest face in the frame
                largest = max(face_data, key=lambda x: (x[0][2]-x[0][0]) * (x[0][1]-x[0][3]))
                _, emb = largest
                embeddings.append(emb)

        if len(embeddings) < 5:
            print(f"[ERROR] Need at least 5 clear face samples (got {len(embeddings)})")
            return False

        # Replace existing encodings for this person
        self.person_all_encodings[name] = embeddings
        self._recently_trained.add(name)
        self.save_arcface_encodings()

        # Also save face images to dataset folder for reference
        person_dir = os.path.join(self.dataset_dir, name)
        os.makedirs(person_dir, exist_ok=True)

        print(f"[OK] Trained '{name}' with {len(embeddings)} ArcFace embeddings")
        return True

    def train_new_face(self, frames, name):
        if self.use_insightface:
            return self.train_new_face_arcface(frames, name)
        return self.train_new_face_lbph(frames, name)

    # ------------------------------------------------------------------ #
    # Recognition — ArcFace
    # ------------------------------------------------------------------ #
    def _strict_temporal_confirm(self, face_key, candidate):
        history = self.recognition_history[face_key]

        if candidate == "Unknown":
            self.consecutive_match[face_key] = 0
            self._unknown_streak[face_key] = self._unknown_streak.get(face_key, 0) + 1
            history.append("Unknown")
            if self._unknown_streak[face_key] >= 5:
                history.clear()
                self._unknown_streak[face_key] = 0
            return "Unknown"

        self._unknown_streak[face_key] = 0
        last = self.consecutive_match.get(face_key, 0)
        if history and history[-1] == candidate:
            self.consecutive_match[face_key] = last + 1
        else:
            self.consecutive_match[face_key] = 1

        history.append(candidate)
        need = self.temporal_frames_required

        if self.consecutive_match[face_key] < need:
            return "Unknown"

        counts = Counter(history)
        best, votes = counts.most_common(1)[0]
        if best == "Unknown":
            return "Unknown"
        required_votes = max(need, int(len(history) * 0.60))
        if votes < required_votes:
            return "Unknown"
        return best

    def detect_emotion(self, face_roi):
        if self.smile_cascade is None or face_roi is None or face_roi.size == 0:
            return "neutral"
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape) == 3 else face_roi
        smiles = self.smile_cascade.detectMultiScale(gray, 1.7, 22, minSize=(20, 20))
        return "happy" if len(smiles) > 0 else "neutral"

    def recognize_arcface(self, frame):
        """Main recognition using InsightFace ArcFace embeddings."""
        face_data = self._get_arcface_embedding(frame)
        results = []

        for (top, right, bottom, left), emb in face_data:
            name = "Unknown"
            confidence = 0

            if self.person_all_encodings:
                best_name, best_score, margin = self._match_arcface(emb)

                if best_score >= self.ARCFACE_ACCEPT and margin >= self.ARCFACE_MARGIN:
                    name = best_name
                    confidence = int(best_score * 100)
                elif best_score >= self.ARCFACE_ACCEPT and len(self.person_all_encodings) == 1:
                    # Only one person enrolled — relaxed margin check
                    name = best_name
                    confidence = int(best_score * 100)

            face_key = f"{left // 50}_{top // 50}_{(right - left) // 30}"
            stable = self._strict_temporal_confirm(face_key, name)
            emotion = self.detect_emotion(frame[top:bottom, left:right])

            if stable != "Unknown":
                display = f"{stable} ({confidence}%) [{emotion}]"
            else:
                display = "Unknown"

            results.append((display, (top, right, bottom, left)))

        return results

    def recognize(self, frame):
        if self.use_insightface:
            return self.recognize_arcface(frame)
        return self.recognize_lbph(frame)

    # ------------------------------------------------------------------ #
    # LBPH fallback methods (kept for compatibility)
    # ------------------------------------------------------------------ #
    def _detect_faces_haar(self, frame, min_px=None):
        min_px = min_px or self.MIN_FACE_PX
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        detections = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=5, minSize=(min_px, min_px)
        )
        faces = []
        for (x, y, fw, fh) in detections:
            faces.append((y, x + fw, y + fh, x))
        return faces

    def _detect_faces_for_enrollment(self, frame):
        faces = self._detect_faces_haar(frame)
        if faces:
            return faces
        faces = self._detect_faces_haar(frame, min_px=40)
        if faces:
            return faces
        h, w = frame.shape[:2]
        size = int(min(w, h) * 0.55)
        cx, cy = w // 2, h // 2
        left = max(0, cx - size // 2)
        top = max(0, cy - size // 2)
        right = min(w, left + size)
        bottom = min(h, top + size)
        return [(top, right, bottom, left)]

    def _face_quality_ok(self, gray_roi):
        if gray_roi is None or gray_roi.size == 0:
            return False
        h, w = gray_roi.shape[:2]
        if min(h, w) < self.MIN_FACE_PX:
            return False
        blur = cv2.Laplacian(gray_roi, cv2.CV_64F).var()
        if blur < self.MIN_BLUR_VAR:
            return False
        mean_brightness = float(np.mean(gray_roi))
        if mean_brightness < 18 or mean_brightness > 250:
            return False
        return True

    def preprocess_face_roi(self, gray_roi):
        roi = cv2.resize(gray_roi, (self.FACE_SIZE, self.FACE_SIZE))
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(roi)

    def augment_image(self, roi):
        augmented = [roi]
        augmented.append(cv2.flip(roi, 1))
        bright = np.clip(roi.astype(np.int16) + 20, 0, 255).astype(np.uint8)
        augmented.append(bright)
        dark = np.clip(roi.astype(np.int16) - 20, 0, 255).astype(np.uint8)
        augmented.append(dark)
        return augmented

    def train_new_face_lbph(self, frames, name):
        person_dir = os.path.join(self.dataset_dir, name)
        os.makedirs(person_dir, exist_ok=True)

        existing = [
            f for f in os.listdir(person_dir)
            if f.lower().endswith((".jpg", ".png", ".jpeg"))
        ]
        start_idx = len(existing)
        saved = 0
        skipped_detect = 0
        skipped_quality = 0

        for i, frame in enumerate(frames):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._detect_faces_for_enrollment(frame)
            if not faces:
                skipped_detect += 1
                continue
            for (top, right, bottom, left) in faces:
                raw_roi = gray[top:bottom, left:right]
                if not self._face_quality_ok(raw_roi):
                    skipped_quality += 1
                    continue
                roi = self.preprocess_face_roi(raw_roi)
                cv2_imwrite_unicode(
                    os.path.join(person_dir, f"{start_idx + saved}.jpg"), roi
                )
                saved += 1
                if i % 4 == 0:
                    for aug_idx, aug in enumerate(self.augment_image(roi)[1:4]):
                        cv2_imwrite_unicode(
                            os.path.join(person_dir, f"{start_idx + saved}_a{aug_idx}.jpg"),
                            aug,
                        )
                        saved += 1
                break

        print(f"[*] Capture stats: saved={saved}, no_face={skipped_detect}, low_quality={skipped_quality}")
        if saved < 8:
            print("[ERROR] Need at least 8 face samples — face the camera, good lighting")
            return False
        print(f"[OK] Saved {saved} face samples for {name}")
        self._recently_trained.add(name)
        ok = self.train_all_lbph()
        if ok:
            self._recently_trained.discard(name)
        return ok

    def train_all_lbph(self):
        training_data, labels_list = [], []
        new_labels, new_reverse, new_id = {}, {}, 0

        people = sorted(
            p for p in os.listdir(self.dataset_dir)
            if os.path.isdir(os.path.join(self.dataset_dir, p))
        )
        if not people:
            print("[ERROR] No people in dataset")
            return False

        for person_name in people:
            person_path = os.path.join(self.dataset_dir, person_name)
            images = [
                f for f in os.listdir(person_path)
                if f.lower().endswith((".jpg", ".png", ".jpeg"))
            ]
            if not images:
                continue
            if len(images) > self.MAX_IMAGES_PER_PERSON:
                rng = random.Random(hash(person_name) & 0xFFFFFFFF)
                images = rng.sample(images, self.MAX_IMAGES_PER_PERSON)

            new_labels[person_name] = new_id
            new_reverse[new_id] = person_name

            for img_name in images:
                roi = cv2_imread_unicode(
                    os.path.join(person_path, img_name), cv2.IMREAD_GRAYSCALE
                )
                if roi is None:
                    continue
                roi = cv2.resize(roi, (self.FACE_SIZE, self.FACE_SIZE))
                training_data.append(roi)
                labels_list.append(new_id)
            new_id += 1

        if len(set(labels_list)) < 1:
            print("[ERROR] No valid training data")
            return False

        self.labels = new_labels
        self.reverse_labels = new_reverse
        self.current_id = new_id

        self.recognizer.train(training_data, np.array(labels_list))
        lbph_write(self.recognizer, self.lbph_model_path)

        with open(self.labels_path, "wb") as f:
            pickle.dump({
                "labels": self.labels,
                "reverse_labels": self.reverse_labels,
                "current_id": self.current_id,
            }, f)

        print(f"[OK] LBPH trained on {len(training_data)} samples for {len(new_labels)} people")
        return True

    def load_lbph_model(self):
        if os.path.exists(self.labels_path):
            try:
                with open(self.labels_path, "rb") as f:
                    data = pickle.load(f)
                if isinstance(data, dict) and "reverse_labels" in data:
                    self.labels = data.get("labels", {})
                    self.reverse_labels = data.get("reverse_labels", {})
                    self.current_id = data.get("current_id", 0)
                elif isinstance(data, dict):
                    self.reverse_labels = data
                    self.labels = {v: k for k, v in data.items()}
                    self.current_id = max(data.keys()) + 1 if data else 0
            except Exception as e:
                print(f"[WARN] Labels load failed: {e}")

        if os.path.exists(self.lbph_model_path):
            try:
                lbph_read(self.recognizer, self.lbph_model_path)
                print("[OK] LBPH model loaded")
            except Exception as e:
                print(f"[WARN] LBPH model load failed: {e}")

    def recognize_lbph(self, frame):
        if not hasattr(self, "recognizer"):
            return []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        results = []
        for (top, right, bottom, left) in self._detect_faces_haar(frame):
            raw_roi = gray[top:bottom, left:right]
            if not self._face_quality_ok(raw_roi):
                results.append(("Unknown", (top, right, bottom, left)))
                continue
            roi = self.preprocess_face_roi(raw_roi)
            try:
                label_id, lbph_conf = self.recognizer.predict(roi)
                if lbph_conf >= self.STRANGER_LBPH_MIN:
                    name = "Unknown"
                else:
                    name = self.reverse_labels.get(label_id, "Unknown")

                face_key = f"{left // 50}_{top // 50}_{(right - left) // 30}"
                stable = self._strict_temporal_confirm(face_key, name)
                emotion = self.detect_emotion(frame[top:bottom, left:right])

                if stable != "Unknown":
                    display = f"{stable} ({int(lbph_conf)}) [{emotion}]"
                else:
                    display = "Unknown"
                results.append((display, (top, right, bottom, left)))
            except Exception:
                results.append(("Unknown", (top, right, bottom, left)))
        return results

    def delete_face(self, name):
        """Remove a person from encodings."""
        if self.use_insightface:
            if name in self.person_all_encodings:
                del self.person_all_encodings[name]
                self.save_arcface_encodings()
                print(f"[OK] Deleted '{name}' from ArcFace encodings")
                return True
        return False

    def list_known_faces(self):
        if self.use_insightface:
            return list(self.person_all_encodings.keys())
        if hasattr(self, "labels"):
            return list(self.labels.keys())
        return []

    def get_enrolled_names(self):
        """Alias for list_known_faces — used by main.py."""
        return self.list_known_faces()

    def _reset_recognition_state(self):
        """Clear temporal confirmation history (called after training new face)."""
        self.recognition_history.clear()
        self.consecutive_match.clear()
        self._unknown_streak.clear()


def main():
    print("=" * 60)
    print("  Face Recognition — InsightFace ArcFace")
    print("=" * 60)
    recognizer = FaceRecognizer()
    known = recognizer.list_known_faces()
    if known:
        print(f"Known people: {', '.join(known)}")
    else:
        print("No faces enrolled yet. Use the app to add faces.")


if __name__ == "__main__":
    main()
