import cv2
import pytesseract
import numpy as np
import re
import os
import shutil
import itertools
from typing import Tuple, List, Dict, Optional

def _find_tesseract() -> Optional[str]:
    """Locate Tesseract on Windows/macOS/Linux."""
    # 1. PATH
    found = shutil.which("tesseract")
    if found and os.path.isfile(found):
        return found

    # 2. Common install locations
    local_app = os.environ.get("LOCALAPPDATA", "")
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")

    candidates = [
        os.path.join(local_app, "Programs", "Tesseract-OCR", "tesseract.exe"),
        os.path.join(program_files, "Tesseract-OCR", "tesseract.exe"),
        os.path.join(program_files_x86, "Tesseract-OCR", "tesseract.exe"),
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path

    # 3. Shallow search under LocalAppData/Programs (Windows user installs)
    search_root = os.path.join(local_app, "Programs")
    if os.path.isdir(search_root):
        for root, _, files in os.walk(search_root):
            if "tesseract.exe" in files:
                return os.path.join(root, "tesseract.exe")
            # Don't descend too deep
            if root.count(os.sep) - search_root.count(os.sep) > 2:
                break

    return None


TESSERACT_CMD = _find_tesseract()
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
    TESS_AVAILABLE = True
    print(f"Tesseract found: {TESSERACT_CMD}")
else:
    TESS_AVAILABLE = False
    print("Warning: Tesseract not found. Install from https://github.com/UB-Mannheim/tesseract/wiki")


class TextReader:
    """Adaptive OCR with quality-driven preprocessing and multi-PSM fusion."""

    def __init__(self, lang='ara+eng'):
        self.lang = lang
        self.primary_lang = lang
        self._last_quality: Optional[Dict] = None

        if TESS_AVAILABLE:
            try:
                available_langs = pytesseract.get_languages()
                print(f"Tesseract languages: {', '.join(available_langs)}")
                if 'ara' in lang and 'ara' not in available_langs:
                    print("Arabic pack missing — falling back to English.")
                    self.lang = 'eng'
                    self.primary_lang = 'eng'
                print(f"OCR mode: {self.lang}")
            except Exception:
                pass

    # ------------------------------------------------------------------ #
    # Image quality analysis
    # ------------------------------------------------------------------ #
    def assess_image_quality(self, frame) -> Dict:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        brightness = float(np.mean(gray))
        contrast = float(gray.std())
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        blur_score = laplacian_var  # higher = sharper

        quality = {
            'brightness': brightness,
            'contrast': contrast,
            'blur_score': blur_score,
            'is_dark': brightness < 85,
            'is_bright': brightness > 200,
            'is_blurry': blur_score < 80,
            'is_low_contrast': contrast < 35,
        }
        self._last_quality = quality
        return quality

    def select_preprocessing_modes(self, quality: Dict) -> List[str]:
        """Pick preprocessing strategies based on image quality (fewer = faster)."""
        modes = ['balanced']

        if quality['is_blurry'] or quality['is_low_contrast']:
            modes.extend(['aggressive', 'binary_vote'])
        elif quality['is_dark'] or quality['is_bright']:
            modes.append('aggressive')
        else:
            modes.insert(0, 'light')

        if quality['is_dark']:
            modes.append('shadow_removed')

        # Preserve order, remove duplicates
        seen = set()
        ordered = []
        for m in modes:
            if m not in seen:
                seen.add(m)
                ordered.append(m)
        return ordered

    # ------------------------------------------------------------------ #
    # Preprocessing helpers
    # ------------------------------------------------------------------ #
    def detect_and_correct_skew(self, image, max_angle=12.0):
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 80, minLineLength=80, maxLineGap=10)

        if lines is None or len(lines) < 3:
            return image

        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if -max_angle <= angle <= max_angle:
                angles.append(angle)

        if not angles:
            return image

        median_angle = float(np.median(angles))
        if abs(median_angle) < 0.4:
            return image

        h, w = gray.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def remove_shadows(self, image):
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        dilated = cv2.dilate(gray, np.ones((7, 7), np.uint8))
        bg = cv2.medianBlur(dilated, 21)
        diff = 255 - cv2.absdiff(gray, bg)
        return cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)

    def sharpen_image(self, image):
        gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
        return cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)

    def advanced_binarization(self, image):
        orig_h, orig_w = image.shape
        _, otsu = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        adaptive_gaussian = cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 3
        )
        adaptive_mean = cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 3
        )

        block_size = 25
        k, r, pad = 0.2, 128, block_size // 2
        padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        mean = cv2.boxFilter(padded.astype(np.float32), cv2.CV_32F, (block_size, block_size))
        sqmean = cv2.boxFilter((padded.astype(np.float32)) ** 2, cv2.CV_32F, (block_size, block_size))
        variance = np.maximum(sqmean - mean ** 2, 0)
        std = np.sqrt(variance)
        threshold = mean * (1 + k * ((std / r) - 1))
        threshold_cropped = threshold[pad:pad + orig_h, pad:pad + orig_w]
        sauvola = np.where(image.astype(np.float32) < threshold_cropped, 0, 255).astype(np.uint8)

        combined = (otsu // 255) + (adaptive_gaussian // 255) + (adaptive_mean // 255) + (sauvola // 255)
        return np.where(combined >= 2, 255, 0).astype(np.uint8)

    def _scale_gray(self, gray, extra_scale=1.0):
        target_height = 1200.0
        scale = max(1.0, target_height / max(1, gray.shape[0])) * extra_scale
        if scale <= 1.01:
            return gray
        return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    def preprocess_image(self, frame, mode='balanced'):
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()

        gray = self.detect_and_correct_skew(gray)
        scale = 1.0

        if mode == 'light':
            processed = self._scale_gray(gray, scale)
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
            return clahe.apply(processed)

        if mode == 'shadow_removed':
            gray = self.remove_shadows(gray)
            mode = 'aggressive'

        if mode == 'aggressive':
            border = 24
            gray = cv2.copyMakeBorder(gray, border, border, border, border, cv2.BORDER_REPLICATE)
            scaled = self._scale_gray(gray, 1.2)
            denoised = cv2.bilateralFilter(scaled, 9, 75, 75)
            sharpened = self.sharpen_image(denoised)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            return clahe.apply(sharpened)

        if mode == 'binary_vote':
            scaled = self._scale_gray(gray)
            denoised = cv2.fastNlMeansDenoising(scaled, None, h=8)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            enhanced = clahe.apply(denoised)
            return self.advanced_binarization(enhanced)

        if mode == 'binary':
            scaled = self._scale_gray(gray)
            _, processed = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return processed

        # balanced (default)
        scaled = self._scale_gray(gray)
        denoised = cv2.fastNlMeansDenoising(scaled, None, h=10)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        if self._last_quality and self._last_quality.get('is_blurry'):
            enhanced = self.sharpen_image(enhanced)
        return enhanced

    # ------------------------------------------------------------------ #
    # Post-processing (retained & tightened)
    # ------------------------------------------------------------------ #
    def separate_concatenated_words(self, text):
        common_words = [
            'THE', 'OF', 'AND', 'IN', 'TO', 'FOR', 'WITH', 'ON', 'AT', 'FROM',
            'KINGDOM', 'SAUDI', 'ARABIA', 'UNITED', 'STATES', 'AMERICA',
            'MINISTRY', 'COMPANY', 'GOVERNMENT', 'DEPARTMENT', 'SERVICE',
            'MUSHAF', 'TAJWEED', 'SPOKESMAN', 'ELECTRONIC', 'DAR', 'NOUR', 'AL'
        ]
        words = text.split()
        result = []
        for word in words:
            if len(word) > 5 and any(c.isupper() for c in word[1:]):
                result.append(re.sub(r'([a-z])([A-Z])', r'\1 \2', word))
            elif len(word) > 15 and word.isupper():
                separated = word
                for common in sorted(common_words, key=len, reverse=True):
                    if common in separated:
                        separated = separated.replace(common, f' {common} ')
                result.append(' '.join(separated.split()))
            else:
                result.append(word)
        return ' '.join(result)

    def remove_noise_characters(self, text):
        words = text.split()
        if not words:
            return ""
        cleaned = []
        for word in words:
            if len(word) == 1 and word.upper() not in ['A', 'I']:
                continue
            if len(word) > 3:
                vowels = sum(1 for c in word if c.lower() in 'aeiou')
                if vowels == 0 and not any('\u0600' <= c <= '\u06FF' for c in word):
                    continue
            if len(word) > 2:
                upper_count = sum(1 for c in word if c.isupper())
                lower_count = sum(1 for c in word if c.islower())
                if upper_count > 0 and lower_count > 0 and len(word) < 4:
                    if not word[0].isupper() or upper_count > 1:
                        continue
            cleaned.append(word)
        text = ' '.join(cleaned)
        for pattern in [r'\bae\b', r'\bend(?![a-z])\b', r'\bpa\b', r'\bSoS\b', r'\byy\b', r'\bV\d+\b']:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        return re.sub(r'\s+', ' ', text).strip()

    def spell_check_english(self, text):
        if not text:
            return ""
        corrections = {
            'tha': 'the', 'teh': 'the', 'tiie': 'the', 'adn': 'and', 'nad': 'and',
            'mav': 'may', 'rnay': 'may', 'vou': 'you', 'vour': 'your', 'trom': 'from',
            'lrom': 'from', 'frorn': 'from', 'rnost': 'most', 'rnore': 'more',
            'sorne': 'some', 'witn': 'with', 'rnake': 'make', 'rnust': 'must',
            'ofsaudi': 'of saudi', 'kingdomof': 'kingdom of',
        }
        corrected = []
        for word in text.split():
            lower = word.lower()
            if lower in corrections:
                fix = corrections[lower]
                if word.isupper():
                    corrected.append(fix.upper())
                elif word and word[0].isupper():
                    corrected.append(fix.capitalize())
                else:
                    corrected.append(fix)
            else:
                corrected.append(word)
        return ' '.join(corrected)

    def is_meaningful_text(self, text):
        if not text or len(text) < 3:
            return False
        words = text.split()
        if not words:
            return False
        meaningful_words = [w for w in words if len(w) > 2]
        if len(meaningful_words) / len(words) < 0.35:
            return False
        single_chars = [w for w in words if len(w) == 1]
        if len(single_chars) > len(words) * 0.45:
            return False
        repetitive = 0
        for word in words:
            if len(word) > 3:
                max_repeat = max(len(list(g)) for _, g in itertools.groupby(word))
                if max_repeat > 3:
                    repetitive += 1
        if repetitive > len(words) * 0.3:
            return False
        avg_len = sum(len(w) for w in words) / len(words)
        if avg_len < 2:
            return False
        has_vowels = any(c in 'aeiouAEIOU' for c in text)
        has_arabic = any('\u0600' <= c <= '\u06FF' for c in text)
        if not has_vowels and not has_arabic and len(text) > 10:
            return False
        return True

    def extract_meaningful_core(self, text):
        words = text.split()
        if len(words) < 3:
            return text
        word_scores = []
        for word in words:
            score = 0
            if len(word) > 3:
                score += 2
            elif len(word) > 2:
                score += 1
            if any(c in 'aeiouAEIOU' for c in word) or any('\u0600' <= c <= '\u06FF' for c in word):
                score += 2
            if word and word[0].isupper() and (len(word) == 1 or not word[1:].isupper()):
                score += 1
            if word.isupper() and len(word) > 2:
                score += 1
            if len(word) <= 2:
                score -= 1
            word_scores.append(score)

        best_start, best_end, best_avg = 0, len(words), 0
        for start in range(len(words)):
            for end in range(start + 3, len(words) + 1):
                window = word_scores[start:end]
                positive = sum(1 for s in window if s > 0)
                if positive / len(window) < 0.6:
                    continue
                avg = sum(window) / len(window)
                if avg > best_avg:
                    best_avg = avg
                    best_start, best_end = start, end
        if best_avg > 0:
            return ' '.join(words[best_start:best_end])
        return text

    def post_process_text(self, text, language='auto'):
        if not text:
            return ""
        arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
        english_chars = sum(1 for c in text if 'a' <= c.lower() <= 'z')
        is_primarily_arabic = arabic_chars > (english_chars * 0.2) and arabic_chars > 2

        text = re.sub(r'\s+', ' ', text)
        if not is_primarily_arabic:
            text = re.sub(r'[\u0600-\u06FF]', '', text)
            text = re.sub(r'[^a-zA-Z0-9 \.,\-\!\?\'\(\)\&/]', '', text)
            replacements = [
                (r'\brn\b', 'm'), (r'\bvv\b', 'w'), (r'\bcl\b', 'd'),
                (r'\b0(?=[a-z])', 'o'), (r'(?<=[a-z])0\b', 'o'),
                (r'\b1(?=[a-z])', 'l'), (r'(?<=[A-Z])1(?=[A-Z])', 'I'),
            ]
            for pattern, replacement in replacements:
                text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
            text = self.separate_concatenated_words(text)
            text = self.remove_noise_characters(text)

        if not is_primarily_arabic:
            text = self.spell_check_english(text)
        text = re.sub(r'\s+', ' ', text).strip(' .,;:\n\t')
        return text if self.is_meaningful_text(text) else ""

    # ------------------------------------------------------------------ #
    # OCR engine
    # ------------------------------------------------------------------ #
    def _score_result(self, text: str, avg_conf: float, word_count: int) -> float:
        length_bonus = min(len(text), 120) * 0.05
        return avg_conf * 0.7 + word_count * 4.5 + length_bonus

    def read_text_multi_psm(self, processed_img, lang, min_conf=40):
        psm_modes = [6, 3, 11, 13]
        best_text, best_conf, best_word_count = "", 0.0, 0

        langs_to_try = []
        if 'eng' in lang:
            langs_to_try.append('eng')
        if 'ara' in lang:
            langs_to_try.append('ara')
        if not langs_to_try:
            langs_to_try.append(lang)

        for l in langs_to_try:
            for psm in psm_modes:
                custom_config = f'--oem 3 --psm {psm}'
                try:
                    data = pytesseract.image_to_data(
                        processed_img, lang=l, config=custom_config,
                        output_type=pytesseract.Output.DICT
                    )
                    words, confidences = [], []
                    for i in range(len(data['text'])):
                        word = data['text'][i].strip()
                        conf_raw = data['conf'][i]
                        conf = int(conf_raw) if str(conf_raw).lstrip('-').isdigit() else -1
                        if word and conf >= min_conf:
                            words.append(word)
                            confidences.append(conf)

                    text = ' '.join(words)
                    if not text:
                        continue

                    avg_conf = sum(confidences) / len(confidences)
                    word_count = len([w for w in words if len(w) > 2])
                    score = self._score_result(text, avg_conf, word_count)
                    best_score = self._score_result(best_text, best_conf, best_word_count)

                    if score > best_score:
                        best_text, best_conf, best_word_count = text, avg_conf, word_count

                    if avg_conf >= 78 and word_count >= 3:
                        return best_text, best_conf
                except Exception:
                    continue

        return best_text, best_conf

    def read_text(self, frame, mode='auto', save_debug=False):
        if not TESS_AVAILABLE:
            return "OCR Error: Tesseract not installed"

        quality = self.assess_image_quality(frame)
        if mode == 'low_light' or quality['is_dark']:
            quality['is_dark'] = True

        preprocessing_modes = self.select_preprocessing_modes(quality)
        best_text, best_conf, best_score, best_mode = "", 0.0, 0.0, None
        early_exit_threshold = 82.0

        for prep_mode in preprocessing_modes:
            processed_img = self.preprocess_image(frame, mode=prep_mode)

            if save_debug:
                debug_dir = os.path.join(os.path.dirname(__file__), "..", "..", "ocr_debug")
                os.makedirs(debug_dir, exist_ok=True)
                cv2.imwrite(os.path.join(debug_dir, f"preprocessed_{prep_mode}.png"), processed_img)

            text, confidence = self.read_text_multi_psm(processed_img, self.lang)
            word_count = len(text.split())
            score = self._score_result(text, confidence, word_count)

            if score > best_score and confidence >= 35:
                best_score, best_conf, best_text, best_mode = score, confidence, text, prep_mode

            if confidence >= early_exit_threshold and word_count >= 2:
                break

        if best_mode:
            print(f"  OCR best: {best_mode} (conf={best_conf:.1f}, words={len(best_text.split())})")

        if save_debug:
            debug_dir = os.path.join(os.path.dirname(__file__), "..", "..", "ocr_debug")
            os.makedirs(debug_dir, exist_ok=True)
            cv2.imwrite(os.path.join(debug_dir, "original.png"), frame)

        return self.post_process_text(best_text, self.lang)


def main():
    reader = TextReader(lang='eng+ara')
    cap = cv2.VideoCapture(0)
    print("Press 's' to scan, 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.putText(frame, "Press 's' to scan", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("SeeAssist OCR", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            text = reader.read_text(frame)
            print(text if text else "No text detected")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
