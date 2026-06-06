"""
SeeAssist — central configuration (edit here to tune the whole app).
"""

# Camera
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

# Performance profile: "balanced" | "quality" | "speed"
PERFORMANCE_PROFILE = "balanced"

PROFILES = {
    "speed": {
        "yolo_model": "yolov8n-oiv7.pt",
        "yolo_conf": 0.32,
        "yolo_imgsz": 640,
        "yolo_infer_width": 640,
        "yolo_max_det": 50,
        "yolo_detect_every": 2,
        "yolo_coverage": True,
    },
    "balanced": {
        "yolo_model": "yolov8s-oiv7.pt",
        "yolo_conf": 0.30,
        "yolo_imgsz": 704,
        "yolo_infer_width": 800,
        "yolo_max_det": 70,
        "yolo_detect_every": 2,
        "yolo_coverage": True,
    },
    "quality": {
        "yolo_model": "yolov8m-oiv7.pt",
        "yolo_conf": 0.28,
        "yolo_imgsz": 832,
        "yolo_infer_width": 960,
        "yolo_max_det": 100,
        "yolo_detect_every": 1,
        "yolo_coverage": True,
    },
}

# UI
MAX_BOXES_DRAWN = 28
MAX_SIDEBAR_ITEMS = 18
SHOW_OBJECT_SIDEBAR = True
SHOW_STATS = True

# Speech
SPEECH_RATE = 158
SPEAK_INTERVAL_OBJECTS = 3.5
SPEAK_INTERVAL_FACES = 5.0

# Face
FACE_TEMPORAL_FRAMES = 1

# OCR
OCR_LOW_LIGHT_THRESHOLD = 85
