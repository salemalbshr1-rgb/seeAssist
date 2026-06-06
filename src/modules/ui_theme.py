"""
Shared UI theme and drawing helpers for SeeAssist.
"""
import cv2
import numpy as np
import time

# Color palette (BGR)
COLORS = {
    "bg_dark": (18, 18, 24),
    "bg_panel": (28, 28, 36),
    "accent_obstacle": (80, 220, 60),
    "accent_read": (255, 180, 0),
    "accent_face": (200, 80, 255),
    "text_primary": (245, 245, 250),
    "text_muted": (160, 165, 175),
    "danger": (60, 60, 255),
    "warning": (80, 160, 255),
    "success": (100, 220, 120),
    "border": (70, 75, 90),
}

MODE_COLORS = {
    "OBSTACLE": COLORS["accent_obstacle"],
    "READ": COLORS["accent_read"],
    "FACE": COLORS["accent_face"],
}

MODE_LABELS = {
    "OBSTACLE": "Object Detection",
    "READ": "Text Reading",
    "FACE": "Face Recognition",
}


def lerp_color(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def draw_glass_panel(frame, x1, y1, x2, y2, alpha=0.72, border_color=None):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), COLORS["bg_panel"], -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    if border_color is not None:
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 1, cv2.LINE_AA)


def draw_corner_box(frame, x, y, w, h, color, thickness=2, corner_len=None):
    if corner_len is None:
        corner_len = min(24, w // 4, h // 4)
    x2, y2 = x + w, y + h
    cv2.line(frame, (x, y), (x + corner_len, y), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x, y), (x, y + corner_len), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y), (x2 - corner_len, y), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y), (x2, y + corner_len), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x, y2), (x + corner_len, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x, y2), (x, y2 - corner_len), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, thickness, cv2.LINE_AA)


def draw_label_chip(frame, x, y, text, color, subtext=None):
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.52, 1)
    pad_x, pad_y = 8, 6
    chip_h = th + pad_y * 2 + (22 if subtext else 0)
    chip_w = max(tw + pad_x * 2, 80)
    chip_y = max(0, y - chip_h - 4)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, chip_y), (x + chip_w, chip_y + chip_h), color, -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    text_color = (20, 20, 25) if sum(color) > 400 else COLORS["text_primary"]
    cv2.putText(frame, text, (x + pad_x, chip_y + th + pad_y - 2),
                font, 0.52, text_color, 1, cv2.LINE_AA)
    if subtext:
        cv2.putText(frame, subtext, (x + pad_x, chip_y + th + pad_y + 18),
                    font, 0.4, text_color, 1, cv2.LINE_AA)


def draw_top_bar(frame, mode, fps):
    h, w = frame.shape[:2]
    accent = MODE_COLORS.get(mode, COLORS["text_primary"])
    draw_glass_panel(frame, 0, 0, w, 56, alpha=0.78, border_color=COLORS["border"])

    # Accent strip
    cv2.rectangle(frame, (0, 54), (w, 56), accent, 2)

    cv2.putText(frame, "SeeAssist", (18, 36), cv2.FONT_HERSHEY_DUPLEX,
                0.85, COLORS["text_primary"], 1, cv2.LINE_AA)

    mode_label = MODE_LABELS.get(mode, mode)
    cv2.putText(frame, mode_label, (168, 36), cv2.FONT_HERSHEY_DUPLEX,
                0.62, accent, 1, cv2.LINE_AA)

    fps_color = COLORS["success"] if fps >= 20 else COLORS["warning"] if fps >= 12 else COLORS["danger"]
    cv2.putText(frame, f"{fps:.0f} FPS", (w - 110, 36), cv2.FONT_HERSHEY_DUPLEX,
                0.58, fps_color, 1, cv2.LINE_AA)


def draw_bottom_bar(frame, hints):
    h, w = frame.shape[:2]
    bar_y = h - 44
    draw_glass_panel(frame, 0, bar_y, w, h, alpha=0.78, border_color=COLORS["border"])
    cv2.line(frame, (0, bar_y), (w, bar_y), COLORS["border"], 1)

    text = "   ".join(hints)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
    tx = max(12, (w - tw) // 2)
    cv2.putText(frame, text, (tx, h - 16), cv2.FONT_HERSHEY_DUPLEX,
                0.42, COLORS["text_muted"], 1, cv2.LINE_AA)


def draw_stats_card(frame, fps, mode, count, extra_lines=None):
    lines = [
        f"FPS {fps:.1f}",
        f"Mode {mode}",
        f"Detections {count}",
    ]
    if extra_lines:
        lines.extend(extra_lines)

    card_w, card_h = 220, 28 + len(lines) * 24
    draw_glass_panel(frame, 14, 64, 14 + card_w, 64 + card_h, alpha=0.7)

    y = 88
    for line in lines:
        cv2.putText(frame, line, (28, y), cv2.FONT_HERSHEY_DUPLEX,
                    0.48, COLORS["text_muted"], 1, cv2.LINE_AA)
        y += 24


def draw_center_message(frame, title, subtitle, accent, progress=None):
    h, w = frame.shape[:2]
    box_w, box_h = 420, 130
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    x2, y2 = x1 + box_w, y1 + box_h

    draw_glass_panel(frame, x1, y1, x2, y2, alpha=0.82, border_color=accent)
    cv2.line(frame, (x1, y1), (x2, y1), accent, 2)

    cv2.putText(frame, title, (x1 + 24, y1 + 48), cv2.FONT_HERSHEY_DUPLEX,
                0.78, accent, 1, cv2.LINE_AA)
    cv2.putText(frame, subtitle, (x1 + 24, y1 + 82), cv2.FONT_HERSHEY_DUPLEX,
                0.55, COLORS["text_primary"], 1, cv2.LINE_AA)

    if progress is not None:
        bar_x1, bar_x2 = x1 + 24, x2 - 24
        bar_y = y2 - 28
        cv2.rectangle(frame, (bar_x1, bar_y), (bar_x2, bar_y + 8), (50, 52, 60), -1)
        fill_x = int(bar_x1 + (bar_x2 - bar_x1) * max(0.0, min(1.0, progress)))
        cv2.rectangle(frame, (bar_x1, bar_y), (fill_x, bar_y + 8), accent, -1)


def draw_scan_animation(frame, start_time, duration=1.2):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    elapsed = time.time() - start_time
    progress = min(1.0, elapsed / duration)
    scan_y = int(progress * h)
    cv2.line(frame, (0, scan_y), (w, scan_y), COLORS["accent_read"], 2, cv2.LINE_AA)

    draw_center_message(
        frame,
        "Scanning Text",
        "Hold steady — improving contrast and focus",
        COLORS["accent_read"],
        progress=progress,
    )


def wrap_text_lines(text, max_chars=42, max_lines=6):
    words = text.split()
    lines, current = [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
        if len(lines) >= max_lines:
            break
    if current and len(lines) < max_lines:
        lines.append(current)
    return lines


def draw_object_sidebar(frame, detections, detector, max_items=18):
    """Right sidebar listing all detected objects (English — readable in OpenCV)."""
    h, w = frame.shape[:2]
    sidebar_w = 200
    x1 = w - sidebar_w - 8
    y1, y2 = 64, h - 52
    draw_glass_panel(frame, x1, y1, w - 8, y2, alpha=0.75, border_color=COLORS["border"])

    cv2.putText(
        frame, f"Objects ({len(detections)})", (x1 + 10, y1 + 22),
        cv2.FONT_HERSHEY_DUPLEX, 0.48, COLORS["accent_obstacle"], 1, cv2.LINE_AA,
    )
    y = y1 + 44
    shown = 0
    for det in detections:
        if shown >= max_items:
            remaining = len(detections) - max_items
            cv2.putText(
                frame, f"+{remaining} more...", (x1 + 10, y),
                cv2.FONT_HERSHEY_DUPLEX, 0.4, COLORS["text_muted"], 1, cv2.LINE_AA,
            )
            break
        name = detector.get_display_label(det["label"])
        pct = int(det["confidence"] * 100)
        line = f"{name[:16]} {pct}%"
        col = COLORS["danger"] if det["distance"] == "CLOSE" else COLORS["text_muted"]
        cv2.putText(frame, line, (x1 + 10, y), cv2.FONT_HERSHEY_DUPLEX, 0.4, col, 1, cv2.LINE_AA)
        y += 20
        shown += 1


def draw_text_result_panel(frame, text, show_until):
    if time.time() > show_until:
        return frame

    h, w = frame.shape[:2]
    lines = wrap_text_lines(text)
    panel_h = 56 + len(lines) * 34
    y1 = max(70, h // 2 - panel_h // 2)
    y2 = min(h - 60, y1 + panel_h)

    draw_glass_panel(frame, 20, y1, w - 20, y2, alpha=0.85, border_color=COLORS["success"])
    cv2.line(frame, (20, y1), (w - 20, y1), COLORS["success"], 2)
    cv2.putText(frame, "Detected Text", (36, y1 + 32), cv2.FONT_HERSHEY_DUPLEX,
                0.62, COLORS["success"], 1, cv2.LINE_AA)

    y = y1 + 62
    for line in lines:
        cv2.putText(frame, line, (36, y), cv2.FONT_HERSHEY_DUPLEX,
                    0.58, COLORS["text_primary"], 1, cv2.LINE_AA)
        y += 34
    return frame
