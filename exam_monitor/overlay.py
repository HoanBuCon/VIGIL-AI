from __future__ import annotations

import cv2
import numpy as np

from .models import AnalysisResult


class OverlayRenderer:
    SAFE = (95, 255, 215)
    WARNING = (93, 201, 244)
    DANGER = (107, 107, 255)
    WHITE = (245, 247, 250)
    MUTED = (150, 150, 160)

    @classmethod
    def draw(cls, frame: np.ndarray, result: AnalysisResult, show_landmarks: bool = True) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        cls._safe_zone(canvas)
        face_boxes = result.face_boxes or ([result.face_box] if result.face_box else [])
        for index, box in enumerate(face_boxes):
            x, y, bw, bh = box
            attentive = (
                not result.eyes_outside_zone
                and result.head_direction in {"center", "unknown"}
            )
            color = cls.SAFE if attentive else cls.WARNING
            if len(face_boxes) > 1:
                color = cls.DANGER
            cls._corner_box(canvas, x, y, bw, bh, color)
            if len(face_boxes) > 1:
                cv2.putText(
                    canvas,
                    f"FACE {index + 1}",
                    (x, max(18, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        cls._object_boxes(canvas, result)
        if show_landmarks:
            for nx, ny in result.landmarks:
                cv2.circle(canvas, (int(nx * w), int(ny * h)), 2, cls.WHITE, -1, cv2.LINE_AA)
        if result.face_count == 1:
            cls._gaze_vector(canvas, result)
        cls._status_chip(canvas, result)
        return canvas

    @classmethod
    def _object_boxes(cls, frame: np.ndarray, result: AnalysisResult) -> None:
        labels = {"cell phone": "PHONE", "book": "BOOK", "person": "PERSON"}
        person_index = 0
        for label, confidence, box in result.object_detections:
            if label == "person":
                person_index += 1
                if result.person_count < 2:
                    continue
            x, y, w, h = box
            color = cls.DANGER if label in {"cell phone", "book"} or result.person_count >= 2 else cls.WARNING
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2, cv2.LINE_AA)
            name = labels.get(label, label.upper())
            if label == "person":
                name = f"PERSON {person_index}"
            text = f"{name} {confidence * 100:.0f}%"
            cv2.putText(
                frame,
                text,
                (x, max(18, y - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                color,
                1,
                cv2.LINE_AA,
            )

    @classmethod
    def _safe_zone(cls, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        x1, x2 = int(w * 0.22), int(w * 0.78)
        y1, y2 = int(h * 0.16), int(h * 0.84)
        color = (70, 74, 82)
        length = max(18, int(min(w, h) * 0.035))
        for x, y, sx, sy in (
            (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)
        ):
            cv2.line(frame, (x, y), (x + sx * length, y), color, 1, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + sy * length), color, 1, cv2.LINE_AA)

    @staticmethod
    def _corner_box(frame: np.ndarray, x: int, y: int, w: int, h: int, color) -> None:
        length = max(18, int(min(w, h) * 0.18))
        thickness = 2
        for px, py, sx, sy in (
            (x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)
        ):
            cv2.line(frame, (px, py), (px + sx * length, py), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (px, py), (px, py + sy * length), color, thickness, cv2.LINE_AA)

    @classmethod
    def _gaze_vector(cls, frame: np.ndarray, result: AnalysisResult) -> None:
        h, w = frame.shape[:2]
        if result.face_box:
            x, y, bw, bh = result.face_box
            origin = (x + bw // 2, y + int(bh * 0.39))
        else:
            origin = (w // 2, h // 2)
        scale = max(90, int(min(w, h) * 0.20))
        safe_radius = (max(24, int(scale * 0.30)), max(20, int(scale * 0.34)))
        cv2.ellipse(frame, origin, safe_radius, 0, 0, 360, (90, 94, 102), 1, cv2.LINE_AA)
        target = (
            int(origin[0] + result.eye_gaze_x * scale),
            int(origin[1] + result.eye_gaze_y * scale),
        )
        color = cls.WARNING if result.eyes_outside_zone else cls.SAFE
        if abs(result.eye_gaze_x) + abs(result.eye_gaze_y) < 0.05:
            cv2.circle(frame, origin, 6, color, 2, cv2.LINE_AA)
            cv2.circle(frame, origin, 2, color, -1, cv2.LINE_AA)
            return
        cv2.arrowedLine(frame, origin, target, (20, 22, 26), 6, cv2.LINE_AA, tipLength=0.24)
        cv2.arrowedLine(frame, origin, target, color, 3, cv2.LINE_AA, tipLength=0.24)
        cv2.circle(frame, origin, 4, color, -1, cv2.LINE_AA)

    @classmethod
    def _status_chip(cls, frame: np.ndarray, result: AnalysisResult) -> None:
        labels = {
            "center": "GAZE CENTERED",
            "left": "LOOKING LEFT",
            "right": "LOOKING RIGHT",
            "up": "LOOKING UP",
            "down": "LOOKING DOWN",
            "unknown": "NO FACE IN FRAME",
        }
        people = result.detected_people_count
        if people >= 2:
            label = f"{people} PEOPLE DETECTED"
        elif result.suspicious_objects:
            label = "PHONE / BOOK DETECTED"
        elif result.is_talking:
            label = "TALKING DETECTED"
        elif result.face_count == 0:
            label = "NO FACE IN FRAME"
        elif result.brightness < 42:
            label = "LOW LIGHT"
        elif result.eyes_outside_zone:
            direction = labels.get(result.eye_direction, "OUTSIDE")
            label = f"EYES OUTSIDE - {direction.replace('LOOKING ', '')}"
        elif result.head_direction not in {"center", "unknown"}:
            direction = labels.get(result.head_direction, "HEAD AWAY")
            label = f"HEAD - {direction.replace('LOOKING ', '')}"
        else:
            label = "EYES INSIDE SAFE ZONE" if result.calibrated else "CALIBRATING EYE GAZE"
        if people >= 2 or result.face_count == 0 or result.suspicious_objects:
            color = cls.DANGER
        elif result.is_talking or result.eyes_outside_zone or result.head_direction not in {"center", "unknown"}:
            color = cls.WARNING
        elif result.face_count == 1:
            color = cls.SAFE
        else:
            color = cls.WARNING
        font = cv2.FONT_HERSHEY_SIMPLEX
        size = 0.52
        thickness = 1
        (tw, th), _ = cv2.getTextSize(label, font, size, thickness)
        x, y = 22, 22
        cv2.rectangle(frame, (x, y), (x + tw + 28, y + th + 22), (15, 16, 19), -1)
        cv2.rectangle(frame, (x, y), (x + 4, y + th + 22), color, -1)
        cv2.putText(frame, label, (x + 16, y + th + 10), font, size, cls.WHITE, thickness, cv2.LINE_AA)
