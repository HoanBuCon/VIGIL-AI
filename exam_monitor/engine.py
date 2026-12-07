from __future__ import annotations

import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .analysis.eye_gaze import (
    VERTICAL_CORNER_GAIN,
    VERTICAL_CORNER_REF,
    VERTICAL_MEASURE,
    VERTICAL_OPENING_GAIN,
    VERTICAL_OPENING_REF,
    eye_direction,
    eye_zone_score,
    head_direction,
    iris_position,
)
from .analysis.face import face_area, face_box, point
from .analysis.head_pose import head_pose, wrap_angle
from .analysis.mouth import mouth_openness, update_talking
from .analysis.fallback import analyze_fallback
from .analysis.objects import create_object_detector, parse_detections
from .analysis.status import status_text
from .models import AnalysisResult
from .overlay import OverlayRenderer  # noqa: F401  (re-exported: engine.OverlayRenderer)


MODEL_PATH = Path(__file__).resolve().parent / "assets" / "face_landmarker.task"
OBJECT_MODEL_PATH = Path(__file__).resolve().parent / "assets" / "efficientdet_lite0.tflite"


class GazeAnalyzer:
    """Local face-landmark, head-pose and relative-gaze analyzer.

    The output is intentionally relative and calibrated per candidate. It is a
    risk signal for a reviewer, not an identity or cheating classifier.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        max_faces: int = 5,
        object_model_path: Path | None = None,
        allowed_materials: set[str] | None = None,
        frame_clock: bool = False,
        object_every: int = 8,
    ):
        self.model_path = Path(model_path or MODEL_PATH)
        self.object_model_path = Path(object_model_path or OBJECT_MODEL_PATH)
        self.max_faces = max_faces
        # On the server frames come from recorded video faster than real time: the model clock must
        # then follow the video timestamps, not the wall clock (frame_clock=True).
        self.frame_clock = bool(frame_clock)
        # Object detection runs on every n-th analysed frame (a desktop camera gives ~25 fps; the
        # server analyses ~5 fps, so it asks for every 2nd frame to keep the same ~0.3 s cadence).
        self.object_every = max(1, int(object_every))
        self.backend_name = "OpenCV fallback"
        self.init_error = ""  # why MediaPipe could not start (shown by --selftest)
        self._landmarker = None
        self._object_detector = None
        self._timestamp_ms = 0
        self._last_wall_time = time.monotonic()
        self._smooth_x = 0.0
        self._smooth_y = 0.0
        self._baseline_x = 0.0
        self._baseline_y = 0.0
        self._calibration_samples: list[tuple[float, float]] = []
        self._calibration_target = 36
        self._calibrated = False
        self._calibration_state = "NOT_STARTED"
        self._calibration_quality = 0.0
        self._calibration_message = "Look at the center target to calibrate."
        self._allowed_materials = {item.lower() for item in (allowed_materials or set())}
        self._recent_confidence: deque[float] = deque(maxlen=20)
        self._mouth_history: deque[tuple[float, float]] = deque(maxlen=90)
        self._talking_score = 0.0
        self._last_valid_result: AnalysisResult | None = None
        self._last_face_seen_at = -1e9
        self._tracking_hold_seconds = 0.8
        self._frame_index = 0
        self._last_object_detections: list[
            tuple[str, float, tuple[int, int, int, int]]
        ] = []
        self._last_objects_at = -1e9
        self._haar = cv2.CascadeClassifier(
            str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        )
        self._init_mediapipe()

    def _init_mediapipe(self) -> None:
        if not self.model_path.exists():
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=RunningMode.VIDEO,
                num_faces=self.max_faces,
                min_face_detection_confidence=0.32,
                min_face_presence_confidence=0.32,
                min_tracking_confidence=0.35,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._mp = mp
            self._landmarker = FaceLandmarker.create_from_options(options)
            self.backend_name = "MediaPipe Face Landmarker"
            self._init_object_detector(BaseOptions, RunningMode)
        except Exception as exc:
            self._landmarker = None
            self.init_error = f"{exc.__class__.__name__}: {exc}"

    def _init_object_detector(self, base_options_cls, running_mode_cls) -> None:
        self._object_detector = create_object_detector(self.object_model_path, base_options_cls, running_mode_cls)
        if self._object_detector is not None:
            self.backend_name += " + EfficientDet"

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    @property
    def calibration_progress(self) -> float:
        if self._calibrated:
            return 1.0
        return min(1.0, len(self._calibration_samples) / self._calibration_target)

    @property
    def calibration_state(self) -> str:
        return self._calibration_state

    @property
    def calibration_quality(self) -> float:
        return self._calibration_quality

    @property
    def calibration_message(self) -> str:
        return self._calibration_message

    def set_allowed_materials(self, materials: set[str]) -> None:
        """Set per-session material policy while retaining raw detections."""
        self._allowed_materials = {item.lower() for item in materials}

    def prohibited_objects(
        self,
        detections: list[tuple[str, float, tuple[int, int, int, int]]],
    ) -> list[str]:
        return sorted({
            label
            for label, _, _ in detections
            if label in {"cell phone", "book"} and label not in self._allowed_materials
        })

    def begin_calibration(self) -> None:
        self._calibration_samples.clear()
        self._baseline_x = 0.0
        self._baseline_y = 0.0
        self._smooth_x = 0.0
        self._smooth_y = 0.0
        self._calibrated = False
        self._calibration_state = "COLLECTING"
        self._calibration_quality = 0.0
        self._calibration_message = "Keep your head still and look at the center target."
        self._recent_confidence.clear()
        self._mouth_history.clear()
        self._talking_score = 0.0
        self._last_valid_result = None
        self._last_face_seen_at = -1e9
        self._last_object_detections.clear()
        self._last_objects_at = -1e9
        self._frame_index = 0

    def calibration_snapshot(self) -> dict:
        """What a restarted server needs to resume this candidate without calibrating again."""
        return {
            "calibrated": self._calibrated,
            "baseline_x": round(float(self._baseline_x), 5),
            "baseline_y": round(float(self._baseline_y), 5),
            "quality": self._calibration_quality,
            "state": self._calibration_state,
            "vertical": self.VERTICAL_MEASURE,
        }

    def restore_calibration(self, snapshot: dict) -> None:
        if not snapshot or not snapshot.get("calibrated"):
            return
        if snapshot.get("vertical") != self.VERTICAL_MEASURE:
            return  # baseline_y from the old eyelid measure: calibrate again on the coming frames
        self._baseline_x = float(snapshot.get("baseline_x") or 0.0)
        self._baseline_y = float(snapshot.get("baseline_y") or 0.0)
        self._calibration_quality = float(snapshot.get("quality") or 0.0)
        self._calibrated = True
        self._calibration_state = "READY"
        self._calibration_message = "Calibration ready."

    def reset_calibration(self) -> None:
        self._calibration_samples.clear()
        self._baseline_x = 0.0
        self._baseline_y = 0.0
        self._calibrated = False
        self._calibration_state = "COLLECTING"
        self._calibration_quality = 0.0
        self._calibration_message = "Recalibration started. Look at the center target."

    def analyze(self, frame_bgr: np.ndarray, timestamp: float | None = None) -> AnalysisResult:
        timestamp = time.monotonic() if timestamp is None else timestamp
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        if self._landmarker is None:
            return self._analyze_fallback(gray, timestamp, brightness)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        h, w = frame_bgr.shape[:2]
        object_detections = self._detect_objects(mp_image, timestamp)
        person_count = sum(label == "person" for label, _, _ in object_detections)
        suspicious_objects = self.prohibited_objects(object_detections)
        if self.frame_clock:
            self._timestamp_ms = max(self._timestamp_ms + 1, int(timestamp * 1000))
        else:
            now = time.monotonic()
            delta_ms = max(1, int((now - self._last_wall_time) * 1000))
            self._timestamp_ms += delta_ms
            self._last_wall_time = now
        detection = self._landmarker.detect_for_video(mp_image, self._timestamp_ms)
        faces = detection.face_landmarks
        if not faces:
            if self._last_valid_result and timestamp - self._last_face_seen_at <= self._tracking_hold_seconds:
                held = replace(
                    self._last_valid_result,
                    timestamp=timestamp,
                    confidence=max(0.25, self._last_valid_result.confidence * 0.78),
                    brightness=brightness,
                    person_count=person_count,
                    suspicious_objects=suspicious_objects,
                    object_detections=object_detections,
                    is_talking=False,
                    talking_score=self._talking_score * 0.7,
                    tracking_held=True,
                    status_text="Đang bắt lại khuôn mặt…",
                )
                return held
            self._prune_mouth_history(timestamp, reset_after=0.9)
            return AnalysisResult(
                timestamp=timestamp,
                face_count=0,
                person_count=person_count,
                suspicious_objects=suspicious_objects,
                object_detections=object_detections,
                brightness=brightness,
                calibrated=self._calibrated,
                status_text="Không thấy khuôn mặt",
            )

        primary = max(faces, key=lambda face: self._face_area(face))
        face_box = self._face_box(primary, w, h)
        face_boxes = [self._face_box(face, w, h) for face in faces]
        yaw, pitch, roll = self._head_pose(primary, w, h)
        iris_x, iris_y, eye_confidence = self._iris_position(primary, w, h)

        # Eye movement and head movement are intentionally kept separate. A
        # candidate can look sideways without turning their head, or turn the
        # whole head while the irises stay near the eye center.
        self._maybe_collect_calibration(iris_x, iris_y, yaw, pitch)
        centered_x = iris_x - self._baseline_x
        centered_y = iris_y - self._baseline_y
        self._smooth_x = self._smooth_x * 0.72 + centered_x * 0.28
        self._smooth_y = self._smooth_y * 0.72 + centered_y * 0.28

        confidence = float(np.clip(eye_confidence * (0.95 if len(faces) == 1 else 0.8), 0.0, 1.0))
        self._recent_confidence.append(confidence)
        eye_direction = self._eye_direction(self._smooth_x, self._smooth_y)
        eye_zone_score = self._eye_zone_score(self._smooth_x, self._smooth_y)
        eyes_outside_zone = (
            self._calibrated
            and len(faces) == 1
            and eye_direction not in {"center", "unknown"}
        )
        head_direction = self._head_direction(yaw, pitch)
        direction = head_direction if head_direction != "center" else eye_direction
        mouth_openness = self._mouth_openness(primary)
        talking_score, is_talking = self._update_talking(
            mouth_openness,
            timestamp,
            enabled=len(faces) == 1,
        )
        status = self._status_text(
            direction,
            len(faces),
            person_count,
            brightness,
            is_talking,
            suspicious_objects,
            eye_direction,
            head_direction,
            eyes_outside_zone,
        )
        points = [
            (float(primary[i].x), float(primary[i].y))
            for i in self._overlay_indices()
            if i < len(primary)
        ]
        display_gaze_x = self._smooth_x + np.clip(yaw / 45.0, -1.0, 1.0) * 0.55
        display_gaze_y = self._smooth_y + np.clip(pitch / 35.0, -1.0, 1.0) * 0.48
        result = AnalysisResult(
            timestamp=timestamp,
            face_count=len(faces),
            direction=direction,
            eye_direction=eye_direction,
            head_direction=head_direction,
            eye_gaze_x=float(np.clip(self._smooth_x, -1.2, 1.2)),
            eye_gaze_y=float(np.clip(self._smooth_y, -1.2, 1.2)),
            eye_zone_score=eye_zone_score,
            eyes_outside_zone=eyes_outside_zone,
            gaze_x=float(np.clip(display_gaze_x, -1.2, 1.2)),
            gaze_y=float(np.clip(display_gaze_y, -1.2, 1.2)),
            yaw=float(yaw),
            pitch=float(pitch),
            roll=float(roll),
            confidence=confidence,
            brightness=brightness,
            mouth_openness=mouth_openness,
            talking_score=talking_score,
            is_talking=is_talking,
            person_count=person_count,
            suspicious_objects=suspicious_objects,
            object_detections=object_detections,
            calibrated=self._calibrated,
            landmarks=points,
            face_box=face_box,
            face_boxes=face_boxes,
            status_text=status,
        )
        self._last_face_seen_at = timestamp
        self._last_valid_result = result
        return result

    def _analyze_fallback(self, gray: np.ndarray, timestamp: float, brightness: float) -> AnalysisResult:
        return analyze_fallback(self._haar, gray, timestamp, brightness)

    def _maybe_collect_calibration(
        self,
        raw_x: float,
        raw_y: float,
        yaw: float,
        pitch: float,
    ) -> None:
        if self._calibrated:
            return
        # Never learn a turned pose as the candidate's neutral direction.
        if abs(raw_x) < 0.9 and abs(raw_y) < 0.9 and abs(yaw) < 13 and abs(pitch) < 11:
            self._calibration_samples.append((raw_x, raw_y))
        if len(self._calibration_samples) >= self._calibration_target:
            samples = np.asarray(self._calibration_samples[-self._calibration_target :], dtype=np.float32)
            baseline = np.median(samples, axis=0)
            median_abs_deviation = float(np.median(np.linalg.norm(samples - baseline, axis=1)))
            centered_distance = float(np.linalg.norm(baseline))
            stability_score = float(np.clip(1.0 - median_abs_deviation / 0.16, 0.0, 1.0))
            centering_score = float(np.clip(1.0 - centered_distance / 0.45, 0.0, 1.0))
            self._calibration_quality = round(stability_score * centering_score, 3)
            if centered_distance > 0.38 or median_abs_deviation > 0.14:
                self._calibration_samples.clear()
                self._calibration_state = "REJECTED"
                self._calibration_message = "Calibration was not neutral. Look at the center target and try again."
                return
            self._baseline_x, self._baseline_y = baseline.tolist()
            self._smooth_x = 0.0
            self._smooth_y = 0.0
            self._calibrated = True
            self._calibration_state = "READY"
            self._calibration_message = "Calibration ready."

    @staticmethod
    def _face_area(face) -> float:
        return face_area(face)

    @staticmethod
    def _face_box(face, width: int, height: int) -> tuple[int, int, int, int]:
        return face_box(face, width, height)

    @staticmethod
    def _point(face, index: int) -> np.ndarray:
        return point(face, index)

    # Vertical gaze constants live in analysis/eye_gaze.py (stored with a calibration).
    VERTICAL_MEASURE = VERTICAL_MEASURE
    VERTICAL_CORNER_GAIN = VERTICAL_CORNER_GAIN
    VERTICAL_CORNER_REF = VERTICAL_CORNER_REF
    VERTICAL_OPENING_GAIN = VERTICAL_OPENING_GAIN
    VERTICAL_OPENING_REF = VERTICAL_OPENING_REF

    def _iris_position(self, face, width: int = 1, height: int = 1) -> tuple[float, float, float]:
        return iris_position(face, width, height)

    def _head_pose(self, face, width: int, height: int) -> tuple[float, float, float]:
        return head_pose(face, width, height)

    @staticmethod
    def _mouth_openness(face) -> float:
        return mouth_openness(face)

    def _update_talking(
        self,
        mouth_openness: float,
        timestamp: float,
        enabled: bool = True,
    ) -> tuple[float, bool]:
        self._talking_score, is_talking = update_talking(
            self._mouth_history, self._talking_score, mouth_openness, timestamp, enabled
        )
        return self._talking_score, is_talking


    def _prune_mouth_history(self, timestamp: float, reset_after: float | None = None) -> None:
        while self._mouth_history and timestamp - self._mouth_history[0][0] > 2.0:
            self._mouth_history.popleft()
        if reset_after is not None and self._mouth_history:
            if timestamp - self._mouth_history[-1][0] > reset_after:
                self._mouth_history.clear()
                self._talking_score = 0.0

    def _detect_objects(
        self,
        mp_image,
        timestamp: float,
    ) -> list[tuple[str, float, tuple[int, int, int, int]]]:
        self._frame_index += 1
        if self._object_detector is None:
            return []
        if self._frame_index % self.object_every == 1 or self.object_every == 1:
            try:
                detected = self._object_detector.detect(mp_image)
                objects = parse_detections(detected)
                self._last_object_detections = objects
                self._last_objects_at = timestamp
            except Exception:
                self._last_object_detections = []
        if timestamp - self._last_objects_at > 1.4:
            return []
        return list(self._last_object_detections)


    @staticmethod
    def _wrap_angle(value: float) -> float:
        return wrap_angle(value)

    @staticmethod
    def _eye_direction(gaze_x: float, gaze_y: float) -> str:
        return eye_direction(gaze_x, gaze_y)

    @staticmethod
    def _eye_zone_score(gaze_x: float, gaze_y: float) -> float:
        """Distance from the calibrated safe ellipse; values above 1 are outside."""
        return eye_zone_score(gaze_x, gaze_y)

    @staticmethod
    def _head_direction(yaw: float, pitch: float) -> str:
        return head_direction(yaw, pitch)

    @staticmethod
    def _status_text(
        direction: str,
        face_count: int,
        person_count: int,
        brightness: float,
        is_talking: bool,
        suspicious_objects: list[str],
        eye_direction: str = "unknown",
        head_direction: str = "unknown",
        eyes_outside_zone: bool = False,
    ) -> str:
        return status_text(
            direction, face_count, person_count, brightness, is_talking,
            suspicious_objects, eye_direction, head_direction, eyes_outside_zone,
        )

    @staticmethod
    def _overlay_indices() -> tuple[int, ...]:
        return (
            10, 33, 61, 93, 133, 152, 159, 145, 234, 263, 291, 323, 362,
            374, 386, 454, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._object_detector is not None:
            self._object_detector.close()
            self._object_detector = None
