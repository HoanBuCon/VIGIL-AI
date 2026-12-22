"""YOLO-Pose detector (two-stage pose pipeline) for VIGIL Classroom.

Handles model loading, fallback mechanisms and single-frame pose inference
with head-pose and multi-cue phone-posture analysis.
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from classroom_monitor.config import DEFAULT_CONFIG, ClassroomConfig
from classroom_monitor.gpu_lock import GPU_LOCK
from classroom_monitor.models import Detection


def _cuda_half(env_name: str) -> bool:
    """Half precision on an NVIDIA GPU (about twice the speed, same detections in practice);
    the environment variable set to 0 keeps float32."""
    if os.getenv(env_name, "1") == "0":
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False

logger = logging.getLogger("ClassroomDetector")


class ModelUnavailableError(RuntimeError):
    """Real perception is unavailable and synthetic inference was not authorized."""


def calculate_head_pose_yaw_pitch(keypoints: np.ndarray) -> Tuple[float, float]:
    """Calculate approximate 3D Head Yaw and Pitch angles from 2D facial keypoints.

    Keypoints mapping (COCO format):
    0: Nose, 1: Left Eye, 2: Right Eye, 3: Left Ear, 4: Right Ear, 5: Left Shoulder, 6: Right Shoulder.
    """
    try:
        nose = keypoints[0][:2]
        l_eye = keypoints[1][:2]
        r_eye = keypoints[2][:2]
        l_ear = keypoints[3][:2]
        r_ear = keypoints[4][:2]
        ls = keypoints[5][:2]
        rs = keypoints[6][:2]

        # Calculate Head Yaw (horizontal rotation)
        if l_ear[0] > 0 and r_ear[0] > 0:
            ear_mid_x = (l_ear[0] + r_ear[0]) / 2.0
            ear_dist = max(1.0, float(np.linalg.norm(l_ear - r_ear)))
            yaw_ratio = (nose[0] - ear_mid_x) / (ear_dist / 2.0)
            yaw = float(np.clip(yaw_ratio * 45.0, -90.0, 90.0))
        elif l_eye[0] > 0 and r_eye[0] > 0:
            eye_mid_x = (l_eye[0] + r_eye[0]) / 2.0
            eye_dist = max(1.0, float(np.linalg.norm(l_eye - r_eye)))
            yaw_ratio = (nose[0] - eye_mid_x) / (eye_dist / 2.0)
            yaw = float(np.clip(yaw_ratio * 45.0, -90.0, 90.0))
        else:
            yaw = 0.0

        # Calculate Head Pitch (vertical tilt: positive = looking down deeply into desk/lap)
        if ls[1] > 0 and rs[1] > 0 and nose[1] > 0:
            shoulder_mid_y = (ls[1] + rs[1]) / 2.0
            shoulder_width = max(1.0, float(np.linalg.norm(ls - rs)))
            nose_to_shoulder_ratio = (shoulder_mid_y - nose[1]) / shoulder_width
            pitch = float(np.clip((0.65 - nose_to_shoulder_ratio) * 60.0, -45.0, 60.0))
        elif (l_ear[1] > 0 or r_ear[1] > 0) and nose[1] > 0:
            ref_ear_y = l_ear[1] if l_ear[1] > 0 else r_ear[1]
            pitch = float(np.clip((nose[1] - ref_ear_y) * 1.5, -45.0, 60.0))
        else:
            pitch = 0.0

        return yaw, pitch
    except Exception:
        return 0.0, 0.0


def check_phone_posture_multicue(
    keypoints: np.ndarray,
    pitch: float,
    wrist_ratio_threshold: float = 0.28,
    pitch_threshold: float = 20.0,
) -> bool:
    """Multi-Cue posture fusion to distinguish normal exam writing from clandestine phone usage."""
    try:
        lw = keypoints[9][:2]   # Left wrist
        rw = keypoints[10][:2]  # Right wrist
        ls = keypoints[5][:2]   # Left shoulder
        rs = keypoints[6][:2]   # Right shoulder

        if lw[0] == 0 or rw[0] == 0 or ls[0] == 0 or rs[0] == 0:
            return False

        hand_dist = float(np.linalg.norm(lw - rw))
        shoulder_width = max(1.0, float(np.linalg.norm(ls - rs)))
        shoulder_y = (ls[1] + rs[1]) / 2.0

        # Cue 1: Hands clustered together
        is_hands_close = (hand_dist / shoulder_width < wrist_ratio_threshold) or (hand_dist < 42.0)

        # Cue 2: Hands held down low in lap/under-desk
        is_hands_low = (lw[1] > shoulder_y + 35.0) and (rw[1] > shoulder_y + 35.0)

        # Cue 3: Head pitched down deeply towards lap
        is_looking_down_deep = pitch >= pitch_threshold

        return is_hands_close and is_hands_low and is_looking_down_deep
    except Exception:
        return False


class PoseClassroomDetector:
    """Two-Stage High-Throughput Pose & Behavior Detector using Single-Pass YOLO-Pose."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        confidence_threshold: Optional[float] = None,
        config: Optional[ClassroomConfig] = None,
        allow_mock: bool = False,
    ):
        self.config = config or DEFAULT_CONFIG
        self.confidence = (
            confidence_threshold
            if confidence_threshold is not None
            else self.config.pose_confidence_threshold
        )
        self.model_path = Path(model_path or self.config.pose_model_path)
        self.class_names = self.config.class_names
        self.model = None
        self._is_mock = False
        self.allow_mock = bool(allow_mock)
        self.model_error: Optional[str] = None
        self.half = _cuda_half("VIGIL_YOLO_FP16")
        self.last_speed: Dict[str, float] = {}

        self._initialize_model()

    def _initialize_model(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError:
            self.model_error = "Ultralytics library is not installed"
            logger.error("%s; real pose inference is unavailable.", self.model_error)
            self._is_mock = True
            return

        if self.model_path.exists() or str(self.model_path).endswith(".pt"):
            logger.info("Loading YOLO-Pose weights: %s", self.model_path)
            try:
                with GPU_LOCK:
                    self.model = YOLO(str(self.model_path))
                return
            except Exception as exc:
                self.model_error = f"Could not load pose model {self.model_path}: {exc}"
                logger.error("%s", self.model_error)

        if self.model_error is None:
            self.model_error = f"Pose weights not found: {self.model_path}"
        logger.error("%s; real pose inference is unavailable.", self.model_error)
        self._is_mock = True

    @property
    def inference_mode(self) -> str:
        if self.model is not None and not self._is_mock:
            return "REAL"
        return "MOCK" if self.allow_mock else "ERROR"

    @property
    def capability_health(self) -> Dict[str, str]:
        return {
            "pose": self.inference_mode,
            "pose_model": str(self.model_path),
            "pose_error": self.model_error or "",
        }

    def ensure_available(self) -> None:
        if self.inference_mode == "ERROR":
            raise ModelUnavailableError(
                f"Real pose model is unavailable: {self.model_error or self.model_path}. "
                "Synthetic detections require explicit allow_mock=True."
            )

    def detect(self, frame: np.ndarray, frame_index: int = 0) -> List[Detection]:
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]

        if self._is_mock or self.model is None:
            self.ensure_available()
            return self._mock_detect(frame, frame_index, w, h)

        try:
            with GPU_LOCK:
                results = self.model(
                    frame,
                    classes=[0],  # Person class
                    conf=self.confidence,
                    imgsz=self.config.pose_input_resolution,
                    half=self.half,
                    verbose=False,
                )[0]
        except Exception as exc:
            self.model_error = f"Pose inference exception: {exc}"
            logger.error("%s", self.model_error)
            raise ModelUnavailableError(self.model_error) from exc

        # Ultralytics' own split (ms): CPU letterbox / GPU model / NMS + keypoints
        self.last_speed = dict(getattr(results, "speed", None) or {})
        if results.boxes is None or len(results.boxes) == 0:
            return []

        raw_boxes = results.boxes.xyxy.cpu().numpy()
        raw_confs = results.boxes.conf.cpu().numpy()
        raw_kps = (
            results.keypoints.data.cpu().numpy()
            if results.keypoints is not None
            else np.zeros((len(raw_boxes), 17, 3))
        )

        detections: List[Detection] = []
        for i, box in enumerate(raw_boxes):
            x1 = max(0, min(w - 1, int(box[0])))
            y1 = max(0, min(h - 1, int(box[1])))
            x2 = max(0, min(w, int(box[2])))
            y2 = max(0, min(h, int(box[3])))
            if (x2 - x1) < 10 or (y2 - y1) < 10:
                continue

            conf = float(raw_confs[i])
            kp = raw_kps[i] if i < len(raw_kps) else np.zeros((17, 3))

            yaw, pitch = calculate_head_pose_yaw_pitch(kp)
            is_phone = check_phone_posture_multicue(
                kp,
                pitch,
                wrist_ratio_threshold=self.config.phone_wrist_ratio_threshold,
                pitch_threshold=self.config.look_down_pitch_threshold,
            )

            # Map to behavioral classes
            if abs(yaw) >= self.config.head_turn_yaw_threshold:
                cls_name = "side peeking"
                cls_id = 4
            elif is_phone:
                cls_name = "phone using"
                cls_id = 3
            else:
                cls_name = "no cheating"
                cls_id = 2

            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    frame_index=frame_index,
                    keypoints=kp,
                )
            )

        return detections

    def detect_cheating_only(self, frame: np.ndarray, frame_index: int = 0) -> List[Detection]:
        return [
            d for d in self.detect(frame, frame_index)
            if d.class_name in self.config.cheating_classes
        ]

    def _mock_detect(
        self, frame: np.ndarray, frame_index: int, width: int, height: int
    ) -> List[Detection]:
        detections = []
        grid = [
            (int(width * 0.15), int(height * 0.2), int(width * 0.35), int(height * 0.7)),
            (int(width * 0.40), int(height * 0.2), int(width * 0.60), int(height * 0.7)),
            (int(width * 0.65), int(height * 0.2), int(width * 0.85), int(height * 0.7)),
        ]

        for idx, (x1, y1, x2, y2) in enumerate(grid, start=1):
            if idx == 2 and 30 <= (frame_index % 120) <= 80:
                cls_id = 4  # side peeking
                conf = 0.88
            elif idx == 3 and 60 <= (frame_index % 180) <= 120:
                cls_id = 3  # phone using
                conf = 0.93
            else:
                cls_id = 2  # no cheating
                conf = 0.95

            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=self.class_names[cls_id],
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    frame_index=frame_index,
                )
            )

        return detections


def pose_detector_for(demo_config: Any, *, allow_mock: bool = False) -> "PoseClassroomDetector":
    """The pose detector of a Classroom run, at the input size the run asks for (``pose_imgsz``)."""
    imgsz = int(getattr(demo_config, "pose_imgsz", 0) or DEFAULT_CONFIG.pose_input_resolution)
    return PoseClassroomDetector(
        confidence_threshold=getattr(demo_config, "pose_conf", None),
        config=replace(DEFAULT_CONFIG, pose_input_resolution=imgsz),
        allow_mock=allow_mock,
    )

