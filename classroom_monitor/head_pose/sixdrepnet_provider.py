"""Pretrained 6DRepNet head orientation provider with batch inference."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from classroom_monitor.gpu_lock import GPU_LOCK
from classroom_monitor.head_pose.base import HeadOrientationEstimate, HeadOrientationProvider
from classroom_monitor.head_pose.crop import HeadCropExtractor

logger = logging.getLogger("HeadPoseProvider")


SIXDREPNET_INPUT = 224
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def sixdrepnet_input(crops: List[np.ndarray], size: int = SIXDREPNET_INPUT) -> np.ndarray:
    """BGR head crops -> (N, 3, size, size) float32, as SixDRepNet's own torchvision transform
    (Resize(shorter side) -> CenterCrop -> ToTensor -> ImageNet Normalize), without PIL per crop."""
    batch = np.empty((len(crops), 3, size, size), dtype=np.float32)
    for i, crop in enumerate(crops):
        h, w = crop.shape[:2]
        # torchvision Resize(int): the shorter side becomes ``size``, the other keeps the ratio (truncated)
        if h <= w:
            new_h, new_w = size, max(size, int(size * w / h))
        else:
            new_w, new_h = size, max(size, int(size * h / w))
        shrinking = new_h < h or new_w < w
        resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
        top, left = int(round((new_h - size) / 2.0)), int(round((new_w - size) / 2.0))
        square = resized[top:top + size, left:left + size, ::-1]  # BGR -> RGB
        batch[i] = square.transpose(2, 0, 1)
    batch *= 1.0 / 255.0
    batch -= _IMAGENET_MEAN
    batch /= _IMAGENET_STD
    return batch


_BATCH_BUCKETS = (4, 8, 16, 24, 32, 48, 64)


def _pad_batch(batch: np.ndarray) -> np.ndarray:
    """Zero-pad the batch to the next fixed size (the extra rows are dropped after the model)."""
    n = len(batch)
    size = next((b for b in _BATCH_BUCKETS if b >= n), n)
    if size == n:
        return batch
    padded = np.zeros((size,) + batch.shape[1:], dtype=batch.dtype)
    padded[:n] = batch
    return padded


class SixDRepNetHeadOrientationProvider(HeadOrientationProvider):
    """High-Throughput Deep Learning 6DRepNet Head Orientation Estimator with Batch Inference."""

    _shared_model: Optional[object] = None
    _model_lock = threading.Lock()

    def __init__(
        self,
        gpu_id: int = 0,
        dict_path: str = "",
        min_quality: float = 0.35,
        crop_extractor: Optional[HeadCropExtractor] = None,
        model_instance: Optional[object] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.gpu_id = gpu_id
        self.dict_path = dict_path
        self.min_quality = min_quality
        self.crop_extractor = crop_extractor or HeadCropExtractor(min_crop_size=24)
        self.last_batch_size: int = 0
        self.last_forward_time_ms: float = 0.0

        if model_instance is not None:
            SixDRepNetHeadOrientationProvider._shared_model = model_instance
        else:
            self._ensure_model_loaded()

    def _ensure_model_loaded(self):
        with SixDRepNetHeadOrientationProvider._model_lock, GPU_LOCK:
            if SixDRepNetHeadOrientationProvider._shared_model is None:
                try:
                    import torch
                    from sixdrepnet import SixDRepNet
                    effective_gpu = self.gpu_id if torch.cuda.is_available() and self.gpu_id >= 0 else -1
                    SixDRepNetHeadOrientationProvider._shared_model = SixDRepNet(
                        gpu_id=effective_gpu,
                        dict_path=self.dict_path,
                    )
                    logger.info("SixDRepNet model successfully initialized (gpu_id=%s)", effective_gpu)
                except ImportError as e:
                    logger.warning("sixdrepnet package not installed: %s", e)
                    SixDRepNetHeadOrientationProvider._shared_model = None
                except Exception as e:
                    logger.error("Failed to load SixDRepNet weights: %s", e)
                    SixDRepNetHeadOrientationProvider._shared_model = None

    @staticmethod
    def _fp16(model_obj) -> bool:
        """Half precision on the GPU (about twice as fast; VIGIL_HPE_FP16=0 keeps float32)."""
        if os.getenv("VIGIL_HPE_FP16", "1") == "0":
            return False
        if not getattr(model_obj, "_vigil_fp16", False):
            try:
                model_obj.model.half()
                model_obj._vigil_fp16 = True
            except Exception as exc:  # keep float32 rather than fail
                logger.warning("SixDRepNet half precision unavailable: %s", exc)
                return False
        return True

    def estimate(
        self,
        keypoints: np.ndarray,
        bbox: Optional[Tuple[float, float, float, float]] = None,
        seat_baseline_yaw: float = 0.0,
        seat_baseline_pitch: float = 0.0,
        frame: Optional[np.ndarray] = None,
    ) -> HeadOrientationEstimate:
        """Single-crop estimation fallback."""
        self.total_single_calls += 1
        batch_res = self.estimate_batch(
            requests=[{
                "seat_id": "DEFAULT",
                "keypoints": keypoints,
                "bbox": bbox,
                "seat_baseline_yaw": seat_baseline_yaw,
                "seat_baseline_pitch": seat_baseline_pitch,
            }],
            frame=frame,
        )
        return batch_res.get("DEFAULT", HeadOrientationEstimate(source="sixdrepnet", quality=0.0))

    def estimate_batch(
        self,
        requests: List[Dict[str, Any]],
        frame: Optional[np.ndarray] = None,
    ) -> Dict[str, HeadOrientationEstimate]:
        """High-Throughput Batched 6DRepNet Inference on GPU for all eligible seat actors."""
        self.total_batch_calls += 1
        self.total_crops_requested += len(requests)

        results: Dict[str, HeadOrientationEstimate] = {}
        if not requests:
            return results

        if frame is None or frame.size == 0 or SixDRepNetHeadOrientationProvider._shared_model is None:
            self.total_crops_rejected += len(requests)
            for req in requests:
                results[req["seat_id"]] = HeadOrientationEstimate(source="sixdrepnet", quality=0.0)
            return results

        valid_crops: List[np.ndarray] = []
        valid_meta: List[Tuple[str, float, float, float]] = []

        # 1. Extract Crops & Apply Quality Gate
        for req in requests:
            s_id = req["seat_id"]
            kps = req.get("keypoints")
            box = req.get("bbox")
            base_yaw = req.get("seat_baseline_yaw", 0.0)
            base_pitch = req.get("seat_baseline_pitch", 0.0)

            crop, quality = self.crop_extractor.extract_crop(frame=frame, keypoints=kps, bbox=box)
            if crop is None or quality < self.min_quality:
                self.total_crops_rejected += 1
                results[s_id] = HeadOrientationEstimate(source="sixdrepnet", quality=quality)
            else:
                self.total_crops_valid += 1
                valid_crops.append(crop)
                valid_meta.append((s_id, quality, base_yaw, base_pitch))

        if not valid_crops:
            self.last_batch_size = 0
            self.last_forward_time_ms = 0.0
            return results

        model_obj = SixDRepNetHeadOrientationProvider._shared_model

        # 2. Fast Batch Tensor Forward
        try:
            t0 = time.perf_counter()
            self.total_model_forward_calls += 1
            self.batch_sizes.append(len(valid_crops))

            if hasattr(model_obj, "transformations") and hasattr(model_obj, "model"):
                import torch
                from sixdrepnet import utils

                batch = sixdrepnet_input(valid_crops)
                on_gpu = hasattr(model_obj, "gpu") and model_obj.gpu != -1 and torch.cuda.is_available()
                if on_gpu and os.getenv("VIGIL_CUDNN_BENCHMARK", "0") == "1":
                    # Opt-in: a few fixed batch sizes so cuDNN can keep tuned kernels per size.
                    # Measured on an RTX 4060 laptop it gained nothing (forward 14.7 vs 14.9 ms)
                    # and padding adds work, so it is off by default.
                    batch = _pad_batch(batch)
                    if not torch.backends.cudnn.benchmark:
                        torch.backends.cudnn.benchmark = True
                # The model is shared by every Live room: the fp16 conversion and the forward pass
                # must not overlap another room's GPU work (see classroom_monitor/gpu_lock.py).
                with GPU_LOCK:
                    batch_tensor = torch.from_numpy(batch)
                    if on_gpu:
                        batch_tensor = batch_tensor.cuda(model_obj.gpu, non_blocking=True)
                        if self._fp16(model_obj):
                            batch_tensor = batch_tensor.half()
                    pre_ms = (time.perf_counter() - t0) * 1000.0
                    self.preprocess_times_ms.append(pre_ms)
                    t0 = time.perf_counter()

                    with torch.inference_mode():
                        preds = model_obj.model(batch_tensor).float()[: len(valid_crops)]
                        euler = utils.compute_euler_angles_from_rotation_matrices(preds) * 180.0 / np.pi
                        p_arr = euler[:, 0].cpu().numpy()
                        y_arr = euler[:, 1].cpu().numpy()
                        r_arr = euler[:, 2].cpu().numpy()
            else:
                # Mock or fallback predictor
                p_list, y_list, r_list = [], [], []
                for c in valid_crops:
                    p, y, r = model_obj.predict(c)
                    p_list.append(float(p[0]) if hasattr(p, "__getitem__") else float(p))
                    y_list.append(float(y[0]) if hasattr(y, "__getitem__") else float(y))
                    r_list.append(float(r[0]) if hasattr(r, "__getitem__") else float(r))
                p_arr, y_arr, r_arr = np.array(p_list), np.array(y_list), np.array(r_list)

            fwd_ms = (time.perf_counter() - t0) * 1000.0
            self.last_forward_time_ms = fwd_ms
            self.forward_times_ms.append(fwd_ms)
            self.last_batch_size = len(valid_crops)

            # 3. Canonical Normalization & Baseline Subtraction
            for i, (s_id, quality, base_yaw, base_pitch) in enumerate(valid_meta):
                raw_pitch = float(p_arr[i])
                raw_yaw = float(y_arr[i])
                raw_roll = float(r_arr[i])

                canonical_yaw = float(np.clip(raw_yaw, -90.0, 90.0))
                canonical_pitch = float(np.clip(-raw_pitch, -45.0, 60.0))
                canonical_roll = float(np.clip(raw_roll, -90.0, 90.0))

                relative_yaw = float(np.clip(canonical_yaw - base_yaw, -90.0, 90.0))
                relative_pitch = float(np.clip(canonical_pitch - base_pitch, -45.0, 60.0))

                results[s_id] = HeadOrientationEstimate(
                    yaw=relative_yaw,
                    pitch=relative_pitch,
                    roll=canonical_roll,
                    quality=quality,
                    source="sixdrepnet",
                )

        except Exception as e:
            logger.warning("Batched 6DRepNet inference failed: %s", e)
            for s_id, qual, _, _ in valid_meta:
                results[s_id] = HeadOrientationEstimate(source="sixdrepnet", quality=0.0)

        return results
