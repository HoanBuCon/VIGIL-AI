from __future__ import annotations


def parse_detections(detected) -> list[tuple[str, float, tuple[int, int, int, int]]]:
    """Convert a MediaPipe ObjectDetector result into (label, score, (x, y, w, h)) tuples."""
    objects: list[tuple[str, float, tuple[int, int, int, int]]] = []
    for detection in detected.detections:
        if not detection.categories:
            continue
        category = detection.categories[0]
        label = (category.category_name or "").lower()
        box = detection.bounding_box
        objects.append(
            (
                label,
                float(category.score or 0.0),
                (int(box.origin_x), int(box.origin_y), int(box.width), int(box.height)),
            )
        )
    return objects


def create_object_detector(model_path, base_options_cls, running_mode_cls):
    """EfficientDet object detector, or None when the model is missing or cannot start."""
    if not model_path.exists():
        return None
    try:
        from mediapipe.tasks.python.vision import ObjectDetector, ObjectDetectorOptions

        options = ObjectDetectorOptions(
            base_options=base_options_cls(model_asset_path=str(model_path)),
            running_mode=running_mode_cls.IMAGE,
            max_results=8,
            score_threshold=0.32,
            category_allowlist=["person", "cell phone", "book"],
        )
        return ObjectDetector.create_from_options(options)
    except Exception:
        return None
