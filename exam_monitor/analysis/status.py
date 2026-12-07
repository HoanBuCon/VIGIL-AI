from __future__ import annotations


def status_text(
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
    detected_people = face_count if face_count >= 2 else max(face_count, person_count)
    if detected_people >= 2:
        return f"Phát hiện {detected_people} người"
    if suspicious_objects:
        return "Phát hiện điện thoại hoặc tài liệu"
    if is_talking:
        return "Nghi ngờ đang nói chuyện"
    if brightness < 42:
        return "Ánh sáng chưa đạt"
    labels = {"left": "trái", "right": "phải", "up": "trên", "down": "dưới"}
    if eyes_outside_zone:
        return f"Mắt ngoài vùng thi • {labels.get(eye_direction, eye_direction)}"
    if head_direction not in {"center", "unknown"}:
        return f"Đầu lệch khỏi màn hình • {labels.get(head_direction, head_direction)}"
    if direction == "center":
        return "Trong vùng an toàn"
    return f"Nhìn lệch {labels.get(direction, direction)}"
