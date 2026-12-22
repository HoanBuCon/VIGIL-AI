"""Hub sync, live push, pairing and sync status."""

from __future__ import annotations
import threading
import time
from pathlib import Path
from tkinter import messagebox
import cv2
from ..hub_client import DISABLED, OFFLINE, PENDING, SYNCED, UNPAIRED, HubError, SyncStatus
from ..models import MonitoringEvent, SessionInfo
from ..sources import DemoSource, VideoSource
from ..theme import COLORS
from .common import LIVE_THUMB_WIDTH, _with_offset


class HubMixin:
    @staticmethod
    def _source_identity(source) -> tuple[str, str, bool]:
        if isinstance(source, DemoSource):
            return "SIMULATION", "built-in-demo", True
        if isinstance(source, VideoSource):
            return "VIDEO", str(getattr(source, "path", "")), False
        return "CAMERA", "camera:0", False

    def _sync_event(self, session: SessionInfo, event: MonitoringEvent, now: float | None = None) -> None:
        """Queue one AI signal (and its snapshot) for VIGIL Hub. Runs on the worker thread."""
        if not self.hub.configured:
            return
        now = time.monotonic() if now is None else now
        elapsed_ms = max(0.0, (now - self._session_started_monotonic - event.duration_seconds) * 1000.0)
        payload = {
            # Hub event ids are global: prefix the short local id with the session id
            "event_id": f"{session.session_id}-{event.event_id}"[:36],
            "event_type": event.event_type.value,
            "severity": event.severity.value,
            "started_at": _with_offset(event.started_at),
            "ended_at": _with_offset(event.ended_at),
            "duration_seconds": round(event.duration_seconds, 2),
            "session_elapsed_ms": round(elapsed_ms, 1),
            "confidence": round(float(event.confidence), 3),
            "label": event.label,
            "reason": event.reason,
            "capability_health": self._capability_health(),
        }
        evidence = event.evidence_path if event.evidence_path and Path(event.evidence_path).is_file() else None
        self.hub.add_event(session.session_id, payload, evidence)

    def _capability_health(self) -> dict[str, str]:
        if isinstance(self.source, DemoSource):
            return {"face": "MOCK", "objects": "MOCK", "audio": "MOCK"}
        analyzer = self.analyzer
        backend = getattr(analyzer, "backend_name", "") or ""
        return {
            "face": "ENABLED" if analyzer and "MediaPipe" in backend else ("DEGRADED" if analyzer else "DISABLED"),
            "objects": "ENABLED" if analyzer and getattr(analyzer, "_object_detector", None) is not None else "DISABLED",
            "audio": "ENABLED" if self._audio_confirmation_enabled else "DISABLED",
        }

    def _push_live(self, session: SessionInfo, display, result, frames: int, fps_started: float, now: float) -> None:
        """Latest state (and a small frame) for the Hub's video wall. Worker thread, every 2 s."""
        if not self.hub.configured:
            return
        jpeg = None
        if bool(self.settings.get("hub_live_preview", True)):
            height, width = display.shape[:2]
            scale = LIVE_THUMB_WIDTH / max(1, width)
            small = cv2.resize(display, (LIVE_THUMB_WIDTH, max(1, int(height * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else display
            ok, encoded = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            jpeg = encoded.tobytes() if ok else None
        labels = {"center": "THẲNG", "left": "TRÁI", "right": "PHẢI", "up": "TRÊN", "down": "DƯỚI", "unknown": "—"}
        if result.face_count == 0:
            eye = "—"
        elif not result.calibrated:
            eye = "ĐANG HỌC"
        else:
            eye = f"NGOÀI • {labels.get(result.eye_direction, '—')}" if result.eyes_outside_zone else "TRONG VÙNG"
        status = {
            "fps": round(frames / max(0.001, now - fps_started), 1),
            "eye": eye,
            "head": labels.get(result.head_direction, "—") if result.face_count else "—",
            "people": int(result.detected_people_count),
            "alerts": len(session.events),
            "risk_score": session.risk_score,
            "calibrated": bool(result.calibrated),
            "capability_health": self._capability_health(),
            "source_kind": self._source_identity(self.source)[0],
            "frame_count": frames,
        }
        self.hub.update_live(session.session_id, status, jpeg)

    def _load_hub_exams(self) -> None:
        if not self.hub.configured:
            return
        threading.Thread(target=lambda: self._put_message("hub_exams", self.hub.list_exams()), daemon=True, name="hub-exams").start()

    def _pair_hub(self) -> None:
        url = self.hub_url_var.get().strip()
        code = self.hub_code_var.get().strip()
        if not url or not code:
            self._toast("Nhập địa chỉ Hub và mã ghép nối", danger=True)
            return
        self.hub_pair_button.configure(state="disabled", text="ĐANG GHÉP…")

        def work() -> None:
            try:
                device = self.hub.pair(url, code)
                self._put_message("hub_paired", {"ok": True, "device": device})
            except HubError as exc:
                self._put_message("hub_paired", {"ok": False, "error": str(exc)})

        threading.Thread(target=work, daemon=True, name="hub-pair").start()

    def _on_hub_paired(self, result: dict) -> None:
        self.hub_pair_button.configure(state="normal", text="GHÉP NỐI")
        if not result.get("ok"):
            self._toast(result.get("error") or "Ghép nối thất bại", danger=True)
            self.hub_status_label.configure(text=result.get("error") or "", fg=COLORS["danger"])
            return
        self.settings["hub_url"] = self.hub.base_url
        self.settings["hub_token"] = self.hub.token
        self._save_settings()
        self.hub_code_var.set("")
        self._toast("Đã ghép nối VIGIL Hub")
        self._on_sync_status(self.hub.status())
        self._load_hub_exams()

    def _unpair_hub(self) -> None:
        if self.monitoring:
            self._toast("Hãy kết thúc phiên trước khi ngắt kết nối", danger=True)
            return
        if not messagebox.askyesno("Ngắt kết nối VIGIL Hub",
                                   "Máy này sẽ chỉ lưu dữ liệu tại chỗ. Các mục chưa gửi vẫn được giữ lại.\nTiếp tục?", parent=self):
            return
        self.settings.pop("hub_token", None)
        self._save_settings()
        self.hub.configure(self.hub.base_url, "")
        self._hub_exams = []
        self.exam_entry.configure(values=())
        self._on_sync_status(self.hub.status())

    def _on_sync_status(self, status: SyncStatus) -> None:
        texts = {
            DISABLED: ("●  CHỈ LƯU TRÊN MÁY", COLORS["text_dim"], "Chưa ghép nối VIGIL Hub"),
            SYNCED: ("●  ĐÃ ĐỒNG BỘ", COLORS["good"], f"VIGIL Hub: {status.hub_url}"),
            PENDING: ("●  ĐANG GỬI", COLORS["warning"], f"Còn {status.pending} mục chờ gửi"),
            OFFLINE: ("●  MẤT KẾT NỐI HUB", COLORS["danger"], f"{status.pending} mục được giữ trên máy, sẽ gửi lại khi có mạng"),
            UNPAIRED: ("●  CẦN GHÉP NỐI LẠI", COLORS["danger"], "Hub đã thu hồi thiết bị này; dữ liệu vẫn lưu trên máy"),
        }
        badge, color, detail = texts.get(status.state, texts[DISABLED])
        if status.failed:
            detail += f" • {status.failed} mục bị Hub từ chối"
        if hasattr(self, "sync_badge"):
            self.sync_badge.configure(text=badge, fg=color)
            self.sync_detail.configure(text=detail)
        if hasattr(self, "dashboard_values"):
            short = {DISABLED: "TẠI CHỖ", SYNCED: "ĐÃ ĐỒNG BỘ", PENDING: f"CHỜ {status.pending}", OFFLINE: "MẤT MẠNG", UNPAIRED: "LỖI GHÉP"}
            self.dashboard_values["mode"].configure(text=short.get(status.state, "—"), fg=color)
        if hasattr(self, "hub_status_label"):
            extra = f"\nLỗi gần nhất: {status.last_error}" if status.last_error else ""
            self.hub_status_label.configure(text=f"Trạng thái: {badge.strip('● ').strip()} — {detail}{extra}", fg=color)
