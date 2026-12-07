"""Dashboard/events/report refresh, bookmark review and exports."""

from __future__ import annotations
import csv
import json
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, simpledialog
from PIL import Image, ImageTk
from ..hub_client import PENDING
from ..models import REVIEW_LABELS, MonitoringEvent, ProctorBookmark, Severity, normalize_review_status
from ..theme import COLORS, FONTS
from .widgets import PillButton


class ReviewMixin:
    def _refresh_dashboard(self) -> None:
        sessions = self.store.list_sessions()
        self.dashboard_values["sessions"].configure(text=str(len(sessions)))
        latest = self.last_session
        if latest is None and sessions:
            recent = sessions[0]
            events = recent.get("events", [])
            risk = recent.get("risk_score", 0)
        elif latest:
            events = latest.events
            risk = latest.risk_score
        else:
            events, risk = [], 0
        self.dashboard_values["events"].configure(text=str(len(events)))
        self.dashboard_values["risk"].configure(text=f"{risk:02d}")
        self.dashboard_values["risk"].configure(fg=self._risk_color(risk))
        for child in self.dashboard_recent.winfo_children():
            child.destroy()
        if not sessions:
            tk.Label(
                self.dashboard_recent,
                text="Chưa có phiên giám sát nào.\nBắt đầu bằng chế độ mô phỏng để xem thử.",
                justify="left",
                bg=COLORS["surface"],
                fg=COLORS["text_muted"],
                font=FONTS["small"],
            ).pack(anchor="w", pady=8)
            return
        for data in sessions[:4]:
            row = tk.Frame(self.dashboard_recent, bg=COLORS["surface"])
            row.pack(fill="x", pady=6)
            tk.Label(row, text=data.get("candidate_id", "—"), bg=COLORS["surface"], fg=COLORS["text"], font=FONTS["body_medium"]).pack(anchor="w")
            meta = f"{data.get('source_name', '—')}  •  {len(data.get('events', []))} sự kiện  •  risk {data.get('risk_score', 0):02d}"
            tk.Label(row, text=meta, bg=COLORS["surface"], fg=COLORS["text_dim"], font=FONTS["small"]).pack(anchor="w", pady=(2, 0))

    def _current_events(self) -> list[MonitoringEvent]:
        if self.session:
            return self.session.events
        if self.last_session:
            return self.last_session.events
        return []

    def _load_latest_session(self) -> None:
        if self.monitoring:
            self._toast("Hãy kết thúc phiên hiện tại trước khi mở lịch sử", danger=True)
            return
        sessions = self.store.list_sessions()
        if not sessions:
            self._toast("Chưa có phiên đã lưu")
            return
        loaded = self.store.load_session(sessions[0].get("session_id", ""))
        if loaded is None:
            self._toast("Không thể đọc phiên đã lưu", danger=True)
            return
        self.last_session = loaded
        self._refresh_events()
        self._refresh_report()
        self._toast(f"Đã mở phiên {loaded.session_id}")

    def _current_bookmarks(self) -> list[ProctorBookmark]:
        if self.session:
            return self.session.bookmarks
        if self.last_session:
            return self.last_session.bookmarks
        return []

    def _refresh_events(self) -> None:
        for item in self.event_tree.get_children():
            self.event_tree.delete(item)
        for event in reversed(self._current_events()):
            time_text = event.started_at.split("T")[-1]
            self.event_tree.insert(
                "",
                "end",
                iid=f"ai:{event.event_id}",
                values=(time_text, event.label, event.severity_label, f"{event.duration_seconds:.1f}s", f"{event.confidence * 100:.0f}%", event.review_label),
            )
        for bookmark in reversed(self._current_bookmarks()):
            time_text = bookmark.captured_at.split("T")[-1]
            self.event_tree.insert(
                "",
                "end",
                iid=f"bookmark:{bookmark.bookmark_id}",
                values=(
                    time_text,
                    "Khung hình được đánh dấu thủ công",
                    "THỦ CÔNG",
                    f"{bookmark.session_elapsed_ms / 1000:.1f}s",
                    "—",
                    REVIEW_LABELS.get(bookmark.review_decision, bookmark.review_decision),
                ),
            )

    def _review_selected_event(self) -> None:
        selected = self.event_tree.selection()
        if not selected:
            self._toast("Hãy chọn một sự kiện trước")
            return
        selected_id = selected[0]
        if selected_id.startswith("bookmark:"):
            bookmark_id = selected_id.split(":", 1)[1]
            bookmark = next((item for item in self._current_bookmarks() if item.bookmark_id == bookmark_id), None)
            if bookmark is not None:
                self._open_bookmark_viewer(bookmark)
            return
        event_id = selected_id.split(":", 1)[-1]
        events = self._current_events()
        event = next((item for item in events if item.event_id == event_id), None)
        if event is None:
            return
        note = simpledialog.askstring("Xem lại cảnh báo", f"{event.label}\n{event.reason}\n\nGhi chú của giám thị:", parent=self)
        if note is None:
            return
        event.review_status = "INCONCLUSIVE"  # seen and noted here; the decision is taken on VIGIL Hub
        event.reviewer_note = note.strip()
        target = self.session or self.last_session
        if target:
            self.store.save_session(target)
        self._refresh_events()
        self._toast("Đã cập nhật trạng thái cảnh báo")

    def _open_bookmark_viewer(self, bookmark: ProctorBookmark) -> None:
        window = tk.Toplevel(self)
        window.title(f"Khung hình đánh dấu {bookmark.bookmark_id}")
        window.geometry("900x680")
        window.configure(bg=COLORS["bg"])
        window.transient(self)

        header = tk.Frame(window, bg=COLORS["surface"])
        header.pack(fill="x")
        tk.Label(
            header,
            text="KHUNG HÌNH ĐÁNH DẤU THỦ CÔNG",
            bg=COLORS["surface"],
            fg=COLORS["text"],
            font=FONTS["h2"],
        ).pack(side="left", padx=16, pady=12)
        tk.Label(
            header,
            text=f"{bookmark.source_kind} • frame {bookmark.frame_id} • {bookmark.session_elapsed_ms / 1000:.1f}s",
            bg=COLORS["surface"],
            fg=COLORS["text_muted"],
            font=FONTS["mono"],
        ).pack(side="right", padx=16)

        image_label = tk.Label(window, bg=COLORS["video_bg"], fg=COLORS["text_muted"])
        image_label.pack(fill="both", expand=True, padx=16, pady=12)
        original = None
        if bookmark.snapshot_path:
            try:
                root = self.store.evidence_dir.resolve()
                image_path = Path(bookmark.snapshot_path).resolve()
                image_path.relative_to(root)
                original = Image.open(image_path).convert("RGB")
            except (OSError, ValueError):
                original = None
        zoom = {"value": 1.0}

        def render() -> None:
            if original is None:
                image_label.configure(text=f"Ảnh không khả dụng\n{bookmark.error_message or ''}", image="")
                return
            max_width, max_height = 840, 490
            scale = min(max_width / original.width, max_height / original.height) * zoom["value"]
            size = (max(1, int(original.width * scale)), max(1, int(original.height * scale)))
            photo = ImageTk.PhotoImage(original.resize(size, Image.Resampling.LANCZOS))
            image_label.configure(image=photo, text="")
            image_label.image = photo

        def change_zoom(delta: float) -> None:
            zoom["value"] = min(2.0, max(0.5, zoom["value"] + delta))
            render()

        render()
        footer = tk.Frame(window, bg=COLORS["surface"])
        footer.pack(fill="x", padx=16, pady=(0, 16))
        tk.Label(
            footer,
            text=bookmark.note or "Không có ghi chú ban đầu.",
            wraplength=420,
            justify="left",
            bg=COLORS["surface"],
            fg=COLORS["text_muted"],
            font=FONTS["body"],
        ).pack(side="left", padx=10, pady=10)
        PillButton(footer, text="−", variant="secondary", command=lambda: change_zoom(-0.25), padx=12, pady=6).pack(side="left", padx=3)
        PillButton(footer, text="+", variant="secondary", command=lambda: change_zoom(0.25), padx=12, pady=6).pack(side="left", padx=3)
        for decision, label in (
            ("INCONCLUSIVE", "CHƯA ĐỦ CĂN CỨ"),
            ("REJECTED", "BỎ QUA"),
            ("CONFIRMED", "XÁC NHẬN QUAN SÁT"),
        ):
            PillButton(
                footer,
                text=label,
                variant="secondary",
                command=lambda value=decision: self._review_local_bookmark(bookmark, value, window),
                padx=10,
                pady=6,
            ).pack(side="right", padx=3)

    def _review_local_bookmark(self, bookmark: ProctorBookmark, decision: str, window: tk.Toplevel) -> None:
        note = simpledialog.askstring(
            "Quyết định của giám thị",
            "Ghi chú cho quyết định này:",
            initialvalue=bookmark.note,
            parent=window,
        )
        if note is None:
            return
        previous = bookmark.review_decision
        bookmark.review_decision = decision
        bookmark.note = note.strip()
        bookmark.review_history.append(
            {
                "previous_decision": previous,
                "decision": decision,
                "reviewer_id": "VIGIL_One",
                "note": bookmark.note,
                "reviewed_at": datetime.now().isoformat(timespec="seconds"),
            }
        )
        target = self.session or self.last_session
        if target:
            self.store.save_session(target)
        self._refresh_events()
        window.destroy()
        self._toast("Đã lưu quyết định của giám thị")

    def _refresh_report(self) -> None:
        session = self.session or self.last_session
        if not session:
            return
        risk = session.risk_score
        self.report_risk.configure(text=f"{risk:02d}", fg=self._risk_color(risk))
        duration = session.duration_seconds
        self.report_session_label.configure(text=f"{session.session_id}  •  {session.candidate_id}  •  {session.exam_name}")
        self.report_meta.configure(
            text=f"Thời lượng: {duration / 60:.1f} phút\nNguồn: {session.source_name}\nSự kiện: {len(session.events)}"
            + (f"\nFPS trung bình: {session.average_fps:.1f}" if self.debug_mode else "")
        )
        counts = {Severity.LOW: 0, Severity.MEDIUM: 0, Severity.HIGH: 0}
        for event in session.events:
            if event.severity in counts:
                counts[event.severity] += 1
        reviewed = sum(normalize_review_status(event.review_status) != "PENDING" for event in session.events)
        text = (
            f"Phiên thi ghi nhận {len(session.events)} sự kiện: {counts[Severity.HIGH]} mức cao, "
            f"{counts[Severity.MEDIUM]} mức trung bình và {counts[Severity.LOW]} mức thấp. "
            f"Hiện có {reviewed}/{len(session.events)} cảnh báo đã được giám thị xem lại.\n\n"
            "Mức ưu tiên rà soát dùng để sắp xếp phiên cần kiểm tra, không phải điểm kết luận gian lận. "
            "Cần xem ảnh bằng chứng, bối cảnh kỳ thi và ghi chú của giám thị trước khi đưa ra quyết định."
        )
        self.report_text.configure(state="normal")
        self.report_text.delete("1.0", "end")
        self.report_text.insert("1.0", text)
        self.report_text.configure(state="disabled")
        self._draw_report_chart()

    def _draw_report_chart(self) -> None:
        if not hasattr(self, "report_canvas"):
            return
        canvas = self.report_canvas
        canvas.delete("all")
        width = max(320, canvas.winfo_width())
        height = max(120, canvas.winfo_height())
        session = self.session or self.last_session
        severities = [
            (Severity.LOW, "THẤP", COLORS["info"]),
            (Severity.MEDIUM, "TRUNG BÌNH", COLORS["warning"]),
            (Severity.HIGH, "CAO", COLORS["danger"]),
        ]
        counts = {severity: 0 for severity, _, _ in severities}
        if session:
            for event in session.events:
                if event.severity in counts:
                    counts[event.severity] += 1
        max_count = max(1, max(counts.values(), default=1))
        bar_width = max(45, min(90, width // 7))
        gap = (width - bar_width * 3) / 4
        for idx, (severity, label, color) in enumerate(severities):
            x1 = gap + idx * (bar_width + gap)
            bar_h = (height - 55) * counts[severity] / max_count
            y1 = height - 28 - bar_h
            canvas.create_rectangle(x1, y1, x1 + bar_width, height - 28, fill=color, outline="")
            canvas.create_text(x1 + bar_width / 2, max(10, y1 - 10), text=str(counts[severity]), fill=COLORS["text"], font=FONTS["body_medium"])
            canvas.create_text(x1 + bar_width / 2, height - 13, text=label, fill=COLORS["text_dim"], font=FONTS["tiny"])

    def _export_json(self) -> None:
        session = self.session or self.last_session
        if not session:
            self._toast("Chưa có báo cáo để xuất")
            return
        path = filedialog.asksaveasfilename(
            title="Xuất báo cáo JSON",
            defaultextension=".json",
            initialfile=f"bao_cao_{session.session_id}.json",
            filetypes=[("JSON", "*.json")],
        )
        if path:
            Path(path).write_text(json.dumps(session.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
            self._toast("Đã xuất báo cáo JSON")

    def _export_csv(self) -> None:
        session = self.session or self.last_session
        if not session:
            self._toast("Chưa có báo cáo để xuất")
            return
        path = filedialog.asksaveasfilename(
            title="Xuất danh sách sự kiện",
            defaultextension=".csv",
            initialfile=f"su_kien_{session.session_id}.csv",
            filetypes=[("CSV", "*.csv")],
        )
        if path:
            with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["ID", "Nguồn", "Loại", "Mức độ", "Bắt đầu", "Thời lượng", "Tin cậy", "Lý do", "Trạng thái", "Ghi chú", "Ảnh", "SHA-256"])
                for event in session.events:
                    writer.writerow([event.event_id, "AI_SIGNAL", event.label, event.severity_label, event.started_at, event.duration_seconds, event.confidence, event.reason, normalize_review_status(event.review_status), event.reviewer_note, event.evidence_path, ""])
                for bookmark in session.bookmarks:
                    writer.writerow([
                        bookmark.bookmark_id,
                        "PROCTOR_BOOKMARK",
                        "Khung hình được đánh dấu thủ công",
                        "HUMAN",
                        bookmark.captured_at,
                        bookmark.session_elapsed_ms / 1000,
                        "",
                        "Khung hình do người dùng chọn",
                        bookmark.review_decision,
                        bookmark.note,
                        bookmark.snapshot_path,
                        bookmark.sha256,
                    ])
            self._toast("Đã xuất danh sách CSV")
