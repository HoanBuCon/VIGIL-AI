"""Monitoring session lifecycle: start/stop, worker loop, frame queue and live metrics."""

from __future__ import annotations
import queue
import threading
import time
import uuid
from concurrent.futures import wait
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import cv2
from PIL import Image, ImageTk
from ..audio import VoiceActivityDetector, speech_is_confirmed
from ..clip_recorder import ClipRecorder
from ..session_recorder import SessionRecorder
from ..engine import GazeAnalyzer
from ..overlay import OverlayRenderer
from ..models import EventType, MonitoringEvent, ProctorBookmark, SessionInfo, Severity
from ..sources import CameraSource, DemoSource, FrameSource, VideoSource
from ..theme import COLORS
from .common import _with_offset, wait_for_worker_shutdown, persist_local_bookmark


class SessionMixin:
    def _quick_demo(self) -> None:
        self.source_var.set("Mô phỏng có sẵn")
        self._show_page("monitor")
        if not self.monitoring:
            self.after(150, self.start_session)

    def _source_changed(self, _event=None) -> None:
        if self.source_var.get() == "Video từ máy":
            self.video_picker.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        else:
            self.video_picker.grid_forget()

    def _pick_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn video phiên thi",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("Tất cả tệp", "*.*")],
        )
        if path:
            self._video_path = Path(path)
            self.video_picker.configure(text=self._video_path.name[:28])

    def start_session(self) -> None:
        if self.monitoring:
            return
        if self._worker and self._worker.is_alive():
            messagebox.showwarning(
                "Đang đóng phiên trước",
                "Bộ phân tích đang giải phóng camera. Hãy thử lại sau một giây.",
                parent=self,
            )
            return
        candidate = self.candidate_entry.get().strip() or "SV-DEMO-001"
        exam = self.exam_entry.get().strip() or "Kỳ thi thử nghiệm"
        exam_id = next((e["id"] for e in self._hub_exams if e.get("name") == exam), None)
        source_label = self.source_var.get()
        try:
            if source_label == "Camera trực tiếp":
                source: FrameSource = CameraSource(0)
            elif source_label == "Video từ máy":
                if not self._video_path:
                    self._pick_video()
                if not self._video_path:
                    return
                source = VideoSource(self._video_path)
            else:
                source = DemoSource()
        except Exception as exc:
            messagebox.showerror("Không thể mở nguồn hình ảnh", str(exc), parent=self)
            return

        if hasattr(source, "capture") and not source.capture.isOpened():
            source.release()
            messagebox.showerror("Không thể mở nguồn hình ảnh", "Hãy kiểm tra quyền camera hoặc chọn một video khác.", parent=self)
            return

        self.source = source
        self._save_evidence_enabled = bool(self.save_evidence_var.get())
        self._show_landmarks_enabled = bool(self.landmark_var.get())
        self._audio_confirmation_enabled = bool(self.audio_confirmation_var.get())
        self._allowed_materials = {"book"} if self.allow_book_var.get() else set()
        session_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4].upper()
        self.session = SessionInfo(
            session_id=session_id,
            candidate_id=candidate,
            exam_name=exam,
            started_at=datetime.now().isoformat(timespec="seconds"),
            source_name=source.label,
            exam_id=exam_id,
        )
        source_kind, _ref, simulation = self._source_identity(source)
        self.hub.open_session(session_id, {
            "candidate_ref": candidate,
            "exam_id": exam_id,
            "exam_name": exam,
            "source_kind": source_kind,
            "simulation": simulation,
            "started_at": _with_offset(self.session.started_at),
        })
        self._last_live_push = 0.0
        self.detector.reset()
        self.last_raw_frame = None
        self.last_display_frame = None
        self._alert_toast_until = 0.0
        self._alert_toast_priority = -1
        self._drain_worker_queues()
        for event_type, var in self.setting_vars.items():
            self.detector.set_threshold(event_type, var.get())
        self.monitoring = True
        self._session_started_monotonic = time.monotonic()
        self._stop_worker.clear()
        self.start_button.configure(state="disabled")
        self.start_button.configure(text="ĐANG GIÁM SÁT…")
        self.start_button.grid_remove()
        self.stop_button.configure(state="normal")
        self.stop_button.grid(row=0, column=0, sticky="ew")
        self.bookmark_button.configure(state="normal")
        self.source_combo.configure(state="disabled")
        self.candidate_entry.configure(state="disabled")
        self.exam_entry.configure(state="disabled")
        self.global_status_dot.configure(fg=COLORS["good"])
        self.global_status.configure(text="Đang giám sát", fg=COLORS["text"])
        self.live_dot.configure(fg=COLORS["danger"])
        self.live_title.configure(text=f"LIVE  •  {candidate}", fg=COLORS["text"])
        self.session_status.configure(text="Đang khởi tạo bộ phân tích…", fg=COLORS["text"])
        self._worker = threading.Thread(target=self._monitoring_loop, daemon=False, name="monitoring-worker")
        self._worker.start()
        self._toast("Phiên giám sát đã bắt đầu")

    def _capture_bookmark(self) -> None:
        """Freeze the current prepared frame, then persist it on the I/O worker."""
        if not self.monitoring or self.session is None or self.last_raw_frame is None:
            self._toast("Chưa có frame đang giám sát để đánh dấu", danger=True)
            return
        frame = self.last_raw_frame.copy()
        session = self.session
        frame_id = session.frame_count
        elapsed_ms = max(0.0, (time.monotonic() - self._session_started_monotonic) * 1000.0)
        note = simpledialog.askstring(
            "Đánh dấu frame nghi ngờ",
            "Mô tả hành vi quan sát được (không tự động kết luận gian lận):",
            parent=self,
        )
        if note is None:
            return
        source_kind, source_ref, simulation = self._source_identity(self.source)

        future = self._bookmark_executor.submit(
            persist_local_bookmark,
            self.store.evidence_dir,
            session_id=session.session_id,
            frame_id=frame_id,
            session_elapsed_ms=elapsed_ms,
            frame=frame,
            note=note.strip(),
            source_kind=source_kind,
            source_ref=source_ref,
            simulation=simulation,
        )
        with self._bookmark_futures_lock:
            self._bookmark_futures.add(future)

        def completed(done_future) -> None:
            try:
                self._put_message("bookmark_saved", done_future.result())
            except Exception as exc:
                self._put_message("error", f"Không thể lưu bookmark: {exc}")

        future.add_done_callback(completed)
        self._toast("Đang lưu frame đã đánh dấu…")

    def _monitoring_loop(self) -> None:
        assert self.source is not None and self.session is not None
        source = self.source
        session = self.session
        is_demo = isinstance(source, DemoSource)
        audio_detector: VoiceActivityDetector | None = None
        if not is_demo:
            if self.analyzer is None:
                self._put_message("status", "Đang tải MediaPipe Face Landmarker…")
                self.analyzer = GazeAnalyzer()
            self.analyzer.set_allowed_materials(self._allowed_materials)
            self.analyzer.begin_calibration()
            if self._audio_confirmation_enabled:
                audio_detector = VoiceActivityDetector()
                audio_state = audio_detector.start()
                if audio_state.available:
                    audio_note = f" Microphone: {audio_state.device_name}."
                else:
                    audio_note = " Không mở được microphone; dùng nhịp môi dự phòng."
            else:
                audio_note = " Xác nhận microphone đang tắt."
            self._put_message(
                "status",
                f"Đã khởi tạo {self.analyzer.backend_name}.{audio_note} Nhìn thẳng để hiệu chỉnh.",
            )
        else:
            self._put_message("status", "Đang chạy kịch bản mô phỏng 35 giây.")

        frames = 0
        fps_started = time.monotonic()
        last_emit = 0.0
        # Hub only: a short MP4 around each signal (local review keeps using the snapshot)
        clips = recorder = None
        if self.hub.configured and self._save_evidence_enabled:
            clips = ClipRecorder(lambda event_id, path: self.hub.add_clip(session.session_id, event_id, path))
        if self.hub.configured:
            # The whole session on video for VIGIL Hub (one file per session once it ends)
            recorder = SessionRecorder(
                self.store.evidence_dir.parent / "recordings" / session.session_id,
                lambda seq, path, start_ms, duration_s: self.hub.add_video_segment(session.session_id, seq, start_ms, duration_s, path),
                started=self._session_started_monotonic)
        try:
            while not self._stop_worker.is_set():
                ok, frame = source.read()
                if not ok or frame is None:
                    interrupted = MonitoringEvent(
                        event_id=uuid.uuid4().hex[:10].upper(),
                        session_id=session.session_id,
                        event_type=EventType.CAMERA_INTERRUPTED,
                        severity=Severity.HIGH,
                        started_at=datetime.now().isoformat(timespec="seconds"),
                        ended_at=datetime.now().isoformat(timespec="seconds"),
                        duration_seconds=0.0,
                        reason="Nguồn camera hoặc video bị gián đoạn.",
                        confidence=1.0,
                    )
                    session.events.append(interrupted)
                    self._sync_event(session, interrupted)
                    self._put_message("event", interrupted)
                    self._put_message("error", "Không nhận được khung hình từ nguồn đã chọn.")
                    break
                now = time.monotonic()
                result = source.last_result if is_demo else self.analyzer.analyze(frame, now)
                if audio_detector is not None:
                    audio_state = audio_detector.snapshot()
                    confirmed_talking = speech_is_confirmed(
                        result.talking_score,
                        result.is_talking,
                        audio_state,
                    )
                    status_text = self.analyzer._status_text(
                        result.direction,
                        result.face_count,
                        result.person_count,
                        result.brightness,
                        confirmed_talking,
                        result.suspicious_objects,
                        result.eye_direction,
                        result.head_direction,
                        result.eyes_outside_zone,
                    )
                    result = replace(
                        result,
                        is_talking=confirmed_talking,
                        audio_available=audio_state.available,
                        voice_detected=audio_state.voice_active,
                        audio_level_db=audio_state.level_db,
                        status_text=status_text,
                    )
                if clips is not None:
                    clips.push(frame, now)
                if recorder is not None:
                    recorder.push(frame, now)
                created = self.detector.update(result, session.session_id, now)
                if created:
                    for event in created:
                        if self._save_evidence_enabled:
                            path = self.store.evidence_dir / f"{session.session_id}_{event.event_id}.jpg"
                            cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                            event.evidence_path = str(path)
                        if clips is not None:
                            clips.request(f"{session.session_id}-{event.event_id}"[:36],
                                          self.store.evidence_dir / f"{session.session_id}_{event.event_id}.mp4", now)
                        session.events.append(event)
                        self._sync_event(session, event, now)
                        self._put_message("event", event)

                display = OverlayRenderer.draw(frame, result, show_landmarks=self._show_landmarks_enabled)
                if now - self._last_live_push >= 2.0:
                    self._last_live_push = now
                    self._push_live(session, display, result, frames, fps_started, now)
                frames += 1
                elapsed = max(0.001, now - fps_started)
                fps = frames / elapsed
                session.frame_count = frames
                session.average_fps = fps
                if now - last_emit >= 1 / 24:
                    self._put_frame(display, frame, result, fps)
                    last_emit = now
                if is_demo:
                    time.sleep(1 / 30)
        except Exception as exc:
            self._put_message("error", f"Bộ phân tích gặp lỗi: {exc}")
        finally:
            if audio_detector is not None:
                audio_detector.stop()
            if recorder is not None:
                recorder.close()
            if clips is not None:
                clips.close()
            source.release()
            self._put_message("worker_stopped", None)

    def _put_frame(self, display, raw, result, fps) -> None:
        item = ("frame", display, raw, result, fps)
        try:
            self._frame_queue.put_nowait(item)
        except queue.Full:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frame_queue.put_nowait(item)
            except queue.Full:
                pass

    def _put_message(self, kind: str, payload) -> None:
        self._message_queue.put_nowait((kind, payload))

    def _drain_worker_queues(self) -> None:
        for worker_queue in (self._frame_queue, self._message_queue):
            try:
                while True:
                    worker_queue.get_nowait()
            except queue.Empty:
                pass

    def _poll_frames(self) -> None:
        try:
            while True:
                self._handle_worker_message(self._message_queue.get_nowait())
        except queue.Empty:
            pass
        latest_frame = None
        try:
            while True:
                item = self._frame_queue.get_nowait()
                if item[0] == "frame":
                    latest_frame = item
        except queue.Empty:
            pass
        if latest_frame:
            _, display, raw, result, fps = latest_frame
            self.last_display_frame = display
            self.last_raw_frame = raw
            self.last_result = result
            self._fps = fps
            self._render_video(display)
            self._update_live_metrics(result, fps)
        self.after(35, self._poll_frames)

    def _handle_worker_message(self, item) -> None:
        kind, payload = item
        if kind == "status":
            self.session_status.configure(text=payload, fg=COLORS["text_muted"])
        elif kind == "event":
            self._on_new_event(payload)
        elif kind == "error":
            self.session_status.configure(text=payload, fg=COLORS["danger"])
            self._toast(payload, danger=True)
        elif kind == "worker_stopped" and self.monitoring and not self._stop_worker.is_set():
            self.after(100, self.stop_session)
        elif kind == "bookmark_saved":
            self._on_bookmark_saved(payload)
        elif kind == "sync":
            self._on_sync_status(payload)
        elif kind == "hub_exams":
            self._hub_exams = payload or []
            names = [e["name"] for e in self._hub_exams]
            self.exam_entry.configure(values=names)
            if names and not self.monitoring and self.exam_var.get() in ("", "Kỳ thi thử nghiệm"):
                self.exam_var.set(names[0])
        elif kind == "hub_paired":
            self._on_hub_paired(payload)

    def _on_bookmark_saved(self, bookmark: ProctorBookmark) -> None:
        with self._bookmark_futures_lock:
            self._bookmark_futures = {future for future in self._bookmark_futures if not future.done()}
        target = self.session if self.session and self.session.session_id == bookmark.session_id else self.last_session
        if target is None or target.session_id != bookmark.session_id:
            return
        if any(item.bookmark_id == bookmark.bookmark_id for item in target.bookmarks):
            return
        target.bookmarks.append(bookmark)
        self.store.save_session(target)
        if bookmark.evidence_status == "READY" and bookmark.snapshot_path:
            self.hub.add_bookmark(target.session_id, {
                "request_id": bookmark.request_id,
                "frame_id": bookmark.frame_id,
                "session_elapsed_ms": round(bookmark.session_elapsed_ms, 1),
                "captured_at": _with_offset(bookmark.captured_at),
                "note": bookmark.note,
                "source_kind": bookmark.source_kind,
                "width": bookmark.coordinate_space.get("width", 0),
                "height": bookmark.coordinate_space.get("height", 0),
            }, bookmark.snapshot_path)
        if self._page_name == "events":
            self._refresh_events()
        if bookmark.evidence_status == "READY":
            self._toast("Đã lưu khung hình đánh dấu")
        else:
            self._toast(f"Bookmark đã ghi nhận nhưng ảnh lỗi: {bookmark.error_message}", danger=True)

    def _render_video(self, frame) -> None:
        width = max(320, self.video_label.winfo_width())
        height = max(240, self.video_label.winfo_height())
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        scale = min(width / image.width, height / image.height)
        target = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        image = image.resize(target, Image.Resampling.LANCZOS)
        background = Image.new("RGB", (width, height), COLORS["video_bg"])
        background.paste(image, ((width - target[0]) // 2, (height - target[1]) // 2))
        self._photo = ImageTk.PhotoImage(background)
        self.video_label.configure(image=self._photo, text="")

    def _update_live_metrics(self, result, fps: float) -> None:
        labels = {"center": "THẲNG", "left": "TRÁI", "right": "PHẢI", "up": "TRÊN", "down": "DƯỚI", "unknown": "—"}
        people = result.detected_people_count
        if result.face_count == 0:
            eye_text = "—"
        elif not result.calibrated:
            eye_text = "ĐANG HỌC"
        elif result.eyes_outside_zone:
            eye_text = f"NGOÀI • {labels.get(result.eye_direction, '—')}"
        else:
            eye_text = "TRONG VÙNG"
        head_text = labels.get(result.head_direction, "—") if result.face_count else "—"
        self.metric_labels["eye"].configure(text=eye_text)
        self.metric_labels["head"].configure(text=head_text)
        self.metric_labels["faces"].configure(text=str(people))
        self.metric_labels["events"].configure(text=str(len(self.session.events) if self.session else 0))
        self.fps_label.configure(text=f"{fps:.1f} FPS")
        if isinstance(self.source, DemoSource):
            mic_text, mic_color = "MIC DEMO", COLORS["text_dim"]
        elif result.audio_available:
            mic_text = "VOICE" if result.voice_detected else f"MIC {result.audio_level_db:.0f}dB"
            mic_color = COLORS["warning"] if result.voice_detected else COLORS["good"]
        elif self._audio_confirmation_enabled:
            mic_text, mic_color = "MIC ERROR", COLORS["danger"]
        else:
            mic_text, mic_color = "MIC OFF", COLORS["text_dim"]
        self.mic_label.configure(text=mic_text, fg=mic_color)
        critical = result.face_count == 0 or people >= 2 or bool(result.suspicious_objects)
        eye_color = COLORS["danger"] if critical else (
            COLORS["warning"] if result.eyes_outside_zone else (
                COLORS["good"] if result.calibrated else COLORS["text_muted"]
            )
        )
        head_color = COLORS["danger"] if critical else (
            COLORS["warning"] if result.head_direction not in {"center", "unknown"} else COLORS["good"]
        )
        self.metric_labels["eye"].configure(fg=eye_color)
        self.metric_labels["head"].configure(fg=head_color)
        self.metric_labels["faces"].configure(fg=COLORS["good"] if people == 1 else COLORS["danger"])
        self.metric_labels["events"].configure(
            fg=COLORS["warning"] if self.session and self.session.events else COLORS["text"]
        )
        if isinstance(self.source, DemoSource):
            progress = 1.0
            text = "Đã hiệu chỉnh (mô phỏng)"
        elif self.analyzer:
            progress = self.analyzer.calibration_progress
            if self.analyzer.calibrated:
                text = f"Đã hiệu chỉnh • chất lượng {self.analyzer.calibration_quality:.0%}"
            elif self.analyzer.calibration_state == "REJECTED":
                text = "Hiệu chỉnh chưa đạt • nhìn vào tâm rồi thử lại"
            else:
                text = f"Nhìn vào tâm màn hình… {progress * 100:.0f}%"
        else:
            progress = 0.0
            text = "Đang khởi tạo"
        calibration_color = (
            COLORS["good"] if self.analyzer and self.analyzer.calibrated
            else COLORS["danger"] if self.analyzer and self.analyzer.calibration_state == "REJECTED"
            else COLORS["text_muted"]
        )
        self.calibration_text.configure(text=text, fg=calibration_color)
        self._draw_progress(self.calibration_bar, progress)
        status_color = COLORS["danger"] if critical else (
            COLORS["warning"]
            if result.eyes_outside_zone or result.head_direction not in {"center", "unknown"} or result.is_talking
            else COLORS["good"]
        )
        self.session_status.configure(text=result.status_text, fg=status_color)

    def _draw_progress(self, canvas: tk.Canvas, progress: float) -> None:
        canvas.update_idletasks()
        canvas.delete("all")
        width = max(10, canvas.winfo_width())
        canvas.create_rectangle(0, 0, width * min(1.0, max(0.0, progress)), 4, fill=COLORS["good"], outline="")

    def _on_new_event(self, event: MonitoringEvent) -> None:
        self._show_event_toast(event)
        if self._page_name == "events":
            self._refresh_events()
        self.metric_labels["events"].configure(text=str(len(self.session.events) if self.session else 0))

    def _show_event_toast(self, event: MonitoringEvent) -> None:
        # Low-risk events remain in the timeline without interrupting the user.
        if event.severity in {Severity.INFO, Severity.LOW}:
            return
        priority = {
            Severity.INFO: 0,
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
        }[event.severity]
        now = time.monotonic()
        if now < self._alert_toast_until and priority <= self._alert_toast_priority:
            return
        self._alert_toast_until = now + 2.8
        self._alert_toast_priority = priority
        self._toast(f"Cảnh báo: {event.label}", danger=event.severity is Severity.HIGH)

    def _wait_for_bookmark_io(self, timeout: float = 5.0) -> bool:
        with self._bookmark_futures_lock:
            pending = list(self._bookmark_futures)
        if not pending:
            return True
        completed, unfinished = wait(pending, timeout=timeout)
        for future in completed:
            try:
                self._on_bookmark_saved(future.result())
            except Exception as exc:
                self._toast(f"Không thể lưu bookmark: {exc}", danger=True)
        return not unfinished

    def stop_session(self) -> None:
        if not self.monitoring:
            return
        if not wait_for_worker_shutdown(self._worker, self._stop_worker, timeout=5.0):
            self.session_status.configure(
                text="Bộ phân tích chưa dừng; phiên chưa được chốt.",
                fg=COLORS["danger"],
            )
            messagebox.showerror(
                "Chưa thể dừng an toàn",
                "Bộ phân tích vẫn đang chạy. Chưa thể bắt đầu phiên mới.",
                parent=self,
            )
            return
        if not self._wait_for_bookmark_io(timeout=5.0):
            self.session_status.configure(
                text="Đang ghi khung hình đánh dấu; phiên chưa được chốt.",
                fg=COLORS["danger"],
            )
            messagebox.showerror(
                "Chưa lưu xong khung hình đánh dấu",
                "Một khung hình đánh dấu vẫn đang được ghi. Hãy thử kết thúc lại.",
                parent=self,
            )
            return
        self.monitoring = False
        if self.session:
            self.session.ended_at = datetime.now().isoformat(timespec="seconds")
            self.store.save_session(self.session)
            self.hub.stop_session(self.session.session_id, {
                "ended_at": _with_offset(self.session.ended_at),
                "frame_count": self.session.frame_count,
                "average_fps": round(self.session.average_fps, 2),
            })
            self.last_session = self.session
        self.start_button.configure(state="normal")
        self.start_button.configure(text="BẮT ĐẦU GIÁM SÁT")
        self.start_button.grid(row=0, column=0, sticky="ew")
        self.stop_button.configure(state="disabled")
        self.stop_button.grid_remove()
        self.bookmark_button.configure(state="disabled")
        self.source_combo.configure(state="readonly")
        self.candidate_entry.configure(state="normal")
        self.exam_entry.configure(state="normal")
        self.global_status_dot.configure(fg=COLORS["text_dim"])
        self.global_status.configure(text="Sẵn sàng", fg=COLORS["text_muted"])
        self.live_dot.configure(fg=COLORS["text_dim"])
        self.live_title.configure(text="PHIÊN ĐÃ KẾT THÚC", fg=COLORS["text_muted"])
        saved_where = "trên máy và đang gửi tới VIGIL Hub" if self.hub.configured else "trên máy"
        self.session_status.configure(text=f"Phiên đã được lưu {saved_where}. Mở Báo cáo để xem tóm tắt.", fg=COLORS["text_muted"])
        self._toast("Đã lưu phiên giám sát")
        self._refresh_dashboard()
        self._refresh_events()
        self._refresh_report()
        self.session = None
