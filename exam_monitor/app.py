from __future__ import annotations
import json
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
import tkinter as tk
from PIL import Image, ImageGrab, ImageTk
from .engine import GazeAnalyzer
from .events import EventDetector, SessionStore
from .hub_client import HubClient
from .models import EventType, SessionInfo
from .sources import FrameSource
from .theme import COLORS, FONTS, THEMES, set_theme
from .ui.shell import ShellMixin
from .ui.pages import PagesMixin
from .ui.session import SessionMixin
from .ui.review import ReviewMixin
from .ui.hub import HubMixin
from .ui.common import APP_TITLE, DATA_DIR, LIVE_THUMB_WIDTH, LOGO_PATH, _with_offset, persist_local_bookmark, wait_for_worker_shutdown  # noqa: F401  (re-exported)
BASE_DIR = Path(__file__).resolve().parent.parent


class ExamMonitorApp(ShellMixin, PagesMixin, SessionMixin, ReviewMixin, HubMixin, tk.Tk):
    def __init__(self, auto_demo: bool = False, screenshot_path: str | None = None):
        super().__init__()
        self.title(APP_TITLE)
        try:
            icon = Image.open(LOGO_PATH).convert("RGBA")
            icon.thumbnail((64, 64), Image.Resampling.LANCZOS)
            self._window_icon = ImageTk.PhotoImage(icon)
            self.iconphoto(True, self._window_icon)
        except OSError:
            pass
        self._settings_path = DATA_DIR / "settings.json"
        self.settings = self._load_settings()
        # Frame rates are developer details: shown only with VIGIL_DEBUG=1 or "debug": true in settings.json
        self.debug_mode = os.environ.get("VIGIL_DEBUG") == "1" or bool(self.settings.get("debug"))
        self.theme_name = self.settings.get("theme", "light")
        if self.theme_name not in THEMES:
            self.theme_name = "light"
        set_theme(self.theme_name)
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        initial_width = min(1400, max(1060, screen_width - 120))
        initial_height = min(860, max(700, screen_height - 120))
        self.geometry(f"{initial_width}x{initial_height}+40+30")
        self.minsize(960, 680)
        self.configure(bg=COLORS["bg"])
        self.resizable(True, True)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.store = SessionStore(DATA_DIR)
        self.detector = EventDetector()
        self.analyzer: GazeAnalyzer | None = None
        self.source: FrameSource | None = None
        self.session: SessionInfo | None = None
        self.last_session: SessionInfo | None = None
        self.last_result = None
        self.last_raw_frame = None
        self.last_display_frame = None
        self.monitoring = False
        self._worker: threading.Thread | None = None
        self._stop_worker = threading.Event()
        self._frame_queue: queue.Queue = queue.Queue(maxsize=2)
        # Control messages must never compete with high-frequency video frames.
        # Keep them on a separate unbounded queue so alerts and camera errors
        # cannot be dropped when rendering falls briefly behind.
        self._message_queue: queue.Queue = queue.Queue()
        self._bookmark_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bookmark-io")
        self._bookmark_futures = set()
        self._bookmark_futures_lock = threading.Lock()
        self._photo = None
        self._page_name = "dashboard"
        self._video_path: Path | None = None
        self._auto_demo = auto_demo
        self._screenshot_path = screenshot_path
        self._save_evidence_enabled = True
        self._show_landmarks_enabled = True
        self._audio_confirmation_enabled = True
        self._fps = 0.0
        self._session_started_monotonic = 0.0
        self._toast_after_id = None
        self._alert_toast_until = 0.0
        self._alert_toast_priority = -1
        self._presentation_mode = False
        self._last_live_push = 0.0
        self._hub_exams: list[dict] = []
        self.hub = HubClient(
            DATA_DIR,
            base_url=self.settings.get("hub_url", ""),
            token=self.settings.get("hub_token", ""),
            on_change=lambda status: self._put_message("sync", status),
        )
        self.hub.start()

        self._setup_ttk()
        self._build_shell()
        self._sidebar_compact = None
        self._vertical_compact = None
        self.bind("<Configure>", self._handle_root_resize)
        self.bind("<Configure>", self._handle_vertical_resize, add="+")
        self.bind("<F11>", self._toggle_presentation)
        self.bind("<Escape>", self._exit_presentation)
        self.bind("<Control-b>", lambda _event: self._capture_bookmark())
        self._show_page("dashboard")
        self.after(35, self._poll_frames)
        self.after(700, self._tick_clock)
        self.after(300, lambda: self._on_sync_status(self.hub.status()))
        self._load_hub_exams()
        if auto_demo:
            self.after(650, lambda: self._show_page("monitor"))
            self.after(900, self.start_session)
        if screenshot_path:
            self.after(5200, self._capture_screenshot)

    def _show_page(self, name: str) -> None:
        self._page_name = name
        titles = {
            "dashboard": ("Tổng quan", "Trung tâm điều khiển phiên giám sát"),
            "monitor": ("Giám sát trực tiếp", "Mắt, hướng đầu và các tín hiệu rủi ro theo thời gian thực"),
            "events": ("Dòng sự kiện", "Bằng chứng có thể giải thích và quy trình giám thị xem lại"),
            "report": ("Báo cáo phiên thi", "Tóm tắt mức ưu tiên rà soát, sự kiện và dữ liệu xuất"),
            "settings": ("Cài đặt", "Ngưỡng phát hiện và kết nối VIGIL Hub"),
        }
        title, subtitle = titles[name]
        self.page_title.configure(text=title)
        self.page_subtitle.configure(text=subtitle)
        self.pages[name].tkraise()
        for key, button in self.nav_buttons.items():
            selected = key == name
            button.configure(
                bg=COLORS["surface_alt"] if selected else COLORS["sidebar"],
                fg=COLORS["text"] if selected else COLORS["text_muted"],
                font=FONTS["body_medium"] if selected else FONTS["body"],
            )
        if name == "dashboard":
            self._refresh_dashboard()
        elif name == "events":
            self._refresh_events()
        elif name == "report":
            self._refresh_report()
        elif name == "monitor" and not self.monitoring:
            self._load_hub_exams()

    def _save_setting(self, key: str, value) -> None:
        self.settings[key] = value
        self._save_settings()

    def _setting_changed(self, event_type: EventType) -> None:
        value = self.setting_vars[event_type].get()
        self.detector.set_threshold(event_type, value)
        self.settings[event_type.value] = round(value, 2)
        self._save_settings()

    def _save_settings(self) -> None:
        self._settings_path.parent.mkdir(parents=True, exist_ok=True)
        self._settings_path.write_text(json.dumps(self.settings, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_settings(self) -> dict:
        try:
            return json.loads(self._settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _tick_clock(self) -> None:
        self.clock_label.configure(text=datetime.now().strftime("%H:%M:%S"))
        self.after(1000, self._tick_clock)

    def _toast(self, text: str, danger: bool = False) -> None:
        if self._toast_after_id:
            self.after_cancel(self._toast_after_id)
        self.toast.configure(
            text=text,
            bg=COLORS["danger"] if danger else COLORS["primary"],
            fg=COLORS["white"] if danger else COLORS["primary_text"],
        )
        self.toast.place(relx=1.0, rely=1.0, x=-24, y=-24, anchor="se")
        self.toast.lift()
        self._toast_after_id = self.after(3200, self.toast.place_forget)

    @staticmethod
    def _risk_color(risk: int) -> str:
        if risk >= 60:
            return COLORS["danger"]
        if risk >= 25:
            return COLORS["warning"]
        return COLORS["good"]

    def _on_close(self) -> None:
        if self.monitoring:
            self.stop_session()
            if self.monitoring or (self._worker and self._worker.is_alive()):
                return
        self._bookmark_executor.shutdown(wait=True, cancel_futures=False)
        self.hub.drain(timeout=3.0)  # anything left stays in the outbox for the next launch
        if self.analyzer:
            try:
                self.analyzer.close()
            except Exception:
                pass
        self.destroy()

    def _recalibrate(self) -> None:
        if self.analyzer is None:
            self.session_status.configure(
                text="Hãy bắt đầu với camera hoặc video thật trước khi hiệu chỉnh.",
                fg=COLORS["text_muted"],
            )
            return
        self.analyzer.reset_calibration()
        self.calibration_text.configure(text="Nhìn vào tâm màn hình… 0%", fg=COLORS["warning"])
        self._draw_progress(self.calibration_bar, 0.0)

    def _capture_screenshot(self) -> None:
        if not self._screenshot_path:
            return
        self.attributes("-topmost", True)
        self.lift()
        self.focus_force()
        self.update_idletasks()
        self.update()
        x = self.winfo_rootx()
        y = self.winfo_rooty()
        width = self.winfo_width()
        height = self.winfo_height()
        Path(self._screenshot_path).parent.mkdir(parents=True, exist_ok=True)
        ImageGrab.grab(bbox=(x, y, x + width, y + height), all_screens=True).save(self._screenshot_path)
        self.attributes("-topmost", False)
        self.after(200, self._on_close)


def run(auto_demo: bool = False, screenshot_path: str | None = None) -> None:
    app = ExamMonitorApp(auto_demo=auto_demo, screenshot_path=screenshot_path)
    app.mainloop()
