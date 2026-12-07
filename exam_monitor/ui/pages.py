"""Page builders: dashboard, monitor, events, report and settings."""

from __future__ import annotations
import time
import tkinter as tk
from tkinter import ttk
from ..models import EventType
from ..theme import COLORS, FONTS
from .widgets import Card, OptionToggle, PillButton


class PagesMixin:
    def _build_dashboard_page(self) -> tk.Frame:
        page = self._new_page()
        page.grid_rowconfigure(1, weight=1)
        page.grid_columnconfigure(0, weight=1)
        page.grid_columnconfigure(1, weight=1)
        page.grid_columnconfigure(2, weight=1)

        stats = tk.Frame(page, bg=COLORS["bg"])
        stats.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 16))
        for idx in range(4):
            stats.grid_columnconfigure(idx, weight=1)
        self.dashboard_values = {}
        for idx, (key, label, value, accent) in enumerate(
            [
                ("sessions", "PHIÊN ĐÃ LƯU", "0", COLORS["text"]),
                ("events", "CẢNH BÁO GẦN NHẤT", "0", COLORS["warning"]),
                ("risk", "ĐIỂM RỦI RO", "00", COLORS["good"]),
                ("mode", "ĐỒNG BỘ HUB", "—", COLORS["text"]),
            ]
        ):
            card = Card(stats)
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0 if idx == 3 else 6))
            tk.Label(card, text=label, bg=COLORS["surface"], fg=COLORS["text_dim"], font=FONTS["tiny"]).pack(anchor="w", padx=16, pady=(14, 7))
            value_label = tk.Label(card, text=value, bg=COLORS["surface"], fg=accent, font=("Segoe UI Semibold", 22))
            value_label.pack(anchor="w", padx=16, pady=(0, 14))
            self.dashboard_values[key] = value_label

        hero = Card(page)
        hero.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=(0, 8))
        hero.grid_rowconfigure(2, weight=1)
        hero.grid_columnconfigure(0, weight=1)
        tk.Label(hero, text="BẮT ĐẦU PHIÊN GIÁM SÁT", bg=COLORS["surface"], fg=COLORS["text_dim"], font=FONTS["tiny"]).grid(row=0, column=0, sticky="w", padx=22, pady=(20, 8))
        tk.Label(
            hero,
            text="Theo dõi ánh nhìn.\nGiải thích từng cảnh báo.",
            justify="left",
            bg=COLORS["surface"],
            fg=COLORS["text"],
            font=FONTS["display"],
        ).grid(row=1, column=0, sticky="nw", padx=22)
        tk.Label(
            hero,
            text="Phân tích hình ảnh chạy ngay trên máy này; khi đã ghép nối, phiên và tín hiệu\nđược gửi tới VIGIL Hub để giám thị theo dõi và rà soát. Kết quả chỉ là tín hiệu hỗ trợ.",
            justify="left",
            bg=COLORS["surface"],
            fg=COLORS["text_muted"],
            font=FONTS["body"],
        ).grid(row=2, column=0, sticky="nw", padx=22, pady=(16, 20))
        action = PillButton(hero, text="MỞ PHÒNG GIÁM SÁT  →", command=lambda: self._show_page("monitor"))
        action.grid(row=3, column=0, sticky="w", padx=22, pady=(0, 22))

        recent = Card(page)
        recent.grid(row=1, column=2, sticky="nsew", padx=(8, 0))
        recent.grid_columnconfigure(0, weight=1)
        tk.Label(recent, text="HOẠT ĐỘNG GẦN ĐÂY", bg=COLORS["surface"], fg=COLORS["text_dim"], font=FONTS["tiny"]).grid(row=0, column=0, sticky="w", padx=18, pady=(18, 12))
        self.dashboard_recent = tk.Frame(recent, bg=COLORS["surface"])
        self.dashboard_recent.grid(row=1, column=0, sticky="nsew", padx=18)
        self.dashboard_empty = tk.Label(
            self.dashboard_recent,
            text="Chưa có phiên giám sát nào.\nBắt đầu bằng chế độ mô phỏng để xem thử.",
            justify="left",
            bg=COLORS["surface"],
            fg=COLORS["text_muted"],
            font=FONTS["small"],
        )
        self.dashboard_empty.pack(anchor="w", pady=8)
        demo = PillButton(recent, text="CHẠY DEMO MÔ PHỎNG", variant="secondary", command=self._quick_demo)
        demo.grid(row=2, column=0, sticky="ew", padx=18, pady=18)
        return page

    def _build_monitor_page(self) -> tk.Frame:
        page = self._new_page()
        page.grid_rowconfigure(0, weight=1)
        page.grid_columnconfigure(0, weight=1, minsize=440)
        page.grid_columnconfigure(1, weight=0, minsize=280)

        viewer_card = Card(page)
        viewer_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        viewer_card.grid_rowconfigure(1, weight=1)
        viewer_card.grid_columnconfigure(0, weight=1)
        viewer_header = tk.Frame(viewer_card, bg=COLORS["surface"])
        viewer_header.grid(row=0, column=0, sticky="ew", padx=14, pady=10)
        self.live_dot = tk.Label(viewer_header, text="●", bg=COLORS["surface"], fg=COLORS["text_dim"], font=("Segoe UI", 9))
        self.live_dot.pack(side="left")
        self.live_title = tk.Label(viewer_header, text="CAMERA CHƯA KHỞI ĐỘNG", bg=COLORS["surface"], fg=COLORS["text_muted"], font=FONTS["tiny"])
        self.live_title.pack(side="left", padx=(6, 0))
        self.fps_label = tk.Label(viewer_header, text="0.0 FPS", bg=COLORS["surface"], fg=COLORS["text_dim"], font=FONTS["mono"])
        if self.debug_mode:
            self.fps_label.pack(side="right")
        self.mic_label = tk.Label(viewer_header, text="MIC —", bg=COLORS["surface"], fg=COLORS["text_dim"], font=FONTS["mono"])
        self.mic_label.pack(side="right", padx=(0, 14))

        self.video_frame = tk.Frame(viewer_card, bg=COLORS["video_bg"])
        self.video_frame.grid(row=1, column=0, sticky="nsew", padx=8)
        self.video_frame.grid_rowconfigure(0, weight=1)
        self.video_frame.grid_columnconfigure(0, weight=1)
        # The PhotoImage changes size on every resize. Do not let its requested
        # dimensions push the control panel outside the window.
        self.video_frame.grid_propagate(False)
        self.video_label = tk.Label(
            self.video_frame,
            text="CAMERA CHƯA KHỞI ĐỘNG\n\nChọn nguồn hình ảnh ở bảng điều khiển\nrồi nhấn Bắt đầu giám sát",
            bg=COLORS["video_bg"],
            fg=COLORS["text_dim"],
            font=FONTS["body"],
            justify="center",
        )
        self.video_label.grid(row=0, column=0, sticky="nsew")

        metrics = tk.Frame(viewer_card, bg=COLORS["surface"])
        metrics.grid(row=2, column=0, sticky="ew", padx=8, pady=8)
        for idx in range(4):
            metrics.grid_columnconfigure(idx, weight=1)
        self.metric_labels = {}
        for idx, (key, label) in enumerate(
            [("eye", "MẮT"), ("head", "ĐẦU"), ("faces", "NGƯỜI"), ("events", "CẢNH BÁO")]
        ):
            cell = tk.Frame(metrics, bg=COLORS["surface_alt"])
            cell.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 3, 0 if idx == 3 else 3))
            tk.Label(cell, text=label, bg=COLORS["surface_alt"], fg=COLORS["text_dim"], font=FONTS["tiny"]).pack(anchor="w", padx=10, pady=(8, 2))
            value = tk.Label(cell, text="—", bg=COLORS["surface_alt"], fg=COLORS["text"], font=FONTS["h2"])
            value.pack(anchor="w", padx=10, pady=(0, 8))
            self.metric_labels[key] = value

        control = Card(page, width=300)
        control.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        control.grid_propagate(False)
        control.grid_columnconfigure(0, weight=1)
        tk.Label(control, text="THIẾT LẬP PHIÊN", bg=COLORS["surface"], fg=COLORS["text_dim"], font=FONTS["tiny"]).grid(row=0, column=0, sticky="w", padx=14, pady=(14, 8))
        self.candidate_entry = self._labeled_entry(control, "Mã thí sinh", "SV-2026-001", 1)
        exam_wrap = tk.Frame(control, bg=COLORS["surface"])
        exam_wrap.grid(row=2, column=0, sticky="ew", padx=14, pady=(2, 7))
        exam_wrap.grid_columnconfigure(0, weight=1)
        tk.Label(exam_wrap, text="Kỳ thi", bg=COLORS["surface"], fg=COLORS["text_muted"], font=FONTS["small"]).grid(row=0, column=0, sticky="w", pady=(0, 5))
        self.exam_var = tk.StringVar(value="Kỳ thi thử nghiệm")
        self.exam_entry = ttk.Combobox(exam_wrap, textvariable=self.exam_var, values=(), style="Vigil.TCombobox")
        self.exam_entry.grid(row=1, column=0, sticky="ew")

        source_wrap = tk.Frame(control, bg=COLORS["surface"])
        source_wrap.grid(row=3, column=0, sticky="ew", padx=14, pady=(2, 7))
        source_wrap.grid_columnconfigure(0, weight=1)
        tk.Label(source_wrap, text="Nguồn hình ảnh", bg=COLORS["surface"], fg=COLORS["text_muted"], font=FONTS["small"]).grid(row=0, column=0, sticky="w", pady=(0, 5))
        self.source_var = tk.StringVar(value="Camera trực tiếp")
        self.source_combo = ttk.Combobox(
            source_wrap,
            textvariable=self.source_var,
            values=("Mô phỏng có sẵn", "Camera trực tiếp", "Video từ máy"),
            state="readonly",
            style="Vigil.TCombobox",
        )
        self.source_combo.grid(row=1, column=0, sticky="ew")
        self.source_combo.bind("<<ComboboxSelected>>", self._source_changed)
        self.video_picker = PillButton(source_wrap, text="CHỌN VIDEO", variant="secondary", command=self._pick_video)

        calibration = tk.Frame(control, bg=COLORS["surface"])
        calibration.grid(row=4, column=0, sticky="ew", padx=14, pady=(7, 4))
        calibration.grid_columnconfigure(0, weight=1)
        tk.Label(calibration, text="VÙNG NHÌN AN TOÀN", bg=COLORS["surface"], fg=COLORS["text_dim"], font=FONTS["tiny"]).grid(row=0, column=0, sticky="w")
        self.calibration_text = tk.Label(calibration, text="Tự động khi bắt đầu", bg=COLORS["surface"], fg=COLORS["text_muted"], font=FONTS["small"])
        self.calibration_text.grid(row=1, column=0, sticky="w", pady=(5, 6))
        self.calibration_bar = tk.Canvas(calibration, height=4, bg=COLORS["surface_hover"], highlightthickness=0)
        self.calibration_bar.grid(row=2, column=0, sticky="ew")
        self.recalibrate_button = PillButton(
            calibration,
            text="HIỆU CHỈNH LẠI",
            variant="secondary",
            command=self._recalibrate,
            pady=6,
        )
        self.recalibrate_button.grid(row=3, column=0, sticky="ew", pady=(7, 0))

        options = tk.Frame(control, bg=COLORS["surface"])
        options.grid(row=5, column=0, sticky="ew", padx=14, pady=7)
        self.landmark_var = tk.BooleanVar(value=False)
        self.save_evidence_var = tk.BooleanVar(value=True)
        self.audio_confirmation_var = tk.BooleanVar(value=True)
        self.allow_book_var = tk.BooleanVar(value=False)
        for text, var in (
            ("Hiện lưới khuôn mặt", self.landmark_var),
            ("Microphone xác nhận giọng nói", self.audio_confirmation_var),
            ("Lưu ảnh bằng chứng", self.save_evidence_var),
        ):
            OptionToggle(options, text=text, variable=var).pack(fill="x", pady=3)
        OptionToggle(
            options,
            text="Cho phép sách/tài liệu trong phiên này",
            variable=self.allow_book_var,
        ).pack(fill="x", pady=3)

        tk.Frame(control, bg=COLORS["border"], height=1).grid(row=6, column=0, sticky="ew", padx=14, pady=4)
        self.session_status_card = tk.Frame(control, bg=COLORS["surface_alt"])
        self.session_status_card.grid(row=7, column=0, sticky="new", padx=14, pady=8)
        self.session_status_heading = tk.Label(
            self.session_status_card,
            text="TRẠNG THÁI HỆ THỐNG",
            bg=COLORS["surface_alt"],
            fg=COLORS["text_dim"],
            font=FONTS["tiny"],
        )
        self.session_status_heading.pack(anchor="w", padx=12, pady=(10, 4))
        self.session_status = tk.Label(
            self.session_status_card,
            text="Hệ thống đang sẵn sàng.",
            wraplength=244,
            justify="left",
            anchor="nw",
            bg=COLORS["surface_alt"],
            fg=COLORS["text_muted"],
            font=FONTS["small"],
            padx=12,
            pady=0,
        )
        self.session_status.pack(fill="x", pady=(0, 11))

        actions = tk.Frame(control, bg=COLORS["surface"])
        actions.grid(row=8, column=0, sticky="sew", padx=14, pady=(4, 14))
        actions.grid_columnconfigure(0, weight=1)
        self.start_button = PillButton(actions, text="BẮT ĐẦU GIÁM SÁT", command=self.start_session)
        self.start_button.grid(row=0, column=0, sticky="ew")
        self.stop_button = PillButton(actions, text="KẾT THÚC PHIÊN", variant="danger", command=self.stop_session, state="disabled")
        self.bookmark_button = PillButton(
            actions,
            text="ĐÁNH DẤU FRAME  (CTRL+B)",
            variant="secondary",
            command=self._capture_bookmark,
            state="disabled",
            pady=7,
        )
        self.bookmark_button.grid(row=1, column=0, sticky="ew", pady=(7, 0))
        control.grid_rowconfigure(7, weight=1)
        return page

    def _labeled_entry(self, parent, label: str, initial: str, row: int) -> tk.Entry:
        wrap = tk.Frame(parent, bg=COLORS["surface"])
        wrap.grid(row=row, column=0, sticky="ew", padx=14, pady=(2, 7))
        wrap.grid_columnconfigure(0, weight=1)
        tk.Label(wrap, text=label, bg=COLORS["surface"], fg=COLORS["text_muted"], font=FONTS["small"]).grid(row=0, column=0, sticky="w", pady=(0, 5))
        entry = tk.Entry(
            wrap,
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            selectbackground=COLORS["surface_hover"],
            disabledbackground=COLORS["surface_alt"],
            disabledforeground=COLORS["text_dim"],
            readonlybackground=COLORS["surface_alt"],
            relief="flat",
            bd=0,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["text_muted"],
            highlightthickness=1,
            font=FONTS["body"],
        )
        entry.insert(0, initial)
        entry.grid(row=1, column=0, sticky="ew", ipady=9)
        return entry

    def _build_events_page(self) -> tk.Frame:
        page = self._new_page()
        page.grid_rowconfigure(1, weight=1)
        page.grid_columnconfigure(0, weight=1)
        tools = tk.Frame(page, bg=COLORS["bg"])
        tools.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        tk.Label(tools, text="Tất cả sự kiện được sinh theo ngưỡng thời gian và cần giám thị xem lại.", bg=COLORS["bg"], fg=COLORS["text_muted"], font=FONTS["small"]).pack(side="left")
        PillButton(tools, text="ĐÁNH DẤU ĐÃ XEM", variant="secondary", command=self._review_selected_event).pack(side="right")
        PillButton(tools, text="MỞ PHIÊN ĐÃ LƯU", variant="secondary", command=self._load_latest_session).pack(side="right", padx=(0, 8))

        card = Card(page)
        card.grid(row=1, column=0, sticky="nsew")
        card.grid_rowconfigure(0, weight=1)
        card.grid_columnconfigure(0, weight=1)
        columns = ("time", "type", "severity", "duration", "confidence", "review")
        self.event_tree = ttk.Treeview(card, columns=columns, show="headings", style="Vigil.Treeview")
        headers = {
            "time": "THỜI ĐIỂM",
            "type": "LOẠI SỰ KIỆN",
            "severity": "MỨC ĐỘ",
            "duration": "THỜI LƯỢNG",
            "confidence": "TIN CẬY",
            "review": "TRẠNG THÁI",
        }
        widths = {"time": 145, "type": 260, "severity": 110, "duration": 110, "confidence": 100, "review": 120}
        for key in columns:
            self.event_tree.heading(key, text=headers[key])
            self.event_tree.column(key, width=widths[key], minwidth=80, anchor="w", stretch=(key == "type"))
        scrollbar = ttk.Scrollbar(card, orient="vertical", command=self.event_tree.yview)
        self.event_tree.configure(yscrollcommand=scrollbar.set)
        self.event_tree.grid(row=0, column=0, sticky="nsew", padx=(1, 0), pady=1)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.event_tree.bind("<Double-1>", lambda _event: self._review_selected_event())
        return page

    def _build_report_page(self) -> tk.Frame:
        page = self._new_page()
        page.grid_rowconfigure(1, weight=1)
        page.grid_columnconfigure(0, weight=1)
        top = tk.Frame(page, bg=COLORS["bg"])
        top.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        self.report_session_label = tk.Label(top, text="Chưa có phiên hoàn tất", bg=COLORS["bg"], fg=COLORS["text_muted"], font=FONTS["small"])
        self.report_session_label.pack(side="left")
        PillButton(top, text="XUẤT CSV", variant="secondary", command=self._export_csv).pack(side="right", padx=(8, 0))
        PillButton(top, text="XUẤT JSON", variant="secondary", command=self._export_json).pack(side="right")

        body = tk.Frame(page, bg=COLORS["bg"])
        body.grid(row=1, column=0, sticky="nsew")
        body.grid_rowconfigure(1, weight=1)
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=2)
        summary = Card(body)
        summary.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 12))
        self.report_risk = tk.Label(summary, text="00", bg=COLORS["surface"], fg=COLORS["good"], font=("Segoe UI Semibold", 38))
        self.report_risk.pack(anchor="w", padx=20, pady=(18, 0))
        tk.Label(summary, text="ĐIỂM RỦI RO / 100", bg=COLORS["surface"], fg=COLORS["text_dim"], font=FONTS["tiny"]).pack(anchor="w", padx=20)
        self.report_meta = tk.Label(summary, text="Chưa có dữ liệu", justify="left", bg=COLORS["surface"], fg=COLORS["text_muted"], font=FONTS["small"])
        self.report_meta.pack(anchor="w", padx=20, pady=(14, 18))

        chart = Card(body)
        chart.grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=(0, 12))
        tk.Label(chart, text="PHÂN BỐ SỰ KIỆN", bg=COLORS["surface"], fg=COLORS["text_dim"], font=FONTS["tiny"]).pack(anchor="w", padx=18, pady=(16, 4))
        self.report_canvas = tk.Canvas(chart, height=155, bg=COLORS["surface"], highlightthickness=0)
        self.report_canvas.pack(fill="both", expand=True, padx=14, pady=(0, 10))
        self.report_canvas.bind("<Configure>", lambda _event: self._draw_report_chart())

        details = Card(body)
        details.grid(row=1, column=0, columnspan=2, sticky="nsew")
        details.grid_rowconfigure(1, weight=1)
        details.grid_columnconfigure(0, weight=1)
        tk.Label(details, text="NHẬN ĐỊNH HỆ THỐNG", bg=COLORS["surface"], fg=COLORS["text_dim"], font=FONTS["tiny"]).grid(row=0, column=0, sticky="w", padx=18, pady=(16, 6))
        self.report_text = tk.Text(
            details,
            bg=COLORS["surface"],
            fg=COLORS["text_muted"],
            insertbackground=COLORS["text"],
            relief="flat",
            bd=0,
            wrap="word",
            font=FONTS["body"],
            padx=18,
            pady=8,
            height=8,
        )
        self.report_text.grid(row=1, column=0, sticky="nsew")
        self.report_text.insert("1.0", "Hoàn tất một phiên giám sát để xem tóm tắt.\n\nLưu ý: cảnh báo là tín hiệu hỗ trợ và không tự động kết luận gian lận.")
        self.report_text.configure(state="disabled")
        return page

    def _build_settings_page(self) -> tk.Frame:
        page = self._new_page()
        page.grid_columnconfigure(0, weight=1)
        card = Card(page)
        card.grid(row=0, column=0, sticky="new")
        card.grid_columnconfigure(1, weight=1)
        tk.Label(card, text="NGƯỠNG PHÁT HIỆN", bg=COLORS["surface"], fg=COLORS["text_dim"], font=FONTS["tiny"]).grid(row=0, column=0, columnspan=3, sticky="w", padx=20, pady=(15, 10))
        self.setting_vars = {}
        settings = [
            (EventType.LOOK_AWAY, "Mắt ra ngoài vùng nhìn an toàn", 0.4, 4.0),
            (EventType.HEAD_TURN, "Quay đầu khỏi màn hình", 0.4, 4.0),
            (EventType.TALKING, "Giọng nói + chuyển động môi", 0.3, 5.0),
            (EventType.NO_FACE, "Không thấy khuôn mặt", 1.0, 6.0),
            (EventType.MULTIPLE_FACES, "Từ 2 người trong khung hình", 0.2, 3.0),
            (EventType.SUSPICIOUS_OBJECT, "Điện thoại hoặc sách/tài liệu", 0.3, 4.0),
            (EventType.LOW_LIGHT, "Ánh sáng kém", 2.0, 10.0),
        ]
        for row, (event_type, label, low, high) in enumerate(settings, start=1):
            tk.Label(card, text=label, bg=COLORS["surface"], fg=COLORS["text"], font=FONTS["body"]).grid(row=row, column=0, sticky="w", padx=(20, 16), pady=10)
            value = self.settings.get(event_type.value, self.detector.rules[event_type].threshold_seconds)
            var = tk.DoubleVar(value=value)
            self.setting_vars[event_type] = var
            scale = tk.Scale(
                card,
                from_=low,
                to=high,
                resolution=0.1,
                orient="horizontal",
                variable=var,
                command=lambda _value, e=event_type: self._setting_changed(e),
                showvalue=False,
                bg=COLORS["surface"],
                fg=COLORS["text"],
                activebackground=COLORS["primary"],
                troughcolor=COLORS["surface_hover"],
                highlightthickness=0,
                bd=0,
                relief="flat",
                sliderrelief="flat",
                sliderlength=12,
                width=5,
            )
            scale.grid(row=row, column=1, sticky="ew", pady=10)
            label_value = tk.Label(card, text=f"{value:.1f} giây", bg=COLORS["surface"], fg=COLORS["text_muted"], font=FONTS["mono"], width=10)
            label_value.grid(row=row, column=2, sticky="e", padx=20, pady=10)
            var.trace_add("write", lambda *_args, v=var, target=label_value: target.configure(text=f"{v.get():.1f} giây"))

        hub = Card(page)
        hub.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        hub.grid_columnconfigure(1, weight=1)
        tk.Label(hub, text="KẾT NỐI VIGIL HUB", bg=COLORS["surface"], fg=COLORS["text_dim"], font=FONTS["tiny"]).grid(row=0, column=0, columnspan=4, sticky="w", padx=20, pady=(15, 10))
        tk.Label(hub, text="Địa chỉ Hub", bg=COLORS["surface"], fg=COLORS["text"], font=FONTS["body"]).grid(row=1, column=0, sticky="w", padx=(20, 12), pady=6)
        self.hub_url_var = tk.StringVar(value=self.settings.get("hub_url", "http://127.0.0.1:8000"))
        tk.Entry(hub, textvariable=self.hub_url_var, bg=COLORS["surface_alt"], fg=COLORS["text"], relief="flat",
                 insertbackground=COLORS["text"], font=FONTS["body"]).grid(row=1, column=1, sticky="ew", pady=6, ipady=5)
        tk.Label(hub, text="Mã ghép nối", bg=COLORS["surface"], fg=COLORS["text"], font=FONTS["body"]).grid(row=2, column=0, sticky="w", padx=(20, 12), pady=6)
        self.hub_code_var = tk.StringVar()
        tk.Entry(hub, textvariable=self.hub_code_var, width=12, bg=COLORS["surface_alt"], fg=COLORS["text"], relief="flat",
                 insertbackground=COLORS["text"], font=FONTS["mono"]).grid(row=2, column=1, sticky="w", pady=6, ipady=5)
        self.hub_pair_button = PillButton(hub, text="GHÉP NỐI", command=self._pair_hub, pady=6)
        self.hub_pair_button.grid(row=2, column=2, sticky="e", padx=(12, 6))
        PillButton(hub, text="NGẮT KẾT NỐI", variant="secondary", command=self._unpair_hub, pady=6).grid(row=2, column=3, sticky="e", padx=(0, 20))
        self.live_preview_var = tk.BooleanVar(value=bool(self.settings.get("hub_live_preview", True)))
        OptionToggle(hub, text="Gửi hình trực tiếp thu nhỏ (cập nhật 2 giây/lần) để giám thị theo dõi",
                     variable=self.live_preview_var).grid(row=3, column=0, columnspan=4, sticky="ew", padx=20, pady=(6, 2))
        self.live_preview_var.trace_add("write", lambda *_a: self._save_setting("hub_live_preview", bool(self.live_preview_var.get())))
        self.hub_status_label = tk.Label(hub, text="", justify="left", anchor="w", wraplength=760, bg=COLORS["surface"],
                                         fg=COLORS["text_muted"], font=FONTS["small"])
        self.hub_status_label.grid(row=4, column=0, columnspan=4, sticky="ew", padx=20, pady=(6, 16))

        note = Card(page)
        note.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        tk.Label(note, text="NGUYÊN TẮC SỬ DỤNG", bg=COLORS["surface"], fg=COLORS["warning"], font=FONTS["tiny"]).pack(anchor="w", padx=20, pady=(17, 7))
        tk.Label(
            note,
            text="Ngưỡng chỉ phục vụ bản demo. Hệ thống không dùng hướng nhìn như bằng chứng duy nhất và không tự động kết luận gian lận.\nDữ liệu sinh trắc học cần được quản lý theo chính sách của đơn vị tổ chức thi.",
            justify="left",
            anchor="w",
            wraplength=790,
            bg=COLORS["surface"],
            fg=COLORS["text_muted"],
            font=FONTS["body"],
        ).pack(anchor="w", padx=20, pady=(0, 18))
        return page
