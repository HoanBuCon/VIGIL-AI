"""Window shell: ttk styling, sidebar, header, resize, theme and presentation mode."""

from __future__ import annotations
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from ..sources import DemoSource
from ..theme import COLORS, FONTS, brand_font, set_theme
from .widgets import PillButton
from .common import LOGO_PATH


class ShellMixin:
    def _setup_ttk(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Vigil.TCombobox",
            fieldbackground=COLORS["surface_alt"],
            background=COLORS["surface_alt"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["text_muted"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["border"],
            darkcolor=COLORS["border"],
            padding=8,
            font=FONTS["body"],
        )
        style.map(
            "Vigil.TCombobox",
            fieldbackground=[("readonly", COLORS["surface_alt"])],
            foreground=[("readonly", COLORS["text"])],
            selectbackground=[("readonly", COLORS["surface_alt"])],
            selectforeground=[("readonly", COLORS["text"])],
        )
        style.configure(
            "Vigil.Treeview",
            background=COLORS["surface"],
            fieldbackground=COLORS["surface"],
            foreground=COLORS["text"],
            rowheight=38,
            borderwidth=0,
            font=FONTS["body"],
        )
        style.configure(
            "Vigil.Treeview.Heading",
            background=COLORS["surface_alt"],
            foreground=COLORS["text_muted"],
            relief="flat",
            borderwidth=0,
            padding=10,
            font=FONTS["tiny"],
        )
        style.map(
            "Vigil.Treeview",
            background=[("selected", COLORS["surface_hover"])],
            foreground=[("selected", COLORS["text"])],
        )
        style.configure(
            "Vigil.Horizontal.TScale",
            background=COLORS["surface"],
            troughcolor=COLORS["surface_hover"],
            bordercolor=COLORS["surface"],
            lightcolor=COLORS["primary"],
            darkcolor=COLORS["primary"],
        )

    def _build_shell(self) -> None:
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.sidebar = tk.Frame(
            self,
            bg=COLORS["sidebar"],
            width=204,
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)
        self.main = tk.Frame(self, bg=COLORS["bg"])
        self.main.grid(row=0, column=1, sticky="nsew")
        self.main.grid_rowconfigure(1, weight=1)
        self.main.grid_columnconfigure(0, weight=1)

        self._build_sidebar()
        self._build_header()
        self.content = tk.Frame(self.main, bg=COLORS["bg"])
        self.content.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 20))
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)

        self.pages = {
            "dashboard": self._build_dashboard_page(),
            "monitor": self._build_monitor_page(),
            "events": self._build_events_page(),
            "report": self._build_report_page(),
            "settings": self._build_settings_page(),
        }
        self.toast = tk.Label(
            self.main,
            text="",
            bg=COLORS["primary"],
            fg=COLORS["primary_text"],
            font=FONTS["body_medium"],
            padx=18,
            pady=10,
        )

    def _build_sidebar(self) -> None:
        brand = tk.Frame(self.sidebar, bg=COLORS["sidebar"])
        self.sidebar_brand = brand
        brand.pack(fill="x", padx=18, pady=(20, 24))
        self._logo_photo = None
        try:
            logo = Image.open(LOGO_PATH).convert("RGBA")
            logo.thumbnail((40, 40), Image.Resampling.LANCZOS)
            self._logo_photo = ImageTk.PhotoImage(logo)
            mark = tk.Label(brand, image=self._logo_photo, bg=COLORS["sidebar"])
        except OSError:
            mark = tk.Label(brand, text="V", bg=COLORS["primary"], fg=COLORS["primary_text"],
                            font=("Segoe UI Black", 14), width=2, height=1)
        mark.pack(side="left")
        names = tk.Frame(brand, bg=COLORS["sidebar"])
        self.sidebar_brand_names = names
        names.pack(side="left", padx=(10, 0))
        tk.Label(names, text="vigil one", bg=COLORS["sidebar"], fg=COLORS["text"], font=brand_font(20)).pack(anchor="w")
        tk.Label(names, text="THÍ SINH TRÊN MÁY TÍNH", bg=COLORS["sidebar"], fg=COLORS["text_dim"], font=FONTS["tiny"]).pack(anchor="w")

        section = tk.Label(
            self.sidebar,
            text="KHÔNG GIAN LÀM VIỆC",
            bg=COLORS["sidebar"],
            fg=COLORS["text_dim"],
            font=FONTS["tiny"],
        )
        self.sidebar_section = section
        section.pack(anchor="w", padx=22, pady=(0, 8))

        self.nav_buttons = {}
        self.nav_specs = {}
        nav_items = [
            ("dashboard", "Tổng quan", "01"),
            ("monitor", "Giám sát trực tiếp", "02"),
            ("events", "Dòng sự kiện", "03"),
            ("report", "Báo cáo phiên thi", "04"),
            ("settings", "Cài đặt", "05"),
        ]
        for key, label, number in nav_items:
            button = tk.Button(
                self.sidebar,
                text=f"{number}     {label}",
                anchor="w",
                bg=COLORS["sidebar"],
                fg=COLORS["text_muted"],
                activebackground=COLORS["surface_alt"],
                activeforeground=COLORS["text"],
                relief="flat",
                bd=0,
                highlightthickness=0,
                font=FONTS["body"],
                padx=18,
                pady=10,
                cursor="hand2",
                command=lambda page=key: self._show_page(page),
            )
            button.pack(fill="x", padx=8, pady=2)
            self.nav_buttons[key] = button
            self.nav_specs[key] = (label, number)

        bottom = tk.Frame(self.sidebar, bg=COLORS["sidebar"])
        self.sidebar_bottom = bottom
        bottom.pack(side="bottom", fill="x", padx=18, pady=18)
        privacy = tk.Frame(bottom, bg=COLORS["sidebar"])
        self.sidebar_privacy = privacy
        privacy.pack(fill="x")
        self.sync_badge = tk.Label(privacy, text="●  CHỈ LƯU TRÊN MÁY", bg=COLORS["sidebar"], fg=COLORS["good"], font=FONTS["tiny"])
        self.sync_badge.pack(anchor="w")
        self.sync_detail = tk.Label(
            privacy,
            text="Chưa ghép nối VIGIL Hub",
            justify="left",
            wraplength=170,
            bg=COLORS["sidebar"],
            fg=COLORS["text_dim"],
            font=FONTS["tiny"],
        )
        self.sync_detail.pack(anchor="w", pady=(4, 0))

    def _build_header(self) -> None:
        self.header = tk.Frame(self.main, bg=COLORS["bg"], height=90)
        self.header.grid(row=0, column=0, sticky="ew", padx=20, pady=(0, 0))
        self.header.grid_propagate(False)
        self.header.grid_columnconfigure(0, weight=1)
        title_wrap = tk.Frame(self.header, bg=COLORS["bg"])
        title_wrap.grid(row=0, column=0, sticky="w", pady=(15, 0))
        self.page_title = tk.Label(title_wrap, text="Tổng quan", bg=COLORS["bg"], fg=COLORS["text"], font=FONTS["h1"])
        self.page_title.pack(anchor="w")
        self.page_subtitle = tk.Label(
            title_wrap,
            text="Trung tâm điều khiển phiên giám sát",
            bg=COLORS["bg"],
            fg=COLORS["text_muted"],
            font=FONTS["small"],
        )
        self.page_subtitle.pack(anchor="w", pady=(3, 0))
        status_wrap = tk.Frame(self.header, bg=COLORS["bg"])
        status_wrap.grid(row=0, column=1, sticky="e", pady=(19, 0))
        self.global_status_dot = tk.Label(status_wrap, text="●", bg=COLORS["bg"], fg=COLORS["text_dim"], font=("Segoe UI", 9))
        self.global_status_dot.pack(side="left")
        self.global_status = tk.Label(status_wrap, text="Sẵn sàng", bg=COLORS["bg"], fg=COLORS["text_muted"], font=FONTS["small"])
        self.global_status.pack(side="left", padx=(5, 14))
        self.clock_label = tk.Label(status_wrap, text="--:--:--", bg=COLORS["bg"], fg=COLORS["text"], font=FONTS["mono"])
        self.clock_label.pack(side="left")
        tk.Frame(status_wrap, width=1, height=26, bg=COLORS["border"]).pack(side="left", padx=12)
        self.theme_button = PillButton(
            status_wrap,
            text="CHẾ ĐỘ TỐI" if self.theme_name == "light" else "CHẾ ĐỘ SÁNG",
            variant="secondary",
            padx=11,
            pady=6,
            command=self._toggle_theme,
        )
        self.theme_button.pack(side="left", padx=(0, 8))
        self.presentation_button = PillButton(
            status_wrap,
            text="TRÌNH CHIẾU",
            variant="secondary",
            padx=11,
            pady=6,
            command=self._toggle_presentation,
        )
        self.presentation_button.pack(side="left")

    def _new_page(self) -> tk.Frame:
        page = tk.Frame(self.content, bg=COLORS["bg"])
        page.grid(row=0, column=0, sticky="nsew")
        return page

    def _handle_root_resize(self, event) -> None:
        if event.widget is not self:
            return
        compact = event.width < 1120
        if compact == self._sidebar_compact:
            return
        self._sidebar_compact = compact
        if compact:
            self.sidebar.configure(width=68)
            self.sidebar_brand.pack_configure(padx=8, pady=(20, 22))
            self.sidebar_brand_names.pack_forget()
            self.sidebar_section.pack_forget()
            self.sidebar_bottom.pack_forget()
            for key, button in self.nav_buttons.items():
                _, number = self.nav_specs[key]
                button.configure(text=number, anchor="center", padx=0)
            self.theme_button.configure(text="TỐI" if self.theme_name == "light" else "SÁNG")
            self.presentation_button.configure(text="F11" if not self._presentation_mode else "THOÁT")
        else:
            self.sidebar.configure(width=204)
            self.sidebar_brand.pack_configure(padx=18, pady=(20, 24))
            if not self.sidebar_brand_names.winfo_manager():
                self.sidebar_brand_names.pack(side="left", padx=(10, 0))
            if not self.sidebar_section.winfo_manager():
                self.sidebar_section.pack(
                    anchor="w",
                    padx=22,
                    pady=(0, 8),
                    before=self.nav_buttons["dashboard"],
                )
            if not self.sidebar_bottom.winfo_manager():
                self.sidebar_bottom.pack(side="bottom", fill="x", padx=18, pady=18)
            for key, button in self.nav_buttons.items():
                label, number = self.nav_specs[key]
                button.configure(text=f"{number}     {label}", anchor="w", padx=18)
            self.theme_button.configure(
                text="CHẾ ĐỘ TỐI" if self.theme_name == "light" else "CHẾ ĐỘ SÁNG"
            )
            self.presentation_button.configure(
                text="TRÌNH CHIẾU" if not self._presentation_mode else "THOÁT TRÌNH CHIẾU"
            )

    def _handle_vertical_resize(self, event) -> None:
        if event.widget is not self:
            return
        compact = event.height < 760
        if compact == self._vertical_compact:
            return
        self._vertical_compact = compact
        if compact:
            self.session_status_card.grid_remove()
        else:
            self.session_status_card.grid()
            if not self.session_status_heading.winfo_manager():
                self.session_status_heading.pack(
                    anchor="w",
                    padx=12,
                    pady=(10, 4),
                    before=self.session_status,
                )
            self.session_status_card.grid_configure(pady=8)
            self.session_status.pack_configure(pady=(0, 11))

    def _toggle_theme(self) -> None:
        old_colors = dict(COLORS)
        self.theme_name = "dark" if self.theme_name == "light" else "light"
        set_theme(self.theme_name)
        self.settings["theme"] = self.theme_name
        self._save_settings()
        self._apply_theme_to_widget(self, old_colors)
        self._setup_ttk()
        self._show_page(self._page_name)
        if isinstance(self.source, DemoSource):
            calibration_progress = 1.0
        elif self.analyzer:
            calibration_progress = self.analyzer.calibration_progress
        else:
            calibration_progress = 0.0
        self._draw_progress(self.calibration_bar, calibration_progress)
        self._draw_report_chart()
        if self.last_display_frame is not None:
            self._render_video(self.last_display_frame)
        compact = self.winfo_width() < 1120
        self.theme_button.configure(
            text=("TỐI" if self.theme_name == "light" else "SÁNG")
            if compact
            else ("CHẾ ĐỘ TỐI" if self.theme_name == "light" else "CHẾ ĐỘ SÁNG")
        )

    def _apply_theme_to_widget(self, widget: tk.Misc, old_colors: dict[str, str]) -> None:
        replacements = {
            value.lower(): COLORS[key]
            for key, value in old_colors.items()
            if key in COLORS and isinstance(value, str)
        }
        options = (
            "background",
            "foreground",
            "activebackground",
            "activeforeground",
            "disabledbackground",
            "disabledforeground",
            "highlightbackground",
            "highlightcolor",
            "insertbackground",
            "readonlybackground",
            "selectbackground",
            "selectforeground",
            "selectcolor",
            "troughcolor",
        )
        updates = {}
        for option in options:
            try:
                current = widget.cget(option)
            except tk.TclError:
                continue
            if isinstance(current, str) and current.lower() in replacements:
                updates[option] = replacements[current.lower()]
        if updates:
            try:
                widget.configure(**updates)
            except tk.TclError:
                pass
        for child in widget.winfo_children():
            self._apply_theme_to_widget(child, old_colors)

    def _toggle_presentation(self, _event=None) -> None:
        self._presentation_mode = not self._presentation_mode
        self.attributes("-fullscreen", self._presentation_mode)
        if self._presentation_mode:
            self.sidebar.grid_remove()
            self.content.grid_configure(padx=14, pady=(0, 14))
            self.presentation_button.configure(text="THOÁT TRÌNH CHIẾU")
        else:
            self.sidebar.grid()
            self.content.grid_configure(padx=20, pady=(0, 20))
            self.presentation_button.configure(text="TRÌNH CHIẾU")
        self.after_idle(lambda: self._handle_root_resize_forced())

    def _handle_root_resize_forced(self) -> None:
        self._sidebar_compact = None
        self._vertical_compact = None
        event = type(
            "ResizeEvent",
            (),
            {"widget": self, "width": self.winfo_width(), "height": self.winfo_height()},
        )()
        self._handle_root_resize(event)
        self._handle_vertical_resize(event)

    def _exit_presentation(self, _event=None) -> None:
        if self._presentation_mode:
            self._toggle_presentation()
