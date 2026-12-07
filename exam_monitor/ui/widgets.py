"""Tk widgets shared by the legacy desktop app and the candidate app."""

from __future__ import annotations

import tkinter as tk

from ..theme import COLORS, FONTS


class Card(tk.Frame):
    def __init__(self, master, **kwargs):
        super().__init__(
            master,
            bg=kwargs.pop("bg", COLORS["surface"]),
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            bd=0,
            **kwargs,
        )


class PillButton(tk.Button):
    def __init__(self, master, text, command=None, variant="primary", **kwargs):
        variants = {
            "primary": (COLORS["primary"], COLORS["primary_text"], COLORS["primary_hover"]),
            "secondary": (COLORS["surface_alt"], COLORS["text"], COLORS["surface_hover"]),
            "danger": (COLORS["danger_dim"], COLORS["danger"], COLORS["danger_hover"]),
        }
        bg, fg, active = variants[variant]
        padx = kwargs.pop("padx", 18)
        pady = kwargs.pop("pady", 10)
        super().__init__(
            master,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=active,
            activeforeground=fg,
            disabledforeground=COLORS["text_dim"],
            font=FONTS["body_medium"],
            relief="flat",
            bd=0,
            padx=padx,
            pady=pady,
            cursor="hand2",
            highlightthickness=0,
            **kwargs,
        )


class OptionToggle(tk.Checkbutton):
    """A full-row option that avoids the inconsistent native checkbox glyph."""

    def __init__(self, master, text: str, variable: tk.BooleanVar, **kwargs):
        self._label = text
        self._variable = variable
        super().__init__(
            master,
            text=text,
            variable=variable,
            indicatoron=False,
            anchor="w",
            justify="left",
            bg=COLORS["surface_alt"],
            fg=COLORS["text_muted"],
            activebackground=COLORS["surface_hover"],
            activeforeground=COLORS["text"],
            selectcolor=COLORS["good_dim"],
            font=FONTS["small"],
            relief="flat",
            offrelief="flat",
            bd=0,
            padx=10,
            pady=6,
            cursor="hand2",
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            command=self._sync_label,
            **kwargs,
        )
        self._variable.trace_add("write", self._sync_label)
        self._sync_label()

    def _sync_label(self, *_args) -> None:
        mark = "✓" if self._variable.get() else " "
        self.configure(text=f"{mark}   {self._label}")


class Button(tk.Button):
    def __init__(self, master, text, command=None, primary=True, **kw):
        super().__init__(master, text=text, command=command, relief="flat", bd=0, cursor="hand2",
                         bg=COLORS["primary"] if primary else COLORS["surface_alt"],
                         fg=COLORS["primary_text"] if primary else COLORS["text"],
                         activebackground=COLORS["primary_hover"] if primary else COLORS["surface_hover"],
                         activeforeground=COLORS["primary_text"] if primary else COLORS["text"],
                         font=FONTS["body_medium"], padx=18, pady=9, **kw)
