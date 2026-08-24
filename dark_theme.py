"""Dark theme for the Tkinter + matplotlib ODE viewers."""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import ttk

BG = "#1e1e1e"
FG = "#d4d4d4"
AXES_BG = "#1e1e1e"
ENTRY_BG = "#2d2d2d"
BUTTON_BG = "#3c3c3c"
BUTTON_HOVER = "#4a4a4a"
SELECT_BG = "#264f78"
SELECT_FG = "#ffffff"
SPINE = "#6e6e6e"
GRID = "#5a5a5a"
LEGEND_BG = "#2d2d2d"
DISABLED = "#888888"
ACCENT = "#3a7ebf"
QUERY_EDGE = "#f0f0f0"
QUIVER = "#8cb0d4"


def apply(root: tk.Misc) -> None:
    """Paint the Tk window and matplotlib defaults dark. Call before building widgets."""
    root.configure(bg=BG)
    _style_ttk(root)
    _style_matplotlib()
    root.after_idle(lambda: _try_dark_titlebar(root))


def style_plot(fig, canvas, toolbar) -> None:
    """Match a figure, TkAgg canvas, and navigation toolbar to the dark window."""
    style_figure(fig)
    try:
        canvas.get_tk_widget().configure(background=BG, highlightthickness=0)
    except tk.TclError:
        pass
    style_toolbar(toolbar)


def style_figure(fig) -> None:
    fig.patch.set_facecolor(BG)
    for ax in fig.axes:
        style_axes(ax)


def style_axes(ax) -> None:
    ax.set_facecolor(AXES_BG)
    ax.tick_params(colors=FG, which="both")
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    if getattr(ax, "zaxis", None) is not None:
        ax.zaxis.label.set_color(FG)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            try:
                axis.pane.set_facecolor(AXES_BG)
                axis.pane.set_edgecolor(SPINE)
                axis.pane.fill = True
            except Exception:
                pass
            try:
                axis.line.set_color(SPINE)
            except Exception:
                pass
    for spine in getattr(ax, "spines", {}).values():
        spine.set_color(SPINE)
    if ax.get_title():
        ax.title.set_color(FG)
    legend = ax.get_legend()
    if legend is not None:
        style_legend(legend)


def style_legend(legend) -> None:
    legend.get_frame().set_facecolor(LEGEND_BG)
    legend.get_frame().set_edgecolor(SPINE)
    for text in legend.get_texts():
        text.set_color(FG)


def style_toolbar(toolbar) -> None:
    def walk(widget) -> None:
        cls = widget.winfo_class()
        try:
            widget.configure(background=BG)
        except tk.TclError:
            pass
        if cls in ("Label", "Message"):
            try:
                widget.configure(foreground=FG)
            except tk.TclError:
                pass
        elif cls in ("Button", "Checkbutton", "Radiobutton"):
            try:
                widget.configure(
                    foreground=FG,
                    activebackground=BUTTON_HOVER,
                    activeforeground=FG,
                    highlightbackground=BG,
                    highlightcolor=BG,
                    relief=tk.FLAT,
                    bd=0,
                )
            except tk.TclError:
                pass
        for child in widget.winfo_children():
            walk(child)

    walk(toolbar)


def _style_ttk(root: tk.Misc) -> None:
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure(".", background=BG, foreground=FG, bordercolor=SPINE, darkcolor=BG, lightcolor=BG)
    style.configure("TFrame", background=BG)
    style.configure("TLabel", background=BG, foreground=FG)
    style.configure("TButton", background=BUTTON_BG, foreground=FG, bordercolor=SPINE, focusthickness=1)
    style.map(
        "TButton",
        background=[("active", BUTTON_HOVER), ("pressed", ACCENT), ("disabled", BUTTON_BG)],
        foreground=[("disabled", DISABLED)],
    )
    style.configure(
        "TEntry",
        fieldbackground=ENTRY_BG,
        foreground=FG,
        insertcolor=FG,
        bordercolor=SPINE,
        lightcolor=SPINE,
        darkcolor=SPINE,
    )
    style.map("TEntry", fieldbackground=[("focus", ENTRY_BG)], bordercolor=[("focus", ACCENT)])
    style.configure(
        "TSpinbox",
        fieldbackground=ENTRY_BG,
        foreground=FG,
        insertcolor=FG,
        background=BUTTON_BG,
        arrowcolor=FG,
        bordercolor=SPINE,
        lightcolor=SPINE,
        darkcolor=SPINE,
    )
    style.map(
        "TSpinbox",
        fieldbackground=[("focus", ENTRY_BG), ("readonly", ENTRY_BG)],
        foreground=[("readonly", FG)],
        arrowcolor=[("disabled", DISABLED)],
    )
    style.configure(
        "TCombobox",
        fieldbackground=ENTRY_BG,
        foreground=FG,
        background=BUTTON_BG,
        arrowcolor=FG,
        bordercolor=SPINE,
        lightcolor=SPINE,
        darkcolor=SPINE,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", ENTRY_BG), ("!readonly", ENTRY_BG)],
        foreground=[("readonly", FG), ("disabled", DISABLED)],
        selectbackground=[("readonly", ENTRY_BG)],
        selectforeground=[("readonly", FG)],
        arrowcolor=[("disabled", DISABLED)],
    )
    style.configure("TCheckbutton", background=BG, foreground=FG, indicatorcolor=ENTRY_BG)
    style.map(
        "TCheckbutton",
        background=[("active", BG)],
        foreground=[("disabled", DISABLED)],
        indicatorcolor=[("selected", ACCENT), ("!selected", ENTRY_BG)],
    )
    style.configure(
        "Treeview",
        background=ENTRY_BG,
        foreground=FG,
        fieldbackground=ENTRY_BG,
        bordercolor=SPINE,
        rowheight=22,
    )
    style.configure("Treeview.Heading", background=BUTTON_BG, foreground=FG, bordercolor=SPINE, relief="flat")
    style.map(
        "Treeview",
        background=[("selected", SELECT_BG)],
        foreground=[("selected", SELECT_FG)],
    )
    style.map("Treeview.Heading", background=[("active", BUTTON_HOVER)])
    style.configure(
        "TScrollbar",
        background=BUTTON_BG,
        troughcolor=BG,
        arrowcolor=FG,
        bordercolor=SPINE,
        lightcolor=BUTTON_BG,
        darkcolor=BUTTON_BG,
    )
    style.map("TScrollbar", background=[("active", BUTTON_HOVER)])

    root.option_add("*TCombobox*Listbox.background", ENTRY_BG)
    root.option_add("*TCombobox*Listbox.foreground", FG)
    root.option_add("*TCombobox*Listbox.selectBackground", SELECT_BG)
    root.option_add("*TCombobox*Listbox.selectForeground", SELECT_FG)
    root.option_add("*Background", BG)
    root.option_add("*Foreground", FG)
    root.option_add("*selectBackground", SELECT_BG)
    root.option_add("*selectForeground", SELECT_FG)


def _style_matplotlib() -> None:
    try:
        import matplotlib as mpl
    except ImportError:
        return
    updates = {
        "figure.facecolor": BG,
        "axes.facecolor": AXES_BG,
        "axes.edgecolor": SPINE,
        "axes.labelcolor": FG,
        "xtick.color": FG,
        "ytick.color": FG,
        "text.color": FG,
        "grid.color": GRID,
        "legend.facecolor": LEGEND_BG,
        "legend.edgecolor": SPINE,
        "legend.labelcolor": FG,
        "savefig.facecolor": BG,
        "savefig.edgecolor": BG,
        "axes.titlecolor": FG,
    }
    for key, value in updates.items():
        try:
            mpl.rcParams[key] = value
        except KeyError:
            pass


def _try_dark_titlebar(window: tk.Misc) -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        value = ctypes.c_int(1)
        for attr in (20, 19):
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(value), ctypes.sizeof(value)
            )
    except Exception:
        pass
