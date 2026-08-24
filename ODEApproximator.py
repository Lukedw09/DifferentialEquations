"""Interactive ODE approximator for scalar IVPs and first-order systems.

Supports five step methods: Improved Euler (Heun), classical RK4,
Adams–Bashforth 4, Adams–Moulton 4, and BDF4. Multi-step methods start
with RK4 for the missing history values.

Enter m = 1..8 first-order equations y_i' = f_i(t, y1, ..., ym) with
initial values at t0. Query arbitrary t values; when a closed-form
solution exists, absolute (Euclidean) and relative errors are shown.

Visualization (time series, and a phase plane or 3D trajectory when m
is 2 or 3) is available only for systems with fewer than 4 equations.
"""

from __future__ import annotations

import re
import tkinter as tk
from tkinter import ttk
from typing import Callable, Sequence

try:
    import matplotlib

    matplotlib.use("TkAgg")
    import numpy as np
    import sympy as sp
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
except ImportError:
    raise SystemExit(
        "This program needs numpy, matplotlib, and sympy.\n"
        "Install them with:  pip install numpy matplotlib sympy"
    )

import dark_theme

from FourthOrderAdamsBashforthMethod import adams_bashforth4_step
from FourthOrderFourStageRungeKutta import rk4_step
from ImprovedEulerMethod import improved_euler_step
from ode_method_viewer import (
    _MAX_STEPS,
    _QUERY_MAX_STEPS,
    _SAFE_ODE_HINTS,
    _TABLE_ROW_CAP,
    _ZOOM_FACTOR,
)

VectorF = Callable[[float, np.ndarray], np.ndarray]
StepFn = Callable[[VectorF, float, np.ndarray, float], np.ndarray]
MultiStepFn = Callable[[VectorF, Sequence[float], Sequence[np.ndarray], float], np.ndarray]

_APPROX_COLORS = ("#1f77b4", "#2ca02c", "#d62728")
_EXACT_COLOR_SCALAR = "#ff7f0e"
_IC_COLOR = "#2ca02c"
_QUERY_EDGE = dark_theme.QUERY_EDGE

_MAX_EQS = 8
_DEFAULT_SCALAR_F = "t + y"
_DEFAULT_SCALAR_Y0 = "1"
_OSCILLATOR_F = ("y2", "-y1")
_OSCILLATOR_Y0 = ("1", "0")


def _references_y_above(text: str, m: int) -> bool:
    """True if an expression mentions y_k for some k > m."""
    return any(int(n) > m for n in re.findall(r"\by(\d+)\b", text))


def _set_line_3d(line, x, y, z) -> None:
    if hasattr(line, "set_data_3d"):
        line.set_data_3d(x, y, z)
    else:
        line.set_data(x, y)
        line.set_3d_properties(z)


def newton_vector(
    g: Callable[[np.ndarray], np.ndarray],
    y0: np.ndarray,
    *,
    tol: float = 1e-12,
    maxiter: int = 50,
) -> np.ndarray:
    """Newton solve g(y) = 0 with a finite-difference Jacobian."""
    y = np.asarray(y0, dtype=float).reshape(-1).copy()
    n = y.size
    nan = np.full(n, np.nan)
    for _ in range(maxiter):
        gy = np.asarray(g(y), dtype=float).reshape(-1)
        if gy.size != n or not np.all(np.isfinite(gy)):
            return nan
        if float(np.linalg.norm(gy)) < tol:
            return y
        jac = np.empty((n, n), dtype=float)
        for j in range(n):
            eps = 1e-8 * (1.0 + abs(y[j]))
            y_pert = y.copy()
            y_pert[j] += eps
            gyp = np.asarray(g(y_pert), dtype=float).reshape(-1)
            if gyp.size != n or not np.all(np.isfinite(gyp)):
                return nan
            jac[:, j] = (gyp - gy) / eps
        try:
            delta = np.linalg.solve(jac, gy)
        except np.linalg.LinAlgError:
            return nan
        y_new = y - delta
        if not np.all(np.isfinite(y_new)):
            return nan
        if float(np.linalg.norm(y_new - y)) <= tol * (1.0 + float(np.linalg.norm(y_new))):
            return y_new
        y = y_new
    return y


def adams_moulton4_step_vector(f, t_hist, y_hist, h):
    """Advance one implicit AM4 step from history [n-2, n-1, n] (vector y)."""
    t_nm2, t_nm1, t_n = t_hist
    y_nm2 = np.asarray(y_hist[0], dtype=float).reshape(-1)
    y_nm1 = np.asarray(y_hist[1], dtype=float).reshape(-1)
    y_n = np.asarray(y_hist[2], dtype=float).reshape(-1)
    f_nm2 = np.asarray(f(t_nm2, y_nm2), dtype=float).reshape(-1)
    f_nm1 = np.asarray(f(t_nm1, y_nm1), dtype=float).reshape(-1)
    f_n = np.asarray(f(t_n, y_n), dtype=float).reshape(-1)
    t_np1 = t_n + h
    known = 19.0 * f_n - 5.0 * f_nm1 + f_nm2
    y_pred = y_n + (h / 12.0) * (23.0 * f_n - 16.0 * f_nm1 + 5.0 * f_nm2)

    def residual(y_np1):
        f_np1 = np.asarray(f(t_np1, y_np1), dtype=float).reshape(-1)
        return y_np1 - y_n - (h / 24.0) * (9.0 * f_np1 + known)

    return newton_vector(residual, y_pred)


def bdf4_step_vector(f, t_hist, y_hist, h):
    """Advance one implicit BDF4 step from history [n-3, n-2, n-1, n] (vector y)."""
    y_nm3 = np.asarray(y_hist[0], dtype=float).reshape(-1)
    y_nm2 = np.asarray(y_hist[1], dtype=float).reshape(-1)
    y_nm1 = np.asarray(y_hist[2], dtype=float).reshape(-1)
    y_n = np.asarray(y_hist[3], dtype=float).reshape(-1)
    t_n = t_hist[-1]
    t_np1 = t_n + h
    known = (48.0 * y_n - 36.0 * y_nm1 + 16.0 * y_nm2 - 3.0 * y_nm3) / 25.0
    y_pred = y_n + h * np.asarray(f(t_n, y_n), dtype=float).reshape(-1)

    def residual(y_np1):
        f_np1 = np.asarray(f(t_np1, y_np1), dtype=float).reshape(-1)
        return y_np1 - known - (12.0 * h / 25.0) * f_np1

    return newton_vector(residual, y_pred)


METHODS: dict[str, dict] = {
    "Improved Euler": {
        "step_fn": improved_euler_step,
        "multistep_fn": None,
        "history_needed": 1,
    },
    "RK4": {
        "step_fn": rk4_step,
        "multistep_fn": None,
        "history_needed": 1,
    },
    "Adams–Bashforth 4": {
        "step_fn": None,
        "multistep_fn": adams_bashforth4_step,
        "history_needed": 4,
    },
    "Adams–Moulton 4": {
        "step_fn": None,
        "multistep_fn": adams_moulton4_step_vector,
        "history_needed": 3,
    },
    "BDF4": {
        "step_fn": None,
        "multistep_fn": bdf4_step_vector,
        "history_needed": 4,
    },
}


class ODEApproximatorApp:
    DEFAULT_T0 = "0"
    DEFAULT_H = "0.1"
    DEFAULT_N = "10"

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ODE Approximator")
        self.root.minsize(980, 740)
        dark_theme.apply(self.root)

        self.t_sym = sp.symbols("t")
        self.m = 1
        self.y_syms: list[sp.Symbol] = [sp.symbols("y")]
        self.y_funs: list[sp.Function] = [sp.Function("y")]

        self.f_callables: list[Callable] | None = None
        self.f_exprs: list | None = None
        self.expr_texts: list[str] = [_DEFAULT_SCALAR_F]
        self.t0 = 0.0
        self.y0 = np.array([1.0])
        self.h = 0.1
        self.n = 10
        self.t_values = np.array([0.0])
        self.y_values = np.array([[1.0]])
        self.exact_callables: list[Callable] | None = None
        self.exact_formula: str | None = None

        self._updating_limits = False
        self._redraw_pending = False
        self._query_pts: list[tuple[float, np.ndarray]] = []
        self._m_building = False
        self._eq_f_entries: list[ttk.Entry] = []
        self._eq_y0_entries: list[ttk.Entry] = []
        self._view_kind = "time"
        self.approx_lines: list = []
        self.exact_lines: list = []

        self._build_ui()
        self._init_plot()
        self.apply_update(reset_view=True)

    def _method_spec(self) -> dict:
        name = self.method_var.get()
        return METHODS.get(name, METHODS["Improved Euler"])

    @property
    def method_name(self) -> str:
        return self.method_var.get()

    @property
    def step_fn(self) -> StepFn | None:
        return self._method_spec()["step_fn"]

    @property
    def multistep_fn(self) -> MultiStepFn | None:
        return self._method_spec()["multistep_fn"]

    @property
    def history_needed(self) -> int:
        return int(self._method_spec()["history_needed"])

    def _build_ui(self) -> None:
        controls = ttk.Frame(self.root, padding=(10, 8))
        controls.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(controls, text="Method").grid(row=0, column=0, sticky=tk.W, padx=(0, 4))
        self.method_var = tk.StringVar(value="Improved Euler")
        self.method_combo = ttk.Combobox(
            controls,
            textvariable=self.method_var,
            values=list(METHODS.keys()),
            state="readonly",
            width=22,
        )
        self.method_combo.grid(row=0, column=1, sticky=tk.W, padx=(0, 12))
        self.method_combo.bind("<<ComboboxSelected>>", lambda _e: self.apply_update(reset_view=True))

        ttk.Label(controls, text="Equations").grid(row=0, column=2, sticky=tk.W, padx=(0, 4))
        self.m_var = tk.StringVar(value="1")
        self.m_spin = ttk.Spinbox(
            controls,
            from_=1,
            to=_MAX_EQS,
            width=4,
            textvariable=self.m_var,
            command=self._on_equation_count_changed,
        )
        self.m_spin.grid(row=0, column=3, sticky=tk.W, padx=(0, 12))
        self.m_spin.bind("<Return>", lambda _e: self._on_equation_count_changed())
        self.m_spin.bind("<FocusOut>", lambda _e: self._on_equation_count_changed())

        ttk.Label(controls, text="t0").grid(row=0, column=4, sticky=tk.W, padx=(0, 4))
        self.t0_entry = ttk.Entry(controls, width=8)
        self.t0_entry.insert(0, self.DEFAULT_T0)
        self.t0_entry.grid(row=0, column=5, sticky=tk.W, padx=(0, 10))

        ttk.Label(controls, text="h").grid(row=0, column=6, sticky=tk.W, padx=(0, 4))
        self.h_entry = ttk.Entry(controls, width=8)
        self.h_entry.insert(0, self.DEFAULT_H)
        self.h_entry.grid(row=0, column=7, sticky=tk.W, padx=(0, 10))

        ttk.Label(controls, text="n").grid(row=0, column=8, sticky=tk.W, padx=(0, 4))
        self.n_entry = ttk.Entry(controls, width=8)
        self.n_entry.insert(0, self.DEFAULT_N)
        self.n_entry.grid(row=0, column=9, sticky=tk.W, padx=(0, 12))

        ttk.Button(controls, text="Update", command=lambda: self.apply_update(reset_view=True)).grid(
            row=0, column=10, padx=(0, 8)
        )
        ttk.Button(controls, text="Zoom In", command=lambda: self._zoom(1.0 / _ZOOM_FACTOR)).grid(
            row=0, column=11, padx=(0, 4)
        )
        ttk.Button(controls, text="Zoom Out", command=lambda: self._zoom(_ZOOM_FACTOR)).grid(
            row=0, column=12, padx=(0, 4)
        )
        ttk.Button(controls, text="Reset View", command=self._reset_view).grid(row=0, column=13, padx=(0, 8))

        ttk.Label(controls, text="View").grid(row=0, column=14, sticky=tk.W, padx=(0, 4))
        self.view_var = tk.StringVar(value="Time series")
        self.view_combo = ttk.Combobox(
            controls,
            textvariable=self.view_var,
            values=("Time series",),
            state="readonly",
            width=14,
        )
        self.view_combo.grid(row=0, column=15, sticky=tk.W)
        self.view_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_view_changed())
        self.view_label = controls.grid_slaves(row=0, column=14)[0]
        self._set_view_controls_visible(False)

        for widget in (self.t0_entry, self.h_entry, self.n_entry):
            widget.bind("<Return>", lambda _e: self.apply_update(reset_view=True))

        self.eq_frame = ttk.Frame(self.root, padding=(10, 0, 10, 6))
        self.eq_frame.pack(side=tk.TOP, fill=tk.X)
        self.eq_frame.columnconfigure(1, weight=1)
        self._rebuild_equation_rows(1, initial=True)

        info = ttk.Frame(self.root, padding=(10, 0, 10, 6))
        info.pack(side=tk.TOP, fill=tk.X)
        self.solution_label = ttk.Label(info, text="", wraplength=1100, justify=tk.LEFT)
        self.solution_label.pack(anchor=tk.W)
        self.status_label = ttk.Label(info, text="", wraplength=1100, justify=tk.LEFT)
        self.status_label.pack(anchor=tk.W)

        query = ttk.Frame(self.root, padding=(10, 0, 10, 6))
        query.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(query, text="Query t =").grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
        self.query_entry = ttk.Entry(query, width=48)
        self.query_entry.insert(0, "0.5, 1")
        self.query_entry.grid(row=0, column=1, sticky=tk.EW, padx=(0, 8))
        self.query_entry.bind("<Return>", lambda _e: self.evaluate_query())
        ttk.Button(query, text="Evaluate", command=self.evaluate_query).grid(row=0, column=2)
        query.columnconfigure(1, weight=1)

        columns = ("t", "y_approx", "y_exact", "abs_error", "rel_error")
        self.result_tree = ttk.Treeview(query, columns=columns, show="headings", height=4)
        headings = {
            "t": "t",
            "y_approx": "Approximation y",
            "y_exact": "Exact y",
            "abs_error": "Abs. error",
            "rel_error": "Rel. error",
        }
        widths = {"t": 110, "y_approx": 180, "y_exact": 180, "abs_error": 140, "rel_error": 140}
        for col in columns:
            self.result_tree.heading(col, text=headings[col])
            self.result_tree.column(col, width=widths[col], anchor=tk.E, stretch=True)
        self.result_tree.grid(row=1, column=0, columnspan=3, sticky=tk.EW, pady=(6, 0))

        body = ttk.Frame(self.root)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.body = body

        self.plot_frame = ttk.Frame(body)
        self.plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        table_frame = ttk.Frame(body, padding=(0, 0, 10, 8))
        table_frame.pack(side=tk.RIGHT, fill=tk.Y)
        self.table_frame = table_frame
        ttk.Label(table_frame, text="Mesh points").pack(anchor=tk.W, padx=4, pady=(4, 2))
        self.step_tree = ttk.Treeview(table_frame, columns=("step", "t", "y"), show="headings", height=24)
        step_scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.step_tree.yview)
        self.step_tree.configure(yscrollcommand=step_scroll.set)
        self.step_tree.pack(side=tk.LEFT, fill=tk.Y, expand=True)
        step_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.step_tree.bind("<<TreeviewSelect>>", self._on_step_select)
        self._configure_mesh_columns(1)

        self.fig = Figure(figsize=(8.2, 5.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.11)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.plot_frame)
        self.toolbar.update()
        dark_theme.style_plot(self.fig, self.canvas, self.toolbar)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self._connect_limit_callbacks()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _set_view_controls_visible(self, visible: bool) -> None:
        if visible:
            self.view_label.grid()
            self.view_combo.grid()
        else:
            self.view_label.grid_remove()
            self.view_combo.grid_remove()

    def _read_m(self) -> int:
        try:
            m = int(float(str(self.m_var.get()).strip()))
        except (TypeError, ValueError):
            m = 1
        return max(1, min(_MAX_EQS, m))

    def _on_equation_count_changed(self, *_args) -> None:
        if self._m_building:
            return
        m = self._read_m()
        if str(m) != str(self.m_var.get()).strip():
            self._m_building = True
            self.m_var.set(str(m))
            self._m_building = False
        if m == self.m:
            return
        self._rebuild_equation_rows(m)
        self.apply_update(reset_view=True)

    def _snapshot_equations(self) -> tuple[list[str], list[str]]:
        exprs = [e.get().strip() for e in self._eq_f_entries]
        y0s = [e.get().strip() for e in self._eq_y0_entries]
        return exprs, y0s

    def _rebuild_equation_rows(self, m: int, *, initial: bool = False) -> None:
        old_m = self.m
        old_exprs, old_y0s = ([], []) if initial else self._snapshot_equations()
        for child in self.eq_frame.winfo_children():
            child.destroy()
        self._eq_f_entries = []
        self._eq_y0_entries = []
        self.m = m
        self._sync_symbols()

        if m == 1:
            if old_m == 1 and old_exprs:
                exprs, y0s = old_exprs[:1], old_y0s[:1]
            elif old_m > 1 and old_exprs:
                expr = old_exprs[0].replace("y1", "y")
                uses_other = any(f"y{i}" in expr for i in range(2, _MAX_EQS + 1))
                if uses_other:
                    exprs, y0s = [_DEFAULT_SCALAR_F], [_DEFAULT_SCALAR_Y0]
                else:
                    exprs = [expr]
                    y0s = old_y0s[:1] if old_y0s else [_DEFAULT_SCALAR_Y0]
            else:
                exprs, y0s = [_DEFAULT_SCALAR_F], [_DEFAULT_SCALAR_Y0]
        else:
            if old_m == 1:
                exprs, y0s = list(_OSCILLATOR_F), list(_OSCILLATOR_Y0)
            else:
                exprs, y0s = list(old_exprs), list(old_y0s)
            while len(exprs) < m:
                exprs.append("0")
                y0s.append("0")
            exprs, y0s = exprs[:m], y0s[:m]
            for i, expr in enumerate(exprs):
                if _references_y_above(expr, m):
                    exprs[i] = "0"

        for i in range(m):
            if m == 1:
                ttk.Label(self.eq_frame, text="y' = f(t, y)").grid(
                    row=i, column=0, sticky=tk.W, padx=(0, 6)
                )
            else:
                ttk.Label(self.eq_frame, text=f"y{i + 1}' =").grid(
                    row=i, column=0, sticky=tk.W, padx=(0, 6)
                )
            f_entry = ttk.Entry(self.eq_frame, width=36)
            f_entry.insert(0, exprs[i] if i < len(exprs) else "0")
            f_entry.grid(row=i, column=1, sticky=tk.EW, padx=(0, 12))
            f_entry.bind("<Return>", lambda _e: self.apply_update(reset_view=True))
            if m == 1:
                ttk.Label(self.eq_frame, text="y0").grid(row=i, column=2, sticky=tk.W, padx=(0, 4))
            else:
                ttk.Label(self.eq_frame, text=f"y{i + 1}(t0) =").grid(
                    row=i, column=2, sticky=tk.W, padx=(0, 4)
                )
            y0_entry = ttk.Entry(self.eq_frame, width=10)
            y0_entry.insert(0, y0s[i] if i < len(y0s) else "0")
            y0_entry.grid(row=i, column=3, sticky=tk.W)
            y0_entry.bind("<Return>", lambda _e: self.apply_update(reset_view=True))
            self._eq_f_entries.append(f_entry)
            self._eq_y0_entries.append(y0_entry)

        self.eq_frame.columnconfigure(1, weight=1)
        if getattr(self, "step_tree", None) is not None:
            self._configure_mesh_columns(m)
        if getattr(self, "view_combo", None) is not None:
            self._sync_view_options()
        if getattr(self, "plot_frame", None) is not None:
            self._sync_plot_visibility()

    def _sync_symbols(self) -> None:
        if self.m == 1:
            y = sp.symbols("y")
            self.y_syms = [y]
            self.y_funs = [sp.Function("y")]
        else:
            self.y_syms = list(sp.symbols(f"y1:{self.m + 1}"))
            self.y_funs = [sp.Function(f"y{i}") for i in range(1, self.m + 1)]

    def _configure_mesh_columns(self, m: int) -> None:
        if m == 1:
            cols = ("step", "t", "y")
            headings = {"step": "step", "t": "t", "y": "y"}
        else:
            cols = ("step", "t") + tuple(f"y{i}" for i in range(1, m + 1))
            headings = {"step": "step", "t": "t"}
            headings.update({f"y{i}": f"y{i}" for i in range(1, m + 1)})
        self.step_tree.configure(columns=cols, displaycolumns=cols)
        for col in cols:
            self.step_tree.heading(col, text=headings[col])
            width = 50 if col == "step" else 110 if col == "t" else 90
            stretch = col != "step"
            self.step_tree.column(col, width=width, anchor=tk.E, stretch=stretch)

    def _sync_view_options(self) -> None:
        if self.m == 2:
            values = ("Time series", "Phase plane")
            self.view_combo.configure(values=values)
            self._set_view_controls_visible(True)
            if self.view_var.get() not in values:
                self.view_var.set("Time series")
        elif self.m == 3:
            values = ("Time series", "3D trajectory")
            self.view_combo.configure(values=values)
            self._set_view_controls_visible(True)
            if self.view_var.get() not in values:
                self.view_var.set("Time series")
        else:
            self.view_var.set("Time series")
            self.view_combo.configure(values=("Time series",))
            self._set_view_controls_visible(False)
        self._view_kind = self._view_kind_from_label(self.view_var.get())

    def _view_kind_from_label(self, label: str) -> str:
        if label == "Phase plane":
            return "phase"
        if label == "3D trajectory":
            return "3d"
        return "time"

    def _on_view_changed(self) -> None:
        if self.m >= 4:
            return
        kind = self._view_kind_from_label(self.view_var.get())
        if kind == self._view_kind and self.ax is not None:
            if kind == "3d" and getattr(self.ax, "name", "") == "3d":
                return
            if kind != "3d" and getattr(self.ax, "name", "") != "3d":
                self._redraw_curves()
                return
        self._view_kind = kind
        self._rebuild_axes()
        self._init_plot()
        self._redraw_curves()
        self._reset_view()

    def _sync_plot_visibility(self) -> None:
        packed = bool(self.plot_frame.winfo_manager())
        if self.m >= 4:
            if packed:
                self.plot_frame.pack_forget()
            self.table_frame.pack_configure(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        else:
            if not packed:
                self.plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, before=self.table_frame)
            self.table_frame.pack_configure(side=tk.RIGHT, fill=tk.Y, expand=False)

    def _connect_limit_callbacks(self) -> None:
        if getattr(self.ax, "name", "") == "3d":
            return
        self.ax.callbacks.connect("xlim_changed", self._on_limits_changed)
        self.ax.callbacks.connect("ylim_changed", self._on_limits_changed)

    def _rebuild_axes(self) -> None:
        self.fig.clear()
        if self._view_kind == "3d":
            self.ax = self.fig.add_subplot(111, projection="3d")
            self.fig.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.08)
        else:
            self.ax = self.fig.add_subplot(111)
            self.fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.11)
        dark_theme.style_figure(self.fig)
        self._connect_limit_callbacks()

    def _init_plot(self) -> None:
        self.approx_lines = []
        self.exact_lines = []
        kind = self._view_kind
        if kind == "phase":
            (line,) = self.ax.plot(
                [],
                [],
                color="#1f77b4",
                lw=2.0,
                marker="o",
                ms=5.5,
                label=f"{self.method_name} approximation",
                zorder=3,
            )
            self.approx_lines = [line]
            (ex,) = self.ax.plot(
                [], [], color=_EXACT_COLOR_SCALAR, lw=2.0, ls="--", label="Exact solution", zorder=2
            )
            self.exact_lines = [ex]
            self.ax.set_xlabel("y1")
            self.ax.set_ylabel("y2")
        elif kind == "3d":
            (line,) = self.ax.plot(
                [],
                [],
                [],
                color="#1f77b4",
                lw=2.0,
                marker="o",
                ms=4.0,
                label=f"{self.method_name} approximation",
            )
            self.approx_lines = [line]
            (ex,) = self.ax.plot(
                [], [], [], color=_EXACT_COLOR_SCALAR, lw=2.0, ls="--", label="Exact solution"
            )
            self.exact_lines = [ex]
            self.ax.set_xlabel("y1")
            self.ax.set_ylabel("y2")
            self.ax.set_zlabel("y3")
        else:
            n_comp = self.m if self.m < 4 else 1
            for i in range(n_comp):
                color = _APPROX_COLORS[i % len(_APPROX_COLORS)]
                label = (
                    f"{self.method_name} approximation"
                    if n_comp == 1
                    else f"{self.method_name} y{i + 1}"
                )
                (line,) = self.ax.plot(
                    [],
                    [],
                    color=color,
                    lw=2.0,
                    marker="o",
                    ms=5.5,
                    label=label,
                    zorder=3,
                )
                self.approx_lines.append(line)
                exact_color = _EXACT_COLOR_SCALAR if n_comp == 1 else color
                exact_label = "Exact solution" if n_comp == 1 else f"Exact y{i + 1}"
                (ex,) = self.ax.plot(
                    [], [], color=exact_color, lw=2.0, ls="--", label=exact_label, zorder=2
                )
                self.exact_lines.append(ex)
            self.ax.set_xlabel("t")
            self.ax.set_ylabel("y" if self.m == 1 else "y_i")

        if kind == "3d":
            self.ic_marker = self.ax.scatter(
                [0.0],
                [0.0],
                [0.0],
                s=70,
                c=_IC_COLOR,
                marker="s",
                zorder=6,
                label="Initial condition",
            )
            self.query_marker = self.ax.scatter(
                [],
                [],
                [],
                s=90,
                marker="o",
                facecolors="none",
                edgecolors=_QUERY_EDGE,
                linewidths=1.8,
                zorder=7,
                label="Queried point(s)",
            )
        else:
            self.ic_marker = self.ax.scatter(
                [], [], s=70, c=_IC_COLOR, marker="s", zorder=6, label="Initial condition"
            )
            self.query_marker = self.ax.scatter(
                [],
                [],
                s=90,
                marker="o",
                facecolors="none",
                edgecolors=_QUERY_EDGE,
                linewidths=1.8,
                zorder=7,
                label="Queried point(s)",
            )
        self.ax.grid(True, alpha=0.28)
        if getattr(self.ax, "name", "") != "3d":
            self.ax.set_autoscale_on(False)
        legend = self.ax.legend(loc="upper left", framealpha=0.92)
        dark_theme.style_legend(legend)
        dark_theme.style_axes(self.ax)

    def _allowed_names(self) -> dict:
        names = {
            "t": self.t_sym,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "asin": sp.asin,
            "acos": sp.acos,
            "atan": sp.atan,
            "sinh": sp.sinh,
            "cosh": sp.cosh,
            "tanh": sp.tanh,
            "exp": sp.exp,
            "log": sp.log,
            "ln": sp.log,
            "sqrt": sp.sqrt,
            "abs": sp.Abs,
            "pi": sp.pi,
            "e": sp.E,
            "E": sp.E,
        }
        if self.m == 1:
            names["y"] = self.y_syms[0]
            names["y1"] = self.y_syms[0]
        else:
            for i, sym in enumerate(self.y_syms, start=1):
                names[f"y{i}"] = sym
        return names

    def _parse_number(self, text: str) -> float:
        value = sp.sympify(text.strip(), locals={"pi": sp.pi, "e": sp.E, "E": sp.E})
        return float(value)

    def parse_inputs(self) -> str | None:
        m = self.m
        expr_texts = [e.get().strip() for e in self._eq_f_entries]
        y0_texts = [e.get().strip() for e in self._eq_y0_entries]
        if any(not text for text in expr_texts):
            return "Enter a function f(t, y)." if m == 1 else "Enter a function for each equation."

        try:
            self.t0 = self._parse_number(self.t0_entry.get())
            y0_vals = [self._parse_number(text) for text in y0_texts]
            self.h = self._parse_number(self.h_entry.get())
        except (TypeError, ValueError, sp.SympifyError):
            return "t0, y0, and h must be numbers (for example 0, 1, 0.1, or pi/4)."

        self.y0 = np.asarray(y0_vals, dtype=float).reshape(-1)
        if self.y0.size != m:
            return "Each equation needs an initial value."
        if not np.isfinite(self.t0) or not np.all(np.isfinite(self.y0)) or not np.isfinite(self.h):
            return "t0, y0, and h must be finite numbers."
        if abs(self.h) < 1e-15:
            return "Step size h must be nonzero."

        n_text = self.n_entry.get().strip()
        try:
            n_val = sp.sympify(n_text)
            if not n_val.is_integer:
                return "n must be a positive integer."
            self.n = int(n_val)
        except (TypeError, ValueError, sp.SympifyError, AttributeError):
            return "n must be a positive integer."
        if self.n < 1:
            return "n must be at least 1."
        if self.n > _MAX_STEPS:
            return f"n is too large; use at most {_MAX_STEPS} steps."

        allowed = self._allowed_names()
        known = {self.t_sym, *self.y_syms}
        exprs = []
        callables = []
        for i, expr_text in enumerate(expr_texts):
            try:
                expr = sp.sympify(expr_text, locals=allowed)
            except (sp.SympifyError, TypeError, SyntaxError) as exc:
                label = "f(t, y)" if m == 1 else f"y{i + 1}'"
                return f"Could not parse {label}: {exc}"
            extra = expr.free_symbols - known
            if extra:
                names = ", ".join(str(s) for s in sorted(extra, key=str))
                if m == 1:
                    return f"f(t, y) uses unknown symbol(s): {names}"
                return f"Equation {i + 1} uses unknown symbol(s): {names}"
            exprs.append(expr)
            callables.append(sp.lambdify((self.t_sym, *self.y_syms), expr, modules=["numpy"]))

        self.f_exprs = exprs
        self.expr_texts = expr_texts
        self.f_callables = callables
        self.exact_callables, self.exact_formula = self._try_exact_solution()
        return None

    def _try_exact_solution(self):
        try:
            t = self.t_sym
            funs = self.y_funs
            odes = []
            for i, expr in enumerate(self.f_exprs):
                rhs = expr
                for j, sym in enumerate(self.y_syms):
                    rhs = rhs.subs(sym, funs[j](t))
                odes.append(sp.Eq(funs[i](t).diff(t), rhs))
            if self.m == 1:
                classified = set(sp.classify_ode(odes[0]))
                hints = [h for h in _SAFE_ODE_HINTS if h in classified]
                if not hints:
                    return None, None
                sol = None
                for hint in hints:
                    try:
                        sol = sp.dsolve(odes[0], funs[0](t), hint=hint, simplify=False)
                        break
                    except Exception:
                        continue
                if sol is None:
                    return None, None
            else:
                ics = {
                    funs[i](sp.nsimplify(self.t0)): sp.nsimplify(self.y0[i])
                    for i in range(self.m)
                }
                try:
                    sol = sp.dsolve(odes, [funs[i](t) for i in range(self.m)], ics=ics)
                except Exception:
                    sol = sp.dsolve(odes, [funs[i](t) for i in range(self.m)])
            eqs = self._coerce_dsolve_eqs(sol)
            if eqs is None:
                return None, None
            eqs = self._order_solution_eqs(eqs)
            if eqs is None:
                return None, None
            if self.m == 1:
                eqs = [self._apply_initial_condition(eqs[0], 0)]
            else:
                eqs = self._apply_system_initial_conditions(eqs)
            rhss = []
            parts = []
            for i, eq in enumerate(eqs):
                explicit = self._as_explicit(eq, funs[i](t))
                if explicit is None:
                    return None, "; ".join(f"{s.lhs} = {s.rhs}" for s in eqs)
                rhs = sp.simplify(explicit)
                if not self._rhs_is_explicit_in_t(rhs):
                    return None, "; ".join(f"{s.lhs} = {s.rhs}" for s in eqs)
                rhss.append(rhs)
                name = "y" if self.m == 1 else f"y{i + 1}"
                parts.append(f"{name}(t) = {rhs}")
            funcs = [sp.lambdify(t, rhs, modules=["numpy"]) for rhs in rhss]
            return funcs, ";  ".join(parts)
        except Exception:
            return None, None

    def _coerce_dsolve_eqs(self, sol) -> list | None:
        if sol is None:
            return None
        if isinstance(sol, sp.Eq):
            eqs = [sol]
        elif isinstance(sol, (list, tuple)):
            eqs = list(sol)
        else:
            return None
        eqs = [eq for eq in eqs if isinstance(eq, sp.Eq)]
        if self.m == 1:
            return eqs[:1] if eqs else None
        if len(eqs) != self.m:
            return None
        return eqs

    def _order_solution_eqs(self, eqs: list) -> list | None:
        if len(eqs) != self.m:
            return None
        ordered: list = [None] * self.m
        leftover = []
        targets = [fun(self.t_sym) for fun in self.y_funs]
        for eq in eqs:
            idx = None
            for i, yi in enumerate(targets):
                if eq.lhs == yi or eq.rhs == yi:
                    idx = i
                    break
            if idx is not None and ordered[idx] is None:
                ordered[idx] = eq
            else:
                leftover.append(eq)
        li = 0
        for i in range(self.m):
            if ordered[i] is None:
                if li >= len(leftover):
                    return None
                ordered[i] = leftover[li]
                li += 1
        return ordered

    def _rhs_is_explicit_in_t(self, rhs) -> bool:
        if rhs.free_symbols - {self.t_sym}:
            return False
        yfuns = set(self.y_funs)
        for atom in rhs.atoms(sp.Function):
            if getattr(atom, "func", None) in yfuns:
                return False
        return True

    def _apply_initial_condition(self, sol: sp.Eq, index: int) -> sp.Eq:
        t0 = sp.nsimplify(self.t0)
        y0 = sp.nsimplify(self.y0[index])
        y_fun = self.y_funs[index]
        ic = sol.subs(self.t_sym, t0)
        ic = ic.subs(y_fun(t0), y0)
        ic = ic.subs(y_fun(self.t_sym).subs(self.t_sym, t0), y0)
        consts = [s for s in sol.free_symbols if s != self.t_sym]
        if not consts:
            return sol
        solved = sp.solve(ic, consts, dict=True)
        if not solved:
            return sol
        return sol.subs(solved[0])

    def _apply_system_initial_conditions(self, sols: list[sp.Eq]) -> list[sp.Eq]:
        t0 = sp.nsimplify(self.t0)
        ic_eqs = []
        for i, sol in enumerate(sols):
            y0 = sp.nsimplify(self.y0[i])
            y_fun = self.y_funs[i]
            ic = sol.subs(self.t_sym, t0)
            ic = ic.subs(y_fun(t0), y0)
            ic = ic.subs(y_fun(self.t_sym).subs(self.t_sym, t0), y0)
            ic_eqs.append(ic)
        consts: list = []
        for sol in sols:
            consts.extend(s for s in sol.free_symbols if s != self.t_sym)
        consts = list(dict.fromkeys(consts))
        if not consts:
            return sols
        solved = sp.solve(ic_eqs, consts, dict=True)
        if not solved:
            return sols
        return [eq.subs(solved[0]) for eq in sols]

    def _as_explicit(self, sol: sp.Eq, y):
        if sol.lhs == y:
            return sol.rhs
        diff = sp.together(sol.lhs - sol.rhs)
        poly = diff.as_poly(y)
        if poly is not None and poly.degree() > 1:
            return None
        solved = sp.solve(sol, y, simplify=False)
        if not solved:
            return None
        return solved[0]

    def apply_update(self, reset_view: bool = False) -> None:
        error = self.parse_inputs()
        if error:
            self.solution_label.config(text=error)
            return

        needed_kind = self._view_kind_from_label(self.view_var.get())
        axes_is_3d = getattr(self.ax, "name", "") == "3d"
        if needed_kind != self._view_kind or (needed_kind == "3d") != axes_is_3d:
            self._view_kind = needed_kind
            self._rebuild_axes()
            self._init_plot()
        elif self.m < 4 and len(self.approx_lines) != (1 if self._view_kind != "time" else self.m):
            self._rebuild_axes()
            self._init_plot()

        self._query_pts = []
        self.t_values, self.y_values = self._run_mesh()
        if self.exact_callables is not None:
            self.solution_label.config(text=f"Exact solution:  {self.exact_formula}")
        elif self.exact_formula is not None:
            self.solution_label.config(
                text=(
                    f"Implicit solution:  {self.exact_formula}  "
                    "(error is shown only for an explicit y(t).)"
                )
            )
        else:
            self.solution_label.config(
                text="No closed-form solution found; the graph shows the numerical approximation only."
            )
        startup_note = ""
        if self.multistep_fn is not None:
            n_start = min(self.history_needed - 1, self.n)
            if n_start:
                startup_note = (
                    f" The first {n_start} step"
                    f"{'s' if n_start != 1 else ''} "
                    "use the fourth-order four-stage Runge–Kutta method "
                    "to estimate the extra starting values."
                )
        y0_text = self._format_vector(self.y0)
        viz_note = ""
        query_hint = "Enter t values and press Evaluate, or click the plot."
        if self.m >= 4:
            viz_note = " Visualization is only available for fewer than 4 equations."
            query_hint = "Enter t values and press Evaluate."
        self.status_label.config(
            text=(
                f"{self.method_name}: {self.n} steps of size h = {self.h:g} "
                f"from (t0, y0) = ({self.t0:g}, {y0_text}).{startup_note}{viz_note}  "
                f"{query_hint}"
            )
        )

        self._fill_step_table()
        self._sync_plot_visibility()
        if self.m < 4:
            self._redraw_curves()
            if reset_view:
                self._reset_view()
            else:
                self.canvas.draw_idle()
        self.evaluate_query(silent=True)

    def _run_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        ts, ys = self._run_n_steps(self.n, self.h)
        t_arr = np.asarray(ts, dtype=float)
        y_arr = np.asarray(ys, dtype=float)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 1)
        return t_arr, y_arr

    def _run_n_steps(self, n: int, h: float) -> tuple[list[float], list[np.ndarray]]:
        ts = [self.t0]
        ys = [np.array(self.y0, dtype=float, copy=True)]
        t, y = self.t0, np.array(self.y0, dtype=float, copy=True)
        if n < 1:
            return ts, ys

        n_start = 0 if self.multistep_fn is None else min(self.history_needed - 1, n)
        for i in range(1, n_start + 1):
            y = self._safe_rk4(t, y, h)
            t = self.t0 + i * h
            ts.append(t)
            ys.append(y)
            if not np.all(np.isfinite(y)):
                return ts, ys

        for i in range(n_start + 1, n + 1):
            if self.multistep_fn is None:
                y = self._safe_step(t, y, h)
            else:
                y = self._safe_multistep(
                    ts[-self.history_needed :], ys[-self.history_needed :], h
                )
            t = self.t0 + i * h
            ts.append(t)
            ys.append(y)
            if not np.all(np.isfinite(y)):
                break
        return ts, ys

    def _as_state(self, nxt) -> np.ndarray:
        try:
            arr = np.asarray(nxt, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return np.full(self.m, np.nan)
        if arr.size != self.m or not np.all(np.isfinite(arr)):
            return np.full(self.m, np.nan)
        return arr

    def _safe_rk4(self, t: float, y: np.ndarray, h: float) -> np.ndarray:
        try:
            return self._as_state(rk4_step(self._eval_f, t, y, h))
        except Exception:
            return np.full(self.m, np.nan)

    def _safe_step(self, t: float, y: np.ndarray, h: float) -> np.ndarray:
        try:
            return self._as_state(self.step_fn(self._eval_f, t, y, h))
        except Exception:
            return np.full(self.m, np.nan)

    def _safe_multistep(
        self, t_hist: Sequence[float], y_hist: Sequence[np.ndarray], h: float
    ) -> np.ndarray:
        try:
            return self._as_state(self.multistep_fn(self._eval_f, t_hist, y_hist, h))
        except Exception:
            return np.full(self.m, np.nan)

    def _to_float_component(self, val) -> float:
        try:
            with np.errstate(all="ignore"):
                arr = np.asarray(val)
            if arr.dtype == object:
                arr = np.array(arr.tolist(), dtype=complex)
            if np.iscomplexobj(arr):
                real = float(np.real(np.ravel(arr)[0]))
                imag = float(np.imag(np.ravel(arr)[0]))
                return real if np.isfinite(imag) and abs(imag) < 1e-8 else float("nan")
            return float(np.ravel(arr)[0])
        except Exception:
            return float("nan")

    def _eval_f(self, t: float, y) -> np.ndarray:
        y = np.asarray(y, dtype=float).reshape(-1)
        if self.f_callables is None or len(self.f_callables) != self.m or y.size != self.m:
            return np.full(self.m, np.nan)
        try:
            with np.errstate(all="ignore"):
                vals = [fn(t, *y) for fn in self.f_callables]
            out = np.array([self._to_float_component(v) for v in vals], dtype=float)
            if out.size != self.m:
                return np.full(self.m, np.nan)
            return out
        except Exception:
            return np.full(self.m, np.nan)

    def _exact_at(self, t: float) -> np.ndarray:
        if self.exact_callables is None or len(self.exact_callables) != self.m:
            return np.full(self.m, np.nan)
        try:
            with np.errstate(all="ignore"):
                vals = [fn(t) for fn in self.exact_callables]
            return np.array([self._to_float_component(v) for v in vals], dtype=float)
        except Exception:
            return np.full(self.m, np.nan)

    def _exact_array(self, t_vals: np.ndarray) -> np.ndarray:
        out = np.full((t_vals.size, self.m), np.nan, dtype=float)
        if self.exact_callables is None or len(self.exact_callables) != self.m:
            return out
        for j, fn in enumerate(self.exact_callables):
            try:
                with np.errstate(all="ignore"):
                    val = fn(t_vals)
                arr = np.asarray(val)
                if arr.dtype == object:
                    with np.errstate(all="ignore"):
                        arr = np.array(arr.tolist(), dtype=complex)
                if np.iscomplexobj(arr):
                    real = np.real(arr)
                    imag = np.imag(arr)
                    arr = np.where(np.isfinite(imag) & (np.abs(imag) < 1e-8), real, np.nan)
                arr = np.asarray(arr, dtype=float)
                if arr.ndim == 0:
                    arr = np.full(t_vals.shape, float(arr), dtype=float)
                out[:, j] = np.ravel(arr)[: t_vals.size]
            except Exception:
                continue
        return out

    def _integrate_to(self, t_target: float) -> tuple[float, np.ndarray]:
        t, y = self.t0, np.array(self.y0, dtype=float, copy=True)
        if abs(t_target - t) < 1e-14:
            return t, y
        h_use = abs(self.h) if t_target >= t else -abs(self.h)
        remaining = t_target - t
        n_full = int(np.floor(abs(remaining) / abs(h_use) + 1e-14))
        n_full = min(n_full, _QUERY_MAX_STEPS)
        ts, ys = self._run_n_steps(n_full, h_use)
        t, y = ts[-1], ys[-1]
        if not np.all(np.isfinite(y)):
            return t, y
        rem = t_target - t
        if abs(rem) > 1e-14 and n_full < _QUERY_MAX_STEPS:
            if self.multistep_fn is None:
                y = self._safe_step(t, y, rem)
            else:
                y = self._safe_rk4(t, y, rem)
            t = t + rem
        return t, y

    def _format_vector(self, y, *, digits: int = 6) -> str:
        arr = np.atleast_1d(np.asarray(y, dtype=float)).reshape(-1)
        if arr.size == 1:
            return f"{arr[0]:.{digits}g}"
        inner = ", ".join(f"{v:.{digits}g}" for v in arr)
        return f"({inner})"

    def _fill_step_table(self) -> None:
        self.step_tree.delete(*self.step_tree.get_children())
        n_rows = min(len(self.t_values), _TABLE_ROW_CAP + 1)
        for i in range(n_rows):
            row = [i, f"{self.t_values[i]:.8f}"]
            yi = np.atleast_1d(self.y_values[i]).reshape(-1)
            row.extend(f"{v:.8f}" for v in yi)
            self.step_tree.insert("", tk.END, values=tuple(row))
        if len(self.t_values) > n_rows:
            dots = ("...",) * (2 + self.m)
            self.step_tree.insert("", tk.END, values=dots)

    def _redraw_curves(self) -> None:
        if self.m >= 4:
            return
        if self._view_kind == "time" and self.m > 1:
            for i, line in enumerate(self.approx_lines):
                line.set_label(f"{self.method_name} y{i + 1}")
        elif self.approx_lines:
            self.approx_lines[0].set_label(f"{self.method_name} approximation")
        if self._view_kind == "phase":
            self._redraw_phase()
        elif self._view_kind == "3d":
            self._redraw_3d()
        else:
            self._redraw_time_series()
        self._set_title()
        self._refresh_legend()
        self.canvas.draw_idle()

    def _redraw_time_series(self) -> None:
        marker_size = 5.5 if len(self.t_values) <= 80 else 0.0
        for i, line in enumerate(self.approx_lines):
            if i >= self.m:
                line.set_data([], [])
                continue
            line.set_data(self.t_values, self.y_values[:, i])
            line.set_markersize(marker_size)
        ic_pts = np.column_stack(
            [np.full(self.m, self.t0), np.atleast_1d(self.y0).reshape(-1)[: self.m]]
        )
        self._set_scatter_2d(self.ic_marker, ic_pts)
        self._redraw_exact()
        self._redraw_query_markers()

    def _redraw_phase(self) -> None:
        if self.y_values.shape[1] < 2:
            return
        marker_size = 5.5 if len(self.t_values) <= 80 else 0.0
        self.approx_lines[0].set_data(self.y_values[:, 0], self.y_values[:, 1])
        self.approx_lines[0].set_markersize(marker_size)
        self._set_scatter_2d(self.ic_marker, np.array([[self.y0[0], self.y0[1]]]))
        self._redraw_exact()
        self._redraw_query_markers()

    def _redraw_3d(self) -> None:
        if self.y_values.shape[1] < 3:
            return
        marker_size = 4.0 if len(self.t_values) <= 80 else 0.0
        line = self.approx_lines[0]
        _set_line_3d(line, self.y_values[:, 0], self.y_values[:, 1], self.y_values[:, 2])
        line.set_markersize(marker_size)
        self.ic_marker._offsets3d = (
            np.array([self.y0[0]]),
            np.array([self.y0[1]]),
            np.array([self.y0[2]]),
        )
        self._redraw_exact()
        self._redraw_query_markers()

    def _set_scatter_2d(self, scatter, pts: np.ndarray) -> None:
        if pts.size == 0:
            scatter.set_offsets(np.empty((0, 2)))
            return
        scatter.set_offsets(np.asarray(pts, dtype=float).reshape(-1, 2))

    def _redraw_exact(self) -> None:
        if self.exact_callables is None:
            for line in self.exact_lines:
                if getattr(self.ax, "name", "") == "3d":
                    _set_line_3d(line, [], [], [])
                else:
                    line.set_data([], [])
                line.set_visible(False)
            return
        if self._view_kind == "time":
            xmin, xmax = self.ax.get_xlim()
            ymin, ymax = self.ax.get_ylim()
            y_span = ymax - ymin
            y_lo, y_hi = ymin - 4 * y_span, ymax + 4 * y_span
            t_ex = np.linspace(xmin, xmax, 600)
            y_ex = self._exact_array(t_ex)
            for i, line in enumerate(self.exact_lines):
                if i >= self.m:
                    line.set_data([], [])
                    line.set_visible(False)
                    continue
                yi = y_ex[:, i]
                mask = np.isfinite(yi) & (yi >= y_lo) & (yi <= y_hi)
                line.set_data(t_ex[mask], yi[mask])
                line.set_visible(True)
            return
        tmin, tmax = float(np.min(self.t_values)), float(np.max(self.t_values))
        if abs(tmax - tmin) < 1e-12:
            tmax = tmin + abs(self.h)
        t_ex = np.linspace(tmin, tmax, 600)
        y_ex = self._exact_array(t_ex)
        finite = np.all(np.isfinite(y_ex), axis=1)
        y_ex = y_ex[finite]
        if self._view_kind == "phase":
            if y_ex.shape[0]:
                self.exact_lines[0].set_data(y_ex[:, 0], y_ex[:, 1])
                self.exact_lines[0].set_visible(True)
            else:
                self.exact_lines[0].set_data([], [])
                self.exact_lines[0].set_visible(False)
        elif self._view_kind == "3d":
            if y_ex.shape[0]:
                _set_line_3d(self.exact_lines[0], y_ex[:, 0], y_ex[:, 1], y_ex[:, 2])
                self.exact_lines[0].set_visible(True)
            else:
                _set_line_3d(self.exact_lines[0], [], [], [])
                self.exact_lines[0].set_visible(False)

    def _redraw_query_markers(self) -> None:
        if not self._query_pts:
            if getattr(self.ax, "name", "") == "3d":
                self.query_marker._offsets3d = (np.array([]), np.array([]), np.array([]))
            else:
                self.query_marker.set_offsets(np.empty((0, 2)))
            return
        if self._view_kind == "time":
            pts = []
            for tq, yq in self._query_pts:
                yq = np.atleast_1d(yq).reshape(-1)
                for i in range(min(self.m, yq.size)):
                    pts.append((tq, float(yq[i])))
            self._set_scatter_2d(self.query_marker, np.asarray(pts) if pts else np.empty((0, 2)))
        elif self._view_kind == "phase":
            pts = []
            for _tq, yq in self._query_pts:
                yq = np.atleast_1d(yq).reshape(-1)
                if yq.size >= 2:
                    pts.append((float(yq[0]), float(yq[1])))
            self._set_scatter_2d(self.query_marker, np.asarray(pts) if pts else np.empty((0, 2)))
        else:
            ys_ok = [
                np.atleast_1d(yq).reshape(-1)
                for _tq, yq in self._query_pts
                if np.atleast_1d(yq).reshape(-1).size >= 3
            ]
            if not ys_ok:
                self.query_marker._offsets3d = (np.array([]), np.array([]), np.array([]))
                return
            xs = np.array([float(yq[0]) for yq in ys_ok])
            ys = np.array([float(yq[1]) for yq in ys_ok])
            zs = np.array([float(yq[2]) for yq in ys_ok])
            self.query_marker._offsets3d = (xs, ys, zs)

    def _set_title(self) -> None:
        if self.f_exprs is None:
            return
        if self.m == 1:
            self.ax.set_title(rf"{self.method_name} for $y' = {sp.latex(self.f_exprs[0])}$")
            return
        parts = ", ".join(sp.latex(expr) for expr in self.f_exprs)
        self.ax.set_title(rf"{self.method_name} for $({parts})$")

    def _refresh_legend(self) -> None:
        handles, labels = self.ax.get_legend_handles_labels()
        keep = []
        for handle, label in zip(handles, labels):
            if "Exact" in label and self.exact_callables is None:
                continue
            if label == "Queried point(s)" and not self._query_pts:
                continue
            keep.append((handle, label))
        if keep:
            legend = self.ax.legend(*zip(*keep), loc="upper left", framealpha=0.92)
            dark_theme.style_legend(legend)

    def _data_limits(self):
        t = self.t_values[np.isfinite(self.t_values)]
        y = self.y_values[np.isfinite(self.y_values).all(axis=1)]
        if t.size == 0:
            t = np.array([self.t0, self.t0 + self.h])
        if y.size == 0:
            y = np.vstack([self.y0 - 1.0, self.y0 + 1.0])
        if self._view_kind == "phase":
            xs, ys = y[:, 0], y[:, 1]
            if self.exact_callables is not None:
                t_ex = np.linspace(float(np.min(t)), float(np.max(t)), 400)
                y_ex = self._exact_array(t_ex)
                finite = np.all(np.isfinite(y_ex), axis=1)
                if np.any(finite):
                    xs = np.concatenate([xs, y_ex[finite, 0]])
                    ys = np.concatenate([ys, y_ex[finite, 1]])
            return self._padded_limits(xs, ys)
        if self._view_kind == "3d":
            xs, ys, zs = y[:, 0], y[:, 1], y[:, 2]
            if self.exact_callables is not None:
                t_ex = np.linspace(float(np.min(t)), float(np.max(t)), 400)
                y_ex = self._exact_array(t_ex)
                finite = np.all(np.isfinite(y_ex), axis=1)
                if np.any(finite):
                    xs = np.concatenate([xs, y_ex[finite, 0]])
                    ys = np.concatenate([ys, y_ex[finite, 1]])
                    zs = np.concatenate([zs, y_ex[finite, 2]])
            return (
                *self._pad_1d(xs, 0.08),
                *self._pad_1d(ys, 0.12),
                *self._pad_1d(zs, 0.12),
            )
        tmin, tmax = float(np.min(t)), float(np.max(t))
        ymin, ymax = float(np.min(y)), float(np.max(y))
        if self.exact_callables is not None:
            t_ex = np.linspace(tmin, tmax, 400)
            y_ex = self._exact_array(t_ex)
            y_ex = y_ex[np.isfinite(y_ex)]
            if y_ex.size:
                ymin = min(ymin, float(np.min(y_ex)))
                ymax = max(ymax, float(np.max(y_ex)))
        return self._padded_limits(np.array([tmin, tmax]), np.array([ymin, ymax]))

    def _pad_1d(self, vals: np.ndarray, pad_frac: float) -> tuple[float, float]:
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if abs(hi - lo) < 1e-12:
            lo, hi = lo - 1.0, hi + 1.0
        pad = pad_frac * (hi - lo)
        return lo - pad, hi + pad

    def _padded_limits(self, xs: np.ndarray, ys: np.ndarray):
        xmin, xmax = self._pad_1d(xs, 0.08)
        ymin, ymax = self._pad_1d(ys, 0.12)
        return xmin, xmax, ymin, ymax

    def _reset_view(self) -> None:
        if self.m >= 4:
            return
        limits = self._data_limits()
        self._updating_limits = True
        if self._view_kind == "3d":
            self.ax.set_xlim(limits[0], limits[1])
            self.ax.set_ylim(limits[2], limits[3])
            self.ax.set_zlim(limits[4], limits[5])
        else:
            self.ax.set_xlim(limits[0], limits[1])
            self.ax.set_ylim(limits[2], limits[3])
        self._updating_limits = False
        self._redraw_curves()

    def _zoom(self, scale: float, center: tuple | None = None) -> None:
        if self.m >= 4:
            return
        if self._view_kind == "3d":
            xlim = self.ax.get_xlim()
            ylim = self.ax.get_ylim()
            zlim = self.ax.get_zlim()
            if center is None:
                cx = 0.5 * (xlim[0] + xlim[1])
                cy = 0.5 * (ylim[0] + ylim[1])
                cz = 0.5 * (zlim[0] + zlim[1])
            else:
                cx, cy, cz = center
            self._updating_limits = True
            self.ax.set_xlim(cx - (cx - xlim[0]) * scale, cx + (xlim[1] - cx) * scale)
            self.ax.set_ylim(cy - (cy - ylim[0]) * scale, cy + (ylim[1] - cy) * scale)
            self.ax.set_zlim(cz - (cz - zlim[0]) * scale, cz + (zlim[1] - cz) * scale)
            self._updating_limits = False
            self.canvas.draw_idle()
            return
        xmin, xmax = self.ax.get_xlim()
        ymin, ymax = self.ax.get_ylim()
        if center is None:
            cx = 0.5 * (xmin + xmax)
            cy = 0.5 * (ymin + ymax)
        else:
            cx, cy = center[:2]
        self._updating_limits = True
        self.ax.set_xlim(cx - (cx - xmin) * scale, cx + (xmax - cx) * scale)
        self.ax.set_ylim(cy - (cy - ymin) * scale, cy + (ymax - cy) * scale)
        self._updating_limits = False
        self._redraw_exact()
        self.canvas.draw_idle()

    def _on_scroll(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        scale = 1.0 / _ZOOM_FACTOR if event.button == "up" else _ZOOM_FACTOR
        if self._view_kind == "3d":
            z = event.zdata if event.zdata is not None else 0.5 * sum(self.ax.get_zlim())
            self._zoom(scale, center=(event.xdata, event.ydata, z))
        else:
            self._zoom(scale, center=(event.xdata, event.ydata))
        return True

    def _on_limits_changed(self, _ax) -> None:
        if self._updating_limits or self.f_callables is None or self.m >= 4:
            return
        if self._redraw_pending:
            return
        self._redraw_pending = True
        self.root.after_idle(self._flush_limit_redraw)

    def _flush_limit_redraw(self) -> None:
        self._redraw_pending = False
        if self.f_callables is None or self.m >= 4:
            return
        self._redraw_exact()
        self.canvas.draw_idle()

    def _on_click(self, event) -> None:
        if self.m >= 4 or self._view_kind != "time":
            return
        if event.inaxes is not self.ax or event.button != 1:
            return
        if self.toolbar.mode:
            return
        if event.xdata is None:
            return
        t = float(event.xdata)
        self.query_entry.delete(0, tk.END)
        self.query_entry.insert(0, f"{t:.6g}")
        self.evaluate_query()

    def _on_step_select(self, _event) -> None:
        selection = self.step_tree.selection()
        if not selection:
            return
        values = self.step_tree.item(selection[0], "values")
        if not values or values[0] == "...":
            return
        t_text = values[1]
        self.query_entry.delete(0, tk.END)
        self.query_entry.insert(0, t_text)
        self.evaluate_query()

    def _parse_query_times(self, text: str) -> list[float] | str:
        chunks = [c for c in re.split(r"[,\s;]+", text.strip()) if c]
        if not chunks:
            return "Enter one or more t values, separated by commas or spaces."
        times: list[float] = []
        for chunk in chunks:
            try:
                times.append(self._parse_number(chunk))
            except (TypeError, ValueError, sp.SympifyError):
                return f"Could not parse t value {chunk!r}."
        return times

    def evaluate_query(self, silent: bool = False) -> None:
        if self.f_callables is None or len(self.f_callables) != self.m:
            return
        parsed = self._parse_query_times(self.query_entry.get())
        if isinstance(parsed, str):
            if not silent:
                self.status_label.config(text=parsed)
            self._query_pts = []
            self._clear_results()
            if self.m < 4:
                self._redraw_query_markers()
                self._refresh_legend()
                self.canvas.draw_idle()
            return

        self._query_pts = []
        self._clear_results()
        messages = []
        for tq in parsed:
            t_hit, y_approx = self._integrate_to(tq)
            if not np.all(np.isfinite(y_approx)):
                self.result_tree.insert(
                    "", tk.END, values=(f"{tq:.8g}", "undefined", "—", "—", "—")
                )
                messages.append(f"t = {tq:g}: approximation is undefined.")
                continue
            self._query_pts.append((tq, y_approx))
            y_exact = self._exact_at(tq)
            if np.all(np.isfinite(y_exact)):
                abs_err = float(np.linalg.norm(y_exact - y_approx))
                denom = float(np.linalg.norm(y_exact))
                rel_err = abs_err / denom if denom > 1e-15 else float("nan")
                rel_text = f"{rel_err:.6g}" if np.isfinite(rel_err) else "—"
                self.result_tree.insert(
                    "",
                    tk.END,
                    values=(
                        f"{tq:.8g}",
                        self._format_vector(y_approx, digits=10),
                        self._format_vector(y_exact, digits=10),
                        f"{abs_err:.6g}",
                        rel_text,
                    ),
                )
            else:
                self.result_tree.insert(
                    "",
                    tk.END,
                    values=(
                        f"{tq:.8g}",
                        self._format_vector(y_approx, digits=10),
                        "—",
                        "—",
                        "—",
                    ),
                )
            if abs(t_hit - tq) > 1e-8:
                messages.append(f"t = {tq:g}: integration stopped early.")

        if self.exact_callables is None:
            extra = " No explicit exact solution, so errors are left blank."
        else:
            extra = ""
        if not silent:
            self.status_label.config(
                text=(
                    f"Evaluated {len(parsed)} point(s) with {self.method_name}, "
                    f"step size h = {self.h:g}.{extra} "
                    + (" ".join(messages) if messages else "")
                )
            )
            if self.m < 4 and self._view_kind == "time":
                self._ensure_queries_visible()
        if self.m < 4:
            self._redraw_query_markers()
            self._refresh_legend()
            self.canvas.draw_idle()

    def _ensure_queries_visible(self) -> None:
        if not self._query_pts or self._view_kind != "time":
            return
        xs = [p[0] for p in self._query_pts]
        ys = [float(v) for _t, y in self._query_pts for v in np.atleast_1d(y)]
        xmin, xmax = self.ax.get_xlim()
        ymin, ymax = self.ax.get_ylim()
        if min(xs) >= xmin and max(xs) <= xmax and min(ys) >= ymin and max(ys) <= ymax:
            return
        pad_t = 0.08 * max(xmax - xmin, max(xs) - min(xs), 1.0)
        pad_y = 0.12 * max(ymax - ymin, max(ys) - min(ys), 1.0)
        self._updating_limits = True
        self.ax.set_xlim(min(xmin, min(xs) - pad_t), max(xmax, max(xs) + pad_t))
        self.ax.set_ylim(min(ymin, min(ys) - pad_y), max(ymax, max(ys) + pad_y))
        self._updating_limits = False
        self._redraw_exact()

    def _clear_results(self) -> None:
        self.result_tree.delete(*self.result_tree.get_children())

    def _on_close(self) -> None:
        self.root.destroy()


def main() -> None:
    try:
        from ctypes import windll

        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = tk.Tk()
    ODEApproximatorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
