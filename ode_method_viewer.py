"""Shared Tkinter viewer for first-order IVP step methods.

Used by ImprovedEulerMethod.py, FourthOrderFourStageRungeKutta.py,
FourthOrderAdamsBashforthMethod.py, FourthOrderAdamsMultonMethod.py,
and FourthOrderBackwardsDifferentationMethod.py.

One-step methods pass ``step_fn(f, t, y, h) -> y_next``. Multi-step
methods pass ``multistep_fn(f, t_hist, y_hist, h) -> y_next`` together
with ``history_needed`` (the number of known points the formula uses).
The first ``history_needed - 1`` steps are taken with the same
fourth-order four-stage Runge–Kutta method as FourthOrderFourStageRungeKutta.py.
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
except ImportError:
    raise SystemExit(
        "This program needs numpy, matplotlib, and sympy.\n"
        "Install them with:  pip install numpy matplotlib sympy"
    )

import dark_theme

ScalarF = Callable[[float, float], float]
StepFn = Callable[[ScalarF, float, float, float], float]
MultiStepFn = Callable[[ScalarF, Sequence[float], Sequence[float], float], float]


def rk4_step(f: ScalarF, t: float, y: float, h: float) -> float:
    k1 = f(t, y)
    k2 = f(t + h / 2.0, y + (h / 2.0) * k1)
    k3 = f(t + h / 2.0, y + (h / 2.0) * k2)
    k4 = f(t + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def newton_scalar(
    g: Callable[[float], float],
    y0: float,
    *,
    tol: float = 1e-12,
    maxiter: int = 50,
) -> float:
    """Newton solve g(y) = 0 with a finite-difference derivative."""
    y = float(y0)
    for _ in range(maxiter):
        gy = g(y)
        if not np.isfinite(gy):
            return float("nan")
        if abs(gy) < tol:
            return y
        eps = 1e-8 * (1.0 + abs(y))
        gyp = g(y + eps)
        if not np.isfinite(gyp):
            return float("nan")
        deriv = (gyp - gy) / eps
        if abs(deriv) < 1e-16:
            return float("nan")
        y_new = y - gy / deriv
        if not np.isfinite(y_new):
            return float("nan")
        if abs(y_new - y) <= tol * (1.0 + abs(y_new)):
            return y_new
        y = y_new
    return y

# Fast first-order hints, preferred first. Avoid lie_group / power series:
# those can hang indefinitely when sympy tries to invert an implicit solution.
_SAFE_ODE_HINTS = (
    "1st_linear",
    "Bernoulli",
    "almost_linear",
    "separable",
    "1st_exact",
    "factorable",
    "nth_algebraic",
    "1st_homogeneous_coeff_best",
    "1st_homogeneous_coeff_subs_indep_div_dep",
    "1st_homogeneous_coeff_subs_dep_div_indep",
    "1st_rational_homogeneous",
    "linear_coefficients",
)

_MAX_STEPS = 50_000
_QUERY_MAX_STEPS = 100_000
_TABLE_ROW_CAP = 2_000
_ZOOM_FACTOR = 1.25


class ODEMethodApp:
    DEFAULT_F = "t + y"
    DEFAULT_T0 = "0"
    DEFAULT_Y0 = "1"
    DEFAULT_H = "0.1"
    DEFAULT_N = "10"

    def __init__(
        self,
        root: tk.Tk,
        *,
        title: str,
        method_name: str,
        step_fn: StepFn | None = None,
        multistep_fn: MultiStepFn | None = None,
        history_needed: int = 1,
    ) -> None:
        if (step_fn is None) == (multistep_fn is None):
            raise ValueError("Provide exactly one of step_fn or multistep_fn.")
        if multistep_fn is not None and history_needed < 2:
            raise ValueError("Multi-step methods need history_needed >= 2.")

        self.root = root
        self.method_name = method_name
        self.step_fn = step_fn
        self.multistep_fn = multistep_fn
        self.history_needed = history_needed
        self.root.title(title)
        self.root.minsize(980, 740)
        dark_theme.apply(self.root)

        self.t_sym = sp.symbols("t")
        self.y_sym = sp.symbols("y")
        self.y_fun = sp.Function("y")

        self.f_np = None
        self.f_expr = None
        self.expr_text = self.DEFAULT_F
        self.t0 = 0.0
        self.y0 = 1.0
        self.h = 0.1
        self.n = 10
        self.t_values = np.array([0.0])
        self.y_values = np.array([1.0])
        self.exact_callable = None
        self.exact_formula = None

        self._updating_limits = False
        self._redraw_pending = False
        self._query_pts: list[tuple[float, float]] = []

        self._build_ui()
        self._init_plot()
        self.apply_update(reset_view=True)

    def _build_ui(self) -> None:
        controls = ttk.Frame(self.root, padding=(10, 8))
        controls.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(controls, text="y' = f(t, y)").grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
        self.f_entry = ttk.Entry(controls, width=28)
        self.f_entry.insert(0, self.DEFAULT_F)
        self.f_entry.grid(row=0, column=1, sticky=tk.EW, padx=(0, 12))
        self.f_entry.bind("<Return>", lambda _e: self.apply_update(reset_view=True))

        ttk.Label(controls, text="t0").grid(row=0, column=2, sticky=tk.W, padx=(0, 4))
        self.t0_entry = ttk.Entry(controls, width=8)
        self.t0_entry.insert(0, self.DEFAULT_T0)
        self.t0_entry.grid(row=0, column=3, sticky=tk.W, padx=(0, 10))

        ttk.Label(controls, text="y0").grid(row=0, column=4, sticky=tk.W, padx=(0, 4))
        self.y0_entry = ttk.Entry(controls, width=8)
        self.y0_entry.insert(0, self.DEFAULT_Y0)
        self.y0_entry.grid(row=0, column=5, sticky=tk.W, padx=(0, 10))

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
        ttk.Button(controls, text="Reset View", command=self._reset_view).grid(row=0, column=13)

        for widget in (self.t0_entry, self.y0_entry, self.h_entry, self.n_entry):
            widget.bind("<Return>", lambda _e: self.apply_update(reset_view=True))

        controls.columnconfigure(1, weight=1)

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
        widths = {"t": 110, "y_approx": 150, "y_exact": 150, "abs_error": 140, "rel_error": 140}
        for col in columns:
            self.result_tree.heading(col, text=headings[col])
            self.result_tree.column(col, width=widths[col], anchor=tk.E, stretch=True)
        self.result_tree.grid(row=1, column=0, columnspan=3, sticky=tk.EW, pady=(6, 0))

        body = ttk.Frame(self.root)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        plot_frame = ttk.Frame(body)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        table_frame = ttk.Frame(body, padding=(0, 0, 10, 8))
        table_frame.pack(side=tk.RIGHT, fill=tk.Y)
        ttk.Label(table_frame, text="Mesh points").pack(anchor=tk.W, padx=4, pady=(4, 2))
        step_cols = ("step", "t", "y")
        self.step_tree = ttk.Treeview(table_frame, columns=step_cols, show="headings", height=24)
        self.step_tree.heading("step", text="step")
        self.step_tree.heading("t", text="t")
        self.step_tree.heading("y", text="y")
        self.step_tree.column("step", width=50, anchor=tk.E, stretch=False)
        self.step_tree.column("t", width=110, anchor=tk.E, stretch=True)
        self.step_tree.column("y", width=130, anchor=tk.E, stretch=True)
        step_scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.step_tree.yview)
        self.step_tree.configure(yscrollcommand=step_scroll.set)
        self.step_tree.pack(side=tk.LEFT, fill=tk.Y, expand=True)
        step_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.step_tree.bind("<<TreeviewSelect>>", self._on_step_select)

        self.fig = Figure(figsize=(8.2, 5.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.11)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        self.toolbar.update()
        dark_theme.style_plot(self.fig, self.canvas, self.toolbar)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.ax.callbacks.connect("xlim_changed", self._on_limits_changed)
        self.ax.callbacks.connect("ylim_changed", self._on_limits_changed)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _init_plot(self) -> None:
        (self.approx_line,) = self.ax.plot(
            [],
            [],
            color="#1f77b4",
            lw=2.0,
            marker="o",
            ms=5.5,
            label=f"{self.method_name} approximation",
            zorder=3,
        )
        (self.exact_line,) = self.ax.plot(
            [], [], color="#ff7f0e", lw=2.0, ls="--", label="Exact solution", zorder=2
        )
        self.ic_marker = self.ax.scatter(
            [], [], s=70, c="#2ca02c", marker="s", zorder=6, label="Initial condition"
        )
        self.query_marker = self.ax.scatter(
            [],
            [],
            s=90,
            marker="o",
            facecolors="none",
            edgecolors=dark_theme.QUERY_EDGE,
            linewidths=1.8,
            zorder=7,
            label="Queried point(s)",
        )
        self.ax.set_xlabel("t")
        self.ax.set_ylabel("y")
        self.ax.grid(True, alpha=0.28)
        self.ax.set_autoscale_on(False)
        legend = self.ax.legend(loc="upper left", framealpha=0.92)
        dark_theme.style_legend(legend)

    def _allowed_names(self) -> dict:
        return {
            "t": self.t_sym,
            "y": self.y_sym,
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

    def _parse_number(self, text: str) -> float:
        value = sp.sympify(text.strip(), locals={"pi": sp.pi, "e": sp.E, "E": sp.E})
        return float(value)

    def parse_inputs(self) -> str | None:
        expr_text = self.f_entry.get().strip()
        if not expr_text:
            return "Enter a function f(t, y)."

        try:
            self.t0 = self._parse_number(self.t0_entry.get())
            self.y0 = self._parse_number(self.y0_entry.get())
            self.h = self._parse_number(self.h_entry.get())
        except (TypeError, ValueError, sp.SympifyError):
            return "t0, y0, and h must be numbers (for example 0, 1, 0.1, or pi/4)."

        if not np.isfinite(self.t0) or not np.isfinite(self.y0) or not np.isfinite(self.h):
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

        try:
            expr = sp.sympify(expr_text, locals=self._allowed_names())
        except (sp.SympifyError, TypeError, SyntaxError) as exc:
            return f"Could not parse f(t, y): {exc}"

        extra = expr.free_symbols - {self.t_sym, self.y_sym}
        if extra:
            names = ", ".join(str(s) for s in sorted(extra, key=str))
            return f"f(t, y) uses unknown symbol(s): {names}"

        self.f_expr = expr
        self.expr_text = expr_text
        self.f_np = sp.lambdify((self.t_sym, self.y_sym), expr, modules=["numpy"])
        self.exact_callable, self.exact_formula = self._try_exact_solution()
        return None

    def _apply_initial_condition(self, sol: sp.Eq) -> sp.Eq:
        t0 = sp.nsimplify(self.t0)
        y0 = sp.nsimplify(self.y0)
        ic = sol.subs(self.t_sym, t0)
        ic = ic.subs(self.y_fun(t0), y0)
        ic = ic.subs(self.y_fun(self.t_sym).subs(self.t_sym, t0), y0)
        consts = [s for s in sol.free_symbols if s != self.t_sym]
        if not consts:
            return sol
        solved = sp.solve(ic, consts, dict=True)
        if not solved:
            return sol
        return sol.subs(solved[0])

    def _try_exact_solution(self):
        try:
            ode_rhs = self.f_expr.subs(self.y_sym, self.y_fun(self.t_sym))
            ode = sp.Eq(self.y_fun(self.t_sym).diff(self.t_sym), ode_rhs)
            classified = set(sp.classify_ode(ode))
            hints = [h for h in _SAFE_ODE_HINTS if h in classified]
            if not hints:
                return None, None
            sol = sp.dsolve(ode, self.y_fun(self.t_sym), hint=hints[0], simplify=False)
            if isinstance(sol, list):
                sol = sol[0]
            if not isinstance(sol, sp.Eq):
                return None, None
            sol = self._apply_initial_condition(sol)
            explicit = self._as_explicit(sol)
            if explicit is not None:
                rhs = sp.simplify(explicit)
                func = sp.lambdify(self.t_sym, rhs, modules=["numpy"])
                return func, f"y(t) = {rhs}"
            return None, f"{sol.lhs} = {sol.rhs}"
        except Exception:
            return None, None

    def _as_explicit(self, sol: sp.Eq):
        y = self.y_fun(self.t_sym)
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

        self.t_values, self.y_values = self._run_mesh()
        if self.exact_callable is not None:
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
        self.status_label.config(
            text=(
                f"{self.method_name}: {self.n} steps of size h = {self.h:g} "
                f"from (t0, y0) = ({self.t0:g}, {self.y0:g}).{startup_note}  "
                "Enter t values and press Evaluate, or click the plot."
            )
        )

        self._fill_step_table()
        self._redraw_curves()
        if reset_view:
            self._reset_view()
        else:
            self.canvas.draw_idle()
        self.evaluate_query(silent=True)

    def _run_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        ts, ys = self._run_n_steps(self.n, self.h)
        return np.asarray(ts, dtype=float), np.asarray(ys, dtype=float)

    def _run_n_steps(self, n: int, h: float) -> tuple[list[float], list[float]]:
        ts = [self.t0]
        ys = [self.y0]
        t, y = self.t0, self.y0
        if n < 1:
            return ts, ys

        n_start = 0 if self.multistep_fn is None else min(self.history_needed - 1, n)
        for i in range(1, n_start + 1):
            y = self._safe_rk4(t, y, h)
            t = self.t0 + i * h
            ts.append(t)
            ys.append(y)
            if not np.isfinite(y):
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
            if not np.isfinite(y):
                break
        return ts, ys

    def _as_finite_float(self, nxt) -> float:
        try:
            val = float(nxt)
        except (TypeError, ValueError):
            return float("nan")
        return val if np.isfinite(val) else float("nan")

    def _safe_rk4(self, t: float, y: float, h: float) -> float:
        try:
            return self._as_finite_float(rk4_step(self._f_scalar, t, y, h))
        except Exception:
            return float("nan")

    def _safe_step(self, t: float, y: float, h: float) -> float:
        try:
            return self._as_finite_float(self.step_fn(self._f_scalar, t, y, h))
        except Exception:
            return float("nan")

    def _safe_multistep(self, t_hist: Sequence[float], y_hist: Sequence[float], h: float) -> float:
        try:
            return self._as_finite_float(self.multistep_fn(self._f_scalar, t_hist, y_hist, h))
        except Exception:
            return float("nan")

    def _f_scalar(self, t: float, y: float) -> float:
        try:
            with np.errstate(all="ignore"):
                val = self.f_np(t, y)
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

    def _exact_at(self, t: float) -> float:
        if self.exact_callable is None:
            return float("nan")
        try:
            with np.errstate(all="ignore"):
                val = self.exact_callable(t)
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

    def _exact_array(self, t_vals: np.ndarray) -> np.ndarray:
        if self.exact_callable is None:
            return np.full_like(t_vals, np.nan, dtype=float)
        try:
            with np.errstate(all="ignore"):
                val = self.exact_callable(t_vals)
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
                arr = np.full_like(t_vals, float(arr), dtype=float)
            return arr
        except Exception:
            return np.full_like(t_vals, np.nan, dtype=float)

    def _integrate_to(self, t_target: float) -> tuple[float, float]:
        t, y = self.t0, self.y0
        if abs(t_target - t) < 1e-14:
            return t, y
        h_use = abs(self.h) if t_target >= t else -abs(self.h)
        remaining = t_target - t
        n_full = int(np.floor(abs(remaining) / abs(h_use) + 1e-14))
        n_full = min(n_full, _QUERY_MAX_STEPS)
        ts, ys = self._run_n_steps(n_full, h_use)
        t, y = ts[-1], ys[-1]
        if not np.isfinite(y):
            return t, y
        rem = t_target - t
        if abs(rem) > 1e-14 and n_full < _QUERY_MAX_STEPS:
            # Multi-step coefficients assume a constant h, so a leftover
            # interval is taken with RK4 (one-step methods use RK4 too
            # only when this remainder would otherwise need a different h;
            # one-step methods still apply their own formula below).
            if self.multistep_fn is None:
                y = self._safe_step(t, y, rem)
            else:
                y = self._safe_rk4(t, y, rem)
            t = t + rem
        return t, y

    def _fill_step_table(self) -> None:
        self.step_tree.delete(*self.step_tree.get_children())
        n_rows = min(len(self.t_values), _TABLE_ROW_CAP + 1)
        for i in range(n_rows):
            self.step_tree.insert(
                "",
                tk.END,
                values=(i, f"{self.t_values[i]:.8f}", f"{self.y_values[i]:.8f}"),
            )
        if len(self.t_values) > n_rows:
            self.step_tree.insert("", tk.END, values=("...", "...", "..."))

    def _redraw_curves(self) -> None:
        marker_size = 5.5 if len(self.t_values) <= 80 else 0.0
        self.approx_line.set_data(self.t_values, self.y_values)
        self.approx_line.set_markersize(marker_size)
        self.ic_marker.set_offsets(np.array([[self.t0, self.y0]]))
        self._redraw_exact()
        self._redraw_query_markers()
        self._set_title()
        self._refresh_legend()
        self.canvas.draw_idle()

    def _redraw_exact(self) -> None:
        xmin, xmax = self.ax.get_xlim()
        ymin, ymax = self.ax.get_ylim()
        y_span = ymax - ymin
        y_lo, y_hi = ymin - 4 * y_span, ymax + 4 * y_span
        if self.exact_callable is None:
            self.exact_line.set_data([], [])
            self.exact_line.set_visible(False)
            return
        t_ex = np.linspace(xmin, xmax, 600)
        y_ex = self._exact_array(t_ex)
        mask = np.isfinite(y_ex) & (y_ex >= y_lo) & (y_ex <= y_hi)
        self.exact_line.set_data(t_ex[mask], y_ex[mask])
        self.exact_line.set_visible(True)

    def _redraw_query_markers(self) -> None:
        if not self._query_pts:
            self.query_marker.set_offsets(np.empty((0, 2)))
            return
        self.query_marker.set_offsets(np.asarray(self._query_pts))

    def _set_title(self) -> None:
        if self.f_expr is None:
            return
        self.ax.set_title(rf"{self.method_name} for $y' = {sp.latex(self.f_expr)}$")

    def _refresh_legend(self) -> None:
        handles, labels = self.ax.get_legend_handles_labels()
        keep = []
        for handle, label in zip(handles, labels):
            if label == "Exact solution" and self.exact_callable is None:
                continue
            if label == "Queried point(s)" and not self._query_pts:
                continue
            keep.append((handle, label))
        if keep:
            legend = self.ax.legend(*zip(*keep), loc="upper left", framealpha=0.92)
            dark_theme.style_legend(legend)

    def _data_limits(self) -> tuple[float, float, float, float]:
        t = self.t_values[np.isfinite(self.t_values)]
        y = self.y_values[np.isfinite(self.y_values)]
        if t.size == 0:
            t = np.array([self.t0, self.t0 + self.h])
        if y.size == 0:
            y = np.array([self.y0 - 1.0, self.y0 + 1.0])
        tmin, tmax = float(np.min(t)), float(np.max(t))
        ymin, ymax = float(np.min(y)), float(np.max(y))
        if self.exact_callable is not None:
            t_ex = np.linspace(tmin, tmax, 400)
            y_ex = self._exact_array(t_ex)
            y_ex = y_ex[np.isfinite(y_ex)]
            if y_ex.size:
                ymin = min(ymin, float(np.min(y_ex)))
                ymax = max(ymax, float(np.max(y_ex)))
        if abs(tmax - tmin) < 1e-12:
            tmin, tmax = tmin - 0.5, tmax + 0.5
        if abs(ymax - ymin) < 1e-12:
            ymin, ymax = ymin - 1.0, ymax + 1.0
        pad_t = 0.08 * (tmax - tmin)
        pad_y = 0.12 * (ymax - ymin)
        return tmin - pad_t, tmax + pad_t, ymin - pad_y, ymax + pad_y

    def _reset_view(self) -> None:
        xmin, xmax, ymin, ymax = self._data_limits()
        self._updating_limits = True
        self.ax.set_xlim(xmin, xmax)
        self.ax.set_ylim(ymin, ymax)
        self._updating_limits = False
        self._redraw_curves()

    def _zoom(self, scale: float, center: tuple[float, float] | None = None) -> None:
        xmin, xmax = self.ax.get_xlim()
        ymin, ymax = self.ax.get_ylim()
        if center is None:
            cx = 0.5 * (xmin + xmax)
            cy = 0.5 * (ymin + ymax)
        else:
            cx, cy = center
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
        self._zoom(scale, center=(event.xdata, event.ydata))
        return True

    def _on_limits_changed(self, _ax) -> None:
        if self._updating_limits or self.f_np is None:
            return
        if self._redraw_pending:
            return
        self._redraw_pending = True
        self.root.after_idle(self._flush_limit_redraw)

    def _flush_limit_redraw(self) -> None:
        self._redraw_pending = False
        if self.f_np is None:
            return
        self._redraw_exact()
        self.canvas.draw_idle()

    def _on_click(self, event) -> None:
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
        if self.f_np is None:
            return
        parsed = self._parse_query_times(self.query_entry.get())
        if isinstance(parsed, str):
            if not silent:
                self.status_label.config(text=parsed)
            self._query_pts = []
            self._clear_results()
            self._redraw_query_markers()
            self._refresh_legend()
            self.canvas.draw_idle()
            return

        self._query_pts = []
        self._clear_results()
        messages = []
        for tq in parsed:
            t_hit, y_approx = self._integrate_to(tq)
            if not np.isfinite(y_approx):
                self.result_tree.insert(
                    "", tk.END, values=(f"{tq:.8g}", "undefined", "—", "—", "—")
                )
                messages.append(f"t = {tq:g}: approximation is undefined.")
                continue
            self._query_pts.append((tq, y_approx))
            y_exact = self._exact_at(tq)
            if np.isfinite(y_exact):
                abs_err = abs(y_exact - y_approx)
                rel_err = abs_err / abs(y_exact) if abs(y_exact) > 1e-15 else float("nan")
                rel_text = f"{rel_err:.6g}" if np.isfinite(rel_err) else "—"
                self.result_tree.insert(
                    "",
                    tk.END,
                    values=(
                        f"{tq:.8g}",
                        f"{y_approx:.10g}",
                        f"{y_exact:.10g}",
                        f"{abs_err:.6g}",
                        rel_text,
                    ),
                )
            else:
                self.result_tree.insert(
                    "",
                    tk.END,
                    values=(f"{tq:.8g}", f"{y_approx:.10g}", "—", "—", "—"),
                )
            if abs(t_hit - tq) > 1e-8:
                messages.append(f"t = {tq:g}: integration stopped early.")

        if self.exact_callable is None:
            extra = " No explicit exact solution, so errors are left blank."
        else:
            extra = ""
        if not silent:
            self.status_label.config(
                text=f"Evaluated {len(parsed)} point(s) with {self.method_name}, step size h = {self.h:g}.{extra} "
                + (" ".join(messages) if messages else "")
            )
            self._ensure_queries_visible()
        self._redraw_query_markers()
        self._refresh_legend()
        self.canvas.draw_idle()

    def _ensure_queries_visible(self) -> None:
        if not self._query_pts:
            return
        xs = [p[0] for p in self._query_pts]
        ys = [p[1] for p in self._query_pts]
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


def run_app(
    *,
    title: str,
    method_name: str,
    step_fn: StepFn | None = None,
    multistep_fn: MultiStepFn | None = None,
    history_needed: int = 1,
) -> None:
    try:
        from ctypes import windll

        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = tk.Tk()
    ODEMethodApp(
        root,
        title=title,
        method_name=method_name,
        step_fn=step_fn,
        multistep_fn=multistep_fn,
        history_needed=history_needed,
    )
    root.mainloop()
