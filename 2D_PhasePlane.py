"""Interactive 2D phase-plane viewer for autonomous systems

    x1' = f(x1, x2),  x2' = g(x1, x2).
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

try:
    import matplotlib

    matplotlib.use("TkAgg")
    import numpy as np
    import sympy as sp
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import FancyArrowPatch
except ImportError:
    raise SystemExit(
        "This program needs numpy, matplotlib, and sympy.\n"
        "Install them with:  pip install numpy matplotlib sympy"
    )

import dark_theme

from FourthOrderFourStageRungeKutta import rk4_step


class PhasePlaneApp:
    ANIM_MS = 33
    STATE_LIMIT = 1.0e12
    N_TRAJ_ARROWS = 5
    N_FIELD = 18
    GREEN = "#2ca02c"
    RED = "#d62728"
    QUIVER_COLOR = dark_theme.QUIVER
    DEFAULT_F = "x2"
    DEFAULT_G = "-x1"
    DEFAULT_X1_0 = "1"
    DEFAULT_X2_0 = "0"
    DEFAULT_TMAX = "20"
    DEFAULT_N_RANDOM = "12"

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("2D Phase Plane")
        self.root.minsize(1000, 700)
        dark_theme.apply(self.root)

        self.x1_sym = sp.symbols("x1")
        self.x2_sym = sp.symbols("x2")

        self.f_np = None
        self.g_np = None
        self.f_expr = None
        self.g_expr = None
        self.x1_0 = 1.0
        self.x2_0 = 0.0
        self.t_max = 20.0
        self.n_random = 12

        self.ax_phase = None
        self.ax_x1t = None
        self.ax_x2t = None
        self._show_time = False
        self._updating_limits = False
        self._redraw_pending = False

        self.green_trajs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.red_traj: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.quiver = None
        self._green_artists: list = []
        self._red_artists: list = []
        self._red_line = None
        self._red_dot = None
        self._x1t_line = None
        self._x2t_line = None
        self._x1t_green_lines: list = []
        self._x2t_green_lines: list = []

        self._anim_active = False
        self._anim_t = 0.0
        self._anim_y = np.zeros(2)
        self._anim_h = 0.05
        self._anim_n_left = 0
        self._anim_steps_per_tick = 1
        self.anim = None

        self._build_ui()
        self._init_plot()
        self.apply_update(reset_view=True)

    def _build_ui(self) -> None:
        controls = ttk.Frame(self.root, padding=(10, 8))
        controls.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(controls, text="x1' =").grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
        self.f_entry = ttk.Entry(controls, width=22)
        self.f_entry.insert(0, self.DEFAULT_F)
        self.f_entry.grid(row=0, column=1, sticky=tk.EW, padx=(0, 12))

        ttk.Label(controls, text="x2' =").grid(row=0, column=2, sticky=tk.W, padx=(0, 6))
        self.g_entry = ttk.Entry(controls, width=22)
        self.g_entry.insert(0, self.DEFAULT_G)
        self.g_entry.grid(row=0, column=3, sticky=tk.EW, padx=(0, 12))

        ttk.Button(controls, text="Update", command=self.apply_update).grid(
            row=0, column=4, padx=(0, 0)
        )
        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(3, weight=1)

        row2 = ttk.Frame(controls)
        row2.grid(row=1, column=0, columnspan=5, sticky=tk.EW, pady=(6, 0))

        ttk.Label(row2, text="x1(0) =").pack(side=tk.LEFT, padx=(0, 6))
        self.x1_0_entry = ttk.Entry(row2, width=10)
        self.x1_0_entry.insert(0, self.DEFAULT_X1_0)
        self.x1_0_entry.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(row2, text="x2(0) =").pack(side=tk.LEFT, padx=(0, 6))
        self.x2_0_entry = ttk.Entry(row2, width=10)
        self.x2_0_entry.insert(0, self.DEFAULT_X2_0)
        self.x2_0_entry.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(row2, text="t max =").pack(side=tk.LEFT, padx=(0, 6))
        self.tmax_entry = ttk.Entry(row2, width=8)
        self.tmax_entry.insert(0, self.DEFAULT_TMAX)
        self.tmax_entry.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(row2, text="Random ICs").pack(side=tk.LEFT, padx=(0, 6))
        self.n_random_entry = ttk.Entry(row2, width=6)
        self.n_random_entry.insert(0, self.DEFAULT_N_RANDOM)
        self.n_random_entry.pack(side=tk.LEFT, padx=(0, 12))

        self.show_time_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            row2,
            text="Show x1, x2 vs t",
            variable=self.show_time_var,
            command=self._on_time_series_toggle,
        ).pack(side=tk.LEFT)

        for widget in (
            self.f_entry,
            self.g_entry,
            self.x1_0_entry,
            self.x2_0_entry,
            self.tmax_entry,
            self.n_random_entry,
        ):
            widget.bind("<Return>", lambda _e: self.apply_update())

        info = ttk.Frame(self.root, padding=(10, 0, 10, 6))
        info.pack(side=tk.TOP, fill=tk.X)
        self.status_label = ttk.Label(info, text="", wraplength=980, justify=tk.LEFT)
        self.status_label.pack(anchor=tk.W)

        plot_frame = ttk.Frame(self.root)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(9.5, 6.2), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        self.toolbar.update()
        dark_theme.style_plot(self.fig, self.canvas, self.toolbar)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_click)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _init_plot(self) -> None:
        self._rebuild_axes()
        self.anim = self.fig.canvas.new_timer(interval=self.ANIM_MS)
        self.anim.add_callback(self._tick)
        self.anim.start()

    def _rebuild_axes(self, xlim=None, ylim=None) -> None:
        self.fig.clear()
        self.quiver = None
        self._green_artists = []
        self._red_artists = []
        self._red_line = None
        self._red_dot = None
        self._x1t_line = None
        self._x2t_line = None
        self._x1t_green_lines = []
        self._x2t_green_lines = []
        self._show_time = bool(self.show_time_var.get())

        if self._show_time:
            gs = GridSpec(
                2,
                2,
                figure=self.fig,
                width_ratios=[1.35, 1.0],
                height_ratios=[1, 1],
                left=0.07,
                right=0.98,
                top=0.90,
                bottom=0.10,
                wspace=0.32,
                hspace=0.12,
            )
            self.ax_phase = self.fig.add_subplot(gs[:, 0])
            self.ax_x1t = self.fig.add_subplot(gs[0, 1])
            self.ax_x2t = self.fig.add_subplot(gs[1, 1], sharex=self.ax_x1t)
        else:
            self.ax_phase = self.fig.add_subplot(111)
            self.ax_x1t = None
            self.ax_x2t = None
            self.fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.10)

        self._style_axes()
        dark_theme.style_figure(self.fig)
        self._updating_limits = True
        if xlim is not None and ylim is not None:
            self.ax_phase.set_xlim(xlim)
            self.ax_phase.set_ylim(ylim)
        self._updating_limits = False

        self.ax_phase.callbacks.connect("xlim_changed", self._on_limits_changed)
        self.ax_phase.callbacks.connect("ylim_changed", self._on_limits_changed)
        self._set_title()

    def _style_axes(self) -> None:
        self.ax_phase.set_xlabel(r"$x_1$")
        self.ax_phase.set_ylabel(r"$x_2$")
        self.ax_phase.set_aspect("equal", adjustable="box")
        self.ax_phase.grid(True, alpha=0.28)
        self.ax_phase.set_autoscale_on(False)

        if self.ax_x1t is not None and self.ax_x2t is not None:
            self.ax_x1t.set_ylabel(r"$x_1$")
            self.ax_x1t.tick_params(labelbottom=False)
            self.ax_x1t.grid(True, alpha=0.28)
            self.ax_x1t.set_autoscale_on(False)
            self.ax_x2t.set_xlabel(r"$t$")
            self.ax_x2t.set_ylabel(r"$x_2$")
            self.ax_x2t.grid(True, alpha=0.28)
            self.ax_x2t.set_autoscale_on(False)

    def _on_time_series_toggle(self) -> None:
        xlim = ylim = None
        if self.ax_phase is not None:
            xlim = self.ax_phase.get_xlim()
            ylim = self.ax_phase.get_ylim()
        self._rebuild_axes(xlim=xlim, ylim=ylim)
        self._redraw_quiver()
        self._draw_green_trajs()
        self._draw_red_traj(with_arrows=not self._anim_active)
        if self._anim_active and self.red_traj is not None:
            _t, x1, x2 = self.red_traj
            (self._red_dot,) = self.ax_phase.plot(
                [x1[-1]],
                [x2[-1]],
                marker="o",
                ms=7,
                color=self.RED,
                zorder=5,
                linestyle="None",
            )
            self._red_artists.append(self._red_dot)
        self.canvas.draw_idle()

    def _allowed_names(self) -> dict:
        return {
            "x1": self.x1_sym,
            "x2": self.x2_sym,
            "x": self.x1_sym,
            "y": self.x2_sym,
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

    def _parse_number(self, text: str, field: str):
        try:
            value = float(sp.sympify(text, locals={"pi": sp.pi, "e": sp.E, "E": sp.E}))
        except (TypeError, ValueError, sp.SympifyError):
            return None, f"{field} must be a number."
        if not np.isfinite(value):
            return None, f"{field} must be a finite number."
        return value, None

    def _parse_rhs(self, text: str, label: str):
        if not text:
            return None, f"Enter a function {label}."
        try:
            expr = sp.sympify(text, locals=self._allowed_names())
        except (sp.SympifyError, TypeError, SyntaxError) as exc:
            return None, f"Could not parse {label}: {exc}"
        extra = expr.free_symbols - {self.x1_sym, self.x2_sym}
        if extra:
            names = ", ".join(str(s) for s in sorted(extra, key=str))
            return None, f"{label} uses unknown symbol(s): {names}"
        return expr, None

    def parse_inputs(self) -> str | None:
        f_text = self.f_entry.get().strip()
        g_text = self.g_entry.get().strip()

        f_expr, error = self._parse_rhs(f_text, "x1'")
        if error:
            return error
        g_expr, error = self._parse_rhs(g_text, "x2'")
        if error:
            return error

        x1_0, error = self._parse_number(self.x1_0_entry.get().strip(), "x1(0)")
        if error:
            return error
        x2_0, error = self._parse_number(self.x2_0_entry.get().strip(), "x2(0)")
        if error:
            return error
        t_max, error = self._parse_number(self.tmax_entry.get().strip(), "t max")
        if error:
            return error
        if t_max <= 0:
            return "t max must be a positive number."

        n_text = self.n_random_entry.get().strip()
        try:
            n_val = sp.sympify(n_text)
            n_random = int(n_val)
            if n_random != n_val or n_random < 0:
                return "Random ICs must be a non-negative integer."
        except (TypeError, ValueError, sp.SympifyError):
            return "Random ICs must be a non-negative integer."

        self.f_expr = f_expr
        self.g_expr = g_expr
        self.x1_0 = x1_0
        self.x2_0 = x2_0
        self.t_max = t_max
        self.n_random = n_random
        self.f_np = sp.lambdify((self.x1_sym, self.x2_sym), f_expr, modules=["numpy"])
        self.g_np = sp.lambdify((self.x1_sym, self.x2_sym), g_expr, modules=["numpy"])
        return None

    def apply_update(self, reset_view: bool = False) -> None:
        self._stop_animation()
        error = self.parse_inputs()
        if error:
            self.status_label.config(text=error)
            return

        self.status_label.config(
            text=(
                f"Parsed autonomous system with IC ({self.x1_0:g}, {self.x2_0:g}), "
                f"t max = {self.t_max:g}, {self.n_random} random ICs."
            )
        )
        if reset_view:
            self._set_default_view()
        self._set_title()
        self._sample_and_integrate_greens()
        self.red_traj = self._integrate(self.x1_0, self.x2_0)
        self._redraw_quiver()
        self._draw_green_trajs()
        self._draw_red_traj(with_arrows=True)
        self.canvas.draw_idle()

    def _set_default_view(self) -> None:
        self._updating_limits = True
        self.ax_phase.set_xlim(-3.0, 3.0)
        self.ax_phase.set_ylim(-3.0, 3.0)
        self._updating_limits = False
        self.toolbar.update()

    def _set_title(self) -> None:
        if self.ax_phase is None:
            return
        if self.f_expr is None or self.g_expr is None:
            self.ax_phase.set_title("Phase plane")
            return
        self.ax_phase.set_title(
            rf"Phase plane of $x_1' = {sp.latex(self.f_expr)}$, "
            rf"$x_2' = {sp.latex(self.g_expr)}$"
        )

    def _view(self):
        xmin, xmax = self.ax_phase.get_xlim()
        ymin, ymax = self.ax_phase.get_ylim()
        return xmin, xmax, ymin, ymax

    def _as_real_array(self, val, like):
        like = np.asarray(like, dtype=float)
        arr = np.asarray(val)
        if arr.dtype == object:
            with np.errstate(all="ignore"):
                arr = np.array(arr.tolist(), dtype=complex)
        if np.iscomplexobj(arr):
            real = np.real(arr)
            imag = np.imag(arr)
            arr = np.where(np.isfinite(imag) & (np.abs(imag) < 1e-8), real, np.nan)
        with np.errstate(all="ignore"):
            arr = np.asarray(arr, dtype=float)
        if arr.ndim == 0:
            arr = np.full_like(like, float(arr), dtype=float)
        return arr

    def _f_eval(self, x1, x2):
        with np.errstate(all="ignore"):
            val = self.f_np(x1, x2)
        return self._as_real_array(val, x1)

    def _g_eval(self, x1, x2):
        with np.errstate(all="ignore"):
            val = self.g_np(x1, x2)
        return self._as_real_array(val, x1)

    def _f_scalar(self, x1: float, x2: float) -> float:
        try:
            val = self._f_eval(np.array(x1), np.array(x2))
            return float(np.ravel(val)[0])
        except Exception:
            return float("nan")

    def _g_scalar(self, x1: float, x2: float) -> float:
        try:
            val = self._g_eval(np.array(x1), np.array(x2))
            return float(np.ravel(val)[0])
        except Exception:
            return float("nan")

    def _rhs(self, t, y):
        x1 = float(np.asarray(y).ravel()[0])
        x2 = float(np.asarray(y).ravel()[1])
        return np.array([self._f_scalar(x1, x2), self._g_scalar(x1, x2)], dtype=float)

    def _rk4_params(self):
        n_steps = int(np.clip(round(self.t_max * 25.0), 200, 800))
        h = self.t_max / n_steps
        return n_steps, h

    def _step_ok(self, y, k=None) -> bool:
        y = np.asarray(y, dtype=float).ravel()
        if y.size < 2 or not np.all(np.isfinite(y)):
            return False
        if float(np.max(np.abs(y))) > self.STATE_LIMIT:
            return False
        if k is None:
            return True
        k = np.asarray(k, dtype=float).ravel()
        if k.size < 2 or not np.all(np.isfinite(k)):
            return False
        if float(np.max(np.abs(k))) > self.STATE_LIMIT:
            return False
        return True

    def _integrate(self, x1_0: float, x2_0: float):
        n_steps, h = self._rk4_params()
        ts = [0.0]
        x1s = [float(x1_0)]
        x2s = [float(x2_0)]
        t = 0.0
        y = np.array([x1_0, x2_0], dtype=float)
        for _ in range(n_steps):
            k = self._rhs(t, y)
            if not self._step_ok(y, k):
                break
            try:
                y_new = np.asarray(rk4_step(self._rhs, t, y, h), dtype=float).ravel()
            except Exception:
                break
            t_new = t + h
            ts.append(t_new)
            x1s.append(float(y_new[0]))
            x2s.append(float(y_new[1]))
            if not self._step_ok(y_new):
                break
            t, y = t_new, y_new
        return np.asarray(ts), np.asarray(x1s), np.asarray(x2s)

    def _sample_and_integrate_greens(self) -> None:
        self.green_trajs = []
        if self.n_random <= 0 or self.f_np is None:
            return
        xmin, xmax, ymin, ymax = self._view()
        rng = np.random.default_rng()
        x1s = rng.uniform(xmin, xmax, self.n_random)
        x2s = rng.uniform(ymin, ymax, self.n_random)
        for x1, x2 in zip(x1s, x2s):
            self.green_trajs.append(self._integrate(float(x1), float(x2)))

    def _redraw_quiver(self) -> None:
        if self.f_np is None or self.g_np is None or self.ax_phase is None:
            return
        xmin, xmax, ymin, ymax = self._view()
        if self.quiver is not None:
            try:
                self.quiver.remove()
            except Exception:
                pass
            self.quiver = None

        n = self.N_FIELD
        xs = np.linspace(xmin, xmax, n)
        ys = np.linspace(ymin, ymax, n)
        dx = (xmax - xmin) / max(n - 1, 1)
        dy = (ymax - ymin) / max(n - 1, 1)
        spacing = min(dx, dy)
        if not np.isfinite(spacing) or spacing <= 0:
            return

        X, Y = np.meshgrid(xs, ys)
        U = self._f_eval(X, Y)
        V = self._g_eval(X, Y)
        mag = np.hypot(U, V)
        finite = np.isfinite(mag)
        pos = finite & (mag > 1e-15)
        Lmax = 0.45 * spacing
        Lmin = 0.08 * spacing
        mag0 = 1.0
        if np.any(pos):
            mag0 = float(np.median(mag[pos]))
            if not np.isfinite(mag0) or mag0 < 1e-15:
                mag0 = 1.0
        length = Lmin + (Lmax - Lmin) * mag / (mag + mag0)
        mag_safe = np.where(pos, mag, 1.0)
        U_disp = np.zeros_like(U)
        V_disp = np.zeros_like(V)
        U_disp[pos] = U[pos] / mag_safe[pos] * length[pos]
        V_disp[pos] = V[pos] / mag_safe[pos] * length[pos]

        self.quiver = self.ax_phase.quiver(
            X,
            Y,
            U_disp,
            V_disp,
            color=self.QUIVER_COLOR,
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.0032,
            minlength=0,
            zorder=1,
        )

    def _remove_artists(self, artists: list) -> None:
        for art in artists:
            try:
                art.remove()
            except Exception:
                pass
        artists.clear()

    def _traj_arrow_patches(self, x1, x2, color: str):
        patches = []
        n = len(x1)
        if n < 3:
            return patches
        seg = np.hypot(np.diff(x1), np.diff(x2))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(s[-1])
        if total < 1e-12:
            return patches
        xmin, xmax, ymin, ymax = self._view()
        span = min(max(xmax - xmin, 1e-12), max(ymax - ymin, 1e-12))
        arrow_len = 0.055 * span
        fracs = np.linspace(1.0 / self.N_TRAJ_ARROWS, 0.96, self.N_TRAJ_ARROWS)
        for frac in fracs:
            idx = int(np.searchsorted(s, frac * total))
            idx = min(max(idx, 1), n - 1)
            tx = float(x1[idx] - x1[idx - 1])
            ty = float(x2[idx] - x2[idx - 1])
            mag = float(np.hypot(tx, ty))
            if mag < 1e-15:
                continue
            x0 = float(x1[idx])
            y0 = float(x2[idx])
            dx = tx / mag * arrow_len
            dy = ty / mag * arrow_len
            patch = FancyArrowPatch(
                (x0 - 0.55 * dx, y0 - 0.55 * dy),
                (x0 + 0.45 * dx, y0 + 0.45 * dy),
                arrowstyle="-|>",
                mutation_scale=11,
                lw=1.15,
                color=color,
                shrinkA=0,
                shrinkB=0,
                zorder=4,
            )
            self.ax_phase.add_patch(patch)
            patches.append(patch)
        return patches

    def _draw_green_trajs(self) -> None:
        self._remove_artists(self._green_artists)
        self._remove_artists(self._x1t_green_lines)
        self._remove_artists(self._x2t_green_lines)
        for t, x1, x2 in self.green_trajs:
            (line,) = self.ax_phase.plot(
                x1, x2, color=self.GREEN, lw=1.45, alpha=0.88, zorder=2, solid_capstyle="round"
            )
            self._green_artists.append(line)
            self._green_artists.extend(self._traj_arrow_patches(x1, x2, self.GREEN))
            if self.ax_x1t is not None and self.ax_x2t is not None:
                (l1,) = self.ax_x1t.plot(
                    t, x1, color=self.GREEN, lw=1.15, alpha=0.72, zorder=2
                )
                (l2,) = self.ax_x2t.plot(
                    t, x2, color=self.GREEN, lw=1.15, alpha=0.72, zorder=2
                )
                self._x1t_green_lines.append(l1)
                self._x2t_green_lines.append(l2)

    def _clear_red_artists(self) -> None:
        self._remove_artists(self._red_artists)
        self._red_line = None
        self._red_dot = None

    def _draw_red_traj(self, with_arrows: bool = True) -> None:
        self._clear_red_artists()
        if self.red_traj is None:
            self._draw_time_series()
            return
        t, x1, x2 = self.red_traj
        (self._red_line,) = self.ax_phase.plot(
            x1, x2, color=self.RED, lw=2.15, zorder=3, solid_capstyle="round"
        )
        self._red_artists.append(self._red_line)
        if with_arrows and len(x1) >= 3:
            arrows = self._traj_arrow_patches(x1, x2, self.RED)
            self._red_artists.extend(arrows)
        self._draw_time_series()

    def _draw_time_series(self) -> None:
        if self.ax_x1t is None or self.ax_x2t is None:
            return
        if self.red_traj is None:
            t = np.array([])
            x1 = np.array([])
            x2 = np.array([])
        else:
            t, x1, x2 = self.red_traj
        if self._x1t_line is None:
            (self._x1t_line,) = self.ax_x1t.plot(t, x1, color=self.RED, lw=1.9, zorder=3)
            (self._x2t_line,) = self.ax_x2t.plot(t, x2, color=self.RED, lw=1.9, zorder=3)
        else:
            self._x1t_line.set_data(t, x1)
            self._x2t_line.set_data(t, x2)
        self._autoscale_time_axes()

    def _autoscale_time_axes(self) -> None:
        if self.ax_x1t is None or self.ax_x2t is None:
            return
        t_hi = float(self.t_max)
        x1_vals: list[np.ndarray] = []
        x2_vals: list[np.ndarray] = []
        for t, x1, x2 in self.green_trajs:
            if len(t):
                t_hi = max(t_hi, float(t[-1]))
            x1_vals.append(np.asarray(x1, dtype=float))
            x2_vals.append(np.asarray(x2, dtype=float))
        if self.red_traj is not None:
            t, x1, x2 = self.red_traj
            if len(t):
                t_hi = max(t_hi, float(t[-1]))
            x1_vals.append(np.asarray(x1, dtype=float))
            x2_vals.append(np.asarray(x2, dtype=float))
        self.ax_x1t.set_xlim(0.0, t_hi)
        self.ax_x2t.set_xlim(0.0, t_hi)
        for ax, parts in ((self.ax_x1t, x1_vals), (self.ax_x2t, x2_vals)):
            if not parts:
                ax.set_ylim(-1.0, 1.0)
                continue
            finite = np.concatenate(parts)
            finite = finite[np.isfinite(finite)]
            if finite.size == 0:
                ax.set_ylim(-1.0, 1.0)
                continue
            lo, hi = float(np.min(finite)), float(np.max(finite))
            if lo == hi:
                pad = max(0.5, abs(lo) * 0.1)
                ax.set_ylim(lo - pad, hi + pad)
            else:
                pad = 0.08 * (hi - lo)
                ax.set_ylim(lo - pad, hi + pad)

    def _stop_animation(self) -> None:
        self._anim_active = False
        if self._red_dot is not None:
            try:
                self._red_dot.remove()
            except Exception:
                pass
            self._red_dot = None

    def _start_red_animation(self, x1_0: float, x2_0: float) -> None:
        self._stop_animation()
        n_steps, h = self._rk4_params()
        self._anim_h = h
        self._anim_n_left = n_steps
        target_ms = 4500
        n_ticks = max(1, target_ms // self.ANIM_MS)
        self._anim_steps_per_tick = max(1, n_steps // n_ticks)
        self._anim_t = 0.0
        self._anim_y = np.array([x1_0, x2_0], dtype=float)
        self.red_traj = (np.array([0.0]), np.array([x1_0]), np.array([x2_0]))
        self._draw_red_traj(with_arrows=False)
        (self._red_dot,) = self.ax_phase.plot(
            [x1_0],
            [x2_0],
            marker="o",
            ms=7,
            color=self.RED,
            zorder=5,
            linestyle="None",
        )
        self._red_artists.append(self._red_dot)
        self._anim_active = True

    def _tick(self) -> None:
        if not self._anim_active or self.f_np is None:
            return
        t = self._anim_t
        y = self._anim_y
        ts, x1s, x2s = self.red_traj
        ts = list(ts)
        x1s = list(x1s)
        x2s = list(x2s)
        stopped = False
        for _ in range(self._anim_steps_per_tick):
            if self._anim_n_left <= 0:
                stopped = True
                break
            k = self._rhs(t, y)
            if not self._step_ok(y, k):
                stopped = True
                break
            try:
                y_new = np.asarray(rk4_step(self._rhs, t, y, self._anim_h), dtype=float).ravel()
            except Exception:
                stopped = True
                break
            t = t + self._anim_h
            self._anim_n_left -= 1
            ts.append(t)
            x1s.append(float(y_new[0]))
            x2s.append(float(y_new[1]))
            if not self._step_ok(y_new):
                stopped = True
                y = y_new
                break
            y = y_new
        self._anim_t = t
        self._anim_y = y
        self.red_traj = (np.asarray(ts), np.asarray(x1s), np.asarray(x2s))
        if self._red_line is not None:
            self._red_line.set_data(x1s, x2s)
        if self._red_dot is not None:
            self._red_dot.set_data([x1s[-1]], [x2s[-1]])
        if self._x1t_line is not None:
            self._x1t_line.set_data(ts, x1s)
            self._x2t_line.set_data(ts, x2s)
            self._autoscale_time_axes()
        if stopped:
            self._anim_active = False
            arrows = self._traj_arrow_patches(np.asarray(x1s), np.asarray(x2s), self.RED)
            self._red_artists.extend(arrows)
            if self._red_dot is not None:
                try:
                    self._red_dot.remove()
                except Exception:
                    pass
                self._red_dot = None
            self.status_label.config(
                text=(
                    f"Red trajectory from ({self.x1_0:g}, {self.x2_0:g}), "
                    f"t = 0 to {t:.4g}."
                )
            )
        self.canvas.draw_idle()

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
        self._redraw_quiver()
        self.canvas.draw_idle()

    def _on_scroll(self, event) -> None:
        if event.inaxes is not self.ax_phase:
            return
        if event.xdata is None or event.ydata is None:
            return
        scale = 1.0 / 1.2 if event.button == "up" else 1.2
        x, y = event.xdata, event.ydata
        xmin, xmax = self.ax_phase.get_xlim()
        ymin, ymax = self.ax_phase.get_ylim()
        self._updating_limits = True
        self.ax_phase.set_xlim(x - (x - xmin) * scale, x + (xmax - x) * scale)
        self.ax_phase.set_ylim(y - (y - ymin) * scale, y + (ymax - y) * scale)
        self._updating_limits = False
        self._redraw_quiver()
        self.canvas.draw_idle()
        return True

    def _set_ic_entries(self, x1: float, x2: float) -> None:
        self.x1_0_entry.delete(0, tk.END)
        self.x1_0_entry.insert(0, f"{x1:.6g}")
        self.x2_0_entry.delete(0, tk.END)
        self.x2_0_entry.insert(0, f"{x2:.6g}")

    def _on_click(self, event) -> None:
        if event.inaxes is not self.ax_phase or event.button != 1:
            return
        if self.toolbar.mode:
            return
        if event.xdata is None or event.ydata is None:
            return
        if self.f_np is None or self.g_np is None:
            return
        x1, x2 = float(event.xdata), float(event.ydata)
        self.x1_0 = x1
        self.x2_0 = x2
        self._set_ic_entries(x1, x2)
        self.status_label.config(text=f"Animating red IC ({x1:g}, {x2:g})...")
        self._start_red_animation(x1, x2)
        self.canvas.draw_idle()

    def _on_close(self) -> None:
        self._stop_animation()
        try:
            if self.anim is not None:
                self.anim.stop()
        except Exception:
            pass
        self.root.destroy()


def main() -> None:
    try:
        from ctypes import windll

        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = tk.Tk()
    PhasePlaneApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
