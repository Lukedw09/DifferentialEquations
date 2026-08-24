"""Interactive 2D direction-field viewer for y' = f(t, y), y(0) = a."""

from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk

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


class DirectionFieldApp:
    N_ARROWS = 20
    N_PARTICLES = 100
    ARROW_FRACTION = 0.42
    ANIM_MS = 33
    SPEED_CAP = 12.0
    RK4_SLOPE_LIMIT = 1.0e3
    DEFAULT_F = "t + y"
    DEFAULT_A = "1"

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("2D Direction Field")
        self.root.minsize(920, 680)
        dark_theme.apply(self.root)

        self.t_sym = sp.symbols("t")
        self.y_sym = sp.symbols("y")
        self.y_fun = sp.Function("y")

        self.f_np = None
        self.f_expr = None
        self.a = 1.0
        self.expr_text = self.DEFAULT_F
        self.exact_callable = None
        self.exact_formula = None

        self._updating_limits = False
        self._redraw_pending = False
        self._pause_until = 0.0
        self._arrow_len = 0.2
        self._solution_text = ""
        self.particle_xy = np.zeros((self.N_PARTICLES, 2))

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

        ttk.Label(controls, text="y(0) =").grid(row=0, column=2, sticky=tk.W, padx=(0, 6))
        self.a_entry = ttk.Entry(controls, width=10)
        self.a_entry.insert(0, self.DEFAULT_A)
        self.a_entry.grid(row=0, column=3, sticky=tk.W, padx=(0, 12))
        self.a_entry.bind("<Return>", lambda _e: self.apply_update(reset_view=True))

        ttk.Button(controls, text="Update", command=lambda: self.apply_update(reset_view=True)).grid(
            row=0, column=4, padx=(0, 18)
        )

        ttk.Label(controls, text="Find t =").grid(row=0, column=5, sticky=tk.W, padx=(0, 6))
        self.t_find = ttk.Entry(controls, width=10)
        self.t_find.insert(0, "0")
        self.t_find.grid(row=0, column=6, sticky=tk.W, padx=(0, 8))
        self.t_find.bind("<Return>", lambda _e: self.find_point())

        ttk.Label(controls, text="y =").grid(row=0, column=7, sticky=tk.W, padx=(0, 6))
        self.y_find = ttk.Entry(controls, width=10)
        self.y_find.insert(0, "1")
        self.y_find.grid(row=0, column=8, sticky=tk.W, padx=(0, 8))
        self.y_find.bind("<Return>", lambda _e: self.find_point())

        ttk.Button(controls, text="Find", command=self.find_point).grid(row=0, column=9)
        controls.columnconfigure(1, weight=1)

        info = ttk.Frame(self.root, padding=(10, 0, 10, 6))
        info.pack(side=tk.TOP, fill=tk.X)
        self.solution_label = ttk.Label(info, text="", wraplength=980, justify=tk.LEFT)
        self.solution_label.pack(anchor=tk.W)
        self.status_label = ttk.Label(info, text="", wraplength=980, justify=tk.LEFT)
        self.status_label.pack(anchor=tk.W)

        plot_frame = ttk.Frame(self.root)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(9.5, 6.2), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.10)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        self.toolbar.update()
        dark_theme.style_plot(self.fig, self.canvas, self.toolbar)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.canvas.mpl_connect("button_release_event", self._on_button_release)
        self.ax.callbacks.connect("xlim_changed", self._on_limits_changed)
        self.ax.callbacks.connect("ylim_changed", self._on_limits_changed)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _init_plot(self) -> None:
        self.quiver = None
        (self.rk4_line,) = self.ax.plot(
            [], [], color="#1f77b4", lw=2.2, label="Numerical solution (RK4)", zorder=3
        )
        (self.exact_line,) = self.ax.plot(
            [], [], color="#ff7f0e", lw=2.0, ls="--", label="Exact solution", zorder=4
        )
        self.particles = self.ax.scatter(
            [], [], s=16, c="#d35400", alpha=0.82, linewidths=0, zorder=5, label="Particles"
        )
        self.point_marker = self.ax.scatter(
            [],
            [],
            s=90,
            marker="o",
            facecolors="none",
            edgecolors=dark_theme.QUERY_EDGE,
            linewidths=1.8,
            zorder=6,
        )
        (self.point_arrow,) = self.ax.plot([], [], color=dark_theme.QUERY_EDGE, lw=2.4, zorder=6)
        self.ic_marker = self.ax.scatter(
            [], [], s=70, c="#2ca02c", marker="s", zorder=6, label="Initial condition"
        )
        self.ax.set_xlabel("t")
        self.ax.set_ylabel("y")
        self.ax.grid(True, alpha=0.28)
        self.ax.set_autoscale_on(False)
        self.legend = self.ax.legend(loc="upper right", framealpha=0.92)
        dark_theme.style_legend(self.legend)

        self.anim = self.fig.canvas.new_timer(interval=self.ANIM_MS)
        self.anim.add_callback(self._tick)
        self.anim.start()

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

    def parse_inputs(self) -> str | None:
        expr_text = self.f_entry.get().strip()
        a_text = self.a_entry.get().strip()
        if not expr_text:
            return "Enter a function f(t, y)."
        try:
            self.a = float(sp.sympify(a_text, locals={"pi": sp.pi, "e": sp.E}))
        except (TypeError, ValueError, sp.SympifyError):
            return "y(0) must be a number."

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
        ic = sol.subs(self.t_sym, 0).subs(self.y_fun(0), sp.nsimplify(self.a))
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
            sol = sp.dsolve(
                ode, self.y_fun(self.t_sym), hint=hints[0], simplify=False
            )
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

        if self.exact_callable is not None:
            self._solution_text = f"Solution:  {self.exact_formula}"
        elif self.exact_formula is not None:
            self._solution_text = (
                f"Implicit solution:  {self.exact_formula}"
                "  (curve shown is a numerical RK4 approximation)."
            )
        else:
            self._solution_text = (
                "No closed-form solution found; showing a numerical RK4 approximation."
            )
        self.solution_label.config(text=self._solution_text)
        self.status_label.config(text="Click the plot or use Find to inspect a point.")

        if reset_view:
            self._updating_limits = True
            self.ax.set_xlim(-1.5, 6.0)
            pad = 4.0
            self.ax.set_ylim(self.a - pad, self.a + pad)
            self._updating_limits = False
            self.toolbar.update()

        self.ic_marker.set_offsets(np.array([[0.0, self.a]]))
        self.y_find.delete(0, tk.END)
        self.y_find.insert(0, f"{self.a:g}")
        self._spawn_particles()
        self._redraw_field_and_solution()
        self._set_title()
        self.canvas.draw_idle()

    def _set_title(self) -> None:
        self.ax.set_title(rf"Direction field of $y' = {sp.latex(self.f_expr)}$")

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

    def _f_eval(self, t, y):
        with np.errstate(all="ignore"):
            val = self.f_np(t, y)
        return self._as_real_array(val, t)

    def _f_scalar(self, t: float, y: float) -> float:
        try:
            val = self._f_eval(np.array(t), np.array(y))
            return float(np.ravel(val)[0])
        except Exception:
            return float("nan")

    def _view(self):
        xmin, xmax = self.ax.get_xlim()
        ymin, ymax = self.ax.get_ylim()
        return xmin, xmax, ymin, ymax

    def _redraw_field_and_solution(self) -> None:
        if self.f_np is None:
            return
        self._redraw_quiver()
        self._redraw_solution()
        self._set_title()
        self.canvas.draw_idle()

    def _redraw_quiver(self) -> None:
        xmin, xmax, ymin, ymax = self._view()
        n = self.N_ARROWS
        t_vals = np.linspace(xmin, xmax, n)
        y_vals = np.linspace(ymin, ymax, n)
        T, Y = np.meshgrid(t_vals, y_vals)
        dt = (xmax - xmin) / max(n - 1, 1)
        dy = (ymax - ymin) / max(n - 1, 1)
        self._arrow_len = self.ARROW_FRACTION * min(dt, dy)

        V = self._f_eval(T, Y)
        U = np.ones_like(V)
        mag = np.hypot(U, V)
        valid = np.isfinite(mag) & (mag > 1e-15)
        U_disp = np.zeros_like(U)
        V_disp = np.zeros_like(V)
        U_disp[valid] = U[valid] / mag[valid] * self._arrow_len
        V_disp[valid] = V[valid] / mag[valid] * self._arrow_len

        if self.quiver is not None:
            self.quiver.remove()
        self.quiver = self.ax.quiver(
            T,
            Y,
            U_disp,
            V_disp,
            color=dark_theme.QUIVER,
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.0032,
            minlength=0,
            zorder=1,
        )

    def _rk4_branch(self, t_end: float, n_steps: int = 400):
        t0 = 0.0
        y0 = self.a
        if abs(t_end - t0) < 1e-15:
            return np.array([t0]), np.array([y0])
        h = (t_end - t0) / n_steps
        ts = [t0]
        ys = [y0]
        t, y = t0, y0
        for _ in range(n_steps):
            k1 = self._f_scalar(t, y)
            if not np.isfinite(k1) or abs(k1) > self.RK4_SLOPE_LIMIT:
                break
            k2 = self._f_scalar(t + 0.5 * h, y + 0.5 * h * k1)
            k3 = self._f_scalar(t + 0.5 * h, y + 0.5 * h * k2)
            k4 = self._f_scalar(t + h, y + h * k3)
            if not np.isfinite(k2 + k3 + k4):
                break
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t = t + h
            if not np.isfinite(y):
                break
            ts.append(t)
            ys.append(y)
        return np.asarray(ts), np.asarray(ys)

    def _redraw_solution(self) -> None:
        xmin, xmax, ymin, ymax = self._view()
        y_span = ymax - ymin
        y_lo, y_hi = ymin - 4 * y_span, ymax + 4 * y_span

        t_back, y_back = self._rk4_branch(xmin)
        t_fwd, y_fwd = self._rk4_branch(xmax)
        t_rk = np.concatenate([t_back[::-1], t_fwd[1:]])
        y_rk = np.concatenate([y_back[::-1], y_fwd[1:]])
        finite = np.isfinite(t_rk) & np.isfinite(y_rk)
        t_rk, y_rk = t_rk[finite], y_rk[finite]
        in_band = (y_rk >= y_lo) & (y_rk <= y_hi)
        self.rk4_line.set_data(t_rk[in_band], y_rk[in_band])

        if self.exact_callable is not None:
            t_ex = np.linspace(xmin, xmax, 500)
            try:
                with np.errstate(all="ignore"):
                    y_ex = self._as_real_array(self.exact_callable(t_ex), t_ex)
            except Exception:
                y_ex = np.full_like(t_ex, np.nan)
            mask = np.isfinite(y_ex) & (y_ex >= y_lo) & (y_ex <= y_hi)
            self.exact_line.set_data(t_ex[mask], y_ex[mask])
            self.exact_line.set_visible(True)
        else:
            self.exact_line.set_data([], [])
            self.exact_line.set_visible(False)

        handles, labels = self.ax.get_legend_handles_labels()
        keep = []
        for h, lab in zip(handles, labels):
            if lab == "Exact solution" and self.exact_callable is None:
                continue
            if lab == "Particles":
                continue
            keep.append((h, lab))
        if keep:
            self.legend = self.ax.legend(*zip(*keep), loc="upper right", framealpha=0.92)
            dark_theme.style_legend(self.legend)

    def _spawn_particles(self) -> None:
        xmin, xmax, ymin, ymax = self._view()
        rng = np.random.default_rng()
        self.particle_xy[:, 0] = rng.uniform(xmin, xmax, self.N_PARTICLES)
        self.particle_xy[:, 1] = rng.uniform(ymin, ymax, self.N_PARTICLES)
        self.particles.set_offsets(self.particle_xy)

    def _particle_velocity(self, t, y):
        vt = np.ones_like(t, dtype=float)
        vy = self._f_eval(t, y)
        mag = np.hypot(vt, vy)
        bad = ~np.isfinite(mag) | ~np.isfinite(vy)
        mag_safe = np.where(bad | (mag == 0), 1.0, mag)
        scale = np.minimum(1.0, self.SPEED_CAP / mag_safe)
        vt = np.where(bad, np.nan, vt * scale)
        vy = np.where(bad, np.nan, vy * scale)
        return vt, vy

    def _tick(self) -> None:
        if self.f_np is None:
            return
        if self.toolbar.mode:
            return
        if time.time() < self._pause_until:
            return

        xmin, xmax, ymin, ymax = self._view()
        t = self.particle_xy[:, 0]
        y = self.particle_xy[:, 1]
        vt, vy = self._particle_velocity(t, y)

        span = max(xmax - xmin, ymax - ymin)
        speed_scale = 0.22 * span
        dt = self.ANIM_MS / 1000.0
        t = t + vt * speed_scale * dt
        y = y + vy * speed_scale * dt

        out = (
            (t < xmin)
            | (t > xmax)
            | (y < ymin)
            | (y > ymax)
            | ~np.isfinite(t)
            | ~np.isfinite(y)
        )
        n_out = int(np.count_nonzero(out))
        if n_out:
            rng = np.random.default_rng()
            t[out] = rng.uniform(xmin, xmax, n_out)
            y[out] = rng.uniform(ymin, ymax, n_out)

        self.particle_xy[:, 0] = t
        self.particle_xy[:, 1] = y
        self.particles.set_offsets(self.particle_xy)
        self.canvas.draw_idle()

    def _pause_briefly(self, seconds: float = 0.18) -> None:
        self._pause_until = time.time() + seconds

    def _on_limits_changed(self, _ax) -> None:
        if self._updating_limits or self.f_np is None:
            return
        self._pause_briefly()
        if self._redraw_pending:
            return
        self._redraw_pending = True
        self.root.after_idle(self._flush_limit_redraw)

    def _flush_limit_redraw(self) -> None:
        self._redraw_pending = False
        if self.f_np is None:
            return
        self._redraw_field_and_solution()

    def _on_scroll(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        self._pause_briefly()
        scale = 1.0 / 1.2 if event.button == "up" else 1.2
        x, y = event.xdata, event.ydata
        xmin, xmax = self.ax.get_xlim()
        ymin, ymax = self.ax.get_ylim()
        self._updating_limits = True
        self.ax.set_xlim(x - (x - xmin) * scale, x + (xmax - x) * scale)
        self.ax.set_ylim(y - (y - ymin) * scale, y + (ymax - y) * scale)
        self._updating_limits = False
        self._redraw_field_and_solution()
        return True

    def _on_click(self, event) -> None:
        if event.inaxes is not self.ax or event.button != 1:
            return
        if self.toolbar.mode:
            self._pause_briefly(0.4)
            return
        if event.xdata is None or event.ydata is None:
            return
        self._set_find_entries(event.xdata, event.ydata)
        self._highlight_point(event.xdata, event.ydata, pan=False)

    def _on_button_release(self, _event) -> None:
        self._pause_briefly(0.12)

    def _set_find_entries(self, t: float, y: float) -> None:
        self.t_find.delete(0, tk.END)
        self.t_find.insert(0, f"{t:.6g}")
        self.y_find.delete(0, tk.END)
        self.y_find.insert(0, f"{y:.6g}")

    def find_point(self) -> None:
        try:
            t = float(sp.sympify(self.t_find.get().strip(), locals={"pi": sp.pi, "e": sp.E}))
            y = float(sp.sympify(self.y_find.get().strip(), locals={"pi": sp.pi, "e": sp.E}))
        except (TypeError, ValueError, sp.SympifyError):
            self.status_label.config(text="Find: t and y must be numbers.")
            return
        self._highlight_point(t, y, pan=True)

    def _highlight_point(self, t: float, y: float, pan: bool) -> None:
        if self.f_np is None:
            return
        xmin, xmax, ymin, ymax = self._view()
        if pan and (t < xmin or t > xmax or y < ymin or y > ymax):
            width = xmax - xmin
            height = ymax - ymin
            self._updating_limits = True
            self.ax.set_xlim(t - 0.5 * width, t + 0.5 * width)
            self.ax.set_ylim(y - 0.5 * height, y + 0.5 * height)
            self._updating_limits = False
            self._redraw_field_and_solution()
            xmin, xmax, ymin, ymax = self._view()

        fy = self._f_scalar(t, y)
        self.point_marker.set_offsets(np.array([[t, y]]))

        if np.isfinite(fy):
            mag = float(np.hypot(1.0, fy))
            length = 1.35 * self._arrow_len
            dt = 1.0 / mag * length
            dy = fy / mag * length
            self.point_arrow.set_data([t, t + dt], [y, y + dy])
            self.status_label.config(
                text=f"Point (t, y) = ({t:.6g}, {y:.6g});  f(t, y) = {fy:.6g}"
            )
        else:
            self.point_arrow.set_data([], [])
            self.status_label.config(
                text=f"Point (t, y) = ({t:.6g}, {y:.6g});  f(t, y) is undefined"
            )
        self.canvas.draw_idle()

    def _on_close(self) -> None:
        try:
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
    DirectionFieldApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
