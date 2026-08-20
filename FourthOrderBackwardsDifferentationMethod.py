"""Interactive fourth-order backward differentiation formula (BDF4) viewer.

Implicit four-step update:

    y_{n+1} = (1/25)(48 y_n - 36 y_{n-1} + 16 y_{n-2} - 3 y_{n-3}
                     + 12 h f(t_{n+1}, y_{n+1}))

Because the unknown y_{n+1} appears on both sides, each step is solved
by Newton iteration. The first three steps after the initial condition
are estimated by the fourth-order four-stage Runge–Kutta method, then
this formula is used for the remaining steps.

Run this file to open a window (like 2D_DirectionField.py) where you can
set f(t, y), h, t0, y0, and n, plot the approximation against the exact
solution when one is available, zoom, and query specific t values.
"""

from __future__ import annotations

import sys
from pathlib import Path


def bdf4_step(f, t_hist, y_hist, h):
    """Advance one implicit BDF4 step from history [n-3, n-2, n-1, n]."""
    from ode_method_viewer import newton_scalar

    y_nm3, y_nm2, y_nm1, y_n = y_hist
    t_n = t_hist[-1]
    t_np1 = t_n + h
    known = (48.0 * y_n - 36.0 * y_nm1 + 16.0 * y_nm2 - 3.0 * y_nm3) / 25.0
    y_pred = y_n + h * f(t_n, y_n)

    def residual(y_np1):
        return y_np1 - known - (12.0 * h / 25.0) * f(t_np1, y_np1)

    return newton_scalar(residual, y_pred)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ode_method_viewer import run_app

    run_app(
        title="Fourth-Order Backward Differentiation Method",
        method_name="BDF4",
        multistep_fn=bdf4_step,
        history_needed=4,
    )
