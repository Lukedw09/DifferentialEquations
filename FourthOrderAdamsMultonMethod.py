"""Interactive fourth-order Adams–Moulton method viewer.

Implicit three-step update:

    y_{n+1} = y_n + (h/24)(9 f_{n+1} + 19 f_n - 5 f_{n-1} + f_{n-2})

where f_k = f(t_k, y_k) and f_{n+1} = f(t_{n+1}, y_{n+1}). Because the
unknown y_{n+1} appears on both sides, each step is solved by Newton
iteration. The first two steps after the initial condition are estimated
by the fourth-order four-stage Runge–Kutta method, then this formula is
used for the remaining steps.

Run this file to open a window (like 2D_DirectionField.py) where you can
set f(t, y), h, t0, y0, and n, plot the approximation against the exact
solution when one is available, zoom, and query specific t values.
"""

from __future__ import annotations

import sys
from pathlib import Path


def adams_moulton4_step(f, t_hist, y_hist, h):
    """Advance one implicit AM4 step from history [n-2, n-1, n]."""
    from ode_method_viewer import newton_scalar

    t_nm2, t_nm1, t_n = t_hist
    y_nm2, y_nm1, y_n = y_hist
    f_nm2 = f(t_nm2, y_nm2)
    f_nm1 = f(t_nm1, y_nm1)
    f_n = f(t_n, y_n)
    t_np1 = t_n + h
    known = 19.0 * f_n - 5.0 * f_nm1 + f_nm2
    # Third-order Adams–Bashforth predictor as the Newton starting guess.
    y_pred = y_n + (h / 12.0) * (23.0 * f_n - 16.0 * f_nm1 + 5.0 * f_nm2)

    def residual(y_np1):
        return y_np1 - y_n - (h / 24.0) * (9.0 * f(t_np1, y_np1) + known)

    return newton_scalar(residual, y_pred)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ode_method_viewer import run_app

    run_app(
        title="Fourth-Order Adams–Moulton Method",
        method_name="Adams–Moulton 4",
        multistep_fn=adams_moulton4_step,
        history_needed=3,
    )
