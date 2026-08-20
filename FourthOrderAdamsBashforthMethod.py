"""Interactive fourth-order Adams–Bashforth method viewer.

Explicit four-step update (the Adams–Bashforth predictor):

    y_{n+1} = y_n + (h/24)(55 f_n - 59 f_{n-1} + 37 f_{n-2} - 9 f_{n-3})

where f_k = f(t_k, y_k). The first three steps after the initial
condition are estimated by the fourth-order four-stage Runge–Kutta
method, then this formula is used for the remaining steps.

Run this file to open a window (like 2D_DirectionField.py) where you can
set f(t, y), h, t0, y0, and n, plot the approximation against the exact
solution when one is available, zoom, and query specific t values.
"""

from __future__ import annotations

import sys
from pathlib import Path


def adams_bashforth4_step(f, t_hist, y_hist, h):
    """Advance one AB4 step from history [n-3, n-2, n-1, n]."""
    f_nm3, f_nm2, f_nm1, f_n = (f(t, y) for t, y in zip(t_hist, y_hist))
    y_n = y_hist[-1]
    return y_n + (h / 24.0) * (55.0 * f_n - 59.0 * f_nm1 + 37.0 * f_nm2 - 9.0 * f_nm3)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ode_method_viewer import run_app

    run_app(
        title="Fourth-Order Adams–Bashforth Method",
        method_name="Adams–Bashforth 4",
        multistep_fn=adams_bashforth4_step,
        history_needed=4,
    )
