"""Interactive classical RK4 (four-stage, fourth-order) method viewer.

Same update as FourthOrderFourStageRungeKutta.ipynb:

    k1 = f(t, y)
    k2 = f(t + h/2, y + (h/2) k1)
    k3 = f(t + h/2, y + (h/2) k2)
    k4 = f(t + h,   y + h k3)
    y  <- y + (h/6)(k1 + 2 k2 + 2 k3 + k4)
    t  <- t + h

Run this file to open a window (like 2D_DirectionField.py) where you can
set f(t, y), h, t0, y0, and n, plot the approximation against the exact
solution when one is available, zoom, and query specific t values.
"""

from __future__ import annotations

import sys
from pathlib import Path


def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h / 2.0, y + (h / 2.0) * k1)
    k3 = f(t + h / 2.0, y + (h / 2.0) * k2)
    k4 = f(t + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ode_method_viewer import run_app

    run_app(
        title="Fourth-Order Four-Stage Runge–Kutta Method",
        method_name="RK4",
        step_fn=rk4_step,
    )
