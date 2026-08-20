"""Interactive Improved Euler (Heun) method viewer.

Same predictor–corrector update as ImprovedEulerMethod.ipynb:

    k1 = f(t, y)
    k2 = f(t + h, y + h k1)
    y  <- y + (h/2)(k1 + k2)
    t  <- t + h

Run this file to open a window (like 2D_DirectionField.py) where you can
set f(t, y), h, t0, y0, and n, plot the approximation against the exact
solution when one is available, zoom, and query specific t values.
"""

from __future__ import annotations

import sys
from pathlib import Path


def improved_euler_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h, y + h * k1)
    return y + (h / 2.0) * (k1 + k2)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ode_method_viewer import run_app

    run_app(
        title="Improved Euler Method",
        method_name="Improved Euler",
        step_fn=improved_euler_step,
    )
