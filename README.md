# Differential Equations

Programs I built while studying ordinary differential equations: interactive viewers for direction fields, phase planes, and several numerical step methods, plus a combined approximator for scalar IVPs and first-order systems.

## Requirements

Python 3 with:

```
pip install numpy matplotlib sympy
```

Run any script from this directory, for example:

```
python ODEApproximator.py
python 2D_DirectionField.py
python ImprovedEulerMethod.py
```

Expressions may use `t`, `y` (or `y1`, `y2`, … for systems), and the usual functions (`sin`, `cos`, `exp`, `log`, `sqrt`, `pi`, and so on).

## Interactive viewers

| File | What it does |
| --- | --- |
| [`ODEApproximator.py`](ODEApproximator.py) | Main combined tool. Choose a step method and solve a scalar IVP or a first-order system of up to 8 equations. Supports Improved Euler (Heun), classical RK4, Adams–Bashforth 4, Adams–Moulton 4, and BDF4. Query arbitrary `t` values and compare against a closed-form solution when one exists. Time series, phase-plane, and 3D trajectory plots are available for systems with fewer than 4 equations. |
| [`2D_DirectionField.py`](2D_DirectionField.py) | Direction field for a scalar ODE \(y' = f(t, y)\) with \(y(0) = a\). Shows slope arrows, an RK4 solution curve, the exact solution when available, and particles that follow the field. Click the plot or use Find to inspect a point. |
| [`2D_PhasePlane.py`](2D_PhasePlane.py) | Phase plane for an autonomous system \(x_1' = f(x_1, x_2)\), \(x_2' = g(x_1, x_2)\). Draws a vector field, random sample trajectories, and an animated trajectory from a chosen initial condition. Optionally shows \(x_1\) and \(x_2\) versus \(t\). |

## Numerical methods (scalar IVPs)

Each of these opens a dedicated window for one method on \(y' = f(t, y)\). Set \(f\), \(t_0\), \(y_0\), step size \(h\), and number of steps \(n\); plot the approximation against the exact solution when one is available; zoom; and query specific \(t\) values.

Multi-step methods start with RK4 to fill the missing history values, then switch to their own formula.

| File | Method |
| --- | --- |
| [`ImprovedEulerMethod.py`](ImprovedEulerMethod.py) | Improved Euler (Heun): one predictor–corrector step of order 2. |
| [`FourthOrderFourStageRungeKutta.py`](FourthOrderFourStageRungeKutta.py) | Classical four-stage RK4. |
| [`FourthOrderAdamsBashforthMethod.py`](FourthOrderAdamsBashforthMethod.py) | Explicit Adams–Bashforth 4 (four-step). |
| [`FourthOrderAdamsMultonMethod.py`](FourthOrderAdamsMultonMethod.py) | Implicit Adams–Moulton 4 (three-step); each step is solved by Newton iteration. |
| [`FourthOrderBackwardsDifferentationMethod.py`](FourthOrderBackwardsDifferentationMethod.py) | Implicit BDF4 (four-step); each step is solved by Newton iteration. |

## Web app

A static browser version of the three interactive viewers lives in [`web/`](web/). It needs no Python runtime: install Node, then from `web/`:

```
npm install
npm test
npm run build
```

The production files are written to `web/dist/` and can be hosted as a static site (for example Cloudflare Pages). Open `web/dist/index.html` through a local static server, or run `npm run preview` after a build.

## Shared code

| File | What it does |
| --- | --- |
| [`ode_method_viewer.py`](ode_method_viewer.py) | Shared Tkinter UI used by the five scalar method scripts: parsing \(f(t,y)\), running the mesh, plotting, querying \(t\), and comparing to an exact solution when SymPy can produce one. |
