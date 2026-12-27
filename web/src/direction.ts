import { compileExpr, parseNumber } from "./math/expr";
import { knownPresetExact } from "./math/exact";
import { integrateRk4Scalar } from "./math/solvers";
import { bindPlotInteraction, input, select } from "./interact";
import { DIRECTION_PRESETS } from "./presets";
import { formatNum, PlotCanvas, THEME } from "./plot/canvas";

interface Curve {
  t: number[];
  y: number[];
  color: string;
}

const CURVE_COLORS = ["#1f77b4", "#2ca02c", "#d62728", "#c678dd", "#56b6c2", "#e5c07b", "#ff7f0e"];

export class DirectionTab {
  private plot: PlotCanvas;
  private f: ((t: number, y: number) => number) | null = null;
  private expr = "t + y";
  private a = 1;
  private curves: Curve[] = [];
  private exact: { t: number[]; y: number[] } | null = null;
  private particles: { t: number; y: number }[] = [];
  private hover: { x: number; y: number } | null = null;
  private anim = 0;
  private lastTs = 0;
  private density = 20;
  private showParticles = true;
  private statusEl: HTMLElement;
  private hoverEl: HTMLElement;

  constructor(canvas: HTMLCanvasElement, statusEl: HTMLElement, hoverEl: HTMLElement) {
    this.plot = new PlotCanvas(canvas, { xmin: -1.5, xmax: 6, ymin: -3, ymax: 5 });
    this.plot.xlabel = "t";
    this.plot.ylabel = "y";
    this.statusEl = statusEl;
    this.hoverEl = hoverEl;
    this.fillPresets();
    this.bindControls();
    bindPlotInteraction(this.plot, {
      onClick: (t, y) => this.addCurve(t, y),
      onHover: (x, y) => {
        this.hover = x === null || y === null ? null : { x, y };
        this.drawHover();
      },
      onViewChange: () => {
        this.syncBoundInputs();
        this.redraw();
      },
    });
  }

  start(): void {
    this.stop();
    this.apply(true);
    this.loop(0);
  }

  stop(): void {
    cancelAnimationFrame(this.anim);
  }

  resize(): void {
    this.plot.resize();
    this.redraw();
  }

  private fillPresets(): void {
    const sel = select("df-preset");
    sel.innerHTML = DIRECTION_PRESETS.map((p) => `<option value="${p.id}">${p.label}</option>`).join("");
  }

  private bindControls(): void {
    const live = () => this.apply(false);
    input("df-f").addEventListener("input", live);
    input("df-a").addEventListener("input", live);
    input("df-density").addEventListener("input", () => {
      this.density = Number(input("df-density").value);
      input("df-density-val").textContent = String(this.density);
      this.redraw();
    });
    for (const id of ["df-tmin", "df-tmax", "df-ymin", "df-ymax"]) {
      input(id).addEventListener("change", () => this.readBounds());
    }
    select("df-preset").addEventListener("change", () => {
      const p = DIRECTION_PRESETS.find((x) => x.id === select("df-preset").value);
      if (!p) return;
      input("df-f").value = p.f;
      input("df-a").value = p.a;
      this.apply(true);
    });
    document.getElementById("df-clear")!.addEventListener("click", () => {
      this.curves = [];
      this.redraw();
      this.statusEl.textContent = "Cleared extra solution curves. Click the canvas to trace a new one.";
    });
    document.getElementById("df-reset")!.addEventListener("click", () => this.apply(true));
    (document.getElementById("df-particles") as HTMLInputElement).addEventListener("change", (e) => {
      this.showParticles = (e.target as HTMLInputElement).checked;
      this.redraw();
    });
  }

  private readBounds(): void {
    try {
      const xmin = parseNumber(input("df-tmin").value);
      const xmax = parseNumber(input("df-tmax").value);
      const ymin = parseNumber(input("df-ymin").value);
      const ymax = parseNumber(input("df-ymax").value);
      if (!(xmax > xmin) || !(ymax > ymin)) throw new Error("Bounds must increase.");
      this.plot.view = { xmin, xmax, ymin, ymax };
      this.spawnParticles();
      this.redraw();
    } catch (err) {
      this.statusEl.textContent = err instanceof Error ? err.message : String(err);
    }
  }

  private syncBoundInputs(): void {
    const v = this.plot.view;
    input("df-tmin").value = formatNum(v.xmin, 4);
    input("df-tmax").value = formatNum(v.xmax, 4);
    input("df-ymin").value = formatNum(v.ymin, 4);
    input("df-ymax").value = formatNum(v.ymax, 4);
  }

  apply(resetView: boolean): void {
    try {
      const fText = input("df-f").value.trim();
      const compiled = compileExpr(fText, ["t", "y"]);
      this.f = (t, y) => compiled({ t, y });
      this.expr = fText;
      this.a = parseNumber(input("df-a").value);
    } catch (err) {
      this.statusEl.textContent = err instanceof Error ? err.message : String(err);
      return;
    }
    if (resetView) {
      this.plot.view = { xmin: -1.5, xmax: 6, ymin: this.a - 4, ymax: this.a + 4 };
      this.syncBoundInputs();
    }
    this.curves = [this.trace(0, this.a, THEME.rk4)];
    const exact = knownPresetExact(this.expr, 0, this.a);
    if (exact) {
      const ts: number[] = [];
      const ys: number[] = [];
      const { xmin, xmax } = this.plot.view;
      for (let i = 0; i <= 400; i += 1) {
        const t = xmin + ((xmax - xmin) * i) / 400;
        ts.push(t);
        ys.push(exact.eval(t));
      }
      this.exact = { t: ts, y: ys };
      this.statusEl.textContent = `Solution: ${exact.formula}. Click anywhere to trace another curve forward and backward.`;
    } else {
      this.exact = null;
      this.statusEl.textContent =
        "No closed-form solution found; showing a numerical RK4 approximation. Click to trace curves.";
    }
    this.spawnParticles();
    this.redraw();
  }

  private fSafe(t: number, y: number): number {
    if (!this.f) return Number.NaN;
    try {
      return this.f(t, y);
    } catch {
      return Number.NaN;
    }
  }

  private trace(t0: number, y0: number, color: string): Curve {
    const f = (t: number, y: number) => this.fSafe(t, y);
    const { xmin, xmax } = this.plot.view;
    const back = integrateRk4Scalar(f, t0, y0, xmin, 400, 1e3);
    const fwd = integrateRk4Scalar(f, t0, y0, xmax, 400, 1e3);
    const t = [...back.t.slice().reverse(), ...fwd.t.slice(1)];
    const y = [...back.y.slice().reverse(), ...fwd.y.slice(1)];
    return { t, y, color };
  }

  private addCurve(t: number, y: number): void {
    const color = CURVE_COLORS[this.curves.length % CURVE_COLORS.length];
    this.curves.push(this.trace(t, y, color));
    const fy = this.fSafe(t, y);
    this.statusEl.textContent = Number.isFinite(fy)
      ? `Curve from (t, y) = (${formatNum(t)}, ${formatNum(y)});  f(t, y) = ${formatNum(fy)}`
      : `Curve from (t, y) = (${formatNum(t)}, ${formatNum(y)});  f is undefined`;
    this.redraw();
  }

  private spawnParticles(): void {
    const { xmin, xmax, ymin, ymax } = this.plot.view;
    this.particles = Array.from({ length: 90 }, () => ({
      t: xmin + Math.random() * (xmax - xmin),
      y: ymin + Math.random() * (ymax - ymin),
    }));
  }

  private loop = (ts: number): void => {
    this.anim = requestAnimationFrame(this.loop);
    if (!this.showParticles || !this.f) return;
    const dt = this.lastTs ? Math.min(0.05, (ts - this.lastTs) / 1000) : 0.033;
    this.lastTs = ts;
    const { xmin, xmax, ymin, ymax } = this.plot.view;
    const span = Math.max(xmax - xmin, ymax - ymin);
    const speed = 0.22 * span;
    for (const p of this.particles) {
      const fy = this.fSafe(p.t, p.y);
      const mag = Math.hypot(1, fy);
      if (!Number.isFinite(fy) || !Number.isFinite(mag) || mag === 0) {
        p.t = xmin + Math.random() * (xmax - xmin);
        p.y = ymin + Math.random() * (ymax - ymin);
        continue;
      }
      const scale = Math.min(1, 12 / mag);
      p.t += 1 * scale * speed * dt;
      p.y += fy * scale * speed * dt;
      if (p.t < xmin || p.t > xmax || p.y < ymin || p.y > ymax || !Number.isFinite(p.t) || !Number.isFinite(p.y)) {
        p.t = xmin + Math.random() * (xmax - xmin);
        p.y = ymin + Math.random() * (ymax - ymin);
      }
    }
    this.redraw();
  };

  redraw(): void {
    this.plot.resize();
    this.plot.clear();
    this.plot.title = `Direction field of y' = ${this.expr}`;
    this.plot.drawAxes();
    this.plot.clipPlot();
    this.drawQuiver();
    if (this.exact) this.plot.polyline(this.exact.t, this.exact.y, THEME.exact, 2, [6, 4]);
    for (const c of this.curves) this.plot.polyline(c.t, c.y, c.color, 2.2);
    this.plot.square(0, this.a, THEME.ic, 8);
    if (this.showParticles) {
      this.plot.markers(
        this.particles.map((p) => p.t),
        this.particles.map((p) => p.y),
        THEME.particle,
        2.1,
      );
    }
    this.plot.unclip();
    const legend = [
      { color: THEME.rk4, label: "Numerical solution (RK4)" },
      ...(this.exact ? [{ color: THEME.exact, label: "Exact solution", dash: true }] : []),
      { color: THEME.ic, label: "Initial condition" },
    ];
    this.plot.legend(legend, "ur");
    this.drawHover();
  }

  private drawQuiver(): void {
    const n = this.density;
    const { xmin, xmax, ymin, ymax } = this.plot.view;
    const dt = (xmax - xmin) / Math.max(n - 1, 1);
    const dy = (ymax - ymin) / Math.max(n - 1, 1);
    const arrowLen = 0.42 * Math.min(dt, dy);
    for (let i = 0; i < n; i += 1) {
      const t = xmin + dt * i;
      for (let j = 0; j < n; j += 1) {
        const y = ymin + dy * j;
        const fy = this.fSafe(t, y);
        const mag = Math.hypot(1, fy);
        if (!Number.isFinite(mag) || mag < 1e-15) continue;
        const u = (1 / mag) * arrowLen;
        const v = (fy / mag) * arrowLen;
        this.plot.arrow(t, y, t + u, y + v, THEME.quiver, 1.15);
      }
    }
  }

  private drawHover(): void {
    if (!this.hover) {
      this.hoverEl.textContent = "Hover the canvas for coordinates.";
      return;
    }
    const fy = this.fSafe(this.hover.x, this.hover.y);
    this.hoverEl.textContent = Number.isFinite(fy)
      ? `t = ${formatNum(this.hover.x, 6)},  y = ${formatNum(this.hover.y, 6)},  f = ${formatNum(fy, 6)}`
      : `t = ${formatNum(this.hover.x, 6)},  y = ${formatNum(this.hover.y, 6)},  f undefined`;
  }
}
