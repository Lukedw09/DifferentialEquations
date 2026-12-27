import { compileExpr, parseNumber } from "./math/expr";
import { integrateRk4System } from "./math/solvers";
import { bindPlotInteraction, input, select } from "./interact";
import { PHASE_PRESETS } from "./presets";
import { contourSegments, formatNum, PlotCanvas, THEME } from "./plot/canvas";

interface Traj {
  t: number[];
  x1: number[];
  x2: number[];
  color: string;
  primary: boolean;
}

const EXTRA_COLORS = ["#2ca02c", "#56b6c2", "#c678dd", "#e5c07b", "#1f77b4", "#ff7f0e"];

export class PhaseTab {
  private plot: PlotCanvas;
  private f: ((x1: number, x2: number) => number) | null = null;
  private g: ((x1: number, x2: number) => number) | null = null;
  private fText = "x2";
  private gText = "-x1";
  private tMax = 20;
  private trajs: Traj[] = [];
  private hover: { x: number; y: number } | null = null;
  private showField = true;
  private showNullclines = true;
  private showTime = false;
  private statusEl: HTMLElement;
  private hoverEl: HTMLElement;
  private timeCanvas: HTMLCanvasElement;

  constructor(
    canvas: HTMLCanvasElement,
    timeCanvas: HTMLCanvasElement,
    statusEl: HTMLElement,
    hoverEl: HTMLElement,
  ) {
    this.plot = new PlotCanvas(canvas, { xmin: -3, xmax: 3, ymin: -3, ymax: 3 });
    this.plot.equalAspect = true;
    this.plot.xlabel = "x₁";
    this.plot.ylabel = "x₂";
    this.timeCanvas = timeCanvas;
    this.statusEl = statusEl;
    this.hoverEl = hoverEl;
    this.fillPresets();
    this.bindControls();
    bindPlotInteraction(this.plot, {
      onClick: (x1, x2) => this.drop(x1, x2),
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
    this.apply(true);
  }

  resize(): void {
    this.plot.resize();
    this.redraw();
  }

  private fillPresets(): void {
    const sel = select("pp-preset");
    sel.innerHTML = PHASE_PRESETS.map((p) => `<option value="${p.id}">${p.label}</option>`).join("");
  }

  private bindControls(): void {
    const live = () => this.apply(false);
    input("pp-f").addEventListener("input", live);
    input("pp-g").addEventListener("input", live);
    input("pp-x1").addEventListener("change", live);
    input("pp-x2").addEventListener("change", live);
    input("pp-tmax").addEventListener("change", live);
    input("pp-nrand").addEventListener("change", live);
    for (const id of ["pp-xmin", "pp-xmax", "pp-ymin", "pp-ymax"]) {
      input(id).addEventListener("change", () => this.readBounds());
    }
    select("pp-preset").addEventListener("change", () => {
      const p = PHASE_PRESETS.find((x) => x.id === select("pp-preset").value);
      if (!p) return;
      input("pp-f").value = p.f;
      input("pp-g").value = p.g;
      input("pp-x1").value = p.x1;
      input("pp-x2").value = p.x2;
      input("pp-tmax").value = p.tMax;
      this.apply(true);
    });
    (document.getElementById("pp-field") as HTMLInputElement).addEventListener("change", (e) => {
      this.showField = (e.target as HTMLInputElement).checked;
      this.redraw();
    });
    (document.getElementById("pp-null") as HTMLInputElement).addEventListener("change", (e) => {
      this.showNullclines = (e.target as HTMLInputElement).checked;
      this.redraw();
    });
    (document.getElementById("pp-time") as HTMLInputElement).addEventListener("change", (e) => {
      this.showTime = (e.target as HTMLInputElement).checked;
      this.timeCanvas.parentElement?.classList.toggle("hidden", !this.showTime);
      this.redraw();
    });
    document.getElementById("pp-clear")!.addEventListener("click", () => {
      this.trajs = this.trajs.filter((t) => t.primary);
      this.redraw();
    });
    document.getElementById("pp-reset")!.addEventListener("click", () => this.apply(true));
  }

  private readBounds(): void {
    try {
      const xmin = parseNumber(input("pp-xmin").value);
      const xmax = parseNumber(input("pp-xmax").value);
      const ymin = parseNumber(input("pp-ymin").value);
      const ymax = parseNumber(input("pp-ymax").value);
      if (!(xmax > xmin) || !(ymax > ymin)) throw new Error("Bounds must increase.");
      this.plot.view = { xmin, xmax, ymin, ymax };
      this.redraw();
    } catch (err) {
      this.statusEl.textContent = err instanceof Error ? err.message : String(err);
    }
  }

  private syncBoundInputs(): void {
    const v = this.plot.view;
    input("pp-xmin").value = formatNum(v.xmin, 4);
    input("pp-xmax").value = formatNum(v.xmax, 4);
    input("pp-ymin").value = formatNum(v.ymin, 4);
    input("pp-ymax").value = formatNum(v.ymax, 4);
  }

  apply(resetView: boolean): void {
    try {
      this.fText = input("pp-f").value.trim();
      this.gText = input("pp-g").value.trim();
      const fc = compileExpr(this.fText, ["x1", "x2", "x", "y"]);
      const gc = compileExpr(this.gText, ["x1", "x2", "x", "y"]);
      this.f = (x1, x2) => fc({ x1, x2, x: x1, y: x2 });
      this.g = (x1, x2) => gc({ x1, x2, x: x1, y: x2 });
      const x10 = parseNumber(input("pp-x1").value);
      const x20 = parseNumber(input("pp-x2").value);
      this.tMax = parseNumber(input("pp-tmax").value);
      if (this.tMax <= 0) throw new Error("t max must be positive.");
      const nRand = Math.max(0, Math.round(parseNumber(input("pp-nrand").value)));
      if (resetView) {
        this.plot.view = { xmin: -3, xmax: 3, ymin: -3, ymax: 3 };
        this.syncBoundInputs();
      }
      this.trajs = [];
      const { xmin, xmax, ymin, ymax } = this.plot.view;
      for (let i = 0; i < nRand; i += 1) {
        const x1 = xmin + Math.random() * (xmax - xmin);
        const x2 = ymin + Math.random() * (ymax - ymin);
        this.trajs.push(this.integrate(x1, x2, EXTRA_COLORS[i % EXTRA_COLORS.length], false));
      }
      this.trajs.push(this.integrate(x10, x20, THEME.red, true));
      this.statusEl.textContent = `Autonomous system with IC (${formatNum(x10)}, ${formatNum(x20)}), t max = ${formatNum(this.tMax)}. Click to drop another trajectory.`;
      this.redraw();
    } catch (err) {
      this.statusEl.textContent = err instanceof Error ? err.message : String(err);
    }
  }

  private fSafe(x1: number, x2: number): number {
    try {
      return this.f ? this.f(x1, x2) : Number.NaN;
    } catch {
      return Number.NaN;
    }
  }

  private gSafe(x1: number, x2: number): number {
    try {
      return this.g ? this.g(x1, x2) : Number.NaN;
    } catch {
      return Number.NaN;
    }
  }

  private integrate(x1: number, x2: number, color: string, primary: boolean): Traj {
    const path = integrateRk4System(
      (a, b) => this.fSafe(a, b),
      (a, b) => this.gSafe(a, b),
      x1,
      x2,
      this.tMax,
    );
    return { ...path, color, primary };
  }

  private drop(x1: number, x2: number): void {
    input("pp-x1").value = formatNum(x1, 6);
    input("pp-x2").value = formatNum(x2, 6);
    this.trajs = this.trajs.filter((t) => !t.primary);
    this.trajs.push(this.integrate(x1, x2, THEME.red, true));
    this.statusEl.textContent = `Trajectory from (${formatNum(x1)}, ${formatNum(x2)}), t = 0 to ${formatNum(this.tMax)}.`;
    this.redraw();
  }

  redraw(): void {
    this.plot.resize();
    this.plot.clear();
    this.plot.title = `Phase plane of x₁' = ${this.fText},  x₂' = ${this.gText}`;
    this.plot.drawAxes();
    this.plot.clipPlot();
    if (this.showField) this.drawQuiver();
    if (this.showNullclines) this.drawNullclines();
    for (const tr of this.trajs) {
      this.plot.polyline(tr.x1, tr.x2, tr.color, tr.primary ? 2.2 : 1.45, [], tr.primary ? 1 : 0.88);
      this.drawTrajArrows(tr);
    }
    const primary = this.trajs.find((t) => t.primary);
    if (primary && primary.x1.length) this.plot.square(primary.x1[0], primary.x2[0], THEME.ic, 8);
    this.plot.unclip();
    this.plot.legend(
      [
        { color: THEME.red, label: "Selected trajectory" },
        { color: THEME.green, label: "Sample trajectories" },
        ...(this.showNullclines
          ? [
              { color: "#d19a66", label: "x₁' = 0" },
              { color: "#61afef", label: "x₂' = 0" },
            ]
          : []),
      ],
      "ur",
    );
    this.drawHover();
    this.drawTime();
  }

  private drawQuiver(): void {
    const n = 18;
    const { xmin, xmax, ymin, ymax } = this.plot.view;
    const dx = (xmax - xmin) / Math.max(n - 1, 1);
    const dy = (ymax - ymin) / Math.max(n - 1, 1);
    const spacing = Math.min(dx, dy);
    const mags: number[] = [];
    const samples: { x: number; y: number; u: number; v: number; mag: number }[] = [];
    for (let i = 0; i < n; i += 1) {
      const x = xmin + dx * i;
      for (let j = 0; j < n; j += 1) {
        const y = ymin + dy * j;
        const u = this.fSafe(x, y);
        const v = this.gSafe(x, y);
        const mag = Math.hypot(u, v);
        samples.push({ x, y, u, v, mag });
        if (Number.isFinite(mag) && mag > 1e-15) mags.push(mag);
      }
    }
    mags.sort((a, b) => a - b);
    const mag0 = mags.length ? mags[Math.floor(mags.length / 2)] : 1;
    const Lmax = 0.45 * spacing;
    const Lmin = 0.08 * spacing;
    for (const s of samples) {
      if (!Number.isFinite(s.mag) || s.mag < 1e-15) continue;
      const length = Lmin + ((Lmax - Lmin) * s.mag) / (s.mag + mag0);
      this.plot.arrow(s.x, s.y, s.x + (s.u / s.mag) * length, s.y + (s.v / s.mag) * length, THEME.quiver, 1.15);
    }
  }

  private drawNullclines(): void {
    const n = 48;
    const { xmin, xmax, ymin, ymax } = this.plot.view;
    const xs = Array.from({ length: n }, (_, i) => xmin + ((xmax - xmin) * i) / (n - 1));
    const ys = Array.from({ length: n }, (_, j) => ymin + ((ymax - ymin) * j) / (n - 1));
    const F = ys.map((y) => xs.map((x) => this.fSafe(x, y)));
    const G = ys.map((y) => xs.map((x) => this.gSafe(x, y)));
    const ctx = this.plot.ctx;
    ctx.save();
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "#d19a66";
    ctx.beginPath();
    for (const [x0, y0, x1, y1] of contourSegments(xs, ys, F, 0)) {
      ctx.moveTo(this.plot.xToPx(x0), this.plot.yToPx(y0));
      ctx.lineTo(this.plot.xToPx(x1), this.plot.yToPx(y1));
    }
    ctx.stroke();
    ctx.strokeStyle = "#61afef";
    ctx.beginPath();
    for (const [x0, y0, x1, y1] of contourSegments(xs, ys, G, 0)) {
      ctx.moveTo(this.plot.xToPx(x0), this.plot.yToPx(y0));
      ctx.lineTo(this.plot.xToPx(x1), this.plot.yToPx(y1));
    }
    ctx.stroke();
    ctx.restore();
  }

  private drawTrajArrows(tr: Traj): void {
    const n = tr.x1.length;
    if (n < 3) return;
    let total = 0;
    const s = [0];
    for (let i = 1; i < n; i += 1) {
      total += Math.hypot(tr.x1[i] - tr.x1[i - 1], tr.x2[i] - tr.x2[i - 1]);
      s.push(total);
    }
    if (total < 1e-12) return;
    const span = Math.min(this.plot.view.xmax - this.plot.view.xmin, this.plot.view.ymax - this.plot.view.ymin);
    const arrowLen = 0.055 * span;
    for (let k = 1; k <= 5; k += 1) {
      const target = (k / 5) * 0.96 * total;
      let idx = s.findIndex((v) => v >= target);
      if (idx < 1) idx = 1;
      const tx = tr.x1[idx] - tr.x1[idx - 1];
      const ty = tr.x2[idx] - tr.x2[idx - 1];
      const mag = Math.hypot(tx, ty);
      if (mag < 1e-15) continue;
      const dx = (tx / mag) * arrowLen;
      const dy = (ty / mag) * arrowLen;
      this.plot.arrow(tr.x1[idx] - 0.55 * dx, tr.x2[idx] - 0.55 * dy, tr.x1[idx] + 0.45 * dx, tr.x2[idx] + 0.45 * dy, tr.color, 1.2);
    }
  }

  private drawTime(): void {
    if (!this.showTime) return;
    const canvas = this.timeCanvas;
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const host = canvas.parentElement ?? canvas;
    const rect = host.getBoundingClientRect();
    canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    canvas.style.width = `${Math.max(1, rect.width)}px`;
    canvas.style.height = `${Math.max(1, rect.height)}px`;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = THEME.bg;
    ctx.fillRect(0, 0, rect.width, rect.height);
    const primary = this.trajs.find((t) => t.primary);
    if (!primary) return;
    const mid = rect.height / 2;
    this.strokeSeries(ctx, primary.t, primary.x1, 8, 8, rect.width - 16, mid - 16, THEME.red, "x₁(t)");
    this.strokeSeries(ctx, primary.t, primary.x2, 8, mid + 4, rect.width - 16, mid - 16, THEME.exact, "x₂(t)");
  }

  private strokeSeries(
    ctx: CanvasRenderingContext2D,
    ts: number[],
    ys: number[],
    x: number,
    y: number,
    w: number,
    h: number,
    color: string,
    label: string,
  ): void {
    const finite = ys.filter(Number.isFinite);
    let lo = finite.length ? Math.min(...finite) : -1;
    let hi = finite.length ? Math.max(...finite) : 1;
    if (lo === hi) {
      lo -= 1;
      hi += 1;
    }
    const pad = 0.08 * (hi - lo);
    lo -= pad;
    hi += pad;
    const t1 = ts[ts.length - 1] || 1;
    ctx.strokeStyle = THEME.spine;
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = THEME.fg;
    ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
    ctx.fillText(label, x + 6, y + 14);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < ts.length; i += 1) {
      if (!Number.isFinite(ys[i])) {
        started = false;
        continue;
      }
      const px = x + (ts[i] / t1) * w;
      const py = y + (1 - (ys[i] - lo) / (hi - lo)) * h;
      if (!started) {
        ctx.moveTo(px, py);
        started = true;
      } else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  private drawHover(): void {
    if (!this.hover) {
      this.hoverEl.textContent = "Hover the canvas for coordinates.";
      return;
    }
    const u = this.fSafe(this.hover.x, this.hover.y);
    const v = this.gSafe(this.hover.x, this.hover.y);
    this.hoverEl.textContent = `x₁ = ${formatNum(this.hover.x, 6)},  x₂ = ${formatNum(this.hover.y, 6)},  (x₁', x₂') = (${formatNum(u, 5)}, ${formatNum(v, 5)})`;
  }
}
