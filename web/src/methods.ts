import { compileExpr, parseNumber } from "./math/expr";
import { knownPresetExact } from "./math/exact";
import {
  integrateMethod,
  integrateRk4Scalar,
  interpolateMesh,
  maxAbsError,
  METHODS,
  type MethodId,
} from "./math/solvers";
import { bindPlotInteraction, input, select } from "./interact";
import { METHOD_PRESETS } from "./presets";
import { formatNum, PlotCanvas, THEME } from "./plot/canvas";

export class MethodsTab {
  private plot: PlotCanvas;
  private statusEl: HTMLElement;
  private hoverEl: HTMLElement;
  private summaryEl: HTMLElement;
  private hover: { x: number; y: number } | null = null;
  private f: ((t: number, y: number) => number) | null = null;
  private expr = "t + y";

  constructor(canvas: HTMLCanvasElement, statusEl: HTMLElement, hoverEl: HTMLElement, summaryEl: HTMLElement) {
    this.plot = new PlotCanvas(canvas, { xmin: -0.1, xmax: 1.1, ymin: 0, ymax: 4 });
    this.plot.xlabel = "t";
    this.plot.ylabel = "y";
    this.statusEl = statusEl;
    this.hoverEl = hoverEl;
    this.summaryEl = summaryEl;
    this.fillPresets();
    this.bindControls();
    bindPlotInteraction(this.plot, {
      onClick: (t) => {
        input("sm-query").value = formatNum(t, 6);
        this.apply(false);
      },
      onHover: (x, y) => {
        this.hover = x === null || y === null ? null : { x, y };
        this.drawHover();
      },
      onViewChange: () => this.redrawCached(),
    });
  }

  private cache: {
    meshes: { id: MethodId; t: number[]; y: number[]; color: string; name: string }[];
    refT: number[];
    refY: number[];
    exactT: number[];
    exactY: number[];
    t0: number;
    y0: number;
  } | null = null;

  start(): void {
    this.apply(true);
  }

  resize(): void {
    this.plot.resize();
    this.redrawCached();
  }

  private fillPresets(): void {
    select("sm-preset").innerHTML = METHOD_PRESETS.map((p) => `<option value="${p.id}">${p.label}</option>`).join("");
    const box = document.getElementById("sm-methods")!;
    box.innerHTML = METHODS.map(
      (m) =>
        `<label class="chip"><input type="checkbox" data-method="${m.id}" checked /><span style="color:${m.color}">${m.name}</span></label>`,
    ).join("");
  }

  private selectedMethods(): MethodId[] {
    return METHODS.map((m) => m.id).filter((id) => {
      const el = document.querySelector(`#sm-methods input[data-method="${id}"]`) as HTMLInputElement | null;
      return !!el?.checked;
    });
  }

  private bindControls(): void {
    const live = () => this.apply(false);
    input("sm-f").addEventListener("input", live);
    input("sm-t0").addEventListener("change", live);
    input("sm-y0").addEventListener("change", live);
    input("sm-tend").addEventListener("change", live);
    input("sm-h").addEventListener("input", () => {
      input("sm-h-val").textContent = Number(input("sm-h").value).toFixed(3);
      this.apply(false);
    });
    input("sm-query").addEventListener("change", live);
    document.getElementById("sm-methods")!.addEventListener("change", live);
    (document.getElementById("sm-ref") as HTMLInputElement).addEventListener("change", live);
    select("sm-preset").addEventListener("change", () => {
      const p = METHOD_PRESETS.find((x) => x.id === select("sm-preset").value);
      if (!p) return;
      input("sm-f").value = p.f;
      input("sm-t0").value = p.t0;
      input("sm-y0").value = p.y0;
      input("sm-tend").value = p.tEnd;
      this.apply(true);
    });
    document.getElementById("sm-reset")!.addEventListener("click", () => this.apply(true));
  }

  apply(resetView: boolean): void {
    try {
      this.expr = input("sm-f").value.trim();
      const compiled = compileExpr(this.expr, ["t", "y"]);
      this.f = (t, y) => compiled({ t, y });
      const t0 = parseNumber(input("sm-t0").value);
      const y0 = parseNumber(input("sm-y0").value);
      const tEnd = parseNumber(input("sm-tend").value);
      const hAbs = parseNumber(input("sm-h").value);
      if (hAbs <= 0) throw new Error("Step size h must be positive.");
      if (Math.abs(tEnd - t0) < 1e-15) throw new Error("Interval must have nonzero length.");
      const h = tEnd >= t0 ? hAbs : -hAbs;
      const n = Math.max(1, Math.round(Math.abs(tEnd - t0) / hAbs));
      if (n > 20000) throw new Error("Too many steps; increase h or shorten the interval.");
      const methods = this.selectedMethods();
      if (!methods.length) throw new Error("Select at least one method.");
      const f = (t: number, y: number) => {
        try {
          return this.f ? this.f(t, y) : Number.NaN;
        } catch {
          return Number.NaN;
        }
      };
      const meshes = methods.map((id) => {
        const mesh = integrateMethod(id, f, t0, y0, h, n);
        const info = METHODS.find((m) => m.id === id)!;
        return { id, t: mesh.t, y: mesh.y, color: info.color, name: info.name };
      });
      const refN = Math.min(8000, Math.max(400, n * 20));
      const ref = integrateRk4Scalar(f, t0, y0, t0 + n * h, refN, 1e9);
      const exact = knownPresetExact(this.expr, t0, y0);
      const exactT: number[] = [];
      const exactY: number[] = [];
      if (exact) {
        for (let i = 0; i <= 500; i += 1) {
          const t = t0 + ((t0 + n * h - t0) * i) / 500;
          exactT.push(t);
          exactY.push(exact.eval(t));
        }
      }
      this.cache = { meshes, refT: ref.t, refY: ref.y, exactT, exactY, t0, y0 };
      if (resetView) this.fitView();
      this.writeSummary(t0, y0, h, n, exact?.formula ?? null);
      this.statusEl.textContent = exact
        ? `Exact solution: ${exact.formula}. Multi-step methods start with RK4 for the missing history values.`
        : "No closed-form solution found; errors are measured against a high-resolution RK4 reference.";
      this.redrawCached();
    } catch (err) {
      this.statusEl.textContent = err instanceof Error ? err.message : String(err);
    }
  }

  private fitView(): void {
    if (!this.cache) return;
    const ts: number[] = [];
    const ys: number[] = [];
    for (const m of this.cache.meshes) {
      ts.push(...m.t.filter(Number.isFinite));
      ys.push(...m.y.filter(Number.isFinite));
    }
    ys.push(...this.cache.refY.filter(Number.isFinite));
    ys.push(...this.cache.exactY.filter(Number.isFinite));
    let tmin = Math.min(...ts);
    let tmax = Math.max(...ts);
    let ymin = Math.min(...ys);
    let ymax = Math.max(...ys);
    if (!Number.isFinite(tmin) || !Number.isFinite(tmax)) {
      tmin = 0;
      tmax = 1;
    }
    if (!Number.isFinite(ymin) || !Number.isFinite(ymax)) {
      ymin = -1;
      ymax = 1;
    }
    if (Math.abs(tmax - tmin) < 1e-12) {
      tmin -= 0.5;
      tmax += 0.5;
    }
    if (Math.abs(ymax - ymin) < 1e-12) {
      ymin -= 1;
      ymax += 1;
    }
    const padT = 0.08 * (tmax - tmin);
    const padY = 0.12 * (ymax - ymin);
    this.plot.view = { xmin: tmin - padT, xmax: tmax + padT, ymin: ymin - padY, ymax: ymax + padY };
  }

  private writeSummary(t0: number, y0: number, h: number, n: number, exactFormula: string | null): void {
    if (!this.cache) return;
    const queryText = input("sm-query").value.trim();
    let queryRows = "";
    if (queryText) {
      const times = queryText.split(/[,\s;]+/).filter(Boolean).map((s) => parseNumber(s));
      queryRows = times
        .map((tq) => {
          const cells = this.cache!.meshes
            .map((m) => `${m.name.split(" ")[0]} ${formatNum(interpolateMesh({ t: m.t, y: m.y }, tq), 7)}`)
            .join(" · ");
          return `<div class="query-line">t = ${formatNum(tq, 6)} · ${cells}</div>`;
        })
        .join("");
    }
    const rows = this.cache.meshes
      .map((m) => {
        const yEnd = m.y[m.y.length - 1];
        const tEnd = m.t[m.t.length - 1];
        let err = Number.NaN;
        if (this.cache!.exactT.length) {
          const exact = knownPresetExact(this.expr, t0, y0);
          if (exact) err = maxAbsError({ t: m.t, y: m.y }, exact.eval);
        } else {
          err = maxAbsError({ t: m.t, y: m.y }, (t) => interpolateMesh({ t: this.cache!.refT, y: this.cache!.refY }, t));
        }
        return `<div class="method-card"><div class="method-name" style="color:${m.color}">${m.name}</div><div>n = ${m.t.length - 1} · h = ${formatNum(h, 5)}</div><div>t = ${formatNum(tEnd, 6)} · y = ${formatNum(yEnd, 8)}</div><div>max |error| = ${formatNum(err, 4)}</div></div>`;
      })
      .join("");
    this.summaryEl.innerHTML = `
      <div class="summary-head">Step summary</div>
      <div class="muted">(t₀, y₀) = (${formatNum(t0)}, ${formatNum(y0)}) · h = ${formatNum(h)} · n = ${n}</div>
      <div class="method-cards">${rows}</div>
      ${exactFormula ? `<div class="muted">${exactFormula}</div>` : `<div class="muted">Reference: RK4 with a much smaller step.</div>`}
      ${queryRows ? `<div class="query-readout">${queryRows}</div>` : ""}
    `;
  }

  private redrawCached(): void {
    this.plot.resize();
    this.plot.clear();
    this.plot.title = `Step methods for y' = ${this.expr}`;
    this.plot.drawAxes();
    if (!this.cache) return;
    this.plot.clipPlot();
    const showRef = (document.getElementById("sm-ref") as HTMLInputElement).checked;
    if (this.cache.exactT.length) {
      this.plot.polyline(this.cache.exactT, this.cache.exactY, THEME.exact, 2, [6, 4]);
    } else if (showRef) {
      this.plot.polyline(this.cache.refT, this.cache.refY, THEME.exact, 2, [6, 4]);
    }
    for (const m of this.cache.meshes) {
      this.plot.polyline(m.t, m.y, m.color, 2.1);
      if (m.t.length <= 80) this.plot.markers(m.t, m.y, m.color, 3);
    }
    this.plot.square(this.cache.t0, this.cache.y0, THEME.ic, 8);
    this.plot.unclip();
    const legend: { color: string; label: string; dash?: boolean }[] = this.cache.meshes.map((m) => ({
      color: m.color,
      label: m.name,
    }));
    if (this.cache.exactT.length) legend.push({ color: THEME.exact, label: "Exact solution", dash: true });
    else if (showRef) legend.push({ color: THEME.exact, label: "RK4 reference", dash: true });
    this.plot.legend(legend, "ul");
    this.drawHover();
  }

  private drawHover(): void {
    if (!this.hover) {
      this.hoverEl.textContent = "Hover the canvas for coordinates. Click to query a t value.";
      return;
    }
    this.hoverEl.textContent = `t = ${formatNum(this.hover.x, 6)},  y = ${formatNum(this.hover.y, 6)}`;
  }
}
