export const THEME = {
  bg: "#1e1e1e",
  fg: "#d4d4d4",
  axesBg: "#1e1e1e",
  entry: "#2d2d2d",
  button: "#3c3c3c",
  hover: "#4a4a4a",
  select: "#264f78",
  spine: "#6e6e6e",
  grid: "#5a5a5a",
  accent: "#3a7ebf",
  quiver: "#8cb0d4",
  query: "#f0f0f0",
  rk4: "#1f77b4",
  exact: "#ff7f0e",
  ic: "#2ca02c",
  green: "#2ca02c",
  red: "#d62728",
  particle: "#d35400",
};

export interface View {
  xmin: number;
  xmax: number;
  ymin: number;
  ymax: number;
}

export interface PlotBox {
  left: number;
  top: number;
  width: number;
  height: number;
}

export function niceTicks(min: number, max: number, target = 6): number[] {
  const span = max - min;
  if (!Number.isFinite(span) || span <= 0) return [min];
  const raw = span / Math.max(target, 1);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  let step = mag;
  if (norm >= 7.5) step = 10 * mag;
  else if (norm >= 3.5) step = 5 * mag;
  else if (norm >= 1.5) step = 2 * mag;
  const start = Math.ceil(min / step) * step;
  const ticks: number[] = [];
  for (let v = start; v <= max + step * 1e-9; v += step) {
    ticks.push(Math.abs(v) < step * 1e-10 ? 0 : v);
  }
  return ticks;
}

export function formatTick(v: number): string {
  if (!Number.isFinite(v)) return "";
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e4 || a < 1e-3)) return v.toExponential(1);
  const s = v.toFixed(4).replace(/\.?0+$/, "");
  return s === "-0" ? "0" : s;
}

export function formatNum(v: number, digits = 5): string {
  if (!Number.isFinite(v)) return "undefined";
  return Number(v.toPrecision(digits)).toString();
}

export class PlotCanvas {
  readonly canvas: HTMLCanvasElement;
  readonly ctx: CanvasRenderingContext2D;
  view: View;
  equalAspect = false;
  xlabel = "t";
  ylabel = "y";
  title = "";
  pad = { l: 56, r: 18, t: 32, b: 42 };

  constructor(canvas: HTMLCanvasElement, view: View) {
    this.canvas = canvas;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas 2D is unavailable.");
    this.ctx = ctx;
    this.view = { ...view };
  }

  resize(): void {
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const host = this.canvas.parentElement ?? this.canvas;
    const rect = host.getBoundingClientRect();
    const cssW = Math.max(1, rect.width);
    const cssH = Math.max(1, rect.height);
    const w = Math.max(1, Math.floor(cssW * dpr));
    const h = Math.max(1, Math.floor(cssH * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.canvas.style.width = `${cssW}px`;
    this.canvas.style.height = `${cssH}px`;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  cssSize(): { w: number; h: number } {
    const host = this.canvas.parentElement ?? this.canvas;
    const rect = host.getBoundingClientRect();
    return { w: Math.max(1, rect.width), h: Math.max(1, rect.height) };
  }

  box(): PlotBox {
    const { w, h } = this.cssSize();
    let left = this.pad.l;
    let top = this.pad.t;
    let width = Math.max(10, w - this.pad.l - this.pad.r);
    let height = Math.max(10, h - this.pad.t - this.pad.b);
    if (this.equalAspect) {
      const { xmin, xmax, ymin, ymax } = this.view;
      const dx = xmax - xmin;
      const dy = ymax - ymin;
      if (dx > 0 && dy > 0) {
        const dataAspect = dx / dy;
        const boxAspect = width / height;
        if (boxAspect > dataAspect) {
          const newW = height * dataAspect;
          left += (width - newW) / 2;
          width = newW;
        } else {
          const newH = width / dataAspect;
          top += (height - newH) / 2;
          height = newH;
        }
      }
    }
    return { left, top, width, height };
  }

  xToPx(x: number): number {
    const b = this.box();
    return b.left + ((x - this.view.xmin) / (this.view.xmax - this.view.xmin)) * b.width;
  }

  yToPx(y: number): number {
    const b = this.box();
    return b.top + (1 - (y - this.view.ymin) / (this.view.ymax - this.view.ymin)) * b.height;
  }

  pxToX(px: number): number {
    const b = this.box();
    return this.view.xmin + ((px - b.left) / b.width) * (this.view.xmax - this.view.xmin);
  }

  pxToY(py: number): number {
    const b = this.box();
    return this.view.ymin + (1 - (py - b.top) / b.height) * (this.view.ymax - this.view.ymin);
  }

  eventToData(ev: PointerEvent | MouseEvent | WheelEvent): { x: number; y: number } | null {
    const rect = this.canvas.getBoundingClientRect();
    const px = ev.clientX - rect.left;
    const py = ev.clientY - rect.top;
    const b = this.box();
    if (px < b.left || px > b.left + b.width || py < b.top || py > b.top + b.height) return null;
    return { x: this.pxToX(px), y: this.pxToY(py) };
  }

  clear(): void {
    const { w, h } = this.cssSize();
    this.ctx.clearRect(0, 0, w, h);
    this.ctx.fillStyle = THEME.bg;
    this.ctx.fillRect(0, 0, w, h);
  }

  clipPlot(): void {
    const b = this.box();
    this.ctx.save();
    this.ctx.beginPath();
    this.ctx.rect(b.left, b.top, b.width, b.height);
    this.ctx.clip();
  }

  unclip(): void {
    this.ctx.restore();
  }

  drawAxes(): void {
    const b = this.box();
    const ctx = this.ctx;
    ctx.fillStyle = THEME.axesBg;
    ctx.fillRect(b.left, b.top, b.width, b.height);

    const xt = niceTicks(this.view.xmin, this.view.xmax, Math.max(4, Math.round(b.width / 90)));
    const yt = niceTicks(this.view.ymin, this.view.ymax, Math.max(4, Math.round(b.height / 70)));

    ctx.strokeStyle = THEME.grid;
    ctx.globalAlpha = 0.28;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const x of xt) {
      const px = this.xToPx(x);
      ctx.moveTo(px, b.top);
      ctx.lineTo(px, b.top + b.height);
    }
    for (const y of yt) {
      const py = this.yToPx(y);
      ctx.moveTo(b.left, py);
      ctx.lineTo(b.left + b.width, py);
    }
    ctx.stroke();
    ctx.globalAlpha = 1;

    ctx.strokeStyle = THEME.spine;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(b.left, b.top, b.width, b.height);

    ctx.fillStyle = THEME.fg;
    ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const x of xt) {
      ctx.fillText(formatTick(x), this.xToPx(x), b.top + b.height + 8);
    }
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const y of yt) {
      ctx.fillText(formatTick(y), b.left - 8, this.yToPx(y));
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.font = "13px ui-sans-serif, system-ui, sans-serif";
    ctx.fillText(this.xlabel, b.left + b.width / 2, this.cssSize().h - 6);

    ctx.save();
    ctx.translate(14, b.top + b.height / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(this.ylabel, 0, 0);
    ctx.restore();

    if (this.title) {
      ctx.fillStyle = THEME.fg;
      ctx.font = "13px ui-sans-serif, system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(this.title, b.left, 8);
    }
  }

  polyline(
    xs: number[],
    ys: number[],
    color: string,
    width = 2,
    dash: number[] = [],
    alpha = 1,
  ): void {
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.globalAlpha = alpha;
    ctx.setLineDash(dash);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    let started = false;
    const yLo = this.view.ymin - 4 * (this.view.ymax - this.view.ymin);
    const yHi = this.view.ymax + 4 * (this.view.ymax - this.view.ymin);
    for (let i = 0; i < xs.length; i += 1) {
      const x = xs[i];
      const y = ys[i];
      if (!Number.isFinite(x) || !Number.isFinite(y) || y < yLo || y > yHi) {
        started = false;
        continue;
      }
      const px = this.xToPx(x);
      const py = this.yToPx(y);
      if (!started) {
        ctx.moveTo(px, py);
        started = true;
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  markers(xs: number[], ys: number[], color: string, r = 3.2): void {
    const ctx = this.ctx;
    ctx.fillStyle = color;
    for (let i = 0; i < xs.length; i += 1) {
      if (!Number.isFinite(xs[i]) || !Number.isFinite(ys[i])) continue;
      ctx.beginPath();
      ctx.arc(this.xToPx(xs[i]), this.yToPx(ys[i]), r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  square(x: number, y: number, color: string, s = 7): void {
    const px = this.xToPx(x);
    const py = this.yToPx(y);
    this.ctx.fillStyle = color;
    this.ctx.fillRect(px - s / 2, py - s / 2, s, s);
  }

  ring(x: number, y: number, color: string, r = 7): void {
    this.ctx.beginPath();
    this.ctx.strokeStyle = color;
    this.ctx.lineWidth = 1.8;
    this.ctx.arc(this.xToPx(x), this.yToPx(y), r, 0, Math.PI * 2);
    this.ctx.stroke();
  }

  arrow(x0: number, y0: number, x1: number, y1: number, color: string, width = 1.4): void {
    const ctx = this.ctx;
    const px0 = this.xToPx(x0);
    const py0 = this.yToPx(y0);
    const px1 = this.xToPx(x1);
    const py1 = this.yToPx(y1);
    const dx = px1 - px0;
    const dy = py1 - py0;
    const mag = Math.hypot(dx, dy);
    if (mag < 0.6) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(px0, py0);
    ctx.lineTo(px1, py1);
    ctx.stroke();
    const ux = dx / mag;
    const uy = dy / mag;
    const ah = Math.min(8, mag * 0.45);
    ctx.beginPath();
    ctx.moveTo(px1, py1);
    ctx.lineTo(px1 - ah * ux + 0.45 * ah * uy, py1 - ah * uy - 0.45 * ah * ux);
    ctx.lineTo(px1 - ah * ux - 0.45 * ah * uy, py1 - ah * uy + 0.45 * ah * ux);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  legend(items: { color: string; label: string; dash?: boolean }[], loc: "ur" | "ul" = "ur"): void {
    if (!items.length) return;
    const ctx = this.ctx;
    const b = this.box();
    ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
    const pad = 8;
    const row = 16;
    let maxW = 0;
    for (const it of items) maxW = Math.max(maxW, ctx.measureText(it.label).width);
    const w = maxW + 36;
    const h = items.length * row + pad;
    const x = loc === "ur" ? b.left + b.width - w - 8 : b.left + 8;
    const y = b.top + 8;
    ctx.fillStyle = "rgba(45,45,45,0.92)";
    ctx.strokeStyle = THEME.spine;
    ctx.lineWidth = 1;
    ctx.fillRect(x, y, w, h);
    ctx.strokeRect(x, y, w, h);
    items.forEach((it, i) => {
      const yy = y + pad / 2 + i * row + 8;
      ctx.strokeStyle = it.color;
      ctx.lineWidth = 2;
      ctx.setLineDash(it.dash ? [5, 4] : []);
      ctx.beginPath();
      ctx.moveTo(x + 8, yy);
      ctx.lineTo(x + 24, yy);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = THEME.fg;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(it.label, x + 28, yy);
    });
  }

  zoomAt(x: number, y: number, scale: number): void {
    const { xmin, xmax, ymin, ymax } = this.view;
    this.view = {
      xmin: x - (x - xmin) * scale,
      xmax: x + (xmax - x) * scale,
      ymin: y - (y - ymin) * scale,
      ymax: y + (ymax - y) * scale,
    };
  }

  panPx(dx: number, dy: number): void {
    const b = this.box();
    const sx = ((this.view.xmax - this.view.xmin) / b.width) * dx;
    const sy = ((this.view.ymax - this.view.ymin) / b.height) * dy;
    this.view.xmin -= sx;
    this.view.xmax -= sx;
    this.view.ymin += sy;
    this.view.ymax += sy;
  }
}

export function contourSegments(
  xs: number[],
  ys: number[],
  field: number[][],
  level = 0,
): Array<[number, number, number, number]> {
  const segs: Array<[number, number, number, number]> = [];
  const ny = ys.length;
  const nx = xs.length;
  const interp = (a: number, b: number, va: number, vb: number) => {
    const d = vb - va;
    if (Math.abs(d) < 1e-15) return a;
    return a + ((level - va) / d) * (b - a);
  };
  for (let j = 0; j < ny - 1; j += 1) {
    for (let i = 0; i < nx - 1; i += 1) {
      const v00 = field[j][i] - level;
      const v10 = field[j][i + 1] - level;
      const v11 = field[j + 1][i + 1] - level;
      const v01 = field[j + 1][i] - level;
      const pts: Array<[number, number]> = [];
      const edge = (va: number, vb: number, xa: number, ya: number, xb: number, yb: number) => {
        if ((va < 0 && vb >= 0) || (va >= 0 && vb < 0) || va === 0) {
          pts.push([interp(xa, xb, va, vb), interp(ya, yb, va, vb)]);
        }
      };
      edge(v00, v10, xs[i], ys[j], xs[i + 1], ys[j]);
      edge(v10, v11, xs[i + 1], ys[j], xs[i + 1], ys[j + 1]);
      edge(v11, v01, xs[i + 1], ys[j + 1], xs[i], ys[j + 1]);
      edge(v01, v00, xs[i], ys[j + 1], xs[i], ys[j]);
      if (pts.length >= 2) segs.push([pts[0][0], pts[0][1], pts[1][0], pts[1][1]]);
    }
  }
  return segs;
}
