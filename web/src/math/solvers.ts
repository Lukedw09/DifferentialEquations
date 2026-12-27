/** Numerical IVP solvers ported from the Python method modules. */

export type ScalarF = (t: number, y: number) => number;
export type VectorF = (t: number, y: number[]) => number[];

export type MethodId = "ie" | "rk4" | "ab4" | "am4" | "bdf4";

export interface MethodInfo {
  id: MethodId;
  name: string;
  short: string;
  order: number;
  color: string;
  historyNeeded: number;
}

export const METHODS: MethodInfo[] = [
  { id: "ie", name: "Improved Euler", short: "IE", order: 2, color: "#e5c07b", historyNeeded: 1 },
  { id: "rk4", name: "RK4", short: "RK4", order: 4, color: "#1f77b4", historyNeeded: 1 },
  { id: "ab4", name: "Adams–Bashforth 4", short: "AB4", order: 4, color: "#c678dd", historyNeeded: 4 },
  { id: "am4", name: "Adams–Moulton 4", short: "AM4", order: 4, color: "#56b6c2", historyNeeded: 3 },
  { id: "bdf4", name: "BDF4", short: "BDF4", order: 4, color: "#e06c75", historyNeeded: 4 },
];

export function methodById(id: MethodId): MethodInfo {
  const m = METHODS.find((x) => x.id === id);
  if (!m) throw new Error(`Unknown method ${id}`);
  return m;
}

function finite(x: number): number {
  return Number.isFinite(x) ? x : Number.NaN;
}

export function improvedEulerStep(f: ScalarF, t: number, y: number, h: number): number {
  const k1 = f(t, y);
  const k2 = f(t + h, y + h * k1);
  return y + (h / 2) * (k1 + k2);
}

export function rk4Step(f: ScalarF, t: number, y: number, h: number): number {
  const k1 = f(t, y);
  const k2 = f(t + h / 2, y + (h / 2) * k1);
  const k3 = f(t + h / 2, y + (h / 2) * k2);
  const k4 = f(t + h, y + h * k3);
  return y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
}

export function rk4StepVec(f: VectorF, t: number, y: number[], h: number): number[] {
  const k1 = f(t, y);
  const y2 = y.map((yi, i) => yi + (h / 2) * k1[i]);
  const k2 = f(t + h / 2, y2);
  const y3 = y.map((yi, i) => yi + (h / 2) * k2[i]);
  const k3 = f(t + h / 2, y3);
  const y4 = y.map((yi, i) => yi + h * k3[i]);
  const k4 = f(t + h, y4);
  return y.map((yi, i) => yi + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
}

export function newtonScalar(
  g: (y: number) => number,
  y0: number,
  tol = 1e-12,
  maxiter = 50,
): number {
  let y = y0;
  for (let i = 0; i < maxiter; i += 1) {
    const gy = g(y);
    if (!Number.isFinite(gy)) return Number.NaN;
    if (Math.abs(gy) < tol) return y;
    const eps = 1e-8 * (1 + Math.abs(y));
    const gyp = g(y + eps);
    if (!Number.isFinite(gyp)) return Number.NaN;
    const deriv = (gyp - gy) / eps;
    if (Math.abs(deriv) < 1e-16) return Number.NaN;
    const yNew = y - gy / deriv;
    if (!Number.isFinite(yNew)) return Number.NaN;
    if (Math.abs(yNew - y) <= tol * (1 + Math.abs(yNew))) return yNew;
    y = yNew;
  }
  return y;
}

export function adamsBashforth4Step(
  f: ScalarF,
  tHist: number[],
  yHist: number[],
  h: number,
): number {
  const fNm3 = f(tHist[0], yHist[0]);
  const fNm2 = f(tHist[1], yHist[1]);
  const fNm1 = f(tHist[2], yHist[2]);
  const fN = f(tHist[3], yHist[3]);
  const yN = yHist[3];
  return yN + (h / 24) * (55 * fN - 59 * fNm1 + 37 * fNm2 - 9 * fNm3);
}

export function adamsMoulton4Step(
  f: ScalarF,
  tHist: number[],
  yHist: number[],
  h: number,
): number {
  const tNm2 = tHist[0];
  const tNm1 = tHist[1];
  const tN = tHist[2];
  const yNm2 = yHist[0];
  const yNm1 = yHist[1];
  const yN = yHist[2];
  const fNm2 = f(tNm2, yNm2);
  const fNm1 = f(tNm1, yNm1);
  const fN = f(tN, yN);
  const tNp1 = tN + h;
  const known = 19 * fN - 5 * fNm1 + fNm2;
  const yPred = yN + (h / 12) * (23 * fN - 16 * fNm1 + 5 * fNm2);
  const residual = (yNp1: number) => yNp1 - yN - (h / 24) * (9 * f(tNp1, yNp1) + known);
  return newtonScalar(residual, yPred);
}

export function bdf4Step(f: ScalarF, tHist: number[], yHist: number[], h: number): number {
  const yNm3 = yHist[0];
  const yNm2 = yHist[1];
  const yNm1 = yHist[2];
  const yN = yHist[3];
  const tN = tHist[3];
  const tNp1 = tN + h;
  const known = (48 * yN - 36 * yNm1 + 16 * yNm2 - 3 * yNm3) / 25;
  const yPred = yN + h * f(tN, yN);
  const residual = (yNp1: number) => yNp1 - known - ((12 * h) / 25) * f(tNp1, yNp1);
  return newtonScalar(residual, yPred);
}

export interface Mesh {
  t: number[];
  y: number[];
}

function safeRk4(f: ScalarF, t: number, y: number, h: number): number {
  try {
    return finite(rk4Step(f, t, y, h));
  } catch {
    return Number.NaN;
  }
}

export function integrateMethod(
  method: MethodId,
  f: ScalarF,
  t0: number,
  y0: number,
  h: number,
  n: number,
): Mesh {
  const info = methodById(method);
  const t: number[] = [t0];
  const y: number[] = [y0];
  let ti = t0;
  let yi = y0;
  if (n < 1) return { t, y };

  const nStart = info.historyNeeded <= 1 ? 0 : Math.min(info.historyNeeded - 1, n);
  for (let i = 1; i <= nStart; i += 1) {
    yi = safeRk4(f, ti, yi, h);
    ti = t0 + i * h;
    t.push(ti);
    y.push(yi);
    if (!Number.isFinite(yi)) return { t, y };
  }

  for (let i = nStart + 1; i <= n; i += 1) {
    try {
      if (method === "ie") yi = finite(improvedEulerStep(f, ti, yi, h));
      else if (method === "rk4") yi = finite(rk4Step(f, ti, yi, h));
      else if (method === "ab4") {
        yi = finite(adamsBashforth4Step(f, t.slice(-4), y.slice(-4), h));
      } else if (method === "am4") {
        yi = finite(adamsMoulton4Step(f, t.slice(-3), y.slice(-3), h));
      } else {
        yi = finite(bdf4Step(f, t.slice(-4), y.slice(-4), h));
      }
    } catch {
      yi = Number.NaN;
    }
    ti = t0 + i * h;
    t.push(ti);
    y.push(yi);
    if (!Number.isFinite(yi)) break;
  }
  return { t, y };
}

export function integrateRk4Scalar(
  f: ScalarF,
  t0: number,
  y0: number,
  tEnd: number,
  nSteps: number,
  slopeLimit = 1e6,
): Mesh {
  const t: number[] = [t0];
  const y: number[] = [y0];
  if (Math.abs(tEnd - t0) < 1e-15) return { t, y };
  const h = (tEnd - t0) / nSteps;
  let ti = t0;
  let yi = y0;
  for (let i = 0; i < nSteps; i += 1) {
    const k1 = f(ti, yi);
    if (!Number.isFinite(k1) || Math.abs(k1) > slopeLimit) break;
    const next = rk4Step(f, ti, yi, h);
    if (!Number.isFinite(next)) break;
    ti += h;
    yi = next;
    t.push(ti);
    y.push(yi);
  }
  return { t, y };
}

const STATE_LIMIT = 1e12;

export function integrateRk4System(
  f: (x1: number, x2: number) => number,
  g: (x1: number, x2: number) => number,
  x10: number,
  x20: number,
  tMax: number,
): { t: number[]; x1: number[]; x2: number[] } {
  const nSteps = Math.min(800, Math.max(200, Math.round(tMax * 25)));
  const h = tMax / nSteps;
  const rhs: VectorF = (_t, y) => [f(y[0], y[1]), g(y[0], y[1])];
  const t = [0];
  const x1 = [x10];
  const x2 = [x20];
  let ti = 0;
  let y = [x10, x20];
  const ok = (state: number[], k?: number[]) => {
    if (!state.every(Number.isFinite)) return false;
    if (Math.max(...state.map(Math.abs)) > STATE_LIMIT) return false;
    if (k) {
      if (!k.every(Number.isFinite)) return false;
      if (Math.max(...k.map(Math.abs)) > STATE_LIMIT) return false;
    }
    return true;
  };
  for (let i = 0; i < nSteps; i += 1) {
    const k = rhs(ti, y);
    if (!ok(y, k)) break;
    let yNew: number[];
    try {
      yNew = rk4StepVec(rhs, ti, y, h);
    } catch {
      break;
    }
    ti += h;
    t.push(ti);
    x1.push(yNew[0]);
    x2.push(yNew[1]);
    if (!ok(yNew)) break;
    y = yNew;
  }
  return { t, x1, x2 };
}

export function maxAbsError(mesh: Mesh, exact: (t: number) => number): number {
  let m = 0;
  for (let i = 0; i < mesh.t.length; i += 1) {
    const ye = exact(mesh.t[i]);
    const ya = mesh.y[i];
    if (!Number.isFinite(ye) || !Number.isFinite(ya)) continue;
    m = Math.max(m, Math.abs(ye - ya));
  }
  return m;
}

export function interpolateMesh(mesh: Mesh, tq: number): number {
  const { t, y } = mesh;
  if (t.length === 0) return Number.NaN;
  if (tq <= t[0]) return y[0];
  if (tq >= t[t.length - 1]) return y[y.length - 1];
  let lo = 0;
  let hi = t.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (t[mid] <= tq) lo = mid;
    else hi = mid;
  }
  const span = t[hi] - t[lo];
  if (Math.abs(span) < 1e-15) return y[lo];
  const a = (tq - t[lo]) / span;
  return y[lo] + a * (y[hi] - y[lo]);
}
