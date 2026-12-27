export interface DirectionPreset {
  id: string;
  label: string;
  f: string;
  a: string;
}

export interface PhasePreset {
  id: string;
  label: string;
  f: string;
  g: string;
  x1: string;
  x2: string;
  tMax: string;
}

export interface MethodPreset {
  id: string;
  label: string;
  f: string;
  t0: string;
  y0: string;
  tEnd: string;
}

/** Defaults taken from the desktop viewers, plus classic textbook systems. */
export const DIRECTION_PRESETS: DirectionPreset[] = [
  { id: "linear", label: "t + y  (repo default)", f: "t + y", a: "1" },
  { id: "exp", label: "Exponential growth  y", f: "y", a: "1" },
  { id: "decay", label: "Exponential decay  −y", f: "-y", a: "1" },
  { id: "logistic", label: "Logistic  y(1 − y)", f: "y*(1-y)", a: "0.2" },
  { id: "forced", label: "Forced decay  cos(t) − y", f: "cos(t) - y", a: "0" },
  { id: "sep", label: "Separable  t y", f: "t*y", a: "1" },
];

export const PHASE_PRESETS: PhasePreset[] = [
  {
    id: "osc",
    label: "Harmonic oscillator  (repo default)",
    f: "x2",
    g: "-x1",
    x1: "1",
    x2: "0",
    tMax: "20",
  },
  {
    id: "vdp",
    label: "Van der Pol  μ = 1",
    f: "x2",
    g: "(1 - x1^2)*x2 - x1",
    x1: "0.5",
    x2: "0",
    tMax: "20",
  },
  {
    id: "damped",
    label: "Damped oscillator",
    f: "x2",
    g: "-x1 - 0.3*x2",
    x1: "1.5",
    x2: "0",
    tMax: "20",
  },
  {
    id: "saddle",
    label: "Saddle  x1' = x1, x2' = −x2",
    f: "x1",
    g: "-x2",
    x1: "0.4",
    x2: "0.4",
    tMax: "8",
  },
  {
    id: "lotka",
    label: "Lotka–Volterra",
    f: "x1*(1.1 - 0.4*x2)",
    g: "x2*(0.4*x1 - 0.9)",
    x1: "1.2",
    x2: "1.2",
    tMax: "20",
  },
  {
    id: "pendulum",
    label: "Pendulum  x2' = −sin(x1)",
    f: "x2",
    g: "-sin(x1)",
    x1: "0.2",
    x2: "0",
    tMax: "20",
  },
];

export const METHOD_PRESETS: MethodPreset[] = [
  { id: "linear", label: "t + y  (repo default)", f: "t + y", t0: "0", y0: "1", tEnd: "1" },
  { id: "exp", label: "y' = y", f: "y", t0: "0", y0: "1", tEnd: "2" },
  { id: "decay", label: "y' = −2y", f: "-2*y", t0: "0", y0: "1", tEnd: "2" },
  { id: "cos", label: "y' = cos(t)", f: "cos(t)", t0: "0", y0: "0", tEnd: "6.28" },
  { id: "logistic", label: "Logistic", f: "y*(1-y)", t0: "0", y0: "0.2", tEnd: "6" },
];
