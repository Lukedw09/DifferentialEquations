/** Lightweight closed-form helpers for common first-order IVPs. */

import { dependsOn, evalExpr, parseExpression, type Expr } from "./expr";

export interface ExactSolution {
  formula: string;
  eval: (t: number) => number;
}

function isConstExpr(expr: Expr, vars: Record<string, number>): number | null {
  try {
    const v = evalExpr(expr, vars);
    return Number.isFinite(v) ? v : null;
  } catch {
    return null;
  }
}

function collectLinearInY(expr: Expr): { a: Expr; b: Expr } | null {
  // Represent f = a(t)*y + b(t) when possible.
  switch (expr.k) {
    case "num":
      return { a: { k: "num", v: 0 }, b: expr };
    case "var":
      if (expr.n === "y") return { a: { k: "num", v: 1 }, b: { k: "num", v: 0 } };
      if (expr.n === "t") return { a: { k: "num", v: 0 }, b: expr };
      return null;
    case "un": {
      const inner = collectLinearInY(expr.a);
      if (!inner) return null;
      if (expr.op === "+") return inner;
      return {
        a: { k: "un", op: "-", a: inner.a },
        b: { k: "un", op: "-", a: inner.b },
      };
    }
    case "bin": {
      if (expr.op === "+" || expr.op === "-") {
        const L = collectLinearInY(expr.a);
        const R = collectLinearInY(expr.b);
        if (!L || !R) return null;
        return {
          a: { k: "bin", op: expr.op, a: L.a, b: R.a },
          b: { k: "bin", op: expr.op, a: L.b, b: R.b },
        };
      }
      if (expr.op === "*") {
        const leftHasY = dependsOn(expr.a, "y");
        const rightHasY = dependsOn(expr.b, "y");
        if (leftHasY && rightHasY) return null;
        if (!leftHasY && !rightHasY) {
          return { a: { k: "num", v: 0 }, b: expr };
        }
        const ySide = leftHasY ? expr.a : expr.b;
        const coeff = leftHasY ? expr.b : expr.a;
        const lin = collectLinearInY(ySide);
        if (!lin) return null;
        // coeff must be independent of y
        if (dependsOn(coeff, "y")) return null;
        return {
          a: { k: "bin", op: "*", a: coeff, b: lin.a },
          b: { k: "bin", op: "*", a: coeff, b: lin.b },
        };
      }
      if (expr.op === "/") {
        if (dependsOn(expr.b, "y")) return null;
        const lin = collectLinearInY(expr.a);
        if (!lin) return null;
        return {
          a: { k: "bin", op: "/", a: lin.a, b: expr.b },
          b: { k: "bin", op: "/", a: lin.b, b: expr.b },
        };
      }
      return null;
    }
    case "call":
      if (dependsOn(expr, "y")) return null;
      return { a: { k: "num", v: 0 }, b: expr };
  }
}

function simpson(f: (t: number) => number, a: number, b: number, n: number): number {
  if (n % 2 === 1) n += 1;
  const h = (b - a) / n;
  let s = f(a) + f(b);
  for (let i = 1; i < n; i += 1) {
    const x = a + i * h;
    s += f(x) * (i % 2 === 0 ? 2 : 4);
  }
  return (h / 3) * s;
}

export function tryExactSolution(fText: string, t0: number, y0: number): ExactSolution | null {
  let expr: Expr;
  try {
    expr = parseExpression(fText, ["t", "y"]);
  } catch {
    return null;
  }

  if (!dependsOn(expr, "y")) {
    const f = (t: number) => evalExpr(expr, { t, y: 0 });
    return {
      formula: `y(t) = ${y0} + ∫ f(s) ds from ${t0} to t`,
      eval: (t: number) => {
        if (!Number.isFinite(t)) return Number.NaN;
        const n = Math.max(64, Math.ceil(Math.abs(t - t0) * 80));
        return y0 + simpson(f, t0, t, n);
      },
    };
  }

  const lin = collectLinearInY(expr);
  if (!lin) return null;

  const aAt = (t: number) => evalExpr(lin.a, { t, y: 0 });
  const bAt = (t: number) => evalExpr(lin.b, { t, y: 0 });

  const a0 = aAt(t0);
  const b0 = bAt(t0);
  if (!Number.isFinite(a0) || !Number.isFinite(b0)) return null;

  const aConst = isConstExpr(lin.a, { t: t0, y: 0 });
  const bConst = isConstExpr(lin.b, { t: t0, y: 0 });
  const aIsConst =
    aConst !== null &&
    Math.abs(aAt(t0 + 0.37) - aConst) < 1e-10 &&
    Math.abs(aAt(t0 - 0.51) - aConst) < 1e-10;
  const bIsConst =
    bConst !== null &&
    Math.abs(bAt(t0 + 0.37) - bConst) < 1e-10 &&
    Math.abs(bAt(t0 - 0.51) - bConst) < 1e-10;

  if (aIsConst && bIsConst && aConst !== null && bConst !== null) {
    if (Math.abs(aConst) < 1e-14) {
      return {
        formula: `y(t) = ${y0} + ${bConst}·(t − ${t0})`,
        eval: (t) => y0 + bConst * (t - t0),
      };
    }
    const c = y0 + bConst / aConst;
    return {
      formula: `y(t) = ${c}·e^(${aConst}·(t − ${t0})) − ${bConst / aConst}`,
      eval: (t) => c * Math.exp(aConst * (t - t0)) - bConst / aConst,
    };
  }

  // Linear first-order: μ = exp(∫ -a), y = (y0 + ∫ μ b) / μ  with μ(t0)=1 after shift.
  return {
    formula: "linear first-order integrating factor",
    eval: (t: number) => {
      const n = Math.max(80, Math.ceil(Math.abs(t - t0) * 100));
      const integA = simpson((s) => -aAt(s), t0, t, n);
      const muT = Math.exp(integA);
      const integ = simpson((s) => Math.exp(simpson((u) => -aAt(u), t0, s, Math.max(40, n))) * bAt(s), t0, t, n);
      return (y0 + integ) / muT;
    },
  };
}

export function knownPresetExact(
  fText: string,
  t0: number,
  y0: number,
): ExactSolution | null {
  const key = fText.replace(/\s+/g, "");
  if (key === "t+y" && Math.abs(t0) < 1e-12) {
    const c = y0 + 1;
    return {
      formula: `y(t) = ${c}·e^t − t − 1`,
      eval: (t) => c * Math.exp(t) - t - 1,
    };
  }
  if (key === "y") {
    return {
      formula: `y(t) = ${y0}·e^(t − ${t0})`,
      eval: (t) => y0 * Math.exp(t - t0),
    };
  }
  if (key === "-y") {
    return {
      formula: `y(t) = ${y0}·e^(−(t − ${t0}))`,
      eval: (t) => y0 * Math.exp(-(t - t0)),
    };
  }
  if (key === "cos(t)" || key === "cos(t)+0*y") {
    return {
      formula: `y(t) = ${y0} + sin(t) − sin(${t0})`,
      eval: (t) => y0 + Math.sin(t) - Math.sin(t0),
    };
  }
  return tryExactSolution(fText, t0, y0);
}
