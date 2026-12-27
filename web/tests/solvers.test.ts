import { describe, expect, it } from "vitest";
import { compileExpr, parseExpression } from "../src/math/expr";
import {
  integrateMethod,
  maxAbsError,
  type MethodId,
  type ScalarF,
} from "../src/math/solvers";

const METHODS: MethodId[] = ["ie", "rk4", "ab4", "am4", "bdf4"];

function run(method: MethodId, f: ScalarF, t0: number, y0: number, tEnd: number, h: number) {
  const n = Math.round((tEnd - t0) / h);
  return integrateMethod(method, f, t0, y0, h, n);
}

describe("expression parser", () => {
  it("evaluates the repo default t + y and Van der Pol RHS", () => {
    const f = compileExpr("t + y", ["t", "y"]);
    expect(f({ t: 2, y: 3 })).toBe(5);
    const g = compileExpr("(1 - x1^2)*x2 - x1", ["x1", "x2"]);
    expect(g({ x1: 0, x2: 1 })).toBe(1);
    expect(() => parseExpression("alert(1)", ["t", "y"])).toThrow();
    expect(() => parseExpression("t + z", ["t", "y"])).toThrow();
  });
});

describe("numerical solvers vs analytical IVPs", () => {
  const problems: Array<{
    name: string;
    f: ScalarF;
    t0: number;
    y0: number;
    tEnd: number;
    exact: (t: number) => number;
  }> = [
    {
      name: "y' = y, y(0) = 1",
      f: (_t, y) => y,
      t0: 0,
      y0: 1,
      tEnd: 1,
      exact: (t) => Math.exp(t),
    },
    {
      name: "y' = t + y, y(0) = 1",
      f: (t, y) => t + y,
      t0: 0,
      y0: 1,
      tEnd: 1,
      exact: (t) => 2 * Math.exp(t) - t - 1,
    },
    {
      name: "y' = -2y, y(0) = 1",
      f: (_t, y) => -2 * y,
      t0: 0,
      y0: 1,
      tEnd: 1,
      exact: (t) => Math.exp(-2 * t),
    },
    {
      name: "y' = cos(t), y(0) = 0",
      f: (t) => Math.cos(t),
      t0: 0,
      y0: 0,
      tEnd: Math.PI / 2,
      exact: (t) => Math.sin(t),
    },
  ];

  for (const method of METHODS) {
    for (const p of problems) {
      it(`${method} tracks ${p.name}`, () => {
        const coarse = run(method, p.f, p.t0, p.y0, p.tEnd, 0.1);
        const fine = run(method, p.f, p.t0, p.y0, p.tEnd, 0.05);
        const errCoarse = maxAbsError(coarse, p.exact);
        const errFine = maxAbsError(fine, p.exact);
        const limit = method === "ie" ? 2e-2 : 2e-4;
        expect(errFine).toBeLessThan(limit);
        expect(errFine).toBeLessThan(errCoarse);
        expect(fine.y.every(Number.isFinite)).toBe(true);
      });
    }
  }

  it("Improved Euler is second order and RK4/AB4/AM4/BDF4 are fourth order on y' = y", () => {
    const f: ScalarF = (_t, y) => y;
    const exact = (t: number) => Math.exp(t);
    const ratio = (method: MethodId) => {
      const e1 = maxAbsError(run(method, f, 0, 1, 1, 0.1), exact);
      const e2 = maxAbsError(run(method, f, 0, 1, 1, 0.05), exact);
      return e1 / e2;
    };
    expect(ratio("ie")).toBeGreaterThan(3.2);
    expect(ratio("rk4")).toBeGreaterThan(12);
    expect(ratio("ab4")).toBeGreaterThan(10);
    expect(ratio("am4")).toBeGreaterThan(10);
    expect(ratio("bdf4")).toBeGreaterThan(8);
  });
});
