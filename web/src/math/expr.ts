/** Safe math-expression parser matching the Python viewers' allowed names. */

export type Vars = Record<string, number>;

type Token =
  | { k: "num"; v: number }
  | { k: "id"; v: string }
  | { k: "op"; v: string }
  | { k: "lp" }
  | { k: "rp" }
  | { k: "comma" }
  | { k: "end" };

export type Expr =
  | { k: "num"; v: number }
  | { k: "var"; n: string }
  | { k: "un"; op: "+" | "-"; a: Expr }
  | { k: "bin"; op: "+" | "-" | "*" | "/" | "^"; a: Expr; b: Expr }
  | { k: "call"; n: string; args: Expr[] };

const FUNCS: Record<string, (...xs: number[]) => number> = {
  sin: Math.sin,
  cos: Math.cos,
  tan: Math.tan,
  asin: Math.asin,
  acos: Math.acos,
  atan: Math.atan,
  sinh: Math.sinh,
  cosh: Math.cosh,
  tanh: Math.tanh,
  exp: Math.exp,
  log: Math.log,
  ln: Math.log,
  sqrt: Math.sqrt,
  abs: Math.abs,
  Abs: Math.abs,
  floor: Math.floor,
  ceil: Math.ceil,
  sign: Math.sign,
  min: Math.min,
  max: Math.max,
  pow: Math.pow,
  atan2: Math.atan2,
};

const CONSTS: Record<string, number> = {
  pi: Math.PI,
  e: Math.E,
  E: Math.E,
};

const FUNC_ARITY: Record<string, number | "var"> = {
  min: "var",
  max: "var",
  pow: 2,
  atan2: 2,
};

export class ExprError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ExprError";
  }
}

function tokenize(src: string): Token[] {
  const s = src.trim();
  const out: Token[] = [];
  let i = 0;
  while (i < s.length) {
    const c = s[i];
    if (c === " " || c === "\t" || c === "\n") {
      i += 1;
      continue;
    }
    if ((c >= "0" && c <= "9") || (c === "." && i + 1 < s.length && s[i + 1] >= "0" && s[i + 1] <= "9")) {
      const start = i;
      i += 1;
      while (i < s.length && ((s[i] >= "0" && s[i] <= "9") || s[i] === ".")) i += 1;
      if (i < s.length && (s[i] === "e" || s[i] === "E")) {
        const save = i;
        i += 1;
        if (i < s.length && (s[i] === "+" || s[i] === "-")) i += 1;
        if (i >= s.length || s[i] < "0" || s[i] > "9") {
          i = save;
        } else {
          while (i < s.length && s[i] >= "0" && s[i] <= "9") i += 1;
        }
      }
      const v = Number(s.slice(start, i));
      if (!Number.isFinite(v)) throw new ExprError(`Invalid number near "${s.slice(start, i)}".`);
      out.push({ k: "num", v });
      continue;
    }
    if ((c >= "a" && c <= "z") || (c >= "A" && c <= "Z") || c === "_") {
      const start = i;
      i += 1;
      while (i < s.length && /[A-Za-z0-9_]/.test(s[i])) i += 1;
      out.push({ k: "id", v: s.slice(start, i) });
      continue;
    }
    if (c === "*" && s[i + 1] === "*") {
      out.push({ k: "op", v: "^" });
      i += 2;
      continue;
    }
    if ("+-*/^".includes(c)) {
      out.push({ k: "op", v: c });
      i += 1;
      continue;
    }
    if (c === "(") {
      out.push({ k: "lp" });
      i += 1;
      continue;
    }
    if (c === ")") {
      out.push({ k: "rp" });
      i += 1;
      continue;
    }
    if (c === ",") {
      out.push({ k: "comma" });
      i += 1;
      continue;
    }
    throw new ExprError(`Unexpected character "${c}".`);
  }
  out.push({ k: "end" });
  return insertImplicitMul(out);
}

function startsPrimary(t: Token): boolean {
  return t.k === "num" || t.k === "id" || t.k === "lp";
}

function insertImplicitMul(tokens: Token[]): Token[] {
  const out: Token[] = [];
  for (let i = 0; i < tokens.length; i += 1) {
    const cur = tokens[i];
    out.push(cur);
    const next = tokens[i + 1];
    if (!next || next.k === "end") continue;
    const leftEnds =
      cur.k === "num" || cur.k === "id" || cur.k === "rp";
    if (leftEnds && startsPrimary(next)) {
      if (cur.k === "id" && next.k === "lp" && (cur.v in FUNCS)) continue;
      out.push({ k: "op", v: "*" });
    }
  }
  return out;
}

class Parser {
  private i = 0;
  constructor(
    private tokens: Token[],
    private allowed: Set<string>,
  ) {}

  peek(): Token {
    return this.tokens[this.i];
  }

  eat(): Token {
    const t = this.tokens[this.i];
    this.i += 1;
    return t;
  }

  parse(): Expr {
    const e = this.parseAdd();
    if (this.peek().k !== "end") throw new ExprError("Unexpected extra input in expression.");
    return e;
  }

  parseAdd(): Expr {
    let a = this.parseMul();
    while (this.peek().k === "op" && (this.peek() as { v: string }).v.match(/^[+-]$/)) {
      const op = (this.eat() as { v: string }).v as "+" | "-";
      a = { k: "bin", op, a, b: this.parseMul() };
    }
    return a;
  }

  parseMul(): Expr {
    let a = this.parsePow();
    while (this.peek().k === "op" && ((this.peek() as { v: string }).v === "*" || (this.peek() as { v: string }).v === "/")) {
      const op = (this.eat() as { v: string }).v as "*" | "/";
      a = { k: "bin", op, a, b: this.parsePow() };
    }
    return a;
  }

  parsePow(): Expr {
    const a = this.parseUnary();
    if (this.peek().k === "op" && (this.peek() as { v: string }).v === "^") {
      this.eat();
      return { k: "bin", op: "^", a, b: this.parsePow() };
    }
    return a;
  }

  parseUnary(): Expr {
    if (this.peek().k === "op" && ((this.peek() as { v: string }).v === "+" || (this.peek() as { v: string }).v === "-")) {
      const op = (this.eat() as { v: string }).v as "+" | "-";
      return { k: "un", op, a: this.parseUnary() };
    }
    return this.parsePrimary();
  }

  parsePrimary(): Expr {
    const t = this.peek();
    if (t.k === "num") {
      this.eat();
      return { k: "num", v: t.v };
    }
    if (t.k === "id") {
      this.eat();
      if (this.peek().k === "lp") {
        if (!(t.v in FUNCS)) throw new ExprError(`Unknown function "${t.v}".`);
        this.eat();
        const args: Expr[] = [];
        if (this.peek().k !== "rp") {
          args.push(this.parseAdd());
          while (this.peek().k === "comma") {
            this.eat();
            args.push(this.parseAdd());
          }
        }
        if (this.peek().k !== "rp") throw new ExprError(`Missing ")" after ${t.v}(.`);
        this.eat();
        const arity = FUNC_ARITY[t.v] ?? 1;
        if (arity === "var") {
          if (args.length < 1) throw new ExprError(`${t.v} needs at least one argument.`);
        } else if (args.length !== arity) {
          throw new ExprError(`${t.v} expects ${arity} argument${arity === 1 ? "" : "s"}.`);
        }
        return { k: "call", n: t.v, args };
      }
      if (t.v in CONSTS) return { k: "num", v: CONSTS[t.v] };
      if (!this.allowed.has(t.v)) throw new ExprError(`Unknown symbol "${t.v}".`);
      return { k: "var", n: t.v };
    }
    if (t.k === "lp") {
      this.eat();
      const e = this.parseAdd();
      if (this.peek().k !== "rp") throw new ExprError('Missing closing ")".');
      this.eat();
      return e;
    }
    throw new ExprError("Expected a number, name, or parenthesized expression.");
  }
}

export function parseExpression(src: string, variables: string[]): Expr {
  const text = src.trim();
  if (!text) throw new ExprError("Enter an expression.");
  const tokens = tokenize(text);
  return new Parser(tokens, new Set(variables)).parse();
}

export function evalExpr(expr: Expr, vars: Vars): number {
  switch (expr.k) {
    case "num":
      return expr.v;
    case "var": {
      const v = vars[expr.n];
      return v === undefined ? Number.NaN : v;
    }
    case "un": {
      const a = evalExpr(expr.a, vars);
      return expr.op === "-" ? -a : a;
    }
    case "bin": {
      const a = evalExpr(expr.a, vars);
      const b = evalExpr(expr.b, vars);
      switch (expr.op) {
        case "+":
          return a + b;
        case "-":
          return a - b;
        case "*":
          return a * b;
        case "/":
          return a / b;
        case "^":
          return a ** b;
      }
      break;
    }
    case "call": {
      const fn = FUNCS[expr.n];
      const args = expr.args.map((a) => evalExpr(a, vars));
      return fn(...args);
    }
  }
  return Number.NaN;
}

export function compileExpr(src: string, variables: string[]): (vars: Vars) => number {
  const expr = parseExpression(src, variables);
  return (vars: Vars) => {
    const v = evalExpr(expr, vars);
    return Number.isFinite(v) ? v : Number.NaN;
  };
}

export function parseNumber(src: string): number {
  const text = src.trim();
  if (!text) throw new ExprError("Enter a number.");
  const fn = compileExpr(text, []);
  const v = fn({});
  if (!Number.isFinite(v)) throw new ExprError(`"${src}" is not a finite number.`);
  return v;
}

export function dependsOn(expr: Expr, name: string): boolean {
  switch (expr.k) {
    case "num":
      return false;
    case "var":
      return expr.n === name;
    case "un":
      return dependsOn(expr.a, name);
    case "bin":
      return dependsOn(expr.a, name) || dependsOn(expr.b, name);
    case "call":
      return expr.args.some((a) => dependsOn(a, name));
  }
}

export function exprToString(expr: Expr): string {
  switch (expr.k) {
    case "num":
      return String(expr.v);
    case "var":
      return expr.n;
    case "un":
      return `${expr.op}${exprToString(expr.a)}`;
    case "bin":
      return `(${exprToString(expr.a)} ${expr.op} ${exprToString(expr.b)})`;
    case "call":
      return `${expr.n}(${expr.args.map(exprToString).join(", ")})`;
  }
}
