import { DirectionTab } from "./direction";
import { MethodsTab } from "./methods";
import { PhaseTab } from "./phase";

type TabId = "direction" | "phase" | "methods";

const direction = new DirectionTab(
  document.getElementById("df-canvas") as HTMLCanvasElement,
  document.getElementById("df-status")!,
  document.getElementById("df-hover")!,
);
const phase = new PhaseTab(
  document.getElementById("pp-canvas") as HTMLCanvasElement,
  document.getElementById("pp-time-canvas") as HTMLCanvasElement,
  document.getElementById("pp-status")!,
  document.getElementById("pp-hover")!,
);
const methods = new MethodsTab(
  document.getElementById("sm-canvas") as HTMLCanvasElement,
  document.getElementById("sm-status")!,
  document.getElementById("sm-hover")!,
  document.getElementById("sm-summary")!,
);

let current: TabId = "direction";

function setTab(id: TabId): void {
  current = id;
  document.querySelectorAll<HTMLButtonElement>(".tab").forEach((btn) => {
    const on = btn.dataset.tab === id;
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.querySelectorAll<HTMLElement>(".panel").forEach((panel) => {
    panel.classList.toggle("active", panel.dataset.panel === id);
  });
  if (id === "direction") direction.start();
  else direction.stop();
  if (id === "phase") phase.start();
  if (id === "methods") methods.start();
  requestAnimationFrame(() => requestAnimationFrame(() => resize()));
}

function resize(): void {
  if (current === "direction") direction.resize();
  if (current === "phase") phase.resize();
  if (current === "methods") methods.resize();
}

document.querySelectorAll<HTMLButtonElement>(".tab").forEach((btn) => {
  btn.addEventListener("click", () => setTab(btn.dataset.tab as TabId));
});

window.addEventListener("resize", resize);
setTab("direction");
