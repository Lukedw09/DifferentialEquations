import type { PlotCanvas } from "./plot/canvas";

export interface InteractHandlers {
  onClick: (x: number, y: number) => void;
  onHover: (x: number | null, y: number | null) => void;
  onViewChange: () => void;
}

export function bindPlotInteraction(plot: PlotCanvas, handlers: InteractHandlers): void {
  const canvas = plot.canvas;
  let dragging = false;
  let moved = false;
  let lastX = 0;
  let lastY = 0;
  let downX = 0;
  let downY = 0;

  canvas.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0) return;
    canvas.setPointerCapture(ev.pointerId);
    dragging = true;
    moved = false;
    lastX = ev.clientX;
    lastY = ev.clientY;
    downX = ev.clientX;
    downY = ev.clientY;
  });

  canvas.addEventListener("pointermove", (ev) => {
    const data = plot.eventToData(ev);
    handlers.onHover(data ? data.x : null, data ? data.y : null);
    if (!dragging) return;
    const dx = ev.clientX - lastX;
    const dy = ev.clientY - lastY;
    if (Math.hypot(ev.clientX - downX, ev.clientY - downY) > 4) moved = true;
    if (moved) {
      plot.panPx(dx, dy);
      handlers.onViewChange();
    }
    lastX = ev.clientX;
    lastY = ev.clientY;
  });

  const endDrag = (ev: PointerEvent) => {
    if (!dragging) return;
    dragging = false;
    try {
      canvas.releasePointerCapture(ev.pointerId);
    } catch {
      /* already released */
    }
    if (!moved) {
      const data = plot.eventToData(ev);
      if (data) handlers.onClick(data.x, data.y);
    }
  };

  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("pointerleave", () => handlers.onHover(null, null));

  canvas.addEventListener(
    "wheel",
    (ev) => {
      ev.preventDefault();
      const data = plot.eventToData(ev);
      if (!data) return;
      const scale = ev.deltaY < 0 ? 1 / 1.2 : 1.2;
      plot.zoomAt(data.x, data.y, scale);
      handlers.onViewChange();
    },
    { passive: false },
  );
}

export function $(id: string): HTMLElement {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing #${id}`);
  return el;
}

export function input(id: string): HTMLInputElement {
  return $(id) as HTMLInputElement;
}

export function select(id: string): HTMLSelectElement {
  return $(id) as HTMLSelectElement;
}

export function debounce<T extends (...args: never[]) => void>(fn: T, ms: number): T {
  let t = 0;
  return ((...args: never[]) => {
    window.clearTimeout(t);
    t = window.setTimeout(() => fn(...args), ms);
  }) as T;
}
