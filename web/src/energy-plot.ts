/**
 * Live plot of the relative energy error |ΔE/E₀| against simulation time,
 * on a log axis. One series: the title names it, so there is no legend.
 *
 * The whole run is kept: when the buffer fills, every other sample is
 * dropped and the sampling interval doubles, so long-term drift (RK4) and
 * bounded oscillation (leapfrog) both stay visible.
 */

interface Sample {
  t: number;
  log: number; // log10 |ΔE/E₀|
}

const CAPACITY = 1200;
const MIN_LOG = -16; // f64 round-off floor
const COLORS = {
  line: "#338ced", // series slot 1 (blue), dark-surface step
  text: "#9c9c9c", // text-secondary
  grid: "rgb(255 255 255 / 0.08)",
  crosshair: "rgb(255 255 255 / 0.35)",
  surface: "#0b0d15",
};
const PAD = { left: 38, right: 10, top: 6, bottom: 18 };

const SUPERSCRIPT: Record<string, string> = {
  "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
  "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
};
const decadeLabel = (d: number) =>
  d === 0 ? "1" : "10" + [...String(d)].map((c) => SUPERSCRIPT[c]).join("");

export function formatTime(t: number): string {
  if (t === 0) return "0";
  return Math.abs(t) >= 1000 ? t.toFixed(0) : t.toPrecision(3);
}

export class EnergyPlot {
  private samples: Sample[] = [];
  private spacing = 0;
  private hoverX: number | null = null;
  private readonly ctx: CanvasRenderingContext2D;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly tooltip: HTMLElement,
  ) {
    this.ctx = canvas.getContext("2d")!;
    canvas.addEventListener("pointermove", (e) => {
      this.hoverX = e.offsetX;
      this.draw();
    });
    canvas.addEventListener("pointerleave", () => {
      this.hoverX = null;
      this.tooltip.hidden = true;
      this.draw();
    });
  }

  reset() {
    this.samples = [];
    this.spacing = 0;
    this.draw();
  }

  /** Record the error at time `t`. Zero errors (t = 0) are skipped: log is undefined. */
  push(t: number, energyError: number) {
    const last = this.samples[this.samples.length - 1];
    if (last && t < last.t) this.reset(); // the run restarted
    if (!(energyError > 0) || !Number.isFinite(energyError)) return;
    if (last && t - last.t < this.spacing) return;
    this.samples.push({ t, log: Math.max(Math.log10(energyError), MIN_LOG) });
    if (this.samples.length > CAPACITY) {
      this.samples = this.samples.filter((_, i) => i % 2 === 0);
      const span = this.samples[this.samples.length - 1].t - this.samples[0].t;
      this.spacing = (2 * span) / CAPACITY;
    }
  }

  draw() {
    const { canvas, ctx } = this;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = "10px ui-monospace, Consolas, monospace";

    const s = this.samples;
    const plotW = w - PAD.left - PAD.right;
    const plotH = h - PAD.top - PAD.bottom;

    // Y domain in whole decades, at least three decades tall.
    let lo = -9;
    let hi = -6;
    if (s.length) {
      lo = Math.floor(Math.min(...s.map((p) => p.log)));
      hi = Math.ceil(Math.max(...s.map((p) => p.log)));
      if (hi === lo) hi += 1;
      if (hi - lo < 3) lo = hi - 3;
      lo = Math.max(lo, MIN_LOG);
    }
    const tMax = s.length ? Math.max(s[s.length - 1].t, 1e-9) : 1;
    const x = (t: number) => PAD.left + (t / tMax) * plotW;
    const y = (v: number) => PAD.top + ((hi - v) / (hi - lo)) * plotH;

    // Gridlines and labels: one per decade, thinned when the range is tall.
    const every = Math.ceil((hi - lo) / 6);
    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let d = hi; d >= lo; d -= every) {
      const yy = Math.round(y(d)) + 0.5;
      ctx.strokeStyle = COLORS.grid;
      ctx.beginPath();
      ctx.moveTo(PAD.left, yy);
      ctx.lineTo(w - PAD.right, yy);
      ctx.stroke();
      ctx.fillStyle = COLORS.text;
      ctx.fillText(decadeLabel(d), PAD.left - 5, yy);
    }

    // Time axis: start and end only, to avoid crowding a small chart.
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    ctx.fillText("t = 0", PAD.left, h - 4);
    ctx.textAlign = "right";
    ctx.fillText(s.length ? `t = ${formatTime(tMax)}` : "waiting for data", w - PAD.right, h - 4);

    if (s.length < 2) return;

    ctx.strokeStyle = COLORS.line;
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    s.forEach((p, i) => (i ? ctx.lineTo(x(p.t), y(p.log)) : ctx.moveTo(x(p.t), y(p.log))));
    ctx.stroke();

    // Latest value marker, ringed in the surface colour.
    const end = s[s.length - 1];
    this.marker(x(end.t), y(end.log));

    // Hover: crosshair, marker and tooltip at the nearest sample.
    if (this.hoverX !== null && this.hoverX >= PAD.left) {
      const t = ((this.hoverX - PAD.left) / plotW) * tMax;
      let best = s[0];
      for (const p of s) if (Math.abs(p.t - t) < Math.abs(best.t - t)) best = p;
      const cx = Math.round(x(best.t)) + 0.5;
      ctx.strokeStyle = COLORS.crosshair;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, PAD.top);
      ctx.lineTo(cx, PAD.top + plotH);
      ctx.stroke();
      this.marker(x(best.t), y(best.log));

      this.tooltip.textContent = `t = ${formatTime(best.t)} · |ΔE/E₀| = ${(10 ** best.log).toExponential(2)}`;
      this.tooltip.hidden = false;
      const left = Math.min(Math.max(cx - this.tooltip.offsetWidth / 2, 0), w - this.tooltip.offsetWidth);
      this.tooltip.style.left = `${left}px`;
    } else {
      this.tooltip.hidden = true;
    }
  }

  private marker(cx: number, cy: number) {
    const { ctx } = this;
    ctx.beginPath();
    ctx.arc(cx, cy, 4, 0, 2 * Math.PI);
    ctx.fillStyle = COLORS.line;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = COLORS.surface;
    ctx.stroke();
  }
}
