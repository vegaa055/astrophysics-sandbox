/**
 * Small live line charts against simulation time: one or a few series on a
 * linear or log axis, with a crosshair tooltip. One series needs no legend
 * (the caption names it); two or more get a legend row and, up to four,
 * a direct label at each line's end.
 *
 * The whole run is kept: when the buffer fills, every other sample is
 * dropped and the sampling interval doubles, so long-term trends (energy
 * drift, core collapse, an inspiral) and short oscillations both stay
 * visible.
 */

export interface Series {
  name: string;
  color: string;
}

export interface PlotOptions {
  series: Series[];
  /** Log10 axis (values ≤ 0 are skipped). */
  log?: boolean;
  /** Log axis: show at least this many decades. */
  minDecades?: number;
  /** Log axis: nothing below 10^floor (e.g. f64 round-off). */
  floor?: number;
  /** Linear axis: fixed range, else padded around the data. */
  range?: [number, number];
  /** Tooltip text for one value. */
  format?: (v: number) => string;
  /** What the tooltip calls the time axis. */
  timeLabel?: string;
}

interface Sample {
  t: number;
  /** Plotted values (log10 for log axes); NaN where missing. */
  y: number[];
}

const CAPACITY = 1200;
const COLORS = {
  text: "#9c9c9c", // secondary ink
  grid: "rgb(255 255 255 / 0.08)",
  crosshair: "rgb(255 255 255 / 0.35)",
  surface: "#0b0d15",
};
const PAD = { left: 38, top: 6, bottom: 18 };
const LABEL_SPACE = 34; // right margin for direct labels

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

const short = (v: number) => String(Number(v.toPrecision(2)));

/** About `count` round tick values covering [lo, hi]. */
function linearTicks(lo: number, hi: number, count: number): number[] {
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((k) => k * mag).find((s) => s >= raw) ?? 10 * mag;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * step; v += step) ticks.push(Number(v.toPrecision(12)));
  return ticks;
}

export class LinePlot {
  private samples: Sample[] = [];
  private spacing = 0;
  private hoverX: number | null = null;
  private readonly ctx: CanvasRenderingContext2D;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly tooltip: HTMLElement,
    private readonly opts: PlotOptions,
    legend?: HTMLElement,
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
    if (legend && opts.series.length > 1) {
      legend.replaceChildren(
        ...opts.series.map((s) => {
          const item = document.createElement("span");
          const swatch = document.createElement("i");
          swatch.style.background = s.color;
          item.append(swatch, s.name);
          return item;
        }),
      );
    }
  }

  reset() {
    this.samples = [];
    this.spacing = 0;
    this.draw();
  }

  /** Record `values` (one per series) at time `t`. */
  push(t: number, values: number[]) {
    const last = this.samples[this.samples.length - 1];
    if (last && t < last.t) this.reset(); // the run restarted
    if (last && t - last.t < this.spacing) return;
    const { log, floor = -Infinity } = this.opts;
    const y = values.map((v) =>
      !Number.isFinite(v) ? NaN : log ? (v > 0 ? Math.max(Math.log10(v), floor) : NaN) : v,
    );
    if (y.every(Number.isNaN)) return;
    this.samples.push({ t, y });
    if (this.samples.length > CAPACITY) {
      this.samples = this.samples.filter((_, i) => i % 2 === 0);
      const span = this.samples[this.samples.length - 1].t - this.samples[0].t;
      this.spacing = (2 * span) / CAPACITY;
    }
  }

  /** The y domain and its gridlines (in plotted units) with labels. */
  private axis(): { lo: number; hi: number; ticks: [number, string][] } {
    const { log, minDecades = 3, floor = -Infinity, range } = this.opts;
    const values = this.samples.flatMap((s) => s.y).filter((v) => !Number.isNaN(v));
    if (log) {
      let lo = values.length ? Math.min(...values) : -minDecades;
      let hi = values.length ? Math.max(...values) : 0;
      if (hi - lo < minDecades) {
        const mid = minDecades >= 2 ? hi : 0.5 * (hi + lo);
        lo = mid - (minDecades >= 2 ? minDecades : minDecades / 2);
        hi = minDecades >= 2 ? hi : mid + minDecades / 2;
      }
      if (minDecades >= 2) {
        // Whole decades, labelled by decade.
        lo = Math.max(Math.floor(lo), floor);
        hi = Math.ceil(hi);
        if (hi === lo) hi += 1;
        const every = Math.ceil((hi - lo) / 6);
        const ticks: [number, string][] = [];
        for (let d = hi; d >= lo; d -= every) ticks.push([d, decadeLabel(d)]);
        return { lo, hi, ticks };
      }
      // Short log ranges: 1–2–5 ticks, or 1–3 past a decade so a small
      // chart isn't crowded.
      const pad = 0.05 * (hi - lo);
      lo -= pad;
      hi += pad;
      const steps = hi - lo > 1.2 ? [1, 3] : [1, 2, 5];
      const ticks: [number, string][] = [];
      for (let d = Math.floor(lo); d <= Math.ceil(hi); d++) {
        for (const k of steps) {
          const v = d + Math.log10(k);
          if (v >= lo && v <= hi) ticks.push([v, short(10 ** v)]);
        }
      }
      return { lo, hi, ticks };
    }
    let [lo, hi] = range ?? [values.length ? Math.min(...values) : 0, values.length ? Math.max(...values) : 1];
    if (!range) {
      const pad = Math.max(0.08 * (hi - lo), 1e-9 * Math.max(Math.abs(hi), 1));
      lo -= pad;
      hi += pad;
    }
    return { lo, hi, ticks: linearTicks(lo, hi, 4).map((v) => [v, short(v)]) };
  }

  draw() {
    const { canvas, ctx, opts } = this;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w === 0 || h === 0) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = "10px ui-monospace, Consolas, monospace";

    const s = this.samples;
    const labelled = opts.series.length > 1 && opts.series.length <= 4;
    const right = labelled ? LABEL_SPACE : 10;
    const plotW = w - PAD.left - right;
    const plotH = h - PAD.top - PAD.bottom;
    const { lo, hi, ticks } = this.axis();
    const t0 = s.length ? s[0].t : 0;
    const t1 = s.length ? Math.max(s[s.length - 1].t, t0 + 1e-9) : 1;
    const x = (t: number) => PAD.left + ((t - t0) / (t1 - t0)) * plotW;
    const y = (v: number) => PAD.top + ((hi - v) / (hi - lo)) * plotH;

    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const [v, label] of ticks) {
      const yy = Math.round(y(v)) + 0.5;
      ctx.strokeStyle = COLORS.grid;
      ctx.beginPath();
      ctx.moveTo(PAD.left, yy);
      ctx.lineTo(PAD.left + plotW, yy);
      ctx.stroke();
      ctx.fillStyle = COLORS.text;
      ctx.fillText(label, PAD.left - 5, yy);
    }

    // Time axis: start and end only, to avoid crowding a small chart.
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    ctx.fillText(`t = ${formatTime(t0)}`, PAD.left, h - 4);
    ctx.textAlign = "right";
    ctx.fillText(s.length ? `t = ${formatTime(t1)}` : "waiting for data", PAD.left + plotW, h - 4);

    if (s.length < 2) {
      this.tooltip.hidden = true;
      return;
    }

    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    opts.series.forEach((series, k) => {
      ctx.strokeStyle = series.color;
      ctx.beginPath();
      let open = false;
      for (const p of s) {
        const v = p.y[k];
        if (Number.isNaN(v)) {
          open = false;
          continue;
        }
        if (open) ctx.lineTo(x(p.t), y(v));
        else ctx.moveTo(x(p.t), y(v));
        open = true;
      }
      ctx.stroke();
    });

    // Latest values: a ringed marker, and a direct label for a few series.
    const end = s[s.length - 1];
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    opts.series.forEach((series, k) => {
      const v = end.y[k];
      if (Number.isNaN(v)) return;
      this.marker(x(end.t), y(v), series.color);
      if (labelled) {
        ctx.fillStyle = COLORS.text;
        ctx.fillText(series.name, x(end.t) + 7, y(v));
      }
    });

    // Hover: crosshair, markers and tooltip at the nearest sample.
    if (this.hoverX !== null && this.hoverX >= PAD.left && this.hoverX <= PAD.left + plotW) {
      const t = t0 + ((this.hoverX - PAD.left) / plotW) * (t1 - t0);
      let best = s[0];
      for (const p of s) if (Math.abs(p.t - t) < Math.abs(best.t - t)) best = p;
      const cx = Math.round(x(best.t)) + 0.5;
      ctx.strokeStyle = COLORS.crosshair;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, PAD.top);
      ctx.lineTo(cx, PAD.top + plotH);
      ctx.stroke();
      const fmt = opts.format ?? ((v: number) => v.toPrecision(3));
      const parts = [`${opts.timeLabel ?? "t"} = ${formatTime(best.t)}`];
      opts.series.forEach((series, k) => {
        const v = best.y[k];
        if (Number.isNaN(v)) return;
        this.marker(x(best.t), y(v), series.color);
        parts.push(`${series.name} ${fmt(opts.log ? 10 ** v : v)}`);
      });
      this.tooltip.textContent = parts.join(" · ");
      this.tooltip.hidden = false;
      const left = Math.min(Math.max(cx - this.tooltip.offsetWidth / 2, 0), w - this.tooltip.offsetWidth);
      this.tooltip.style.left = `${left}px`;
    } else {
      this.tooltip.hidden = true;
    }
  }

  private marker(cx: number, cy: number, color: string) {
    const { ctx } = this;
    ctx.beginPath();
    ctx.arc(cx, cy, 4, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = COLORS.surface;
    ctx.stroke();
  }
}
