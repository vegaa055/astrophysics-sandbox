import init, { App } from "./wasm/sandbox.js";
import { LinePlot, formatTime } from "./plot";
import { EXPLAIN, GROUPS } from "./explain";
import { Recording, canRecord, download, snapshot, stamp } from "./capture";

const DEFAULT_SCENE = "figure8";
const DEFAULT_SEED = 1n;
/** Click-to-follow: how close (CSS pixels) a click must land, and how far the pointer may move before it counts as a drag. */
const PICK_RADIUS = 16;
const PICK_RADIUS_TOUCH = 28;
const CLICK_SLOP = 4;
/** Device pixel ratios above this cost a lot of fill rate for little gain. */
const MAX_DPR = 2;

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>("view");
const message = $<HTMLDivElement>("message");
const panel = $("panel");
const ui = {
  scene: $<HTMLSelectElement>("scene"),
  description: $("description"),
  fewControls: $("few-controls"),
  gpuControls: $("gpu-controls"),
  integrator: $<HTMLSelectElement>("integrator"),
  paramLabel: $("param-label"),
  param: $<HTMLInputElement>("param"),
  speed: $<HTMLInputElement>("speed"),
  speedValue: $<HTMLOutputElement>("speed-value"),
  count: $<HTMLSelectElement>("count"),
  seed: $<HTMLInputElement>("seed"),
  reseed: $<HTMLButtonElement>("reseed"),
  icParams: $<HTMLFieldSetElement>("ic-params"),
  icLegend: $("ic-legend"),
  icParamRows: $("ic-param-rows"),
  follow: $<HTMLSelectElement>("follow"),
  recenter: $<HTMLButtonElement>("recenter"),
  save: $<HTMLButtonElement>("save"),
  load: $<HTMLButtonElement>("load"),
  loadFile: $<HTMLInputElement>("load-file"),
  copyLink: $<HTMLButtonElement>("copy-link"),
  notice: $("notice"),
  dark: $<HTMLInputElement>("dark"),
  darkValue: $<HTMLOutputElement>("dark-value"),
  steps: $<HTMLInputElement>("steps"),
  stepsValue: $<HTMLOutputElement>("steps-value"),
  gpuDt: $<HTMLInputElement>("gpu-dt"),
  softening: $<HTMLInputElement>("softening"),
  solver: $<HTMLSelectElement>("solver"),
  thetaRow: $("theta-row"),
  theta: $<HTMLInputElement>("theta"),
  thetaValue: $<HTMLOutputElement>("theta-value"),
  pause: $<HTMLButtonElement>("pause"),
  reset: $<HTMLButtonElement>("reset"),
  exposure: $<HTMLInputElement>("exposure"),
  exposureValue: $<HTMLOutputElement>("exposure-value"),
  bloom: $<HTMLInputElement>("bloom"),
  bloomValue: $<HTMLOutputElement>("bloom-value"),
  tonemap: $<HTMLSelectElement>("tonemap"),
  palette: $<HTMLSelectElement>("palette"),
  quality: $<HTMLSelectElement>("quality"),
  reducedMotion: $<HTMLInputElement>("reduced-motion"),
  collapse: $<HTMLButtonElement>("collapse"),
  panelBody: $("panel-body"),
  openGallery: $<HTMLButtonElement>("open-gallery"),
  openExplain: $<HTMLButtonElement>("open-explain"),
  snapshot: $<HTMLButtonElement>("snapshot"),
  openRecord: $<HTMLButtonElement>("open-record"),
  openHelp: $<HTMLButtonElement>("open-help"),
  explain: $("explain"),
  explainTitle: $("explain-title"),
  explainBody: $("explain-body"),
  closeExplain: $<HTMLButtonElement>("close-explain"),
  gallery: $<HTMLDialogElement>("gallery"),
  gallerySections: $("gallery-sections"),
  help: $<HTMLDialogElement>("help"),
  record: $<HTMLDialogElement>("record"),
  recForm: $<HTMLFormElement>("record-form"),
  recSeconds: $<HTMLSelectElement>("rec-seconds"),
  recFps: $<HTMLSelectElement>("rec-fps"),
  recBitrate: $<HTMLSelectElement>("rec-bitrate"),
  recSize: $("rec-size"),
  recStart: $<HTMLButtonElement>("rec-start"),
  recProgress: $("rec-progress"),
  recBar: $<HTMLProgressElement>("rec-bar"),
  recStatus: $("rec-status"),
  recCancel: $<HTMLButtonElement>("rec-cancel"),
  toast: $("toast"),
  stat: {
    time: $("stat-time"),
    steps: $("stat-steps"),
    solver: $("stat-solver"),
    dt: $("stat-dt"),
    energy: $("stat-energy"),
    angmom: $("stat-angmom"),
    virial: $("stat-virial"),
    sources: $("stat-sources"),
    watchE: $("stat-watch-e"),
    watchEmax: $("stat-watch-emax"),
    watchInc: $("stat-watch-inc"),
    horizon: $("stat-horizon"),
    isco: $("stat-isco"),
    photon: $("stat-photon"),
    shadow: $("stat-shadow"),
    shadowShift: $("stat-shadow-shift"),
    shadowAngle: $("stat-shadow-angle"),
    sgrA: $("stat-sgra"),
    m87: $("stat-m87"),
    samples: $("stat-samples"),
    prec: $("stat-prec"),
    precOrbit: $("stat-prec-orbit"),
    merges: $("stat-merges"),
    sep: $("stat-sep"),
  },
  perf: {
    adapter: $("perf-adapter"),
    fps: $("perf-fps"),
    cpu: $("perf-cpu"),
    sim: $("perf-sim"),
    simLabel: $("perf-sim-label"),
    gpu: $("perf-gpu"),
    res: $("perf-res"),
  },
};

function fail(text: string): never {
  message.textContent = text;
  message.className = "error";
  message.hidden = false;
  throw new Error(text);
}

/** Check for WebGPU before loading wasm, so unsupported browsers get a clear message. */
async function detectWebGpu(): Promise<GPUAdapter> {
  if (!("gpu" in navigator)) {
    fail(
      "This browser does not support WebGPU. Try a recent Chrome or Edge, Firefox 141+ on Windows, or Safari 26+.",
    );
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    fail("WebGPU is available, but no GPU adapter was found. Hardware acceleration may be turned off.");
  }
  return adapter;
}

/**
 * Size the canvas's pixels to its CSS size times the device pixel ratio
 * (capped) and the render scale. Sizes are even, as video encoders need.
 */
function fitCanvas(maxDim: number, scale: number): [number, number] {
  const ratio = Math.min(window.devicePixelRatio || 1, MAX_DPR) * scale;
  const size = (css: number) => Math.max(2, 2 * Math.floor(Math.min(maxDim, Math.round(css * ratio)) / 2));
  const w = size(canvas.clientWidth);
  const h = size(canvas.clientHeight);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return [w, h];
}

const fmtExp = (x: number | undefined) => (x === undefined ? "…" : x === 0 ? "0" : x.toExponential(2));
const fmtMs = (x: number | undefined) => (x === undefined ? "n/a" : `${x.toFixed(2)} ms`);
const fmtCount = (n: number) =>
  n % 1048576 === 0 ? `${n / 1048576}M` : n % 1024 === 0 ? `${n / 1024}k` : n.toLocaleString();

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const nextFrame = () => new Promise<number>((resolve) => requestAnimationFrame(resolve));

/** The URL always holds the current scenario (scene, seed, changed settings), so it can be shared. */
function writeUrl(app: App) {
  history.replaceState(null, "", `?${app.scenario_query}`);
}

let noticeTimer: number | undefined;
/** A short message under the scenario buttons. */
function notify(text: string, error = false) {
  ui.notice.textContent = text;
  ui.notice.className = error ? "error" : "";
  ui.notice.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = window.setTimeout(() => (ui.notice.hidden = true), error ? 8000 : 2500);
}

let toastTimer: number | undefined;
/** A short message over the view, for actions that may come from the keyboard. */
function toast(text: string, ms = 2500) {
  ui.toast.textContent = text;
  ui.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => (ui.toast.hidden = true), ms);
}

// ---- display settings, kept between visits ----

type Quality = "auto" | "high" | "medium" | "low";
/** Render scale (times the device pixel ratio) and black hole samples per pixel. */
const QUALITY: Record<Quality, { scale: number; samples: number }> = {
  auto: { scale: 1, samples: 64 },
  high: { scale: 1, samples: 64 },
  medium: { scale: 0.75, samples: 32 },
  low: { scale: 0.5, samples: 16 },
};
const MIN_AUTO_SCALE = 0.5;

interface Settings {
  quality: Quality;
  palette: string;
  /** Unset: follow the system's prefers-reduced-motion. */
  reducedMotion?: boolean;
}
const SETTINGS_KEY = "astrophysics-sandbox.settings";

function loadSettings(): Settings {
  const fallback: Settings = { quality: "auto", palette: "orange-blue" };
  try {
    const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? "{}");
    const s = { ...fallback, ...saved };
    if (!(s.quality in QUALITY)) s.quality = "auto";
    return s;
  } catch {
    return fallback;
  }
}

function saveSettings(s: Settings) {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(s));
  } catch {
    // Storage may be disabled; settings then last for this visit only.
  }
}

const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

interface ParamSpec {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  default: number;
  value: number;
  /** Names of the values 0, 1, … of a menu; empty for a number. */
  choices: string[];
}

/** `App.precession`: angles in arcminutes per orbit, null until known. */
interface Precession {
  pair: [string, string];
  last: number | null;
  mean: number | null;
  predicted: number | null;
  orbits: number;
  a: number | null;
  e: number | null;
}

interface Radii {
  horizon: number;
  isco: number;
  photon_prograde: number;
  photon_retrograde: number;
}

/** `App.shadow`: sizes in M, `angle` in degrees, `sgr_a` and `m87` in µas. */
interface Shadow {
  width: number;
  height: number;
  shift: number;
  diameter: number;
  angle: number;
  sgr_a: number;
  m87: number;
}

/** Up to 3 significant digits, without trailing zeros. */
const fmtValue = (v: number) => String(Number(v.toPrecision(3)));

/** Fill the particle-count menu for a GPU scene, selecting `selected`. */
function fillCounts(sceneId: string, selected: number) {
  ui.count.replaceChildren();
  const counts = [...App.gpu_counts(sceneId)];
  if (selected > 0 && !counts.includes(selected)) counts.push(selected);
  counts.sort((a, b) => a - b);
  for (const n of counts) {
    const option = new Option(fmtCount(n), String(n));
    option.title = n.toLocaleString();
    ui.count.add(option);
  }
  ui.count.value = String(selected);
}

const thumbUrl = (id: string) => `${import.meta.env.BASE_URL}thumbs/${id}.webp`;

/** Build an element with a class and children. */
function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className: string,
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (className) e.className = className;
  e.append(...children);
  return e;
}

// ---- gallery thumbnails (development only) ----

/**
 * Frames (at 60 per simulated second for few-body scenes; GPU scenes take
 * their steps per frame) to run before taking a scene's thumbnail, where the
 * default is too early to show what the scene is about.
 */
const THUMB_FRAMES: Record<string, number> = {
  pythagorean: 600,
  kozai: 900,
  circumbinary: 600,
  cluster: 600,
  "s-stars": 600,
  bbh: 400,
  collapse: 100,
  galaxy: 600,
  toomre: 450,
  antennae: 900,
  merger: 1200,
  "minor-merger": 1200,
  "smbh-merger": 1200,
  tde: 600,
  "lensed-merger": 600,
};
const THUMB_SIZE: [number, number] = [480, 300];

/**
 * `?thumbnails` (dev server only): render every scene (or those listed,
 * `?thumbnails=kerr,merger`), crop the middle of the view to the gallery's
 * aspect ratio and hand each image to the dev server, which writes
 * public/thumbs/<id>.webp.
 */
async function makeThumbnails(app: App, ids: string[], only: string) {
  const wanted = only ? ids.filter((id) => only.split(",").includes(id)) : ids;
  const out = document.createElement("canvas");
  [out.width, out.height] = THUMB_SIZE;
  const ctx = out.getContext("2d")!;
  message.hidden = false;
  for (const [k, id] of wanted.entries()) {
    message.textContent = `Rendering thumbnail ${k + 1} of ${wanted.length}: ${id}`;
    app.load_scene(id, 0, DEFAULT_SEED);
    app.set_ray_samples(32);
    const frames = THUMB_FRAMES[id] ?? 240;
    for (let i = 0; ; i++) {
      await nextFrame();
      app.frame(1 / 60);
      const done = app.is_black_hole && !app.has_backdrop ? app.samples >= app.max_samples || i > 1200 : i >= frames;
      if (!done) continue;
      // Crop to the thumbnail's aspect ratio, in the task that drew the frame;
      // closer in for few-body orbits, whose thin lines vanish when shrunk.
      const aspect = out.width / out.height;
      const zoom = app.is_few_body ? 0.55 : 1;
      let sw = canvas.width * zoom;
      let sh = sw / aspect;
      if (sh > canvas.height * zoom) {
        sh = canvas.height * zoom;
        sw = sh * aspect;
      }
      ctx.drawImage(canvas, (canvas.width - sw) / 2, (canvas.height - sh) / 2, sw, sh, 0, 0, out.width, out.height);
      break;
    }
    const blob = await new Promise<Blob | null>((resolve) => out.toBlob(resolve, "image/webp", 0.85));
    if (!blob) throw new Error(`could not encode the ${id} thumbnail`);
    const response = await fetch(`/__thumbnail/${id}`, { method: "POST", body: blob });
    if (!response.ok) throw new Error(`the dev server did not save the ${id} thumbnail`);
  }
  message.textContent = `Saved ${wanted.length} thumbnails to web/public/thumbs/.`;
}

async function main() {
  const adapter = await detectWebGpu();
  const maxDim = adapter.limits.maxTextureDimension2D;
  await init();

  const settings = loadSettings();
  let renderScale = QUALITY[settings.quality].scale;
  fitCanvas(maxDim, renderScale);
  const sceneIds = App.scene_ids();

  let app: App;
  try {
    app = await App.create(canvas, DEFAULT_SCENE, 0, DEFAULT_SEED);
  } catch (e) {
    fail(`Could not start the renderer: ${errorText(e)}`);
  }

  const query = new URLSearchParams(location.search);
  if (import.meta.env.DEV && query.has("thumbnails")) {
    await makeThumbnails(app, sceneIds, query.get("thumbnails") ?? "");
    return;
  }

  // A scenario in the URL (a shared link) replaces the default scene.
  let urlError: string | undefined;
  try {
    app.load_scenario_query(location.search);
  } catch (e) {
    urlError = `Link not loaded: ${errorText(e)}`;
  }

  app.palette = settings.palette;
  const reducedMotion = () => settings.reducedMotion ?? reducedMotionQuery.matches;
  app.reduced_motion = reducedMotion();
  reducedMotionQuery.addEventListener("change", () => {
    app.reduced_motion = reducedMotion();
    ui.reducedMotion.checked = reducedMotion();
  });

  // ---- live plots ----
  const plotArea = (id: string) => {
    const c = $<HTMLCanvasElement>(id);
    return [c, c.nextElementSibling as HTMLElement] as const;
  };
  const energyPlot = new LinePlot(...plotArea("energy-plot"), {
    series: [{ name: "|ΔE/E₀|", color: "#338ced" }],
    log: true,
    minDecades: 3,
    floor: -16,
    format: (v) => v.toExponential(2),
  });
  // 10%, 50% and 90% mass radii: an ordinal ramp, inner (light) to outer (dark).
  const fractions = App.lagrangian_fractions();
  const lagrangianShown = [0.1, 0.5, 0.9].map((f) => fractions.findIndex((x) => Math.abs(x - f) < 1e-9));
  const lagrangianPlot = new LinePlot(
    ...plotArea("lagrangian-plot"),
    {
      series: [
        { name: "10%", color: "#9dc8f7" },
        { name: "50%", color: "#519ced" },
        { name: "90%", color: "#1b64be" },
      ],
      log: true,
      minDecades: 1,
      format: (v) => v.toPrecision(3),
    },
    $("lagrangian-legend"),
  );
  const eccPlot = new LinePlot(...plotArea("ecc-plot"), {
    series: [{ name: "e", color: "#338ced" }],
    range: [0, 1],
    format: (v) => v.toFixed(4),
  });
  const smaPlot = new LinePlot(...plotArea("sma-plot"), {
    series: [{ name: "a", color: "#338ced" }],
    format: (v) => v.toPrecision(4),
  });
  const plots = [energyPlot, lagrangianPlot, eccPlot, smaPlot];
  /** Whether this run has had a pair to plot (it may merge later). */
  let pairSeen = false;

  /** Rows that only some scenes have, shown once they have a value. */
  const showOptional = () => {
    const toggle = (attr: string, show: boolean) => {
      for (const e of document.querySelectorAll<HTMLElement>(`[${attr}]`)) e.hidden = !show;
    };
    toggle("data-prec", app.precession !== undefined);
    toggle("data-merge", app.merges > 0);
    toggle("data-sep", app.black_hole_separation !== undefined);
    pairSeen ||= app.is_few_body && app.pair_elements !== undefined;
    toggle("data-pair", pairSeen);
  };

  // ---- menus ----
  for (const id of sceneIds) ui.scene.add(new Option(App.scene_label(id), id));
  const integratorIds = App.integrator_ids();
  for (const id of integratorIds) ui.integrator.add(new Option(App.integrator_label(id), id));

  // ---- panel state from the app ----
  const showKind = () => {
    const hole = app.is_black_hole;
    ui.fewControls.hidden = !app.is_few_body;
    ui.gpuControls.hidden = !app.is_gpu;
    const watch = app.watch_e !== undefined;
    for (const e of document.querySelectorAll<HTMLElement>("[data-few]")) e.hidden = !app.is_few_body;
    for (const e of document.querySelectorAll<HTMLElement>("[data-gpu]")) e.hidden = !app.is_gpu;
    // A black hole with a live backdrop still has a simulation clock.
    for (const e of document.querySelectorAll<HTMLElement>("[data-sim]")) e.hidden = hole && !app.has_backdrop;
    showOptional();
    for (const e of document.querySelectorAll<HTMLElement>("[data-bh]")) e.hidden = !hole;
    for (const e of document.querySelectorAll<HTMLElement>("[data-gpu-compute]")) e.hidden = !app.is_gpu && !hole;
    ui.perf.simLabel.textContent = hole
      ? app.has_backdrop
        ? "tracing / backdrop (gpu)"
        : "ray tracing (gpu)"
      : "simulation (gpu)";
    ui.icLegend.textContent = hole ? "black hole and view" : "initial conditions";
    for (const e of document.querySelectorAll<HTMLElement>("[data-watch]")) e.hidden = !watch;
    // Restricted encounters: test particles feel only a few point masses, whose
    // (parabolic) orbit has E ≈ 0, so relative energy error means nothing.
    const sources = app.sources;
    const restricted = app.is_gpu && sources < app.count;
    for (const e of document.querySelectorAll<HTMLElement>("[data-restricted]")) e.hidden = !restricted;
    for (const e of document.querySelectorAll<HTMLElement>("[data-selfgrav]")) {
      e.hidden = hole || restricted || (e.dataset.gpu !== undefined && !app.is_gpu);
    }
    ui.stat.sources.textContent = `${sources} of ${app.count.toLocaleString()}`;
  };

  // Parameter controls (GPU initial conditions, black hole settings),
  // built from the scene's parameter list: sliders, or menus for choices.
  // Rows are rebuilt only when the scene changes, so a control keeps focus.
  let paramSignature = "";
  const syncParams = () => {
    const specs: ParamSpec[] = JSON.parse(app.param_specs);
    const signature = `${app.scene_id}:${specs.map((s) => s.key).join(",")}`;
    ui.icParams.hidden = specs.length === 0;
    // Black hole settings apply live (the image refines progressively);
    // GPU initial conditions take a moment to rebuild, so only on release.
    const live = app.is_black_hole;
    if (signature !== paramSignature) {
      paramSignature = signature;
      ui.icParamRows.replaceChildren(
        ...specs.map((spec) => {
          const row = el("label", "row");
          const name = el("span", "", spec.label);
          if (spec.choices.length > 0) {
            const select = document.createElement("select");
            select.dataset.key = spec.key;
            spec.choices.forEach((c, i) => select.add(new Option(c, String(i))));
            select.addEventListener("change", () => {
              app.set_param_value(spec.key, Number(select.value));
              if (live) writeUrl(app);
              else restartRun();
            });
            row.append(name, select);
            return row;
          }
          row.title = `default ${fmtValue(spec.default)}`;
          const input = document.createElement("input");
          input.type = "range";
          Object.assign(input, { min: String(spec.min), max: String(spec.max), step: String(spec.step) });
          input.dataset.key = spec.key;
          const out = document.createElement("output");
          input.addEventListener("input", () => {
            out.textContent = fmtValue(Number(input.value));
            if (live) app.set_param_value(spec.key, Number(input.value));
          });
          input.addEventListener("change", () => {
            app.set_param_value(spec.key, Number(input.value));
            if (live) writeUrl(app);
            else restartRun();
          });
          row.append(name, input, out);
          return row;
        }),
      );
    }
    for (const spec of specs) {
      const control = ui.icParamRows.querySelector<HTMLInputElement | HTMLSelectElement>(`[data-key="${spec.key}"]`);
      // Leave a control alone while the user is working it.
      if (!control || control === document.activeElement) continue;
      control.value = String(spec.value);
      if (control instanceof HTMLInputElement) {
        (control.nextElementSibling as HTMLOutputElement).textContent = fmtValue(spec.value);
      }
    }
  };

  // What the camera can follow; refilled when the scene changes.
  let followSignature = "";
  const syncFollow = () => {
    const options = app.follow_options();
    const signature = `${app.scene_id}:${options.join("|")}`;
    if (signature !== followSignature) {
      followSignature = signature;
      ui.follow.replaceChildren(new Option("nothing", ""), ...options.map((label, i) => new Option(label, String(i))));
    }
    ui.follow.value = app.follow === undefined ? "" : String(app.follow);
  };
  // The solver menu, θ (only while the tree is in use) and the stat line.
  const syncSolver = () => {
    ui.solver.value = app.solver ?? "auto";
    const tree = app.solver_in_use === "tree";
    ui.thetaRow.hidden = !tree;
    ui.theta.value = String(app.theta);
    ui.thetaValue.textContent = app.theta.toFixed(2);
    ui.stat.solver.textContent = tree ? `tree, θ ${app.theta.toFixed(2)}` : "direct";
  };
  const syncSpeed = () => {
    ui.speed.value = String(Math.log10(Math.max(app.speed, 0.1)));
    ui.speedValue.textContent = `${app.speed.toPrecision(2)} t/s`;
  };
  const syncSteps = () => {
    ui.steps.value = String(app.steps_per_frame);
    ui.stepsValue.textContent = String(app.steps_per_frame);
  };

  // ---- explain panel ----
  const renderExplain = () => {
    const id = app.scene_id;
    const x = EXPLAIN[id];
    ui.explainTitle.textContent = App.scene_label(id);
    if (!x) {
      ui.explainBody.replaceChildren(el("p", "", app.description));
      return;
    }
    const list = (items: string[], className = "") => el("ul", className, ...items.map((t) => el("li", "", t)));
    ui.explainBody.replaceChildren(
      el("h3", "", "What you're seeing"),
      el("p", "", x.see),
      el("h3", "", "Try this"),
      list(x.try),
      el("h3", "", "The physics"),
      el("p", "", x.physics),
      el("h3", "", "Read more"),
      list(x.refs, "refs"),
    );
  };
  const setExplain = (open: boolean) => {
    ui.explain.hidden = !open;
    ui.openExplain.setAttribute("aria-expanded", String(open));
    if (open) renderExplain();
  };
  ui.openExplain.addEventListener("click", () => setExplain(ui.explain.hidden !== false));
  ui.closeExplain.addEventListener("click", () => setExplain(false));

  const refreshPanel = () => {
    ui.scene.value = app.scene_id;
    ui.description.textContent = app.description;
    showKind();
    if (app.is_few_body && app.integrator) {
      ui.integrator.value = app.integrator;
      const adaptive = App.integrator_is_adaptive(app.integrator);
      ui.paramLabel.textContent = adaptive ? "accuracy η" : "step dt";
      ui.param.value = String(app.param);
      syncSpeed();
    }
    if (app.is_gpu) {
      fillCounts(app.scene_id, app.requested_count);
      ui.seed.value = String(app.seed ?? "");
      syncSteps();
      ui.gpuDt.value = String(Number(app.gpu_dt.toPrecision(4)));
      ui.softening.value = String(Number(app.softening.toPrecision(4)));
      syncSolver();
    }
    syncParams();
    syncFollow();
    ui.pause.textContent = app.paused ? "Play" : "Pause";
    if (!ui.explain.hidden) renderExplain();
    writeUrl(app);
  };
  const refreshLook = () => {
    ui.exposure.value = String(Math.log2(app.exposure));
    ui.exposureValue.textContent = `${app.exposure.toFixed(2)}×`;
    ui.bloom.value = String(app.bloom);
    ui.bloomValue.textContent = app.bloom === 0 ? "off" : app.bloom.toFixed(2);
    ui.tonemap.value = app.tonemap;
    ui.dark.value = String(app.dark_matter);
    ui.darkValue.textContent = app.dark_matter === 0 ? "hidden" : app.dark_matter.toFixed(2);
    ui.palette.value = app.palette;
    ui.quality.value = settings.quality;
    ui.reducedMotion.checked = reducedMotion();
  };
  let maxWatchE = 0;
  const resetPlots = () => {
    for (const p of plots) p.reset();
    pairSeen = false;
    maxWatchE = 0;
  };
  const restartRun = () => {
    resetPlots();
    // A new black hole starts with the default sample count.
    app.set_ray_samples(QUALITY[settings.quality].samples);
    refreshPanel();
  };
  /** Run `action`, reporting a thrown error under the scenario buttons. */
  const attempt = (action: () => void) => {
    try {
      action();
      restartRun();
    } catch (e) {
      notify(errorText(e), true);
    }
  };
  const loadScene = (id: string) => {
    app.load_scene(id, 0, DEFAULT_SEED);
    restartRun();
  };

  ui.scene.addEventListener("change", () => loadScene(ui.scene.value));
  ui.count.addEventListener("change", () => attempt(() => app.rebuild(Number(ui.count.value), undefined)));
  ui.seed.addEventListener("change", () => {
    const text = ui.seed.value.trim();
    if (!/^\d+$/.test(text)) return refreshPanel();
    attempt(() => app.rebuild(undefined, BigInt(text) & 0xffff_ffff_ffff_ffffn));
  });
  ui.reseed.addEventListener("click", () => {
    const seed = BigInt(crypto.getRandomValues(new Uint32Array(1))[0]);
    attempt(() => app.rebuild(undefined, seed));
  });

  ui.follow.addEventListener("change", () => {
    app.follow = ui.follow.value === "" ? undefined : Number(ui.follow.value);
  });
  const recenter = () => {
    app.recenter();
    ui.follow.value = "";
  };
  ui.recenter.addEventListener("click", recenter);
  /** Follow the next body in the menu (after the last: nothing). */
  const followNext = () => {
    const n = app.follow_options().length;
    if (n === 0) return;
    const next = app.follow === undefined ? 0 : app.follow + 1;
    app.follow = next < n ? next : undefined;
    syncFollow();
    toast(app.follow === undefined ? "Following nothing" : `Following ${app.follow_options()[app.follow]}`);
  };

  // ---- scenarios: file save/load and shareable links ----
  ui.save.addEventListener("click", () => {
    download(new Blob([app.scenario_json + "\n"], { type: "application/json" }), `${app.scene_id}.scenario.json`);
  });
  ui.load.addEventListener("click", () => ui.loadFile.click());
  ui.loadFile.addEventListener("change", async () => {
    const file = ui.loadFile.files?.[0];
    ui.loadFile.value = "";
    if (!file) return;
    const text = await file.text();
    attempt(() => {
      app.load_scenario_json(text);
      notify(`Loaded ${file.name}`);
    });
  });
  ui.copyLink.addEventListener("click", async () => {
    writeUrl(app);
    try {
      await navigator.clipboard.writeText(location.href);
      notify("Link copied");
    } catch {
      notify("Could not copy: the address bar has the link", true);
    }
  });
  const setIntegrator = (id: string) => {
    app.set_integrator(id, undefined);
    restartRun();
  };
  ui.integrator.addEventListener("change", () => setIntegrator(ui.integrator.value));
  ui.param.addEventListener("change", () => {
    const v = Number(ui.param.value);
    if (app.integrator && Number.isFinite(v) && v > 0) app.set_integrator(app.integrator, v);
    restartRun();
  });
  ui.speed.addEventListener("input", () => {
    app.speed = 10 ** Number(ui.speed.value);
    ui.speedValue.textContent = `${app.speed.toPrecision(2)} t/s`;
  });
  ui.speed.addEventListener("change", () => writeUrl(app));
  ui.steps.addEventListener("input", () => {
    app.steps_per_frame = Number(ui.steps.value);
    ui.stepsValue.textContent = ui.steps.value;
  });
  ui.steps.addEventListener("change", () => writeUrl(app));
  /** `[` and `]`: halve or double the speed, or one step per frame fewer or more. */
  const faster = (up: boolean) => {
    if (app.is_few_body) {
      const [lo, hi] = [Number(ui.speed.min), Number(ui.speed.max)];
      app.speed = 10 ** Math.min(hi, Math.max(lo, Math.log10(app.speed) + (up ? 1 : -1) * Math.log10(2)));
      syncSpeed();
      toast(`Speed ${app.speed.toPrecision(2)} time units per second`);
    } else if (app.is_gpu) {
      app.steps_per_frame = Math.min(Number(ui.steps.max), Math.max(1, app.steps_per_frame + (up ? 1 : -1)));
      syncSteps();
      toast(`${app.steps_per_frame} step${app.steps_per_frame === 1 ? "" : "s"} per frame`);
    } else {
      return;
    }
    writeUrl(app);
  };
  const applyGpuParams = () => {
    const dt = Number(ui.gpuDt.value);
    const eps = Number(ui.softening.value);
    if (Number.isFinite(dt) && dt > 0 && Number.isFinite(eps) && eps > 0) {
      app.set_gpu_params(dt, eps);
      // A new softening changes the potential, so the energy baseline restarts.
      resetPlots();
    }
    refreshPanel();
  };
  ui.gpuDt.addEventListener("change", applyGpuParams);
  ui.softening.addEventListener("change", applyGpuParams);
  // A different solver (or θ) changes the forces and the potential: the
  // energy baseline restarts, as for softening.
  const applySolver = () => {
    attempt(() => app.set_solver(ui.solver.value, Number(ui.theta.value)));
  };
  ui.solver.addEventListener("change", applySolver);
  ui.theta.addEventListener("input", () => (ui.thetaValue.textContent = Number(ui.theta.value).toFixed(2)));
  ui.theta.addEventListener("change", applySolver);

  ui.exposure.addEventListener("input", () => {
    app.exposure = 2 ** Number(ui.exposure.value);
    refreshLook();
  });
  ui.bloom.addEventListener("input", () => {
    app.bloom = Number(ui.bloom.value);
    refreshLook();
  });
  ui.dark.addEventListener("input", () => {
    app.dark_matter = Number(ui.dark.value);
    refreshLook();
  });
  ui.tonemap.addEventListener("change", () => {
    app.tonemap = ui.tonemap.value;
  });
  ui.palette.addEventListener("change", () => {
    app.palette = ui.palette.value;
    settings.palette = app.palette;
    saveSettings(settings);
  });
  ui.reducedMotion.addEventListener("change", () => {
    settings.reducedMotion = ui.reducedMotion.checked;
    app.reduced_motion = ui.reducedMotion.checked;
    saveSettings(settings);
  });

  // ---- resolution and quality ----
  let recording: Recording | null = null;
  let resizePending = false;
  const applySize = () => {
    // The video keeps the size it started with.
    if (recording) {
      resizePending = true;
      return;
    }
    const [w, h] = fitCanvas(maxDim, renderScale);
    app.resize(w, h);
    ui.perf.res.textContent = `${w} × ${h}${renderScale < 1 ? ` (${Math.round(renderScale * 100)}%)` : ""}`;
  };
  ui.quality.addEventListener("change", () => {
    settings.quality = ui.quality.value as Quality;
    saveSettings(settings);
    renderScale = QUALITY[settings.quality].scale;
    app.set_ray_samples(QUALITY[settings.quality].samples);
    applySize();
  });

  /**
   * Auto quality, judged 4×/s from the frame rate: a second of slow frames
   * first trims the GPU steps per frame if the simulation is what takes the
   * time, else lowers the resolution; three seconds of fast frames raise it
   * again, but not back to a scale that was too slow in the last 20 s.
   */
  const auto = { slow: 0, fast: 0, ceiling: 1, ceilingUntil: 0 };
  const autoQuality = (fps: number, now: number) => {
    if (settings.quality !== "auto" || recording || document.hidden) return;
    // A converged black hole image costs nothing, whatever its size.
    const idle = app.is_black_hole && !app.has_backdrop && app.samples >= app.max_samples;
    if (fps < 45) {
      auto.slow++;
      auto.fast = 0;
    } else if (fps > 56 && !idle) {
      auto.fast++;
      auto.slow = 0;
    } else {
      auto.slow = auto.fast = 0;
    }
    if (auto.slow >= 4) {
      auto.slow = 0;
      const sim = app.sim_time_ms;
      if (app.is_gpu && sim !== undefined && sim > 12 && app.steps_per_frame > 1) {
        app.steps_per_frame = Math.max(1, Math.floor(app.steps_per_frame / 2));
        syncSteps();
        writeUrl(app);
        toast(`Auto quality: ${app.steps_per_frame} steps per frame to keep up the frame rate`, 4000);
      } else if (renderScale > MIN_AUTO_SCALE) {
        auto.ceiling = renderScale;
        auto.ceilingUntil = now + 20_000;
        renderScale = Math.max(MIN_AUTO_SCALE, renderScale - 0.125);
        applySize();
      }
    } else if (auto.fast >= 12 && renderScale < 1) {
      auto.fast = 0;
      const next = Math.min(1, renderScale + 0.125);
      if (next < auto.ceiling || now > auto.ceilingUntil) {
        renderScale = next;
        applySize();
      }
    }
  };

  // ---- pause, reset, panel ----
  const togglePause = () => {
    app.paused = !app.paused;
    ui.pause.textContent = app.paused ? "Play" : "Pause";
  };
  const reset = () => {
    app.reset();
    resetPlots();
  };
  const togglePanel = () => {
    const body = ui.panelBody;
    body.hidden = !body.hidden;
    ui.collapse.setAttribute("aria-expanded", String(!body.hidden));
    ui.collapse.textContent = body.hidden ? "+" : "–";
    ui.collapse.title = body.hidden ? "Show panel (P)" : "Hide panel (P)";
  };
  ui.collapse.addEventListener("click", togglePanel);
  ui.pause.addEventListener("click", togglePause);
  ui.reset.addEventListener("click", reset);

  // ---- dialogs: gallery, help, record ----
  for (const dialog of [ui.gallery, ui.help, ui.record]) {
    for (const b of dialog.querySelectorAll<HTMLButtonElement>("[data-close]")) {
      b.addEventListener("click", () => dialog.close());
    }
    // A click on the backdrop (outside the box) closes it.
    dialog.addEventListener("click", (e) => {
      if (e.target !== dialog) return;
      const r = dialog.getBoundingClientRect();
      const inside = e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
      if (!inside) dialog.close();
    });
  }

  const buildGallery = () => {
    const known = new Set(sceneIds);
    const groups = GROUPS.map((g) => ({ title: g.title, ids: g.ids.filter((id) => known.has(id)) }));
    const listed = new Set(groups.flatMap((g) => g.ids));
    const rest = sceneIds.filter((id) => !listed.has(id));
    if (rest.length > 0) groups.push({ title: "More", ids: rest });
    ui.gallerySections.replaceChildren(
      ...groups
        .filter((g) => g.ids.length > 0)
        .map((g) => {
          const cards = g.ids.map((id) => {
            const img = document.createElement("img");
            img.className = "thumb";
            img.alt = "";
            img.loading = "lazy";
            img.decoding = "async";
            img.src = thumbUrl(id);
            // No thumbnail yet: keep the plain placeholder.
            img.addEventListener("error", () => img.replaceWith(el("div", "thumb")));
            const card = el(
              "button",
              "card",
              img,
              el("strong", "", App.scene_label(id)),
              el("span", "", EXPLAIN[id]?.summary ?? ""),
            );
            card.type = "button";
            card.dataset.id = id;
            card.addEventListener("click", () => {
              loadScene(id);
              ui.gallery.close();
            });
            return card;
          });
          return el("section", "", el("h3", "", g.title), el("div", "cards", ...cards));
        }),
    );
  };
  buildGallery();
  const openGallery = () => {
    let current: HTMLElement | null = null;
    for (const card of ui.gallerySections.querySelectorAll<HTMLElement>(".card")) {
      const here = card.dataset.id === app.scene_id;
      card.setAttribute("aria-current", String(here));
      if (here) current = card;
    }
    ui.gallery.showModal();
    current?.focus();
    current?.scrollIntoView({ block: "nearest" });
  };
  ui.openGallery.addEventListener("click", openGallery);
  ui.openHelp.addEventListener("click", () => ui.help.showModal());

  // ---- capture ----
  let snapshotPending = false;
  ui.snapshot.addEventListener("click", () => (snapshotPending = true));

  const openRecord = () => {
    if (recording) return;
    ui.recForm.hidden = false;
    ui.recProgress.hidden = true;
    const ok = canRecord();
    ui.recStart.disabled = !ok;
    ui.recSize.textContent = ok
      ? `${canvas.width} × ${canvas.height} pixels. Set the quality to high for full resolution.`
      : "This browser has no WebCodecs video encoder: try a recent Chrome, Edge or Safari.";
    ui.record.showModal();
  };
  ui.openRecord.addEventListener("click", openRecord);
  ui.recForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const opts = {
      seconds: Number(ui.recSeconds.value),
      fps: Number(ui.recFps.value),
      bitrate: Number(ui.recBitrate.value) * 1e6,
    };
    const frames = Math.round(opts.seconds * opts.fps);
    ui.recForm.hidden = true;
    ui.recProgress.hidden = false;
    ui.recBar.value = 0;
    ui.recStatus.textContent = `frame 0 of ${frames}`;
    ui.recCancel.focus();
    const rec = new Recording();
    recording = rec;
    try {
      const blob = await rec.run(
        canvas,
        opts,
        (dt) => app.frame(dt),
        (done) => {
          ui.recBar.value = done;
          ui.recStatus.textContent = `frame ${Math.round(done * frames)} of ${frames}`;
        },
      );
      if (blob) {
        download(blob, `${app.scene_id}_${stamp()}.webm`);
        toast(`Saved a ${opts.seconds} s video (${(blob.size / 1e6).toFixed(1)} MB)`, 4000);
      } else {
        toast("Recording cancelled");
      }
    } catch (err) {
      toast(`Recording failed: ${errorText(err)}`, 8000);
    } finally {
      recording = null;
      ui.record.close();
      if (resizePending) {
        resizePending = false;
        applySize();
      }
    }
  });
  ui.recCancel.addEventListener("click", () => recording?.cancel());
  // Esc or a click outside while recording stops the recording too.
  ui.record.addEventListener("close", () => recording?.cancel());

  // ---- keyboard ----
  window.addEventListener("keydown", (e) => {
    const target = e.target as HTMLElement;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (target.matches("input, select, textarea")) return;
    // Open modal dialogs handle their own keys (Esc closes them).
    if (document.querySelector("dialog[open]")) return;
    const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const actions: Record<string, () => void> = {
      " ": togglePause,
      r: reset,
      c: recenter,
      f: followNext,
      g: openGallery,
      e: () => setExplain(ui.explain.hidden !== false),
      h: () => ui.help.showModal(),
      "?": () => ui.help.showModal(),
      p: togglePanel,
      s: () => (snapshotPending = true),
      v: openRecord,
      "[": () => faster(false),
      "]": () => faster(true),
      Escape: () => setExplain(false),
    };
    const digit = Number(key);
    if (Number.isInteger(digit) && digit >= 1 && digit <= integratorIds.length && key !== " ") {
      if (app.is_few_body) {
        setIntegrator(integratorIds[digit - 1]);
        toast(App.integrator_label(integratorIds[digit - 1]));
      }
      return;
    }
    const action = actions[key];
    if (!action) return;
    e.preventDefault();
    action();
  });

  message.hidden = true;
  panel.hidden = false;
  // Browsers hide the device name from wgpu; adapter.info has the vendor and architecture.
  const { vendor, architecture, description } = adapter.info;
  ui.perf.adapter.textContent = [vendor, architecture].filter(Boolean).join(" ") || description || app.adapter;
  // Small screens start with the bottom sheet folded, so the view shows.
  if (window.matchMedia("(max-width: 640px)").matches) togglePanel();
  app.set_ray_samples(QUALITY[settings.quality].samples);
  refreshPanel();
  refreshLook();
  if (urlError) notify(urlError, true);

  // ---- view input ----
  // Mouse: left-drag orbits, right/middle or shift-drag pans, a click picks.
  // Touch: one finger orbits (a tap picks), two pinch to zoom and pan.
  new ResizeObserver(applySize).observe(canvas);
  applySize();

  const pointers = new Map<number, { x: number; y: number }>();
  let drag: "orbit" | "pan" | "pinch" | null = null;
  let dragDistance = 0;
  let pinch = { distance: 0, x: 0, y: 0 };
  const pinchState = () => {
    const [a, b] = [...pointers.values()];
    return { distance: Math.hypot(a.x - b.x, a.y - b.y), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  };
  /** Canvas pixels per CSS pixel. */
  const pixelScale = () => canvas.width / Math.max(1, canvas.clientWidth);

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("pointerdown", (e) => {
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    canvas.setPointerCapture(e.pointerId);
    if (pointers.size === 1) {
      drag = e.button === 0 && !e.shiftKey ? "orbit" : "pan";
      dragDistance = 0;
    } else if (pointers.size === 2) {
      drag = "pinch";
      pinch = pinchState();
    }
  });
  const release = (e: PointerEvent, cancelled: boolean) => {
    if (!pointers.has(e.pointerId)) return;
    // A left click or tap that barely moved picks something to follow.
    if (!cancelled && drag === "orbit" && pointers.size === 1 && dragDistance < CLICK_SLOP) {
      const rect = canvas.getBoundingClientRect();
      const s = pixelScale();
      const radius = e.pointerType === "touch" ? PICK_RADIUS_TOUCH : PICK_RADIUS;
      const k = app.pick((e.clientX - rect.left) * s, (e.clientY - rect.top) * s, radius * s);
      if (k !== undefined) {
        app.follow = k;
        ui.follow.value = String(k);
      }
    }
    pointers.delete(e.pointerId);
    if (pointers.size === 1 && drag === "pinch") {
      // The remaining finger carries on orbiting, but can no longer tap.
      drag = "orbit";
      dragDistance = Infinity;
    } else if (pointers.size === 0) {
      drag = null;
    }
  };
  canvas.addEventListener("pointerup", (e) => release(e, false));
  canvas.addEventListener("pointercancel", (e) => release(e, true));
  canvas.addEventListener("pointermove", (e) => {
    const p = pointers.get(e.pointerId);
    if (!p || !drag) return;
    const dx = e.clientX - p.x;
    const dy = e.clientY - p.y;
    p.x = e.clientX;
    p.y = e.clientY;
    if (drag === "pinch") {
      if (pointers.size < 2) return;
      const now = pinchState();
      // Zoom by the ratio of finger spreads; pan with their midpoint.
      if (now.distance > 0 && pinch.distance > 0) app.zoom((pinch.distance / now.distance - 1) * 1000);
      const s = pixelScale();
      app.pan((now.x - pinch.x) * s, (now.y - pinch.y) * s);
      pinch = now;
      return;
    }
    dragDistance += Math.hypot(dx, dy);
    if (drag === "orbit") app.orbit(dx, dy);
    else app.pan(dx * pixelScale(), dy * pixelScale());
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const scale = e.deltaMode === WheelEvent.DOM_DELTA_LINE ? 33 : 1;
      app.zoom(e.deltaY * scale);
    },
    { passive: false },
  );

  // ---- render loop; text readouts refresh 4×/s, the plots 10×/s ----
  let last = performance.now();
  let frames = 0;
  let cpuSum = 0;
  let stepSum = 0;
  let statsTime = last;
  let plotTime = last;
  let lastEnergyTime: number | undefined;

  const tick = (now: number) => {
    requestAnimationFrame(tick);
    const dt = Math.min((now - last) / 1000, 0.1);
    last = now;
    // While recording, the recorder advances and draws each frame.
    if (recording) {
      frames = cpuSum = stepSum = 0;
      statsTime = now;
      return;
    }

    const t0 = performance.now();
    app.frame(dt);
    cpuSum += performance.now() - t0;
    frames++;
    stepSum += app.steps_last_frame;
    // The canvas holds this frame only until the task ends.
    if (snapshotPending) {
      snapshotPending = false;
      snapshot(canvas)
        .then((blob) => {
          download(blob, `${app.scene_id}_${stamp()}.png`);
          toast(`Saved a ${canvas.width} × ${canvas.height} PNG`);
        })
        .catch((e) => toast(`Screenshot failed: ${errorText(e)}`, 6000));
    }

    // GPU scenes measure asynchronously: plot each measurement once.
    const et = app.energy_time;
    if (et !== undefined && et !== lastEnergyTime) {
      const error = app.energy_error;
      if (error !== undefined) energyPlot.push(et, [error]);
      const radii = app.lagrangian;
      if (radii) lagrangianPlot.push(et, lagrangianShown.map((k) => radii[k]));
      lastEnergyTime = et;
    }
    if (app.is_few_body) {
      const pair = app.pair_elements;
      if (pair) {
        smaPlot.push(app.time, [pair[0]]);
        eccPlot.push(app.time, [pair[1]]);
      }
    }
    const watchE = app.watch_e;
    if (watchE !== undefined) maxWatchE = Math.max(maxWatchE, watchE);
    if (now - plotTime >= 100) {
      if (!ui.panelBody.hidden) for (const p of plots) p.draw();
      plotTime = now;
    }

    if (now - statsTime >= 250) {
      const elapsed = (now - statsTime) / 1000;
      const fps = frames / elapsed;
      autoQuality(fps, now);
      ui.perf.fps.textContent = fps.toFixed(0);
      ui.perf.cpu.textContent = fmtMs(cpuSum / frames);
      ui.perf.gpu.textContent = fmtMs(app.gpu_time_ms);
      if (app.is_black_hole) {
        const r: Radii = JSON.parse(app.radii);
        ui.stat.horizon.textContent = `${r.horizon.toFixed(3)} M`;
        ui.stat.isco.textContent = `${r.isco.toFixed(3)} M`;
        ui.stat.photon.textContent = `${r.photon_prograde.toFixed(2)}, ${r.photon_retrograde.toFixed(2)} M`;
        const shadow = app.shadow;
        if (shadow !== undefined) {
          const s: Shadow = JSON.parse(shadow);
          ui.stat.shadow.textContent = `${s.diameter.toFixed(2)} M (${s.width.toFixed(2)} × ${s.height.toFixed(2)})`;
          ui.stat.shadowShift.textContent = `${s.shift.toFixed(2)} M`;
          ui.stat.shadowAngle.textContent = `${(2 * s.angle).toFixed(1)}°`;
          ui.stat.sgrA.textContent = `${s.sgr_a.toFixed(1)} µas`;
          ui.stat.m87.textContent = `${s.m87.toFixed(1)} µas`;
        }
        const done = app.samples >= app.max_samples;
        ui.stat.samples.textContent = done ? `${app.max_samples} (done)` : `${app.samples} of ${app.max_samples}`;
        // Once converged only the backdrop (if any) still computes.
        ui.perf.sim.textContent = done && !app.has_backdrop ? "idle" : fmtMs(app.sim_time_ms);
        // The camera moves inclination and distance: keep the sliders and
        // the shareable link in step.
        syncParams();
        const q = `?${app.scenario_query}`;
        if (q !== location.search) writeUrl(app);
      }
      const unit = app.time_unit;
      ui.stat.time.textContent = unit ? `${formatTime(app.time)} ${unit}` : formatTime(app.time);
      showOptional();
      const precession = app.precession;
      if (precession !== undefined) {
        const p: Precession = JSON.parse(precession);
        const arcmin = (x: number | null) => (x === null ? "…" : `${x.toFixed(2)}′`);
        const gr = p.predicted === null ? "" : ` (GR ${arcmin(p.predicted)})`;
        ui.stat.prec.textContent =
          p.orbits === 0
            ? `measuring…${gr}`
            : `${arcmin(p.mean)} / orbit${gr}, ${p.orbits} orbit${p.orbits === 1 ? "" : "s"}`;
        ui.stat.precOrbit.textContent =
          p.a === null || p.e === null ? "merged" : `${p.a.toPrecision(4)}, ${p.e.toFixed(4)}`;
      }
      ui.stat.merges.textContent = String(app.merges);
      const sep = app.black_hole_separation;
      if (sep !== undefined) ui.stat.sep.textContent = sep.toPrecision(3);
      ui.stat.energy.textContent = fmtExp(app.energy_error);
      if (app.is_few_body) {
        ui.stat.steps.textContent = app.capped ? `${app.steps_last_frame} (capped)` : String(app.steps_last_frame);
        ui.stat.steps.classList.toggle("warn", app.capped);
        ui.stat.dt.textContent = fmtExp(app.last_dt);
        ui.stat.angmom.textContent = fmtExp(app.angular_momentum_error);
        const inc = app.watch_inclination;
        if (watchE !== undefined && inc !== undefined) {
          ui.stat.watchE.textContent = watchE.toFixed(3);
          ui.stat.watchEmax.textContent = maxWatchE.toFixed(3);
          ui.stat.watchInc.textContent = `${inc.toFixed(1)}°`;
        }
      } else if (app.is_gpu || app.has_backdrop) {
        ui.stat.steps.textContent = (stepSum / frames).toFixed(1);
        ui.stat.steps.classList.remove("warn");
        const v = app.virial_ratio;
        ui.stat.virial.textContent = v === undefined ? "…" : v.toFixed(3);
        if (app.is_gpu) ui.perf.sim.textContent = fmtMs(app.sim_time_ms);
      }
      frames = 0;
      cpuSum = 0;
      stepSum = 0;
      statsTime = now;
    }
  };
  requestAnimationFrame(tick);
}

main().catch((e) => console.error(e));
