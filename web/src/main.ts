import init, { App } from "./wasm/sandbox.js";
import { EnergyPlot, formatTime } from "./energy-plot";

const DEFAULT_SCENE = "figure8";
const DEFAULT_SEED = 1n;
/** Click-to-follow: how close (CSS pixels) a click must land, and how far the pointer may move before it counts as a drag. */
const PICK_RADIUS = 16;
const CLICK_SLOP = 4;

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

/** Match the canvas's pixel size to its CSS size times the device pixel ratio. */
function fitCanvas(maxDim: number): [number, number] {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.min(maxDim, Math.round(canvas.clientWidth * dpr)));
  const h = Math.max(1, Math.min(maxDim, Math.round(canvas.clientHeight * dpr)));
  canvas.width = w;
  canvas.height = h;
  return [w, h];
}

const fmtExp = (x: number | undefined) => (x === undefined ? "…" : x === 0 ? "0" : x.toExponential(2));
const fmtMs = (x: number | undefined) => (x === undefined ? "n/a" : `${x.toFixed(2)} ms`);
const fmtCount = (n: number) =>
  n % 1048576 === 0 ? `${n / 1048576}M` : n % 1024 === 0 ? `${n / 1024}k` : n.toLocaleString();

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));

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

async function main() {
  const adapter = await detectWebGpu();
  const maxDim = adapter.limits.maxTextureDimension2D;
  await init();

  fitCanvas(maxDim);
  const sceneIds = App.scene_ids();

  let app: App;
  try {
    app = await App.create(canvas, DEFAULT_SCENE, 0, DEFAULT_SEED);
  } catch (e) {
    fail(`Could not start the renderer: ${errorText(e)}`);
  }
  // A scenario in the URL (a shared link) replaces the default scene.
  let urlError: string | undefined;
  try {
    app.load_scenario_query(location.search);
  } catch (e) {
    urlError = `Link not loaded: ${errorText(e)}`;
  }

  /** Rows that only some scenes have, shown once they have a value. */
  const showOptional = () => {
    const toggle = (attr: string, show: boolean) => {
      for (const el of document.querySelectorAll<HTMLElement>(`[${attr}]`)) el.hidden = !show;
    };
    toggle("data-prec", app.precession !== undefined);
    toggle("data-merge", app.merges > 0);
    toggle("data-sep", app.black_hole_separation !== undefined);
  };

  const plot = new EnergyPlot($<HTMLCanvasElement>("energy-plot"), $("plot-tooltip"));

  // ---- menus ----
  for (const id of sceneIds) ui.scene.add(new Option(App.scene_label(id), id));
  for (const id of App.integrator_ids()) ui.integrator.add(new Option(App.integrator_label(id), id));

  // ---- panel state from the app ----
  const showKind = () => {
    const hole = app.is_black_hole;
    ui.fewControls.hidden = !app.is_few_body;
    ui.gpuControls.hidden = !app.is_gpu;
    const watch = app.watch_e !== undefined;
    for (const el of document.querySelectorAll<HTMLElement>("[data-few]")) el.hidden = !app.is_few_body;
    for (const el of document.querySelectorAll<HTMLElement>("[data-gpu]")) el.hidden = !app.is_gpu;
    // A black hole with a live backdrop still has a simulation clock.
    for (const el of document.querySelectorAll<HTMLElement>("[data-sim]")) el.hidden = hole && !app.has_backdrop;
    showOptional();
    for (const el of document.querySelectorAll<HTMLElement>("[data-bh]")) el.hidden = !hole;
    for (const el of document.querySelectorAll<HTMLElement>("[data-gpu-compute]")) el.hidden = !app.is_gpu && !hole;
    ui.perf.simLabel.textContent = hole
      ? app.has_backdrop
        ? "tracing / backdrop (gpu)"
        : "ray tracing (gpu)"
      : "simulation (gpu)";
    ui.icLegend.textContent = hole ? "black hole and view" : "initial conditions";
    for (const el of document.querySelectorAll<HTMLElement>("[data-watch]")) el.hidden = !watch;
    // Restricted encounters: test particles feel only a few point masses, whose
    // (parabolic) orbit has E ≈ 0, so relative energy error means nothing.
    const sources = app.sources;
    const restricted = app.is_gpu && sources < app.count;
    for (const el of document.querySelectorAll<HTMLElement>("[data-restricted]")) el.hidden = !restricted;
    for (const el of document.querySelectorAll<HTMLElement>("[data-selfgrav]")) {
      el.hidden = hole || restricted || (el.dataset.gpu !== undefined && !app.is_gpu);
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
          const row = document.createElement("label");
          row.className = "row";
          const name = document.createElement("span");
          name.textContent = spec.label;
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
      const el = ui.icParamRows.querySelector<HTMLInputElement | HTMLSelectElement>(`[data-key="${spec.key}"]`);
      // Leave a control alone while the user is working it.
      if (!el || el === document.activeElement) continue;
      el.value = String(spec.value);
      if (el instanceof HTMLInputElement) {
        (el.nextElementSibling as HTMLOutputElement).textContent = fmtValue(spec.value);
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
  const refreshPanel = () => {
    ui.scene.value = app.scene_id;
    ui.description.textContent = app.description;
    showKind();
    if (app.is_few_body && app.integrator) {
      ui.integrator.value = app.integrator;
      const adaptive = App.integrator_is_adaptive(app.integrator);
      ui.paramLabel.textContent = adaptive ? "accuracy η" : "step dt";
      ui.param.value = String(app.param);
      ui.speed.value = String(Math.log10(Math.max(app.speed, 0.1)));
      ui.speedValue.textContent = `${app.speed.toPrecision(2)} t/s`;
    }
    if (app.is_gpu) {
      fillCounts(app.scene_id, app.requested_count);
      ui.seed.value = String(app.seed ?? "");
      ui.steps.value = String(app.steps_per_frame);
      ui.stepsValue.textContent = String(app.steps_per_frame);
      ui.gpuDt.value = String(Number(app.gpu_dt.toPrecision(4)));
      ui.softening.value = String(Number(app.softening.toPrecision(4)));
      syncSolver();
    }
    syncParams();
    syncFollow();
    ui.pause.textContent = app.paused ? "Play" : "Pause";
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
  };
  let maxWatchE = 0;
  const restartRun = () => {
    plot.reset();
    maxWatchE = 0;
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

  ui.scene.addEventListener("change", () => {
    app.load_scene(ui.scene.value, 0, DEFAULT_SEED);
    restartRun();
  });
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

  // ---- scenarios: file save/load and shareable links ----
  ui.save.addEventListener("click", () => {
    const blob = new Blob([app.scenario_json + "\n"], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${app.scene_id}.scenario.json`;
    a.click();
    URL.revokeObjectURL(a.href);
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
  ui.integrator.addEventListener("change", () => {
    app.set_integrator(ui.integrator.value, undefined);
    restartRun();
  });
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
  const applyGpuParams = () => {
    const dt = Number(ui.gpuDt.value);
    const eps = Number(ui.softening.value);
    if (Number.isFinite(dt) && dt > 0 && Number.isFinite(eps) && eps > 0) {
      app.set_gpu_params(dt, eps);
      // A new softening changes the potential, so the energy baseline restarts.
      plot.reset();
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

  const togglePause = () => {
    app.paused = !app.paused;
    ui.pause.textContent = app.paused ? "Play" : "Pause";
  };
  const reset = () => {
    app.reset();
    plot.reset();
    maxWatchE = 0;
  };
  const collapse = $<HTMLButtonElement>("collapse");
  collapse.addEventListener("click", () => {
    const body = $("panel-body");
    body.hidden = !body.hidden;
    collapse.setAttribute("aria-expanded", String(!body.hidden));
    collapse.textContent = body.hidden ? "+" : "–";
    collapse.title = body.hidden ? "Show panel" : "Hide panel";
  });
  ui.pause.addEventListener("click", togglePause);
  ui.reset.addEventListener("click", reset);
  window.addEventListener("keydown", (e) => {
    const target = e.target as HTMLElement;
    if (target.matches("input, select, textarea")) return;
    if (e.code === "Space") {
      e.preventDefault();
      togglePause();
    } else if (e.key === "r" || e.key === "R") {
      reset();
    } else if (e.key === "c" || e.key === "C") {
      recenter();
    }
  });

  message.hidden = true;
  panel.hidden = false;
  // Browsers hide the device name from wgpu; adapter.info has the vendor and architecture.
  const { vendor, architecture, description } = adapter.info;
  ui.perf.adapter.textContent = [vendor, architecture].filter(Boolean).join(" ") || description || app.adapter;
  refreshPanel();
  refreshLook();
  if (urlError) notify(urlError, true);

  // ---- view input: left-drag orbits, right/middle or shift-drag pans ----
  new ResizeObserver(() => {
    const [w, h] = fitCanvas(maxDim);
    app.resize(w, h);
  }).observe(canvas);

  let drag: "orbit" | "pan" | null = null;
  let dragDistance = 0;
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("pointerdown", (e) => {
    drag = e.button === 0 && !e.shiftKey ? "orbit" : "pan";
    dragDistance = 0;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointerup", (e) => {
    // A left click that barely moved picks something to follow.
    if (drag === "orbit" && dragDistance < CLICK_SLOP) {
      const rect = canvas.getBoundingClientRect();
      const sx = canvas.width / rect.width;
      const k = app.pick((e.clientX - rect.left) * sx, (e.clientY - rect.top) * sx, PICK_RADIUS * sx);
      if (k !== undefined) {
        app.follow = k;
        ui.follow.value = String(k);
      }
    }
    drag = null;
  });
  canvas.addEventListener("pointercancel", () => (drag = null));
  canvas.addEventListener("pointermove", (e) => {
    const dpr = window.devicePixelRatio || 1;
    if (drag) dragDistance += Math.hypot(e.movementX, e.movementY);
    if (drag === "orbit") app.orbit(e.movementX, e.movementY);
    else if (drag === "pan") app.pan(e.movementX * dpr, e.movementY * dpr);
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

  // ---- render loop; text readouts refresh 4×/s, the plot 10×/s ----
  let last = performance.now();
  let frames = 0;
  let cpuSum = 0;
  let stepSum = 0;
  let statsTime = last;
  let plotTime = last;
  let lastEnergyTime: number | undefined;

  const tick = (now: number) => {
    const dt = Math.min((now - last) / 1000, 0.1);
    last = now;

    const t0 = performance.now();
    app.frame(dt);
    cpuSum += performance.now() - t0;
    frames++;
    stepSum += app.steps_last_frame;

    // GPU scenes measure energy asynchronously: plot each measurement once.
    const et = app.energy_time;
    const error = app.energy_error;
    if (et !== undefined && error !== undefined && et !== lastEnergyTime) {
      plot.push(et, error);
      lastEnergyTime = et;
    }
    const watchE = app.watch_e;
    if (watchE !== undefined) maxWatchE = Math.max(maxWatchE, watchE);
    if (now - plotTime >= 100) {
      plot.draw();
      plotTime = now;
    }

    if (now - statsTime >= 250) {
      const elapsed = (now - statsTime) / 1000;
      ui.perf.fps.textContent = (frames / elapsed).toFixed(0);
      ui.perf.cpu.textContent = fmtMs(cpuSum / frames);
      ui.perf.gpu.textContent = fmtMs(app.gpu_time_ms);
      if (app.is_black_hole) {
        const r: Radii = JSON.parse(app.radii);
        ui.stat.horizon.textContent = `${r.horizon.toFixed(3)} M`;
        ui.stat.isco.textContent = `${r.isco.toFixed(3)} M`;
        ui.stat.photon.textContent = `${r.photon_prograde.toFixed(2)}, ${r.photon_retrograde.toFixed(2)} M`;
        const done = app.samples >= app.max_samples;
        ui.stat.samples.textContent = done ? `${app.max_samples} (done)` : `${app.samples} of ${app.max_samples}`;
        // Once converged only the backdrop (if any) still computes.
        ui.perf.sim.textContent = done && !app.has_backdrop ? "idle" : fmtMs(app.sim_time_ms);
        // The camera moves inclination and distance: keep the sliders and
        // the shareable link in step.
        syncParams();
        const query = `?${app.scenario_query}`;
        if (query !== location.search) writeUrl(app);
      }
      const unit = app.time_unit;
      ui.stat.time.textContent = unit ? `${formatTime(app.time)} ${unit}` : formatTime(app.time);
      showOptional();
      const precession = app.precession;
      if (precession !== undefined) {
        const p: Precession = JSON.parse(precession);
        const arcmin = (x: number | null) => (x === null ? "…" : `${x.toFixed(2)}′`);
        const gr = p.predicted === null ? "" : ` (GR ${arcmin(p.predicted)})`;
        ui.stat.prec.textContent = p.orbits === 0 ? `measuring…${gr}` : `${arcmin(p.mean)} / orbit${gr}, ${p.orbits} orbit${p.orbits === 1 ? "" : "s"}`;
        ui.stat.precOrbit.textContent = p.a === null || p.e === null ? "merged" : `${p.a.toPrecision(4)}, ${p.e.toFixed(4)}`;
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
        const q = app.virial_ratio;
        ui.stat.virial.textContent = q === undefined ? "…" : q.toFixed(3);
        if (app.is_gpu) ui.perf.sim.textContent = fmtMs(app.sim_time_ms);
      }
      frames = 0;
      cpuSum = 0;
      stepSum = 0;
      statsTime = now;
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

main().catch((e) => console.error(e));
