import init, { App } from "./wasm/sandbox.js";
import { EnergyPlot, formatTime } from "./energy-plot";

const DEFAULT_SCENE = "figure8";
const DEFAULT_COUNT = 10_000;
const SEED = 1n;

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>("view");
const message = $<HTMLDivElement>("message");
const panel = $("panel");
const ui = {
  scene: $<HTMLSelectElement>("scene"),
  description: $("description"),
  simControls: $("sim-controls"),
  staticControls: $("static-controls"),
  integrator: $<HTMLSelectElement>("integrator"),
  paramLabel: $("param-label"),
  param: $<HTMLInputElement>("param"),
  speed: $<HTMLInputElement>("speed"),
  speedValue: $<HTMLOutputElement>("speed-value"),
  pause: $<HTMLButtonElement>("pause"),
  reset: $<HTMLButtonElement>("reset"),
  count: $<HTMLSelectElement>("count"),
  stat: {
    time: $("stat-time"),
    steps: $("stat-steps"),
    dt: $("stat-dt"),
    energy: $("stat-energy"),
    angmom: $("stat-angmom"),
  },
  perf: {
    adapter: $("perf-adapter"),
    fps: $("perf-fps"),
    cpu: $("perf-cpu"),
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

const fmtExp = (x: number) => (x === 0 ? "0" : x.toExponential(2));

/** URL state: ?scene=…&integrator=…&n=… */
const params = new URLSearchParams(location.search);
function writeUrl(app: App) {
  const url = new URL(location.href);
  url.search = "";
  url.searchParams.set("scene", app.scene_id);
  if (app.is_simulation && app.integrator) url.searchParams.set("integrator", app.integrator);
  if (!app.is_simulation) url.searchParams.set("n", ui.count.value);
  history.replaceState(null, "", url);
}

function requestedCount(): number {
  const n = Number(params.get("n"));
  return Number.isFinite(n) && n > 0 ? Math.min(Math.floor(n), 4_000_000) : DEFAULT_COUNT;
}

async function main() {
  const adapter = await detectWebGpu();
  const maxDim = adapter.limits.maxTextureDimension2D;
  await init();

  fitCanvas(maxDim);
  const sceneIds = App.scene_ids();
  const sceneParam = params.get("scene");
  const initialScene = sceneParam && sceneIds.includes(sceneParam) ? sceneParam : DEFAULT_SCENE;
  const count = requestedCount();

  let app: App;
  try {
    app = await App.create(canvas, initialScene, count, SEED);
  } catch (e) {
    fail(`Could not start the renderer: ${e instanceof Error ? e.message : String(e)}`);
  }
  const integratorParam = params.get("integrator");
  if (app.is_simulation && integratorParam && App.integrator_ids().includes(integratorParam)) {
    app.set_integrator(integratorParam, undefined);
  }

  const plot = new EnergyPlot($<HTMLCanvasElement>("energy-plot"), $("plot-tooltip"));

  // ---- menus ----
  for (const id of sceneIds) ui.scene.add(new Option(App.scene_label(id), id));
  for (const id of App.integrator_ids()) ui.integrator.add(new Option(App.integrator_label(id), id));
  if (![...ui.count.options].some((o) => Number(o.value) === count)) {
    ui.count.add(new Option(count.toLocaleString(), String(count)));
  }
  ui.count.value = String(count);

  // ---- panel state from the app ----
  const refreshPanel = () => {
    ui.scene.value = app.scene_id;
    ui.description.textContent = app.description;
    ui.simControls.hidden = !app.is_simulation;
    ui.staticControls.hidden = app.is_simulation;
    if (app.is_simulation && app.integrator) {
      ui.integrator.value = app.integrator;
      const adaptive = App.integrator_is_adaptive(app.integrator);
      ui.paramLabel.textContent = adaptive ? "accuracy η" : "step dt";
      ui.param.value = String(app.param);
      ui.speed.value = String(Math.log10(Math.max(app.speed, 0.1)));
      ui.speedValue.textContent = `${app.speed.toPrecision(2)} t/s`;
      ui.pause.textContent = app.paused ? "Play" : "Pause";
    }
    writeUrl(app);
  };
  const restartRun = () => {
    plot.reset();
    refreshPanel();
  };

  ui.scene.addEventListener("change", () => {
    app.load_scene(ui.scene.value, Number(ui.count.value), SEED);
    restartRun();
  });
  ui.count.addEventListener("change", () => {
    app.load_scene(app.scene_id, Number(ui.count.value), SEED);
    restartRun();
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
  const togglePause = () => {
    app.paused = !app.paused;
    ui.pause.textContent = app.paused ? "Play" : "Pause";
  };
  const reset = () => {
    app.reset();
    plot.reset();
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
    if (target.matches("input, select, textarea") || !app.is_simulation) return;
    if (e.code === "Space") {
      e.preventDefault();
      togglePause();
    } else if (e.key === "r" || e.key === "R") {
      reset();
    }
  });

  message.hidden = true;
  panel.hidden = false;
  // Browsers hide the device name from wgpu; adapter.info has the vendor and architecture.
  const { vendor, architecture, description } = adapter.info;
  ui.perf.adapter.textContent = [vendor, architecture].filter(Boolean).join(" ") || description || app.adapter;
  refreshPanel();

  // ---- view input ----
  new ResizeObserver(() => {
    const [w, h] = fitCanvas(maxDim);
    app.resize(w, h);
  }).observe(canvas);

  let dragging = false;
  canvas.addEventListener("pointerdown", (e) => {
    dragging = true;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointerup", () => (dragging = false));
  canvas.addEventListener("pointercancel", () => (dragging = false));
  canvas.addEventListener("pointermove", (e) => {
    if (dragging) app.orbit(e.movementX, e.movementY);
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
  let statsTime = last;
  let plotTime = last;

  const tick = (now: number) => {
    const dt = Math.min((now - last) / 1000, 0.1);
    last = now;

    const t0 = performance.now();
    app.frame(dt);
    cpuSum += performance.now() - t0;
    frames++;

    if (app.is_simulation) {
      plot.push(app.time, app.energy_error);
      if (now - plotTime >= 100) {
        plot.draw();
        plotTime = now;
      }
    }

    if (now - statsTime >= 250) {
      const elapsed = (now - statsTime) / 1000;
      ui.perf.fps.textContent = (frames / elapsed).toFixed(0);
      ui.perf.cpu.textContent = `${(cpuSum / frames).toFixed(2)} ms`;
      const gpu = app.gpu_time_ms;
      ui.perf.gpu.textContent = gpu === undefined ? "n/a" : `${gpu.toFixed(2)} ms`;
      if (app.is_simulation) {
        ui.stat.time.textContent = formatTime(app.time);
        ui.stat.steps.textContent = app.capped ? `${app.steps_last_frame} (capped)` : String(app.steps_last_frame);
        ui.stat.steps.classList.toggle("warn", app.capped);
        ui.stat.dt.textContent = fmtExp(app.last_dt);
        ui.stat.energy.textContent = fmtExp(app.energy_error);
        ui.stat.angmom.textContent = fmtExp(app.angular_momentum_error);
      }
      frames = 0;
      cpuSum = 0;
      statsTime = now;
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

main().catch((e) => console.error(e));
