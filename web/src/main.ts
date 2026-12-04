import init, { App } from "./wasm/sandbox.js";
import { EnergyPlot, formatTime } from "./energy-plot";

const DEFAULT_SCENE = "figure8";
const SEED = 1n;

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
  steps: $<HTMLInputElement>("steps"),
  stepsValue: $<HTMLOutputElement>("steps-value"),
  gpuDt: $<HTMLInputElement>("gpu-dt"),
  softening: $<HTMLInputElement>("softening"),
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
    dt: $("stat-dt"),
    energy: $("stat-energy"),
    angmom: $("stat-angmom"),
    virial: $("stat-virial"),
  },
  perf: {
    adapter: $("perf-adapter"),
    fps: $("perf-fps"),
    cpu: $("perf-cpu"),
    sim: $("perf-sim"),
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
const fmtCount = (n: number) => (n % 1024 === 0 ? `${n / 1024}k` : n.toLocaleString());

/** URL state: ?scene=…&integrator=… (few-body) or ?scene=…&n=… (GPU). */
const params = new URLSearchParams(location.search);
function writeUrl(app: App) {
  const url = new URL(location.href);
  url.search = "";
  url.searchParams.set("scene", app.scene_id);
  if (app.is_few_body && app.integrator) url.searchParams.set("integrator", app.integrator);
  if (app.is_gpu) url.searchParams.set("n", String(app.count));
  history.replaceState(null, "", url);
}

/** ?n=… for GPU scenes; 0 means the scene's default. */
function requestedCount(): number {
  const n = Number(params.get("n"));
  return Number.isFinite(n) && n > 0 ? Math.min(Math.floor(n), 1 << 20) : 0;
}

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
  const sceneParam = params.get("scene");
  const initialScene = sceneParam && sceneIds.includes(sceneParam) ? sceneParam : DEFAULT_SCENE;

  let app: App;
  try {
    app = await App.create(canvas, initialScene, requestedCount(), SEED);
  } catch (e) {
    fail(`Could not start the renderer: ${e instanceof Error ? e.message : String(e)}`);
  }
  const integratorParam = params.get("integrator");
  if (app.is_few_body && integratorParam && App.integrator_ids().includes(integratorParam)) {
    app.set_integrator(integratorParam, undefined);
  }

  const plot = new EnergyPlot($<HTMLCanvasElement>("energy-plot"), $("plot-tooltip"));

  // ---- menus ----
  for (const id of sceneIds) ui.scene.add(new Option(App.scene_label(id), id));
  for (const id of App.integrator_ids()) ui.integrator.add(new Option(App.integrator_label(id), id));

  // ---- panel state from the app ----
  const showKind = () => {
    ui.fewControls.hidden = !app.is_few_body;
    ui.gpuControls.hidden = !app.is_gpu;
    for (const el of document.querySelectorAll<HTMLElement>("[data-few]")) el.hidden = !app.is_few_body;
    for (const el of document.querySelectorAll<HTMLElement>("[data-gpu]")) el.hidden = !app.is_gpu;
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
      fillCounts(app.scene_id, app.count);
      ui.steps.value = String(app.steps_per_frame);
      ui.stepsValue.textContent = String(app.steps_per_frame);
      ui.gpuDt.value = String(Number(app.gpu_dt.toPrecision(4)));
      ui.softening.value = String(Number(app.softening.toPrecision(4)));
    }
    ui.pause.textContent = app.paused ? "Play" : "Pause";
    writeUrl(app);
  };
  const refreshLook = () => {
    ui.exposure.value = String(Math.log2(app.exposure));
    ui.exposureValue.textContent = `${app.exposure.toFixed(2)}×`;
    ui.bloom.value = String(app.bloom);
    ui.bloomValue.textContent = app.bloom === 0 ? "off" : app.bloom.toFixed(2);
    ui.tonemap.value = app.tonemap;
  };
  const restartRun = () => {
    plot.reset();
    refreshPanel();
  };

  ui.scene.addEventListener("change", () => {
    app.load_scene(ui.scene.value, 0, SEED);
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
  ui.steps.addEventListener("input", () => {
    app.steps_per_frame = Number(ui.steps.value);
    ui.stepsValue.textContent = ui.steps.value;
  });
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

  ui.exposure.addEventListener("input", () => {
    app.exposure = 2 ** Number(ui.exposure.value);
    refreshLook();
  });
  ui.bloom.addEventListener("input", () => {
    app.bloom = Number(ui.bloom.value);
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
    }
  });

  message.hidden = true;
  panel.hidden = false;
  // Browsers hide the device name from wgpu; adapter.info has the vendor and architecture.
  const { vendor, architecture, description } = adapter.info;
  ui.perf.adapter.textContent = [vendor, architecture].filter(Boolean).join(" ") || description || app.adapter;
  refreshPanel();
  refreshLook();

  // ---- view input: left-drag orbits, right/middle or shift-drag pans ----
  new ResizeObserver(() => {
    const [w, h] = fitCanvas(maxDim);
    app.resize(w, h);
  }).observe(canvas);

  let drag: "orbit" | "pan" | null = null;
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("pointerdown", (e) => {
    drag = e.button === 0 && !e.shiftKey ? "orbit" : "pan";
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointerup", () => (drag = null));
  canvas.addEventListener("pointercancel", () => (drag = null));
  canvas.addEventListener("pointermove", (e) => {
    const dpr = window.devicePixelRatio || 1;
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
    if (now - plotTime >= 100) {
      plot.draw();
      plotTime = now;
    }

    if (now - statsTime >= 250) {
      const elapsed = (now - statsTime) / 1000;
      ui.perf.fps.textContent = (frames / elapsed).toFixed(0);
      ui.perf.cpu.textContent = fmtMs(cpuSum / frames);
      ui.perf.gpu.textContent = fmtMs(app.gpu_time_ms);
      ui.stat.time.textContent = formatTime(app.time);
      ui.stat.energy.textContent = fmtExp(app.energy_error);
      if (app.is_few_body) {
        ui.stat.steps.textContent = app.capped ? `${app.steps_last_frame} (capped)` : String(app.steps_last_frame);
        ui.stat.steps.classList.toggle("warn", app.capped);
        ui.stat.dt.textContent = fmtExp(app.last_dt);
        ui.stat.angmom.textContent = fmtExp(app.angular_momentum_error);
      } else {
        ui.stat.steps.textContent = (stepSum / frames).toFixed(1);
        ui.stat.steps.classList.remove("warn");
        const q = app.virial_ratio;
        ui.stat.virial.textContent = q === undefined ? "…" : q.toFixed(3);
        ui.perf.sim.textContent = fmtMs(app.sim_time_ms);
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
