import init, { App } from "./wasm/sandbox.js";

const DEFAULT_COUNT = 10_000;
const SEED = 1n;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>("view");
const message = $<HTMLDivElement>("message");
const hud = $<HTMLDivElement>("hud");
const countSelect = $<HTMLSelectElement>("hud-count");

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

function initialCount(): number {
  const n = Number(new URLSearchParams(location.search).get("n"));
  return Number.isFinite(n) && n > 0 ? Math.min(Math.floor(n), 4_000_000) : DEFAULT_COUNT;
}

async function main() {
  const adapter = await detectWebGpu();
  const maxDim = adapter.limits.maxTextureDimension2D;
  await init();

  fitCanvas(maxDim);
  const count = initialCount();
  let app: App;
  try {
    app = await App.create(canvas, count, SEED);
  } catch (e) {
    fail(`Could not start the renderer: ${e instanceof Error ? e.message : String(e)}`);
  }

  message.hidden = true;
  hud.hidden = false;
  // Browsers hide the device name from wgpu; adapter.info has the vendor and architecture.
  const { vendor, architecture, description } = adapter.info;
  $("hud-adapter").textContent =
    [vendor, architecture].filter(Boolean).join(" ") || description || app.adapter;
  if (![...countSelect.options].some((o) => Number(o.value) === count)) {
    countSelect.add(new Option(count.toLocaleString(), String(count)));
  }
  countSelect.value = String(count);
  countSelect.addEventListener("change", () => {
    const n = Number(countSelect.value);
    app.set_count(n, SEED);
    const url = new URL(location.href);
    url.searchParams.set("n", String(n));
    history.replaceState(null, "", url);
  });

  new ResizeObserver(() => {
    const [w, h] = fitCanvas(maxDim);
    app.resize(w, h);
  }).observe(canvas);

  // Orbit with a mouse/touch drag, zoom with the wheel.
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

  // Render loop with a HUD refreshed four times a second.
  const fpsEl = $("hud-fps");
  const cpuEl = $("hud-cpu");
  const gpuEl = $("hud-gpu");
  let last = performance.now();
  let frames = 0;
  let cpuSum = 0;
  let hudTime = last;

  const tick = (now: number) => {
    const dt = Math.min((now - last) / 1000, 0.1);
    last = now;

    const t0 = performance.now();
    app.frame(dt);
    cpuSum += performance.now() - t0;
    frames++;

    if (now - hudTime >= 250) {
      const elapsed = (now - hudTime) / 1000;
      fpsEl.textContent = (frames / elapsed).toFixed(0);
      cpuEl.textContent = `${(cpuSum / frames).toFixed(2)} ms`;
      const gpu = app.gpu_time_ms;
      gpuEl.textContent = gpu === undefined ? "n/a" : `${gpu.toFixed(2)} ms`;
      frames = 0;
      cpuSum = 0;
      hudTime = now;
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

main().catch((e) => console.error(e));
