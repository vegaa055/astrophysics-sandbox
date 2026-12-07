# Architecture

How the sandbox is put together: which crate does what, how a frame runs,
where data lives on the GPU, and how the browser shell drives it. For the
physics and its references see [PHYSICS.md](PHYSICS.md).

## Overview

```
            ┌───────────────────────── browser ─────────────────────────┐
            │  web/src (TypeScript)                                      │
            │   main.ts   panel, input, plots, gallery, capture, quality  │
            │   plot.ts   live line charts        explain.ts  scene notes │
            │   capture.ts + webm.ts  PNG and WebCodecs → WebM            │
            └───────────────┬───────────────────────────────────────────┘
                            │ wasm-bindgen `App`
┌─────────────┐   ┌─────────▼────────┐   ┌───────────────┐
│ native      │──▶│ scene            │──▶│ render        │  wgpu: camera, sprites,
│ (winit,     │   │ CPU presets, GPU │   │               │  trails, HDR, bloom,
│  benches)   │   │ runs, black holes│   │               │  tone map, env maps
└─────────────┘   │ scenarios, follow│   └───────────────┘
                  └──┬────────────┬──┘
                     │            │
            ┌────────▼───┐   ┌────▼────────┐
            │ sim-core   │   │ sim-gpu     │  WGSL compute: gravity (direct and
            │ f64 physics│   │ f32 compute │  Barnes–Hut), leapfrog, energies,
            │ (CPU)      │   │             │  mass profile, Kerr ray tracer
            └────────────┘   └─────────────┘
```

Everything above the TypeScript layer is Rust and is shared by the browser
(wasm32 + WebGPU) and the native app (Vulkan, DX12 or Metal through wgpu).
The browser build is single-threaded: no `SharedArrayBuffer`, so no
cross-origin isolation headers are needed to host it.

## Crates

| Crate | Role | Depends on |
|---|---|---|
| `sim-core` | f64 physics with no GPU code: the `System` of bodies, force laws (Newtonian, softened, EIH 1PN, 2.5PN), five integrators, diagnostics (energy, angular momentum, virial ratio, Runge–Lenz apsides), Kepler elements, presets, initial conditions (`ic/`), and the Kerr metric with an f64 reference geodesic tracer. | glam |
| `sim-gpu` | f32 compute on wgpu: the N-body kernels (`nbody.wgsl`), the Barnes–Hut tree (`tree.wgsl`), the progressive Kerr ray tracer (`kerr.wgsl`). Owns its buffers; never draws. | sim-core, wgpu |
| `render` | Drawing: camera, particle and point sprites, trails, ray-traced images, environment cube maps, the HDR target, bloom, tone mapping and GPU timers. | wgpu |
| `scene` | The glue both front ends share: a `Scene` is a CPU preset, a GPU run or a black hole (with an optional live backdrop). It steps the simulation each frame, samples trails, handles picking and camera follow, and turns runs into scenarios (JSON or URL query). | sim-core, sim-gpu, render |
| `web` | `wasm-bindgen` wrapper exposing one `App` class to TypeScript. Builds only for wasm32. | scene, render |
| `native` | A winit window with the same renderer, plus the `--bench`, `--tree-bench` and `--kerr-bench` harnesses. | scene, render |

## A frame

`App::frame(dt)` (or the native event loop) does, in order:

1. **Advance.** CPU presets integrate in f64 for `speed · dt` time units,
   with the step size the integrator chooses (capped per frame so a slow
   scene can't stall the page). GPU runs record `steps_per_frame` leapfrog
   steps into one command encoder: force pass (direct tiles or tree build
   then walk), kick, drift. Black holes advance their progressive ray
   tracer by one pass.
2. **Measure (GPU runs).** When the previous readback has finished, the
   same encoder appends the energy reduction (kinetic and potential sums per
   workgroup, then a final reduction) and the mass-profile histogram, and
   copies both into one staging buffer. The buffer is mapped asynchronously
   and read on a later frame, so the simulation never waits for the CPU.
   This is why GPU plots are sampled at `energy_time`, not every frame.
3. **Draw.** Bodies or particles are drawn as additive sprites straight
   from the simulation's position buffer (no copy back to the CPU) into an
   `rgba16float` target, followed by trails, bloom (13-tap downsample,
   tent upsample), and AgX or ACES tone mapping to the swap chain.
4. **Time.** Timestamp queries (when the adapter has them) give separate
   GPU times for simulation and rendering, shown in the panel.

## GPU data

N-body state lives in storage buffers of `vec4<f32>`: position and mass,
velocity and a colour tag. The tree adds Morton keys, sort scratch, node
arrays (children, boxes, centres of mass, opening radii) and a work queue
for the bottom-up pass. The energy reduction writes eight f32 sums; the
mass profile is 128 atomic `u32` bins of log₂ r (eight per octave from
r = 2⁻⁸), each holding mass in fixed point (2³⁰ for the whole system), so
atomics can sum it exactly. The CPU turns the bins into Lagrangian radii by
interpolating the cumulative mass in log r. A unit test checks them against
the analytic Plummer profile to within 3% (measured 1%).

The Kerr tracer keeps an accumulation image (sum of samples per pixel) and,
for the lensed backdrop, each pixel's mean escape direction and footprint,
so a moving environment can be re-lensed with one cube-map lookup.

## Scenarios

A scenario is the scene id, seed, particle count and every setting that
differs from the scene's defaults. It serialises to JSON (Save/Load) and to
a URL query (`?scene=merger&seed=42&n=1048576&p.pericenter=2`), which the
browser keeps in the address bar at all times. Initial conditions come from
a seeded generator in f64, so the same scenario gives the same run on every
machine (up to GPU floating-point differences once it runs).

## The browser shell (`web/src`)

- `main.ts` checks for WebGPU, loads the wasm, creates `App`, and wires the
  panel. Panel rows are shown or hidden from `data-*` attributes
  (`data-gpu`, `data-few`, `data-bh`, `data-selfgrav`, `data-pair`…) so
  each scene kind shows only what applies. Initial-condition sliders are
  built from the scene's own parameter list, so new scenes need no UI code.
- **Input:** pointer events handle mouse and touch alike: one pointer
  orbits (or pans with the right button or Shift), two pointers pinch to
  zoom and pan; a click or tap that barely moved picks a body to follow.
  Keyboard shortcuts are listed in the help dialog (H).
- **Plots** (`plot.ts`): small canvas line charts against simulation time
  with a crosshair tooltip. The buffer keeps the whole run by dropping
  every other sample when full and doubling the sampling interval.
  Series colours follow the project's dataviz rules: one series has no
  legend; two to four get a legend and direct labels; the Lagrangian radii
  use a validated single-hue ordinal ramp.
- **Gallery and explain panel** (`explain.ts`): per-scene summaries,
  "what you're seeing", things to try, the physics and references. Gallery
  thumbnails are static files in `web/public/thumbs/`, made by the page
  itself (below).
- **Capture** (`capture.ts`, `webm.ts`): a WebGPU canvas keeps its image
  only until the browser presents it, so screenshots call `toBlob` in the
  same task that drew the frame. Video renders offline at a fixed step:
  for each frame the recorder calls `App::frame(1/fps)`, wraps the canvas
  in a `VideoFrame`, and encodes VP9 (or VP8) with WebCodecs. A small
  in-memory Matroska writer (EBML header, Info, Tracks, Clusters of
  SimpleBlocks, Cues) produces the WebM. The main loop stops drawing while
  a recording runs, and the canvas size is frozen until it ends.
- **Quality:** the canvas is sized to CSS pixels × min(devicePixelRatio, 2)
  × a render scale (high 1, medium 0.75, low 0.5), rounded to even sizes
  for video. Black holes stop refining at 64, 32 or 16 samples per pixel.
  *Auto* watches the frame rate 4× a second. After a second below 45 fps it
  first halves the GPU steps per frame if the simulation takes more than
  12 ms, and otherwise lowers the render scale by 1/8, to no less than 0.5.
  After three seconds above 56 fps it raises the scale again, but not
  within 20 s back to a scale that was too slow. Converged black hole
  images don't count as fast, since they cost nothing at any size. Settings
  (quality, palette, reduced motion) persist in `localStorage`.
- **Accessibility:** a viridis palette for every colour-mapped quantity;
  reduced motion (from `prefers-reduced-motion` unless set) turns off the
  automatic camera rotation; dialogs are native `<dialog>` elements (focus
  trapping, Esc to close); the panel becomes a bottom sheet on narrow
  screens with larger touch targets on coarse pointers.

### Remaking the gallery thumbnails

With the dev server running (`npm run dev`), open
`http://localhost:5173/?thumbnails` (or `?thumbnails=kerr,merger` for some
scenes). The page loads each scene, runs it for a scene-specific number of
frames, crops the view to 16:10 and posts a WebP to the dev server, which
writes `web/public/thumbs/<id>.webp` (a Vite plugin in `vite.config.ts`,
present only in `serve` mode). Keep the page visible while it runs:
browsers throttle hidden pages.

## Builds and deployment

- `npm run dev` builds the debug wasm and starts Vite with hot reload.
- `npm run build` builds release wasm, type-checks and bundles into
  `web/dist/`. `BASE_PATH` sets the URL prefix (e.g. `/astrophysics-sandbox/`
  for a GitHub Pages project site).
- `.github/workflows/ci.yml` runs fmt, clippy (native and wasm32), tests and
  the web build on every push and pull request.
- `.github/workflows/pages.yml` builds with the right base path and
  publishes `web/dist` to GitHub Pages when run from the Actions tab.
  `web/dist` is plain static files, so any static host works.
- `vercel.json` and `scripts/vercel-build.sh` build the same site on Vercel,
  adding the wasm32 target to the image's Rust (or installing Rust if
  missing) and fetching `wasm-bindgen` into `target/tools/bin`, which it
  puts on PATH. The live site is
  <https://astrophysics-sandbox-z8ag.vercel.app/>. Keep `WASM_BINDGEN_VERSION` in the script in step with
  `Cargo.lock`, as in the two workflows.

## Testing

- `cargo test --workspace` runs the physics validation suite (orbits,
  convergence orders, conservation laws, initial conditions, PN rates, Kerr
  geometry against closed forms) and the GPU tests, which compare GPU
  kernels with the f64 CPU code and skip when no adapter is available.
- The browser shell is checked by `tsc --noEmit` and by hand. Headless
  browser smoke tests (Playwright, from the roadmap's cross-cutting plan)
  are not set up yet.
