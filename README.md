# Astrophysics Sandbox

A browser physics sandbox for gravitational N-body dynamics and relativistic
light bending around a Kerr black hole. Physics in Rust (compiled to
WebAssembly), GPU work in WebGPU through `wgpu`. See [ROADMAP.md](ROADMAP.md)
for the phase plan.

**Status:** Phase 2 (GPU N-body). Few-body systems integrate in f64 on the
CPU with orbit trails and a choice of five integrators; star clusters of
4k–128k particles integrate on the GPU with all-pairs softened gravity and
are drawn straight from the simulation's buffers through an HDR pipeline
with bloom and tone mapping. Both show a live energy-error plot.

## Layout

```
crates/
  sim-core/   pure f64 physics: forces, integrators, diagnostics, Kepler orbits, presets, ICs
  sim-gpu/    f32 GPU gravity: tiled O(N²) WGSL kernel, leapfrog, on-GPU energy reduction
  render/     wgpu renderer shared by web and native: camera, sprites, trails, HDR, bloom,
              tone mapping, GPU timer
  scene/      glue: runs a CPU preset or a GPU scene, samples trails, drives each frame
  web/        wasm-bindgen glue exposing an `App` class to TypeScript (wasm32 only)
  native/     desktop window (winit) using the same renderer
web/          Vite + TypeScript shell: WebGPU detection, HUD, input
```

## Prerequisites

- Rust (stable) with the wasm target: `rustup target add wasm32-unknown-unknown`
- `wasm-bindgen-cli` matching the crate version: `cargo install wasm-bindgen-cli --version 0.2.130 --locked`
- Node.js 20+ (developed on 24)
- A WebGPU browser: Chrome/Edge 113+, Firefox 141+ on Windows, or Safari 26+

## Run in the browser

```powershell
cd web
npm install
npm run dev
```

Open <http://localhost:5173>. Drag to orbit, right- or shift-drag to pan,
scroll to zoom, Space to pause, R to reset. For few-body scenes the panel
picks the integrator, step size (or η for the adaptive Hermite) and playback
speed; for GPU scenes, the particle count, steps per frame, dt and softening.
Exposure, bloom and tone mapping (AgX, ACES, none) apply to every scene.
Settings are mirrored in the URL, e.g. `?scene=binary&integrator=rk4` or
`?scene=plummer&n=65536`.

After changing Rust code, run `npm run wasm` in `web/`; Vite reloads the page.

Production build (release wasm, type-check, bundle into `web/dist/`):

```powershell
cd web
npm run build
```

## Run natively

```powershell
cargo run -p native --release -- --scene pythagorean
```

Options: `--scene <id>`, `--integrator <id>`, `--n`/`--seed` for GPU scenes
(`--scene plummer --n 65536`), and `--bench <seconds>` to print frame rate,
median GPU simulation and render times, energy error and virial ratio, then
exit. Keys: Space pause, R reset, 1–5 switch integrator, ↑/↓ speed (GPU
scenes: steps per frame), B bloom on/off, T cycle tone mapping, Esc quit.
Left-drag orbits; right- or shift-drag pans. The window title shows time,
energy error, fps, GPU times and backend.
Set `WGPU_BACKEND=dx12` or `vulkan` to choose a backend.

## Physics

Few-body scenes (CPU, f64, all G = 1): `binary` (Kepler, e = 0.6), `figure8`
(Chenciner–Montgomery), `pythagorean` (Burrau's 3-4-5 problem), `triple`
(hierarchical, inclined 40°) and `cluster` (N = 24 Plummer, softened).

GPU scenes (f32, Hénon units, softening ε = 0.05, default N = 32768):
`plummer` (a Plummer sphere in virial equilibrium, coloured by speed) and
`collapse` (a uniform sphere released with 2K/|W| = 0.05 that collapses in
about one free-fall time and relaxes violently; colour marks each star's
starting shell).

| Integrator | Order | Symplectic | Step |
|---|---|---|---|
| `leapfrog` (KDK) | 2 | yes | fixed |
| `verlet` (velocity Verlet, same map as KDK) | 2 | yes | fixed |
| `rk4` | 4 | no | fixed |
| `yoshida4` | 4 | yes | fixed |
| `hermite` (P(EC)², Aarseth criterion) | 4 | no | adaptive (η) |

The validation suite (`crates/sim-core/tests/validation.rs`) checks:
Kepler orbits closing after one period; measured convergence order for every
integrator; leapfrog ≡ velocity Verlet; bounded leapfrog energy error versus
secular RK4 drift over 10⁶ steps; exact angular-momentum conservation for
leapfrog; the figure-eight returning to its start after ten periods; the
Pythagorean problem ending with the 4–5 binary and the mass-3 star escaping;
momentum and center-of-mass conservation in the cluster.

`crates/sim-gpu/tests/gpu.rs` checks the GPU kernel against the f64 CPU
forces and energies (N = 4096), that a Plummer sphere stays in virial
equilibrium to t = 10 with small energy drift, and that changing the
softening re-measures the energy baseline. These tests skip with a message
when no GPU adapter is available (as on CI).

### GPU performance

RTX 2080 Ti, Vulkan (`--bench`); Chrome/WebGPU gives the same GPU times.

| N | GPU time per step | fps at 1 step/frame |
|---|---|---|
| 32,768 | 4.4 ms | 60 (vsync) |
| 65,536 | 11 ms | 60 (vsync) |
| 131,072 | 46 ms | 20 |

Rendering (scene, six-level bloom, composite) takes 0.1–0.4 ms.

## Checks

```powershell
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p web --target wasm32-unknown-unknown -- -D warnings
cargo test --workspace
```

`web/`: `npm run check` type-checks the TypeScript. CI runs all of the above
plus the production web build (`.github/workflows/ci.yml`).

## Notes

- GPU timing uses `timestamp-query` when the adapter supports it, and the HUD
  shows "n/a" otherwise. On DX12 the start-of-pass timestamp appears to include
  swapchain wait, so Vulkan numbers are the ones to trust natively.
- The scene renders into an `rgba16float` target; bloom is a 13-tap
  downsample (Karis-averaged first level) and tent-filter upsample chain,
  then AgX ("punchy" look) or ACES tone mapping. Sprite brightness still
  scales with 1/√N so dense cores keep some structure.
- Browsers throttle hidden tabs and panes to a few fps; benchmark with the
  page in view.
