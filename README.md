# Astrophysics Sandbox

A browser physics sandbox for gravitational N-body dynamics and relativistic
light bending around a Kerr black hole. Physics in Rust (compiled to
WebAssembly), GPU work in WebGPU through `wgpu`. See [ROADMAP.md](ROADMAP.md)
for the phase plan.

**Status:** Phase 1 (CPU reference physics). Multi-star systems integrate
in f64 in real time, in the browser (wasm) and natively, with orbit trails,
a choice of five integrators and a live energy-error plot. The large
Plummer cluster is still drawn statically until GPU gravity in Phase 2.

## Layout

```
crates/
  sim-core/   pure f64 physics: forces, integrators, diagnostics, Kepler orbits, presets
  render/     wgpu renderer shared by web and native: camera, point sprites, trails, GPU timer
  scene/      glue between the two: runs a preset, samples trails, uploads to the renderer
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

Open <http://localhost:5173>. Drag to orbit, scroll to zoom, Space to pause,
R to reset. The panel picks the scene, integrator, step size (or η for the
adaptive Hermite) and playback speed. Settings are mirrored in the URL, e.g.
`?scene=binary&integrator=rk4` or `?scene=plummer&n=100000`.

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

Options: `--scene <id>`, `--integrator <id>`, and `--n`/`--seed` for the
static cluster (`--scene plummer --n 1000000`). Keys: Space pause, R reset,
1–5 switch integrator, ↑/↓ speed, Esc quit. The window title shows time,
energy error, fps, GPU pass time and backend.
Set `WGPU_BACKEND=dx12` or `vulkan` to choose a backend.

## Physics

Scenes (all G = 1): `binary` (Kepler, e = 0.6), `figure8` (Chenciner–Montgomery),
`pythagorean` (Burrau's 3-4-5 problem), `triple` (hierarchical, inclined 40°),
`cluster` (N = 24 Plummer, softened), and `plummer` (static, large N).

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
- Brightness per sprite scales with 1/√N so large clusters don't saturate
  as quickly; the dense core still clips to white until HDR and tone mapping
  arrive in Phase 2.
