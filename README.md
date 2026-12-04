# Astrophysics Sandbox

A browser physics sandbox for gravitational N-body dynamics and relativistic
light bending around a Kerr black hole. Physics in Rust (compiled to
WebAssembly), GPU work in WebGPU through `wgpu`. See [ROADMAP.md](ROADMAP.md)
for the phase plan.

**Status:** Phase 0 (foundations). Renders a static Plummer-sphere star
cluster as instanced point sprites, in the browser and as a native desktop app.

## Layout

```
crates/
  sim-core/   pure f64 physics: particles, seeded RNG, initial conditions (tested natively)
  render/     wgpu renderer shared by web and native: device setup, camera, point sprites, GPU timer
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

Open <http://localhost:5173>. Drag to orbit, scroll to zoom. Pick the particle
count in the HUD, or pass it in the URL: `?n=100000`.

After changing Rust code, run `npm run wasm` in `web/`; Vite reloads the page.

Production build (release wasm, type-check, bundle into `web/dist/`):

```powershell
cd web
npm run build
```

## Run natively

```powershell
cargo run -p native --release -- --n 1000000
```

The window title shows fps, GPU pass time, particle count and backend. Esc quits.
Set `WGPU_BACKEND=dx12` or `vulkan` to choose a backend.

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
