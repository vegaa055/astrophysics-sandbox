# Astrophysics Sandbox

A browser physics sandbox for gravitational N-body dynamics and relativistic
light bending around a Kerr black hole. Physics in Rust (compiled to
WebAssembly), GPU work in WebGPU through `wgpu`. See [ROADMAP.md](ROADMAP.md)
for the phase plan.

**Status:** Phase 4 (scaling to 10⁶ particles). Few-body systems
integrate in f64 on the CPU with orbit trails and a choice of five
integrators, including Kozai–Lidov and circumbinary-planet demos. Star
clusters, disk galaxies with live dark halos, restricted (Toomre & Toomre)
encounters and full self-consistent galaxy mergers integrate on the GPU,
with up to a million self-gravitating particles: forces come from all-pairs
summation or from a Barnes–Hut tree built on the GPU every step. Particles
are drawn straight from the simulation's buffers through an HDR pipeline
with bloom and tone mapping. Every run is described by a scenario (scene,
seed and changed settings) that can be saved as JSON or shared as a link.

## Layout

```
crates/
  sim-core/   pure f64 physics: forces, integrators, diagnostics, Kepler orbits, presets,
              initial conditions (Plummer, Hernquist via Eddington inversion, exponential
              disks, composite galaxies, encounter orbits)
  sim-gpu/    f32 GPU gravity: tiled O(N²) kernel, Barnes–Hut tree (Morton keys, radix
              sort, Karras radix tree, group walk), leapfrog, on-GPU energy reduction
  render/     wgpu renderer shared by web and native: camera, sprites, trails, HDR, bloom,
              tone mapping, GPU timer
  scene/      glue: runs a CPU preset or a GPU scene, samples trails, drives each frame,
              scenarios (JSON / URL), picking and camera follow
  web/        wasm-bindgen glue exposing an `App` class to TypeScript (wasm32 only)
  native/     desktop window (winit) using the same renderer; tree benchmark harness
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
scroll to zoom, Space to pause, R to reset. Click a star (few-body) or a
galaxy center (GPU encounters) to follow it with the camera; C recenters.
For few-body scenes the panel picks the integrator, step size (or η for the
adaptive Hermite) and playback speed; for GPU scenes, the particle count
(4k to 1M), seed, steps per frame, dt and softening, the gravity solver and
the tree's opening angle θ, plus sliders for the scene's initial conditions
(Toomre Q, halo mass; for encounters the mass ratio, pericenter,
eccentricity, start distance and each disk's tilt). Exposure,
bloom, dark-matter brightness and tone mapping (AgX, ACES, none) apply to
every scene.

The URL always holds the current scenario, e.g.
`?scene=merger&seed=42&n=1048576&p.pericenter=2`,
`?scene=galaxy&seed=1&n=262144&solver=tree&theta=0.7` or
`?scene=binary&integrator=rk4`; **Copy link** copies it, **Save** downloads
it as JSON and **Load…** opens a saved file. A scenario lists only what
differs from the scene's defaults, and the same scenario gives the same
initial conditions on every machine.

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

Options: `--scenario <file.json>` (a saved scenario), `--scene <id>`,
`--integrator <id>`, `--n`/`--seed` for GPU scenes, `--set key=value` for
initial-condition parameters (`--scene merger --set pericenter=2 --set
incl_b=180`), `--solver auto|direct|tree` and `--theta <θ>` for the gravity
solver, and `--bench <seconds>` to print frame rate, median GPU simulation
and render times, energy error and virial ratio, then exit.
Command-line options override the file; `--help` lists every scene and its
parameters. Keys: Space pause, R reset, 1–5 switch integrator, ↑/↓ speed
(GPU scenes: steps per frame), F cycle what the camera follows, C recenter,
S print the scenario as JSON, B bloom on/off, D dark matter on/off, T cycle
tone mapping, G cycle the gravity solver, [ and ] change θ, Esc quit. Left-click follows a star or galaxy center;
left-drag orbits; right- or shift-drag pans. The window title shows time,
energy error, fps, GPU times and backend.
Set `WGPU_BACKEND=dx12` or `vulkan` to choose a backend.

Tree benchmark (no window): times direct summation and the tree at each N,
and measures the tree's force error against an f64 direct sum over 2048
sampled particles, for each θ:

```powershell
cargo run -p native --release -- --tree-bench default --thetas 0.3,0.5,0.7,1.0
cargo run -p native --release -- --tree-bench 65536,1048576 --scene merger
```

## Physics

Few-body scenes (CPU, f64, all G = 1): `binary` (Kepler, e = 0.6), `figure8`
(Chenciner–Montgomery), `pythagorean` (Burrau's 3-4-5 problem), `triple`
(hierarchical, inclined 40°), `kozai` (a planet around one star of a wide
binary, inclined 65°: its eccentricity swings up to e_max = √(1 − 5/3 cos² i)
≈ 0.84 and back, shown live in the panel), `circumbinary` (two planets
around an eccentric binary, one inside the Holman–Wiegert stability limit,
which is soon disrupted, and one outside) and `cluster` (12 stars with a
power-law mass spectrum that eject members through close encounters).

GPU scenes (f32, Hénon-like units, G = 1):

- `plummer`, `hernquist`: spheres in equilibrium, sampled from their
  distribution functions (Hernquist by numerical Eddington inversion,
  checked against the analytic DF); coloured by speed.
- `collapse`: a cold uniform sphere that collapses and relaxes violently.
- `galaxy`: an exponential disk (velocities from the Jeans equations and
  epicyclic approximation at a chosen Toomre Q) with a Hernquist bulge in a
  live Hernquist dark halo; the spheroids are sampled from Eddington DFs of
  the total potential. Below Q ≈ 1.5 the disk grows spiral arms and a bar.
- `toomre`, `antennae`: restricted encounters after Toomre & Toomre (1972):
  two softened point masses on a Kepler orbit, each with a disk of massless
  test particles (131k by default, up to 1M). Only the masses are force
  sources, so the GPU cost is O(N).
- `merger`, `minor-merger`: two live galaxies (disk, bulge and halo, all
  self-gravitating) on a parabolic or bound orbit; dynamical friction turns
  the encounter into a merger. Galaxy A's disk is blue, B's orange, halos
  dim violet.

Gravity on the GPU (`gravity` in the panel):

- **direct**: every source on every particle, O(N · sources), tiled in
  shared memory (Nyland, Harris & Prins 2007). Exact up to f32 round-off.
  Used for restricted encounters (two sources) and below 64k bodies, and
  refused above 256k bodies, where one step takes seconds.
- **tree**: Barnes & Hut (1986) on a linear BVH rebuilt from scratch every
  step, entirely on the GPU: a bounding box, 48-bit Morton keys, a stable
  4-bit radix sort, a Karras (2012) binary radix tree, then centers of mass
  and boxes bottom up (one dispatch per tree level, since WGSL has no
  device-wide memory fence). A node acts as a point mass when a particle is
  farther from its center of mass than l/θ + δ (l the node's size, δ the
  offset of its center of mass from its box center: Barnes 1994). Forces
  use a group walk (Bonsai, Bédorf et al. 2012): each workgroup takes a
  group of up to 64 particles that is itself a tree node, so it is compact
  in space. It walks the tree once against the group's box, collects an
  interaction list and sums it in shared-memory tiles like direct
  summation. The opening test against the whole box makes each particle's
  error no worse than with its own walk.
- **auto** (default): the tree from 64k gravitating bodies, else direct.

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

Phase 3 adds: Kozai–Lidov e_max within 0.12 of theory (measured 0.841 vs
0.84) with the inner semi-major axis conserved; the circumbinary inner
planet disrupted and the outer one stable; the Eddington DF within 3% of
the analytic Hernquist DF; sampled spheres in virial equilibrium; the
sampled disk's Toomre Q within 6% of target; a composite galaxy staying in
equilibrium; encounter orbits reaching the requested pericenter at the
predicted time; restricted test particles on circular orbits; and
scenarios round-tripping through JSON and URLs.

`crates/sim-gpu/tests/gpu.rs` checks the GPU kernel against the f64 CPU
forces and energies (N = 4096), that a Plummer sphere stays in virial
equilibrium to t = 10 with small energy drift, that changing the
softening re-measures the energy baseline, and that a restricted encounter
matches the CPU and reports the galaxy centers it tracks. For the tree:
forces converge to direct summation as θ shrinks (median error 0.07% at
θ = 0.5, 0.002% at θ = 0.1, N = 20,000); every tree node is built for
awkward sizes (2, 3, 255–257, 1000) and for thousands of particles at
identical positions (equal Morton keys); a Plummer sphere keeps
|ΔE/E| < 2×10⁻⁴ and 2K/|W| ≈ 1 with the tree; and switching solvers
mid-run re-measures the baseline. These tests skip with a message when no
GPU adapter is available (as on CI).

### GPU performance

RTX 2080 Ti, Vulkan. Plummer sphere, `--tree-bench` (wall-clock time per
step; force error relative to an f64 direct sum):

| N | direct | tree θ = 0.5 | median error | tree θ = 0.7 | median error |
|---|---|---|---|---|---|
| 16,384 | 1.6 ms | 1.7 ms | 0.08% | 1.4 ms | 0.17% |
| 65,536 | 12 ms | 2.6 ms | 0.08% | 2.0 ms | 0.19% |
| 262,144 | 192 ms | 6.9 ms | 0.10% | 4.7 ms | 0.22% |
| 1,048,576 | — | 27 ms | 0.13% | 17 ms | 0.28% |

Of the 27 ms at 10⁶ particles, building the tree takes about 9 ms (sort
4.6 ms, bottom-up 3.3 ms) and the walk the rest. The galaxy, merger and
Hernquist scenes give the same times within 15% and median errors of
0.07–0.14% at θ = 0.5. Live, a 10⁶-particle merger runs at 38 fps natively
(`--bench`: 25 ms of GPU time per step) and 36 fps in Chrome, where the
initial conditions take about 3 s to build. Rendering (scene, six-level
bloom, composite) takes 0.1–1 ms.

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
  page in view, and with no other GPU work running (a second simulation in
  another window slows both).
