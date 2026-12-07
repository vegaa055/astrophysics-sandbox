# Astrophysics Sandbox

A browser physics sandbox for gravitational N-body dynamics and relativistic
light bending around a Kerr black hole. Physics in Rust (compiled to
WebAssembly), GPU work in WebGPU through `wgpu`. See [ROADMAP.md](ROADMAP.md)
for the phase plan, [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how it
fits together and [docs/PHYSICS.md](docs/PHYSICS.md) for the physics and
references.

**Live:** <https://astrophysics-sandbox-z8ag.vercel.app/> (needs a WebGPU
browser: a recent Chrome or Edge, Firefox 141+ on Windows, or Safari 26+).

**Status:** all seven phases done; Phase 7 added the gallery, explanations,
live plots, capture, quality scaling, accessibility and deployment. Few-body systems
integrate in f64 on the CPU with orbit trails and a choice of five
integrators, including Kozai–Lidov and circumbinary-planet demos. Star
clusters, disk galaxies with live dark halos, restricted (Toomre & Toomre)
encounters and full self-consistent galaxy mergers integrate on the GPU,
with up to a million self-gravitating particles: forces come from all-pairs
summation or from a Barnes–Hut tree built on the GPU every step. Particles
are drawn straight from the simulation's buffers through an HDR pipeline
with bloom and tone mapping. Spinning (Kerr) black holes with thin
accretion disks are ray traced on the GPU, one null geodesic per pixel, with
gravitational lensing, the photon shadow, Doppler beaming and redshift.
The two halves meet in Phase 6: post-Newtonian gravity (1PN precession,
2.5PN radiation reaction, mergers) for the S-stars around Sgr A* and an
inspiralling black hole binary; black holes in GPU galaxy mergers and a
pseudo-Newtonian hole that tidally disrupts a star; and a live galaxy
merger seen through a Kerr black hole. Every run is described by a scenario (scene, seed and changed settings)
that can be saved as JSON or shared as a link. A gallery shows every scene
with a thumbnail, and an "explain" panel says what each one shows, what to
try and where to read more. Live plots show the energy error, Lagrangian
radii and the main pair's orbital elements, and the panel reads out the
black hole shadow's size (also as it would appear for Sgr A* and M87*).
The view can be saved as a PNG or recorded as a WebM video, rendered
offline at a fixed time step.

## Layout

```
crates/
  sim-core/   pure f64 physics: forces, integrators, diagnostics, Kepler orbits, presets,
              initial conditions (Plummer, Hernquist via Eddington inversion, exponential
              disks, composite galaxies, encounter orbits); Kerr metric, ISCO, shadow,
              Novikov–Thorne disk and the reference geodesic tracer; post-Newtonian forces
              (EIH 1PN, 2.5PN radiation reaction), mergers and apsidal precession
  sim-gpu/    f32 GPU compute: tiled O(N²) gravity, Barnes–Hut tree (Morton keys, radix
              sort, Karras radix tree, group walk), leapfrog, on-GPU energy reduction;
              progressive Kerr ray tracer (geodesic or thin lens); a Paczyński–Wiita
              central mass that swallows particles
  render/     wgpu renderer shared by web and native: camera, sprites, trails, ray-traced
              images, environment cube maps seen through a lens, HDR, bloom, tone
              mapping, GPU timer
  scene/      glue: runs a CPU preset, a GPU scene or a black hole, samples trails, drives
              each frame, scenarios (JSON / URL), picking and camera follow
  web/        wasm-bindgen glue exposing an `App` class to TypeScript (wasm32 only)
  native/     desktop window (winit) using the same renderer; tree and ray tracer benchmarks
web/          Vite + TypeScript shell: WebGPU detection, panel, input (mouse, touch, keys),
              live plots, gallery and explanations, PNG and WebM capture, quality scaling
docs/         ARCHITECTURE.md (how it fits together), PHYSICS.md (physics notes, references)
```

## Prerequisites

- Rust (stable) with the wasm target: `rustup target add wasm32-unknown-unknown`
- `wasm-bindgen-cli` matching the crate version: `cargo install wasm-bindgen-cli --version 0.2.130 --locked`
- Node.js 20+ (developed on 24)
- A WebGPU browser: Chrome/Edge 113+, Firefox 141+ on Windows, or Safari 26+

Rust targets belong to one toolchain and `cargo install`ed tools to one
machine, so run both commands above after cloning onto a new computer.

### Troubleshooting

**``can't find crate for `core` ``** — the active toolchain lacks the wasm
target. `rustup show` names the active toolchain; add the target to it:

```powershell
rustup target add wasm32-unknown-unknown
```

**``linking with `x86_64-w64-mingw32-gcc` failed``**, for example with
`ld returned 57 exit status` (Windows, `-gnu` toolchain) — Rust is using a
MinGW installation from `PATH`, such as MSYS2's, whose linker does not run.
Point Cargo at the linker that ships with the toolchain, in the PowerShell
window you build from:

```powershell
$env:CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER = "$(rustc --print sysroot)\lib\rustlib\x86_64-pc-windows-gnu\bin\self-contained\x86_64-w64-mingw32-gcc.exe"
```

To make it permanent, put the same path in `~/.cargo/config.toml` as `linker`
under `[target.x86_64-pc-windows-gnu]`. Leave MSYS2 on `PATH`: the native build
still needs its `dlltool`.

One known cause is a stray `zlib1.dll` in `C:\Windows\System32`, which Windows
loads instead of MSYS2's own. This prints `-1073741511` (a missing DLL entry
point) when that happens:

```powershell
& C:\msys64\ucrt64\x86_64-w64-mingw32\bin\ld.exe --version; $LASTEXITCODE
```

The same fault stops MSYS2's `gcc` from compiling C, which
`cargo install wasm-bindgen-cli` needs. Set this as well before installing:

```powershell
$env:CFLAGS = "-BC:/msys64/ucrt64/bin/"
```

The other option is the MSVC toolchain
(`rustup default stable-x86_64-pc-windows-msvc`), which needs Visual Studio or
its Build Tools with the "Desktop development with C++" workload, including a
Windows SDK. Add the wasm target again after switching.

**`wasm-bindgen` is not recognized** (or `spawnSync wasm-bindgen ENOENT`) —
install `wasm-bindgen-cli` as above. A schema version mismatch error means the
installed version differs from the one in `crates/web/Cargo.toml`.

## Run in the browser

```powershell
cd web
npm install
npm run dev
```

Open <http://localhost:5173>. Drag to orbit, right- or shift-drag to pan,
scroll to zoom, Space to pause, R to reset. Click a star (few-body) or a
galaxy center (GPU encounters) to follow it with the camera; C recenters.
On a touch screen, one finger orbits (a tap follows a body) and two pinch
to zoom and pan; on narrow screens the panel becomes a bottom sheet.

Keys: G opens the scene gallery, E the explanation of the current scene,
H or ? the list of controls. F follows the next body, [ and ] halve or
double the speed (GPU scenes: one step per frame fewer or more), 1–5 pick
the integrator, P hides the panel, S saves a PNG and V records a video
(length, frame rate and bit rate; each frame advances the scene by exactly
1/fps, so the video is smooth even when the scene runs slowly live). Esc
closes a dialog.
For few-body scenes the panel picks the integrator, step size (or η for the
adaptive Hermite) and playback speed; for GPU scenes, the particle count
(4k to 1M), seed, steps per frame, dt and softening, the gravity solver and
the tree's opening angle θ, plus sliders for the scene's initial conditions
(Toomre Q, halo mass; for encounters the mass ratio, pericenter,
eccentricity, start distance and each disk's tilt). For black holes, the
camera is the observer: drag up and down to change the inclination, scroll
to change the distance; sliders set the spin (−0.998 to 0.998), field of
view, disk size, temperature and brightness, and the sky (stars, a
coordinate grid that shows the lensing map, or none). The image refines
progressively and shows the samples per pixel so far; light bending can be
switched between full geodesics and the thin-lens approximation. Relativistic
few-body scenes add the gravity (Newtonian, 1PN, 1PN + 2.5PN) and a "speed
of light ×" slider, and show the measured pericenter shift per orbit next to
the GR prediction, the pair's a and e, and mergers. Exposure, bloom,
dark-matter brightness and tone mapping (AgX, ACES, none) apply to every
scene, as do three display settings that are remembered between visits:

- **colours:** the default orange–blue map or viridis, which stays
  readable with every common form of colour blindness;
- **quality:** high, medium or low (render scale 1, 0.75 or 0.5 times the
  device pixel ratio, capped at 2; black holes refine to 64, 32 or 16
  samples per pixel), or auto (the default), which lowers the resolution
  when the frame rate drops below 45 fps (or first halves the GPU steps per
  frame if the simulation is the bottleneck) and raises it again when
  there is headroom;
- **reduced motion:** no automatic camera rotation; on by default when the
  system asks for reduced motion.

The URL always holds the current scenario, e.g.
`?scene=merger&seed=42&n=1048576&p.pericenter=2`,
`?scene=galaxy&seed=1&n=262144&solver=tree&theta=0.7` or
`?scene=binary&integrator=rk4`, `?scene=kerr&p.spin=0.5&p.inclination=60` or
`?scene=s-stars&p.light_speed=0.2`;
**Copy link** copies it, **Save** downloads
it as JSON and **Load…** opens a saved file. A scenario lists only what
differs from the scene's defaults, and the same scenario gives the same
initial conditions on every machine.

After changing Rust code, run `npm run wasm` in `web/`; Vite reloads the page.

The gallery's thumbnails (`web/public/thumbs/`) are rendered by the page
itself: with the dev server running, open
<http://localhost:5173/?thumbnails> (or `?thumbnails=kerr,merger` for a
few) and keep it visible until it reports that the files are saved.

Production build (release wasm, type-check, bundle into `web/dist/`):

```powershell
cd web
npm run build
```

## Deploy

`web/dist` is a static site: the wasm build is single-threaded, so it needs
no cross-origin isolation (COOP/COEP) headers and any static host works.
`BASE_PATH` sets the URL prefix it is served under (default `/`).

For GitHub Pages: in the repository's Settings → Pages, set the source to
"GitHub Actions", then run the **Pages** workflow
(`.github/workflows/pages.yml`) from the Actions tab. It builds with the
repository's base path and publishes the site. It runs only when started by
hand; the file says how to publish on every push instead.

For Vercel (where the live site runs): import the repository in the Vercel
dashboard, keep the root directory at the repository root and choose the
"Other" preset (not "Services", and not the `web` folder on its own);
`vercel.json` sets everything else. The build command
(`scripts/vercel-build.sh`) adds the wasm32 target to the image's Rust
(installing a minimal toolchain if there is none) and fetches the prebuilt
`wasm-bindgen` 0.2.130 from its GitHub release, then runs `npm run build`.
A build takes about a minute, mostly compiling the wasm. Vercel deploys every push, with a preview URL for each
branch and pull request; `vercel deploy` from the repository root works too
(`.vercelignore` keeps `target/` and `node_modules/` out of the upload). The
site is served at `/`, and hashed files under `/assets/` are cached for a
year.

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
tone mapping, G cycle the gravity solver, [ and ] change θ, K cycle the sky
behind a black hole (↑/↓ change its spin), Esc quit. Left-click follows a star or galaxy center;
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

Ray tracer benchmark (no window): GPU time of one full-resolution pass for
every black hole scene at each image size:

```powershell
cargo run -p native --release -- --kerr-bench default
cargo run -p native --release -- --kerr-bench 1920x1080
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

Black hole scenes (geometric units G = c = M = 1): `kerr` (a = 0.9, disk
to 20 M, seen from 80°), `schwarzschild` (a = 0), `kerr-retrograde`
(a = −0.9, the disk orbiting against the spin) and `kerr-shadow`
(a = 0.998 edge-on, no disk, grid sky).

- **Geodesics:** Boyer–Lindquist coordinates, in Hamiltonian form with the
  photon's energy at infinity E = 1 and Mino time (dλ = Σ dσ), which
  removes every 1/Σ from Hamilton's equations. State (r, θ, φ, p_r, p_θ)
  plus the conserved L = p_φ; Carter's constant Q and H = 0 measure the
  error. Adaptive Dormand–Prince 5(4) (rtol 10⁻⁵ in f32 on the GPU, 10⁻⁹
  in the f64 reference).
- **Camera:** a zero-angular-momentum observer (ZAMO) at finite radius,
  so aberration and the frame dragging of the observer are included. Rays
  are traced backwards from each pixel and stop at the horizon (r₊ + 0.01),
  on the disk, or exactly at an escape radius (max(2r, 400) M): stopping
  every ray at the same radius keeps the remaining bending (≈ 2/r) the
  same across pixels, so the sky does not jitter.
- **Disk:** opaque and geometrically thin in the equatorial plane, from the
  ISCO (Bardeen, Press & Teukolsky 1972) to an outer edge, with the
  Novikov–Thorne flux (Page & Thorne 1974, closed form) and T ∝ F^¼. Each
  pixel shows a blackbody at the observed temperature gT, with intensity
  ∝ (gT)⁴, where g = ν_observed/ν_emitted combines the Doppler shift of the
  orbiting gas, gravitational redshift and the camera's own motion.
- **Sky:** procedural point stars and a faint band. Stars are points, so
  each one is drawn as a round spot whose flux is multiplied by the lensing
  magnification; the mapping from pixels to sky comes from neighbouring
  rays in the same workgroup. (Spots of fixed size on the sky would be
  smeared into arcs near the Einstein ring, where lensing shears the sky.)
- **Progressive rendering:** after any change, one ray per block of pixels
  (sized to about 8 ms of measured GPU time), then every pixel, then
  jittered samples accumulated up to 64 per pixel, after which the tracer
  idles. The HDR result goes through the same bloom and tone mapping as
  the particle scenes.

`sim_core::kerr` tests check: the horizon, and the ISCO against tabulated
values (prograde and retrograde) and against dE/dr = 0; equatorial photon
orbits as double roots of the radial potential; camera photons that are
null; Carter's constant and H conserved to 10⁻⁶ along traced rays; the
Schwarzschild shadow at the angular radius of Synge (1966),
sin ψ = √27 √(1 − 2/r)/r, at r = 8, 30 and 200, with impact parameter √27
to 10⁻⁶; shadow edges found by bisection lying on Bardeen's (1973) critical
curve (η of the spherical photon orbit with the same ξ, to 10⁻⁵) for
a = 0.9, 0.998, 0.5 and −0.7 at several inclinations; the edge-on
a = 0.998 curve flattened at α = −2.11 and reaching 7.00; every traced ray's
capture agreeing with its radial potential; disk hits inside the disk and
blueshifted only on the approaching side; and the closed-form disk flux
matching numerical quadrature to 10⁻⁴ and the Newtonian 3/(8πr³) far out.
`crates/sim-gpu/tests/kerr.rs` traces four views on the GPU and with the
f64 tracer: at least 99.97% of pixels end in the same place (horizon, sky
or disk), and disk radius and redshift agree to a median of 2×10⁻⁵.

Relativity in the N-body scenes (Phase 6):

- **Post-Newtonian forces** (`sim_core::pn`, CPU, f64): the
  Einstein–Infeld–Hoffmann 1PN acceleration (harmonic gauge) for every
  pair, plus the 2.5PN radiation-reaction term of each pair (Blanchet 2014,
  eq. 219). The 1PN energy (from the EIH Lagrangian) and momentum are what
  the diagnostics conserve. Velocity-dependent forces are handled by
  predicting the velocity at the end of the drift (leapfrog, Verlet), at
  each stage (RK4) and in Hermite's predictor. Pairs closer than 6 G(m₁ +
  m₂)/c², where the PN series fails, merge into one body, conserving mass
  and 1PN momentum. Apsidal precession is measured from the Runge–Lenz
  vector at successive apocenters.
- `s-stars` (AU, yr, M☉): Sgr A* (4.261×10⁶ M☉) and eight S-stars on their
  measured orbits (GRAVITY 2020 for S2, Gillessen et al. 2017 for the rest),
  seen as from Earth. With 1PN gravity S2 advances by 12.17′, 12.16′, 12.11′
  over three orbits, against 6πGM/(c²a(1 − e²)) = 12.16′ (GRAVITY 2020 measured
  1.10 ± 0.19 times the GR value).
- `bbh`: two black holes (0.6, 0.4) with c lowered to 7: the 1PN rosette,
  then 2.5PN circularisation and inspiral along the Peters (1964) track, and
  a merger at t ≈ 200. |ΔE/E₀| and |ΔL| then measure what the waves carry
  away.
- `smbh-merger` (GPU): the galaxy merger with a black hole (5% of the disk
  mass by default) at the center of each galaxy. Dynamical friction sinks
  them to the center of the remnant, where they pair up and stall near the
  softening length; their separation is shown.
- `tde` (GPU): a self-gravitating star (16k particles) on a parabolic orbit
  past a hole 1000 times heavier, with pericenter at the tidal radius. The
  hole is a fixed Paczyński–Wiita (1980) potential −GM/(r − r_s) (or
  Newtonian), which reproduces the ISCO and marginally bound orbits, and
  swallows particles within 2 r_s. Half the debris escapes; the bound half
  returns from t ≈ 70 and, with Paczyński–Wiita, precesses so the stream
  crosses itself.
- `lensed-merger` (black hole): a live 32k-particle galaxy merger behind
  a Kerr hole (a = 0.9, observer at 100 M). Each frame the merger is drawn
  into a 512² environment cube map around the hole, with mips. The tracer
  stores, per pixel, the mean escape direction of its rays and their
  footprint on the sky, and the image looks the cube up there with a
  matching mip level. Once the ray directions have converged (64 samples),
  lensing the moving galaxies costs one texture lookup per pixel. Dragging
  sideways moves the hole off the line of sight.
- **Thin lens:** α = (2M/b)(1 + cos θ) for a ray leaving the observer at
  angle θ from the hole (the full 4M/b far from it, half when it starts at
  closest approach), captured when b < √27 M in front of the observer.

Phase 6 tests: the EIH acceleration reduces to the Schwarzschild test-particle
1PN limit; its energy and momentum errors fall as c⁻⁴ (×16 when c doubles);
a binary precesses by the 1PN rate; the 2.5PN energy loss matches Peters &
Mathews and the orbit follows the Peters a(e) track (invariant to 10⁻⁴); the
S2 test above; `bbh` merges with mass conserved and a remnant drifting below
0.005c; elements → state vectors round-trip; on the GPU, a Paczyński–Wiita
mass keeps circular orbits circular and swallows plunging particles; the
environment cube map puts a particle in direction d where a cube sampler
reads d (all six faces, `crates/render/tests/env.rs`); and far from the hole
the thin lens matches the geodesics with an error times b² below the size of
the terms it neglects (15π/4 + 4a, measured 13.8 at a = 0 and 19.2 M² at
a = 0.9), disagreeing only on the edge of the (shifted, flattened) Kerr
shadow.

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

Kerr ray tracer, `--kerr-bench` (GPU time of one full-resolution pass, one
geodesic per pixel):

| scene | 1280×800 | 1920×1080 | 3840×2160 |
|---|---|---|---|
| `kerr` | 2.6 ms | 5.3 ms | 14 ms |
| `schwarzschild` | 2.0 ms | 3.8 ms | 15 ms |
| `kerr-retrograde` | 2.3 ms | 3.8 ms | 16 ms |
| `kerr-shadow` | 2.9 ms | 5.2 ms | 22 ms |

That is 350–600 million geodesics per second, so a 1080p view refines to 64
samples per pixel in about 0.3 s, and on this GPU the tracer keeps full
resolution while the camera moves.

## Checks

```powershell
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p web --target wasm32-unknown-unknown -- -D warnings
cargo test --workspace
```

`web/`: `npm run check` type-checks the TypeScript. CI runs all of the above
plus the production web build (`.github/workflows/ci.yml`). The browser UI
is checked by hand; headless browser smoke tests are not set up yet.

The Lagrangian radii come from a GPU histogram of mass in log r; a GPU test
checks them against the analytic Plummer profile (within 1% for 65,536
particles). `sim_core::kerr::shadow_size` is checked against 2√27 M without
spin, and the a = 0.998 edge-on shadow comes out narrower than it is tall
and shifted.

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
