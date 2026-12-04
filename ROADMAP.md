# Astrophysics Sandbox — Roadmap

A browser physics sandbox for gravitational N-body dynamics (multi-star systems,
galaxy mergers) and relativistic light bending around a Kerr black hole.
The physics core is written in **Rust → WebAssembly**, and the GPU work uses **WebGPU**.

---

## Guiding architecture

```
┌──────────────────────────── Browser ────────────────────────────┐
│  TypeScript shell (Vite)                                        │
│   • UI panels, scenario picker, URL state, recording            │
│   • thin bindings → wasm                                        │
│                                                                 │
│  Rust crate graph (compiled to wasm32)                          │
│   sim-core   pure physics, f64, no GPU deps (native-testable)   │
│   sim-gpu    wgpu compute pipelines + WGSL kernels              │
│   render     wgpu render pipelines (points, HDR, bloom, BH)     │
│   web        wasm-bindgen glue, canvas/surface, input           │
└─────────────────────────────────────────────────────────────────┘
```

**Key design decisions (defaults; see "Open decisions" below)**

| Decision | Default | Why |
|---|---|---|
| Language | **Rust** (not C++) | `wgpu` gives one WebGPU API for native and web; `wasm-bindgen`/`wasm-pack` tooling is mature; `cargo test` runs physics natively. C++ would need Emscripten + Dawn/emdawnwebgpu, which is workable but adds friction. |
| GPU API | `wgpu` (WebGPU backend on web, Vulkan/DX12 native) | The same code runs as a native desktop binary, so benchmarks and debugging (RenderDoc, PIX) work outside the browser. |
| Shaders | WGSL | Native to WebGPU. |
| UI | TypeScript + Vite + a small panel library (Tweakpane or lil-gui) | Faster iteration than building UI in Rust; keeps the wasm module small. |
| Precision split | **f64 on CPU (wasm)** for few-body systems; **f32 on GPU** for large N and ray tracing | WGSL has **no f64**. Chaotic few-body orbits need f64; galaxies of 10⁵–10⁶ particles are statistical and tolerate f32 with softening. |
| Units | N-body units (G = M = R = 1) internally; display converters for AU / M☉ / yr and kpc / 10¹⁰ M☉ / Myr; geometrized units (G = c = M = 1) for Kerr | Avoids precision loss and keeps the kernels unit-free. |

---

## Phase 0 — Foundations & toolchain

**Goal:** an empty app that boots WebGPU from Rust/wasm and draws something.

- Install the toolchain: `rustup`, the `wasm32-unknown-unknown` target, `wasm-pack` (or `trunk`), and Node (already installed: v24).
- Set up a Cargo workspace (`sim-core`, `sim-gpu`, `render`, `web`) and a Vite front end that loads the wasm package.
- Detect WebGPU and show a clear fallback message where it is unavailable (Safari without the flag, older Firefox).
- Draw a full-screen pass, then instanced point sprites from a storage buffer.
- Add a frame-time HUD and GPU timestamp queries where the `timestamp-query` feature exists.
- Add a native desktop target (`winit` + `wgpu`) that shares the same `render` crate.
- Set up git, formatting/lint (`rustfmt`, `clippy`, `eslint`), and CI that runs `cargo test` plus a wasm build.

**Done when:** `npm run dev` shows 10k static points rendered by Rust/wgpu in Chrome or Edge, and `cargo run -p native` shows the same window on the desktop.

> **Status (2026-12-04): done.** 10k–1M points render in the browser (WebGPU) and natively (Vulkan and DX12). Measured on an RTX 2080 Ti with Vulkan: 1M sprites in ~3 ms of GPU time. Deviations from the plan: `sim-gpu` is deferred to Phase 2, where it gets its first kernel; TypeScript is checked with `tsc --noEmit` rather than eslint for now.

---

## Phase 1 — CPU reference physics core (`sim-core`, f64)

**Goal:** correct, testable gravity before making it fast.

- Data layout: structure-of-arrays (positions, velocities, masses, accelerations).
- Force: direct summation with Plummer softening ε.
- Integrators, behind a trait so they can be swapped:
  - Leapfrog KDK (symplectic; the default)
  - Velocity Verlet
  - RK4 (to show energy drift in non-symplectic methods)
  - 4th-order Hermite with an adaptive timestep (the few-body workhorse)
  - *Stretch:* Yoshida 4th-order symplectic; IAS15-style adaptive
- Diagnostics: total energy, linear and angular momentum, center-of-mass drift, relative energy error |ΔE/E₀|.
- Close encounters: adaptive Δt from the Aarseth criterion; regularization (KS / chain) is a stretch goal.

**Validation (unit tests):**
- A two-body Kepler orbit matches the analytic period and eccentricity to within tolerance.
- The figure-eight three-body orbit (Chenciner–Montgomery) stays periodic over many periods.
- The Pythagorean three-body problem (3:4:5) reproduces the known ejection outcome.
- Leapfrog keeps energy error bounded over 10⁶ steps; RK4 drifts secularly (the expected contrast).

**Done when:** the multi-star presets run in the browser through wasm in real time, with a live energy-error plot.

> **Status (2026-12-04): done.** Five integrators (leapfrog KDK, velocity Verlet, RK4, Yoshida 4, Hermite 4) and five presets run in real time in the browser and natively, with orbit trails and a live |ΔE/E₀| plot. All four validation items pass, plus convergence-order and conservation tests. Notes: Hermite uses P(EC)² by default; it was 20–100× more accurate than single-correction Hermite at the same η. Pythagorean runs reach |ΔE/E₀| ≈ 2×10⁻⁶ at η = 0.005 without regularization, so KS/chain regularization stays a stretch goal. A shared `scene` crate (not in the original layout) now drives both front ends.

---

## Phase 2 — GPU N-body, direct summation (`sim-gpu`)

**Goal:** 10⁴–10⁵ particles at interactive frame rates, entirely on the GPU.

- WGSL compute kernel for tiled O(N²) direct summation, using workgroup shared memory (the classic GPU Gems 3 ch. 31 pattern).
- Leapfrog on the GPU with ping-pong storage buffers and **no CPU readback per frame**.
- The render pass reads particle positions straight from the storage buffer.
- Rendering: additive-blended point sprites, HDR target, bloom, ACES or AgX tone mapping, colour by mass, velocity, or population (stars, dark matter).
- Camera: orbit, pan, zoom; follow the center of mass or a selected body.
- On-GPU diagnostics: a parallel reduction for kinetic and potential energy, read back asynchronously every N frames.
- Cross-check: GPU f32 accelerations match `sim-core` f64 accelerations to the expected relative error.

**Done when:** a 32k-particle Plummer sphere runs at ≥60 fps on a mid-range discrete GPU and stays in virial equilibrium (2K/|W| ≈ 1).

> **Status (2026-12-04): done.** On an RTX 2080 Ti (Vulkan, and Chrome/WebGPU) a 32k Plummer sphere runs at 60 fps (vsync) with one step per frame: 4.4 ms of GPU time per step (about 2.4×10¹¹ pair interactions/s), 0.1–0.4 ms for rendering, and 2K/|W| holding at 0.98–1.00 with |ΔE/E₀| ≈ 10⁻⁶. 64k also holds 60 fps (11 ms/step); 128k runs at 20 fps (46 ms/step). The GPU kernel matches the f64 CPU forces to a median relative error of 6×10⁻⁷. A cold-collapse scene was added. Deviations from the plan: kick, drift and force kernels update buffers in place (separate dispatches make ping-pong buffers unnecessary); energies are read back whenever the previous readback has finished rather than every N frames; colour is by speed or a per-particle tag (equal masses make colour-by-mass moot until Phase 3); "follow a selected body" is deferred to Phase 3 with picking. AgX uses the "punchy" look because the base look greyed out the star palette.

---

## Phase 3 — Scenarios & initial conditions

**Goal:** physically meaningful starting states and a library of presets.

**Multi-star systems (CPU f64 path)**
- Binary and hierarchical triples, the Kozai–Lidov oscillation demo, figure-eight, Pythagorean problem, circumbinary planets, a random small-N cluster with ejections.

**Galaxies (GPU path)**
- Plummer sphere and Hernquist bulge, sampled from their distribution functions.
- An exponential disk with a velocity field set by Jeans equations / epicyclic approximation and a chosen Toomre Q.
- Live dark-matter halo (NFW or Hernquist).
- A stepping stone: Toomre & Toomre (1972)-style *restricted* mergers (massless test-particle disks around two point masses). These are cheap, visually striking, and good for validating the merger set-up.
- Merger set-up UI: mass ratio, pericenter distance, orbital eccentricity, the spin orientation of each disk (prograde/retrograde), and initial separation.

**Infrastructure**
- Scenario format in JSON (parameters plus a seed, not raw particles), save/load, and shareable URLs.
- Deterministic seeded RNG so the same URL gives the same initial conditions.

**Done when:** a two-disk merger produces tidal tails and bridges qualitatively matching the classic Toomre results, and each preset loads in one click.

> **Status (2026-12-04): done.** New few-body presets: Kozai–Lidov (measured e_max 0.841 against the theoretical 0.84, with live e and mutual inclination in the panel), circumbinary planets either side of the Holman–Wiegert limit, and a 12-star cluster with a power-law mass spectrum that ejects members. GPU scenes: a Hernquist sphere (numerical Eddington inversion, within 3% of the analytic DF), a disk galaxy (exponential disk from the Jeans equations at a chosen Toomre Q, measured Q within 6% of target, with a Hernquist bulge and live Hernquist halo sampled from DFs of the total potential), two restricted Toomre & Toomre encounters (prograde parabolic; the Antennae), a major and a minor live merger. Restricted encounters and live mergers both form bridges and tidal tails at first passage (checked in the browser). Each scene declares its initial-condition parameters, so the browser builds sliders and the native app takes `--set key=value` with no per-scene UI code. Scenarios (scene, seed, count and any settings that differ from defaults) serialise to JSON and to URL query strings; the URL always holds the current scenario, and the panel saves, loads and copies it. Clicking a star or galaxy center follows it with the camera. On an RTX 2080 Ti (Vulkan): a restricted encounter with 1M test particles runs 16 steps per frame in 5.5 ms (forces cost O(N · sources): the kernel now stops at the last source); a 32k live merger takes 6.5 ms per frame (two steps) at 60 fps with |ΔE/E₀| ≈ 10⁻⁵; 64k runs at 42 fps. Deviations from the plan: the halo is Hernquist rather than NFW (finite mass, analytic checks); the restricted encounters run on the GPU rather than the CPU; the Kozai and circumbinary demos are validated in the test suite rather than by eye.

---

## Phase 4 — Scaling to 10⁶ particles

**Goal:** large-N galaxy mergers in the browser.

- Option A (preferred): **GPU Barnes–Hut on a linear BVH/octree**. Morton codes, then a GPU radix sort, then a Karras (2012) parallel tree build, then bottom-up computation of center of mass and multipole moments, then a stack-based tree walk with an opening angle θ.
- Option B (fallback): build the octree on the CPU in wasm with threads (`wasm-bindgen-rayon`; needs SharedArrayBuffer, so COOP/COEP headers), upload it, and walk it on the GPU.
- *Stretch:* particle-mesh (PM) via FFT for the halo plus direct/tree forces for the disk (TreePM-lite).
- Block (hierarchical) timesteps for dense cores.
- Benchmark harness: the same scenario at N = 10⁴…10⁶, measuring force error against direct summation as a function of θ.

**Done when:** 10⁶ particles run at ≥20 fps on a discrete GPU with median force error below 0.5% at θ ≈ 0.5.

> **Status (2026-12-04): done.** Option A: GPU Barnes–Hut on a linear BVH, rebuilt from scratch every step, entirely on the GPU. A bounding-box reduction, 48-bit Morton keys, a stable 4-bit LSD radix sort, a Karras (2012) binary radix tree, then centers of mass, boxes and opening radii (l/θ + δ, Barnes 1994) bottom up, then a group walk (Bonsai, Bédorf et al. 2012). WGSL has no device-scope memory fence, so the bottom-up pass is one indirect dispatch per tree level, fed by a work queue, rather than the usual single-dispatch climb with atomics. Two changes made the walk fast. First, groups are tree nodes of at most 64 particles rather than 64 consecutive sorted particles: a run of consecutive particles can straddle a Morton cell boundary, its box spans half the system and its interaction list approaches N, which stalled the whole GPU (walk time 96 → 28 ms at 10⁶). Second, the walk workgroups are persistent, with node stacks in global memory, so shared memory stays near 7 KiB per workgroup and more workgroups fit per core. On an RTX 2080 Ti (Vulkan), a Plummer sphere of 10⁶ particles takes 27 ms per step at θ = 0.5 (about 9 ms to build the tree) with a median force error of 0.13% (99th percentile 0.49%). The galaxy, merger and Hernquist scenes give 0.07–0.14%. A live 10⁶-particle merger runs at 38 fps natively and 36 fps in Chrome. The tree beats direct summation from about 24k particles (65k: 2.6 ms against 12 ms; 262k: 6.9 ms against 192 ms). The solver is a per-run choice (auto, direct or tree, plus θ) stored in scenarios. Auto uses the tree from 64k gravitating bodies; direct summation is refused above 256k, where one dispatch would take long enough for Windows to reset the GPU. The benchmark harness is `native --tree-bench`: time per step for each solver, interactions per particle, and force error against an f64 direct sum over sampled particles, for each N and θ. Deviations from the plan: the tree is monopole-only, since the group walk's conservative opening test already meets the accuracy target and quadrupoles were not needed. Block timesteps and TreePM are deferred: with softening 0.05 the galaxy scenes have no cores dense enough to need them, and 10⁶ particles already run at 38 fps. Energy drift with the tree reaches |ΔE/E₀| ≈ 5×10⁻⁴ by the first passage of a 10⁶-particle merger (t ≈ 27), against about 10⁻⁵ with direct summation at 32k. That is expected: tree forces are not pairwise symmetric.

---

## Phase 5 — Kerr black hole lensing (relativistic ray tracer)

**Goal:** a physically correct image of a spinning black hole with an accretion disk.

**Physics**
- Null geodesics in the Kerr metric, using **Kerr–Schild Cartesian coordinates** (no coordinate singularity at the horizon; simpler camera set-up) or Boyer–Lindquist with a Hamiltonian formulation.
- Use the constants of motion (E, L_z, Carter constant Q) to check accuracy and renormalize rays.
- Integrate per pixel in a WGSL compute shader with adaptive RK4/RKF45 (step size ∝ distance from the horizon). Rays terminate at the horizon, at the disk plane, or at escape radius.
- Camera: an observer at finite radius in a local orthonormal frame (ZAMO or static tetrad), giving correct aberration.

**Visuals**
- A background sky (procedural starfield or an equirectangular skymap) lensed through the geodesics.
- A thin Novikov–Thorne disk: inner edge at the spin-dependent ISCO, temperature profile T(r), blackbody colour.
- Redshift factor g = ν_obs/ν_emit combining Doppler beaming and gravitational redshift; observed intensity ∝ g⁴ (bolometric).
- Photon ring(s) and shadow, with controls for spin a ∈ [0, 0.998] (Thorne limit), inclination, and observer distance.
- Performance: progressive refinement (low-res while the camera moves, accumulate when still), plus optional precomputed deflection lookup tables for real-time orbiting.

**Validation**
- Schwarzschild limit: shadow radius b = √27 M.
- Kerr shadow outline matches the analytic Bardeen (1973) critical curve for several values of a and inclination.
- ISCO radius matches Bardeen–Press–Teukolsky for prograde and retrograde orbits.
- A CPU f64 reference tracer in `sim-core` agrees with the GPU f32 tracer pixel by pixel within tolerance.

**Done when:** an interactive Kerr viewer shows the correct D-shaped shadow at a ≈ 0.9 and high inclination, with an asymmetric disk brightness from beaming, and passes the validation suite.

> **Status (2026-12-04): done.** Four black hole scenes (`kerr`, `schwarzschild`, `kerr-retrograde`, `kerr-shadow`) render in the browser and natively: the D-shaped shadow at a = 0.998 edge-on, the lensed far side of the disk arching over the hole, the photon ring, and a disk that is blue-white on the approaching side and dim red on the receding side. The f64 reference tracer passes the validation suite (Synge's Schwarzschild shadow at finite distance, Bardeen's critical curve for four spins, ISCO against BPT, Carter-constant conservation, capture against the radial potential, Novikov–Thorne closed form against quadrature). The f32 GPU tracer agrees with it on at least 99.97% of pixels, with disk radius and redshift to a median of 2×10⁻⁵. On an RTX 2080 Ti a full 1080p pass takes 4–5 ms (350–600 million geodesics/s), so refinement to 64 samples per pixel takes about 0.3 s and the view stays at full resolution while orbiting. Deviations from the plan: Boyer–Lindquist with a Mino-time Hamiltonian rather than Kerr–Schild (rays stop 0.01 M outside the horizon, so the coordinate singularity is never reached); Dormand–Prince 5(4) rather than RKF45; ray constants are checked in tests rather than renormalised in flight; no precomputed deflection tables, which the measured speed made unnecessary; the sky is procedural (no skymap upload yet); and stars are drawn as magnified point sources using the pixel-to-sky Jacobian from neighbouring rays, so they don't smear into arcs near the Einstein ring.

---

## Phase 6 — Bridging dynamics & relativity

**Goal:** combine the two halves of the sandbox.

- **Black holes in the N-body sim:** massive particles with optional post-Newtonian (1PN, then 2.5PN radiation reaction) corrections, or a pseudo-Newtonian (Paczyński–Wiita) potential near the hole.
- Presets:
  - S-stars orbiting Sgr A*, showing pericenter precession (Schwarzschild precession of S2).
  - A supermassive black hole binary in a galaxy merger, sinking by dynamical friction.
  - Tidal disruption of a star cluster or a "star" modeled as a particle blob.
- **Lensing overlay:** render the N-body scene to an environment cube, then ray-trace it through the Kerr/Schwarzschild metric, so a merger can be viewed *through* a black hole. (Thin-lens approximation for distant views; full geodesics up close.)

**Done when:** S2's simulated precession per orbit matches the 1PN prediction (~12′), and the lensing overlay runs interactively.

> **Status (2026-12-04): done.** S2 advances 12.17′, 12.16′ and 12.11′ per orbit over three orbits against the 1PN prediction of 12.16′ (GRAVITY 2020 measured 1.10 ± 0.19 times the GR value), in the `s-stars` scene (Sgr A* and eight S-stars on their measured orbits, in AU, years and M☉), which shows the measured shift beside the prediction live. The CPU core gained the Einstein–Infeld–Hoffmann 1PN acceleration and pairwise 2.5PN radiation reaction for every integrator (velocity-dependent forces use a predicted end-of-drift velocity), the 1PN energy and momentum as conserved quantities, Runge–Lenz apsis tracking, and mergers inside 6 GM/c² that conserve mass and 1PN momentum; `bbh` circularises along the Peters track and merges. On the GPU, `smbh-merger` puts a black hole in each galaxy of a live merger, where dynamical friction sinks them to the center; `tde` tears a 16k-particle star apart in a Paczyński–Wiita potential that swallows particles within 2 r_s, and its bound debris returns and crosses itself. The lensing overlay (`lensed-merger`) draws a live 32k-particle merger into a mip-mapped 512² cube map around a Kerr hole every frame. The tracer stores each pixel's mean escape direction and footprint, so once the rays converge the moving, lensed galaxies cost one texture lookup per pixel and run at 60 fps in Chrome. Thin lens or full geodesics is a per-scene switch; far from the hole they agree to within the neglected O(M²/b²) terms. Deviations from the plan: the S-star and binary scenes use the CPU f64 core (PN terms are tiny corrections that f32 cannot resolve), and the GPU holes are Newtonian point masses (SMBH merger) or a fixed pseudo-Newtonian potential (TDE) rather than PN particles; the "star cluster" disruption is a single particle-blob star; and the cube map is centred on the hole and treated as infinitely far away (no parallax between the observer and the hole), which is the standard environment-map approximation and fine at 100 M.

---

## Phase 7 — Polish, education & deployment

- UI/UX: scenario gallery with thumbnails, an "explain" panel for each preset (what physics you're seeing), keyboard shortcuts, mobile-friendly controls.
- Live plots: energy error, Lagrangian radii, orbital elements, shadow-radius readout.
- Capture: screenshots and video export through WebCodecs (deterministic offline render at a fixed Δt).
- Performance pass: quality presets, auto-scaling N and ray-trace resolution to hold the frame budget.
- Accessibility: colour-blind-safe colour maps, reduced-motion mode.
- Deployment: static hosting. If wasm threads are used, the host must send COOP/COEP headers (Cloudflare Pages or Netlify; GitHub Pages needs the `coi-serviceworker` workaround).
- Documentation: a README, architecture notes, and a physics notes page with references.

> **Status (2026-12-04): done.** A gallery (G) shows all 24 scenes in four groups with thumbnails that the page renders itself (`?thumbnails` on the dev server, saved through a dev-only Vite endpoint). An explain panel (E) gives each scene a summary, what you're seeing, things to try, the physics and references. A help dialog (H) lists the controls. Shortcuts cover pause, reset, recenter, follow next, speed or steps per frame, integrators 1–5, panel, PNG and video. Touch: one finger orbits or taps to follow, two pinch to zoom and pan; on narrow screens the panel is a bottom sheet with larger targets. Live plots: the energy error; Lagrangian radii (10/50/90%) from a new GPU mass-profile histogram (log r bins, fixed-point atomics, read back with the energies), within 1% of the analytic Plummer profile; and the main pair's e(t) and a(t). The panel reads out the shadow's width, height, shift and apparent size from Bardeen's critical curve, and its angular diameter as Sgr A* (52.8 µas at a = 0; EHT ring 51.8 ± 2.3) and M87* (39.7 µas; EHT 42 ± 3). Capture: PNG in the same task as the draw, and WebM video encoded with WebCodecs (VP9, else VP8) through a small built-in Matroska writer. Video is rendered offline at a fixed Δt = 1/fps, so it is deterministic and smooth (a 5 s 1280×800 recording checked for duration, seeking and content). Quality presets (high/medium/low render scale and ray-trace samples) and an auto mode that trims GPU steps per frame or the render scale below 45 fps and restores it with hysteresis. Accessibility: a viridis palette for bodies, particles and trails, a reduced-motion setting that follows `prefers-reduced-motion`, and native `<dialog>`s. Settings persist in `localStorage`. Deployment: `web/dist` is static and single-threaded, so no COOP/COEP is needed. `BASE_PATH` sets the URL prefix, and a manually run GitHub Pages workflow builds and publishes it (checked locally under `/astrophysics-sandbox/`). Docs: `docs/ARCHITECTURE.md` and `docs/PHYSICS.md` (with references), and the README. Deviations from the plan: auto quality scales resolution and GPU steps per frame rather than the particle count (changing N would restart the run); accretion disks keep their physical blackbody colours under either palette; the bottom sheet was checked in mobile emulation, but pinch and one-finger gestures have not been tried on a real touch screen; headless Playwright smoke tests are still to do (they need a browser download).

---

## Cross-cutting concerns

- **Testing:** physics invariants run as `cargo test` natively; GPU-vs-CPU agreement tests run in the native wgpu build; a few headless browser smoke tests (Playwright) check WebGPU start-up.
- **Determinism:** seeded initial conditions; a fixed-Δt mode for reproducible recordings.
- **Performance budget:** ~16 ms per frame, split between simulation steps and rendering; adjust substeps per frame to fit.
- **Browser support:** Chrome and Edge (WebGPU stable), Firefox (WebGPU shipping on Windows), Safari 26+. Optional features (`timestamp-query`, `shader-f16`) are detected at runtime.

## Risks

| Risk | Mitigation |
|---|---|
| No f64 in WGSL limits GPU accuracy | Use the CPU f64 path for few-body; for galaxies, use positions relative to the center of mass, or double-float emulation for positions if needed. |
| A GPU tree build (Phase 4) is the hardest engineering item | Phase 2's direct summation already yields a usable product; Option B (CPU tree) is the fallback. |
| Ray tracing cost for Kerr at full resolution | Progressive refinement, half-resolution plus upscale, lookup tables. |
| wasm threads need cross-origin isolation | Keep threads optional; the single-threaded build always works. |
| Browser and driver variance in WebGPU limits | Query `adapter.limits` and size workgroups and buffers adaptively. |

## Open decisions

1. **Rust vs C++:** this plan assumes Rust. Switching to C++ (Emscripten plus WebGPU via emdawnwebgpu) changes Phase 0 tooling but not the phase structure.
2. **Audience:** education/outreach (more "explain" UI, presets) vs research-grade (more integrators, data export). This affects the depth of Phases 1, 3, and 7.
3. **Order of Phase 5:** the Kerr ray tracer is independent of Phases 2–4 and could be built right after Phase 1, or in parallel, if the black hole visuals are the priority.
4. **Target hardware:** integrated laptop GPUs vs discrete GPUs set the particle-count targets above.

## Key references

- Aarseth, *Gravitational N-Body Simulations* (2003): integrators, timesteps, regularization
- Nyland, Harris & Prins, "Fast N-Body Simulation with CUDA", *GPU Gems 3* ch. 31
- Barnes & Hut (1986), *Nature* 324, 446; Karras (2012), "Maximizing Parallelism in the Construction of BVHs, Octrees, and k-d Trees"
- Toomre & Toomre (1972), *ApJ* 178, 623
- Bardeen, Press & Teukolsky (1972), *ApJ* 178, 347; Bardeen (1973), in *Black Holes* (Les Houches)
- Novikov & Thorne (1973); Luminet (1979), *A&A* 75, 228
- James et al. (2015), "Gravitational lensing by spinning black holes in astrophysics, and in the movie *Interstellar*", *CQG* 32, 065001
- Chan, Psaltis & Özel (2013), GRay: GPU ray tracing in Kerr spacetime
