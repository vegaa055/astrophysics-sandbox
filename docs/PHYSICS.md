# Physics notes

What the sandbox computes, the approximations it makes, how each part is
checked, and where to read more. The README has the measured numbers for
each test; [ARCHITECTURE.md](ARCHITECTURE.md) has how the code is laid out.

## Units

- **Few-body and GPU scenes:** G = 1. Few-body presets use whatever masses
  and lengths make the orbit readable (the figure-eight has m = 1, period
  6.33). Star clusters and galaxies use Hénon units: G = M = 1 and total
  energy E = −1/4, so the virial radius is 1 and the crossing time is
  about 2√2.
- **S-stars:** AU, years and solar masses (G = 4π²), with c = 63,240 AU/yr.
- **Black holes:** geometric units G = c = M = 1, so lengths and times are
  in M (GM/c² and GM/c³).

## Newtonian N-body

Each body feels a = −Σ G mⱼ (rᵢ − rⱼ) / (|rᵢ − rⱼ|² + ε²)^{3/2}. Few-body
scenes run in f64 on the CPU, unsoftened (ε = 0) except for a tiny
ε = 2×10⁻³ in the 12-star cluster. GPU scenes use
Plummer softening ε (default 0.05), which removes the singularity of close
encounters, at the price of the force within a few ε; the softened
potential energy is what the diagnostics conserve.

### Integrators

| Integrator | Order | Symplectic | Notes |
|---|---|---|---|
| Leapfrog (kick–drift–kick) | 2 | yes | Energy error bounded and oscillating; angular momentum exact to round-off |
| Velocity Verlet | 2 | yes | The same map as KDK, written differently (tested equal) |
| RK4 | 4 | no | Accurate per step, but energy drifts secularly |
| Yoshida 4 | 4 | yes | Three leapfrog steps with weights w₁ = 1/(2 − 2^{1/3}), w₀ = 1 − 2w₁ |
| Hermite 4, P(EC)² | 4 | no | Uses the jerk; adaptive step from Aarseth's criterion, dt = √(η ·(\|a\|\|a⁽²⁾\| + \|ȧ\|²)/(\|ȧ\|\|a⁽³⁾\| + \|a⁽²⁾\|²)) |

Symplectic integrators preserve phase-space volume and conserve a
"shadow" Hamiltonian close to the real one, which is why their energy
error stays bounded over millions of steps. The GPU uses leapfrog
throughout.

**References:** Hairer, Lubich & Wanner, *Geometric Numerical Integration*
(2nd ed., Springer 2006); Yoshida, Phys. Lett. A 150, 262 (1990); Makino &
Aarseth, PASJ 44, 141 (1992) (Hermite scheme); Aarseth, *Gravitational
N-Body Simulations* (Cambridge 2003).

### Few-body scenes

- **Figure-eight:** Chenciner & Montgomery, Ann. Math. 152, 881 (2000);
  Moore, PRL 70, 3675 (1993).
- **Pythagorean problem:** Burrau, Astron. Nachr. 195, 113 (1913);
  Szebehely & Peters, AJ 72, 876 (1967).
- **Hierarchical stability:** Mardling & Aarseth, MNRAS 321, 398 (2001).
- **Kozai–Lidov:** the quadrupole tide averaged over both orbits conserves
  √(1 − e²) cos i, so from e ≈ 0 at inclination i₀ > 39.2° the eccentricity
  reaches √(1 − 5/3 cos² i₀). Kozai, AJ 67, 591 (1962); Lidov, Planet.
  Space Sci. 9, 719 (1962); Naoz, ARA&A 54, 441 (2016).
- **Circumbinary planets:** Holman & Wiegert, AJ 117, 621 (1999).
- **Mass segregation and binaries in clusters:** Heggie, MNRAS 173, 729
  (1975).

## Initial conditions for star systems

- **Plummer sphere:** ρ ∝ (1 + r²/a²)^{−5/2}, a = 3π/16 in Hénon units.
  Speeds are drawn by rejection from f(E) ∝ (−E)^{7/2}. Aarseth, Hénon &
  Wielen, A&A 37, 183 (1974); Plummer, MNRAS 71, 460 (1911).
- **Hernquist sphere:** ρ = M a / (2π r (r + a)³), potential −GM/(r + a).
  The distribution function comes from Eddington's formula,
  f(E) = 1/(√8 π²) d/dE ∫ (d²ρ/dΨ²) dΨ/√(E − Ψ), evaluated numerically
  (tested against Hernquist's closed form). Hernquist, ApJ 356, 359 (1990).
- **Disk galaxy:** an exponential disk Σ ∝ e^{−R/R_d} with a sech² vertical
  profile, a Hernquist bulge and a live Hernquist halo. Bulge and halo are
  sampled from Eddington DFs of the *total* potential, so they start in
  equilibrium with the disk. Disk velocities come from the Jeans equations
  with the epicyclic approximation, σ_R set by the requested Toomre
  Q = σ_R κ / (3.36 G Σ). Hernquist, ApJS 86, 389 (1993); Toomre, ApJ 139,
  1217 (1964); Binney & Tremaine, *Galactic Dynamics* (2nd ed., Princeton
  2008), ch. 4–6.
- **Encounters:** two galaxies on a Kepler orbit with a chosen pericentre
  and eccentricity, started at a chosen separation. Restricted runs
  (`toomre`, `antennae`) give each galaxy a disk of massless test particles
  around one softened point mass. Toomre & Toomre, ApJ 178, 623 (1972).
  Live mergers: Barnes & Hernquist, ARA&A 30, 705 (1992).

## Gravity on the GPU

- **Direct summation** tiles sources through workgroup shared memory:
  Nyland, Harris & Prins, *GPU Gems 3*, ch. 31 (2007).
- **Barnes–Hut tree:** Barnes & Hut, Nature 324, 446 (1986). The tree is a
  linear BVH over 48-bit Morton keys (Karras, HPG 2012), rebuilt every step.
  A node is accepted when the particle is farther than l/θ + δ from its
  centre of mass, where δ is that centre's offset from the box centre
  (Barnes, J. Comp. Phys. 87, 161, 1990; the "δ" form from Barnes 1994).
  The walk is done per group of ≤ 64 particles that form a tree node
  (Bédorf, Gaburov & Portegies Zwart, J. Comp. Phys. 231, 2825, 2012).
  Tree forces are not pairwise symmetric, so momentum and energy drift
  slowly (|ΔE/E| ≈ 5×10⁻⁴ by the first passage of a 10⁶-particle merger).

## Diagnostics

- **Energy error** |ΔE/E₀|: kinetic plus potential (softened, or 1PN for
  relativistic scenes) against the start of the run. On the GPU the sums
  are reduced in f32 (per workgroup, then a final pass) and compared in f64
  on the CPU, so |ΔE/E| bottoms out near 10⁻⁶–10⁻⁷.
  Restricted encounters hide it: their only gravitating bodies are on a
  parabolic orbit with E ≈ 0.
- **Virial ratio** 2K/|W|: 1 in equilibrium. A cold collapse starts at 0.05,
  overshoots past 1 and settles back to 1.
- **Lagrangian radii:** the radii about the origin that enclose 10%, 50%
  (the half-mass radius) and 90% of the gravitating mass. The GPU bins
  mass in log r (8 bins per octave) with fixed-point atomics, and the CPU
  interpolates the cumulative profile. For a Plummer sphere the exact
  values are r_f = a (f^{−2/3} − 1)^{−1/2}, which the test matches to 1%.
  Flat lines mean equilibrium; a collapse shows them plunge and rebound;
  core collapse (not reached here) would show the inner ones shrink.
- **Orbital elements** of the main pair (a two-body scene, the S2–Sgr A*
  pair, the inner Kozai binary): osculating semi-major axis
  a = −G M / (2ε) and eccentricity from the Runge–Lenz vector
  e = (v × L)/(GM) − r̂, with ε the specific orbital energy and M the pair's
  mass.
- **Pericentre shift:** the angle between successive Runge–Lenz directions,
  measured at apocentre where the osculating orbit is least perturbed.

## Post-Newtonian dynamics

- **1PN:** the Einstein–Infeld–Hoffmann acceleration (harmonic gauge) for
  every pair, with the EIH energy and momentum as conserved quantities. A
  test particle's orbit then advances by Δϖ = 6πGM / (c² a (1 − e²)) per
  orbit: 12.16′ for S2, against 12.17′, 12.16′, 12.11′ measured.
  GRAVITY Collaboration, A&A 636, L5 (2020); Will, Living Rev. Relativ. 17,
  4 (2014).
- **2.5PN radiation reaction:** the leading dissipative term for each pair
  (Blanchet, Living Rev. Relativ. 17, 2, 2014, eq. 219). The energy loss
  matches Peters & Mathews (Phys. Rev. 131, 435, 1963), and a and e follow
  the Peters (Phys. Rev. 136, B1224, 1964) track,
  a ∝ e^{12/19} (1 + 121e²/304)^{870/2299} / (1 − e²).
- **Mergers:** pairs closer than 6 G(m₁ + m₂)/c², where the PN expansion is
  no longer useful, merge into one body conserving mass and 1PN momentum.
  No recoil kick or radiated mass is modelled.
- **Velocity-dependent forces** in symplectic integrators: the velocity at
  the end of the drift is predicted, which keeps the schemes second (or
  fourth) order but no longer exactly symplectic.

## Black holes in N-body scenes

- **SMBH pairs in mergers:** Newtonian point masses that sink by dynamical
  friction, at a rate ∝ m ρ / v² (Chandrasekhar, ApJ 97, 255, 1943). They
  stall near the softening length, where a real binary would harden by
  ejecting stars until gravitational waves take over: Begelman, Blandford &
  Rees, Nature 287, 307 (1980); Milosavljević & Merritt, ApJ 563, 34
  (2001).
- **Tidal disruption:** the Paczyński–Wiita potential −GM/(r − r_s)
  reproduces the Schwarzschild ISCO (6M) and marginally bound orbit (4M)
  exactly, so orbits near the hole precess. Particles inside 2 r_s are
  swallowed. Tidal radius r_t = R⋆ (M/m⋆)^{1/3}. Paczyński & Wiita, A&A 88,
  23 (1980); Rees, Nature 333, 523 (1988); Gezari, ARA&A 59, 21 (2021).

## Kerr black holes

- **Metric and geodesics:** Boyer–Lindquist coordinates. Photons follow the
  Hamiltonian H = ½ g^{μν} p_μ p_ν = 0 with E = 1 and L = p_φ conserved,
  integrated in Mino time (dλ = Σ dσ) with adaptive Dormand–Prince 5(4).
  Carter's constant Q and H measure the error. Carter, Phys. Rev. 174,
  1559 (1968); Chandrasekhar, *The Mathematical Theory of Black Holes*
  (Oxford 1983).
- **Horizon and orbits:** r₊ = M + √(M² − a²); the ISCO and equatorial
  photon orbits from Bardeen, Press & Teukolsky, ApJ 178, 347 (1972).
- **Observer:** a zero-angular-momentum observer at finite radius, so the
  camera's own motion (frame dragging, aberration) is included. Bardeen,
  Press & Teukolsky (1972).
- **Shadow:** the boundary of rays that fall in is Bardeen's critical
  curve, the image of the unstable spherical photon orbits with
  ξ = L/E and η = Q/E² of each orbit radius r in [r_ph⁺, r_ph⁻]. Seen from
  inclination θ_o, a point on it has α = −ξ / sin θ_o and
  β = ±√(η + a² cos² θ_o − ξ² cot² θ_o). Without spin it is a circle of
  radius √27 M (Synge, MNRAS 131, 463, 1966). With spin it flattens on the
  prograde side and shifts. The panel reports its width, height and mean
  diameter in M, its centre's shift, and the angular diameter it would
  have for Sgr A* (4.26×10⁶ M☉ at 8.28 kpc, 52.8 µas at a = 0) and M87*
  (6.5×10⁹ M☉ at 16.8 Mpc, 39.7 µas). The EHT ring diameters are
  51.8 ± 2.3 µas and 42 ± 3 µas. The ring is the lensed emission just
  outside the shadow, so it is close to, but not exactly, the shadow's size.
  Bardeen, in *Black Holes* (Les Houches 1972, Gordon & Breach 1973);
  EHT Collaboration, ApJL 875, L1 (2019) and ApJL 930, L12 (2022).
- **Accretion disk:** geometrically thin, optically thick, in the
  equatorial plane from the ISCO outwards, with the Novikov–Thorne flux
  (closed form from Page & Thorne, ApJ 191, 499, 1974) and T ∝ F^{1/4}. Each
  pixel shows a blackbody at the observed temperature gT and intensity
  ∝ (gT)⁴, where g = ν_obs/ν_em combines Doppler shift, gravitational
  redshift and the observer's motion. Novikov & Thorne, in *Black Holes*
  (1973); Luminet, A&A 75, 228 (1979); James, von Tunzelmann, Franklin &
  Thorne, Class. Quantum Grav. 32, 065001 (2015).
- **Thin lens:** far from the hole, a ray with impact parameter b is bent by
  α = 4GM/(c²b); the sandbox uses (2M/b)(1 + cos θ) for a ray leaving the
  observer at angle θ from the hole, which accounts for the observer being
  at finite distance. An Einstein ring has angular radius
  θ_E = √(4GM D_ls / (c² D_l D_s)). Schneider, Ehlers & Falco,
  *Gravitational Lenses* (Springer 1992).

## What is not modelled

- No gas dynamics, star formation or feedback: galaxies are collisionless.
- No regularisation (KS or chain) for few-body close encounters; the
  adaptive Hermite step handles the Pythagorean problem to |ΔE/E| ≈ 10⁻⁶.
- GPU runs use one global timestep, no block timesteps.
- No relativistic effects on GPU particles beyond the fixed
  pseudo-Newtonian hole; no gravitational-wave recoil.
- The accretion disk has no thickness, no radiative transfer, and no
  returning radiation; the sky is procedural.
