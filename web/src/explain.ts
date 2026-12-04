/**
 * What each scene shows, for the gallery and the "explain" panel: a one-line
 * summary, what to look at, things to try, the physics in brief and where
 * to read more. Plain data, keyed by scene id.
 */

export interface Explanation {
  /** One line for the gallery card. */
  summary: string;
  /** What you're seeing (a short paragraph). */
  see: string;
  /** Things to try in the panel. */
  try: string[];
  /** The physics in a sentence or two (equations in plain text). */
  physics: string;
  /** Further reading. */
  refs: string[];
}

export interface Group {
  title: string;
  ids: string[];
}

/** Gallery sections, in order. Scenes missing here go in a last section. */
export const GROUPS: Group[] = [
  { title: "Few-body orbits (CPU, f64)", ids: ["binary", "figure8", "pythagorean", "triple", "kozai", "circumbinary", "cluster"] },
  { title: "Star clusters and galaxies (GPU)", ids: ["plummer", "hernquist", "collapse", "galaxy", "toomre", "antennae", "merger", "minor-merger"] },
  { title: "Relativity meets dynamics", ids: ["s-stars", "bbh", "smbh-merger", "tde", "lensed-merger"] },
  { title: "Black holes (ray traced)", ids: ["kerr", "schwarzschild", "kerr-retrograde", "kerr-shadow"] },
];

export const EXPLAIN: Record<string, Explanation> = {
  binary: {
    summary: "Two stars on an eccentric Kepler orbit",
    see: "Two stars orbit their common center of mass on ellipses with e = 0.6. Each sweeps out equal areas in equal times, so they race through pericenter and crawl at apocenter.",
    try: [
      "Switch the integrator to RK4 and watch the energy error climb steadily, while leapfrog's stays bounded.",
      "Raise the step dt tenfold: leapfrog's orbit precesses but stays closed in energy; RK4 spirals.",
    ],
    physics: "Newtonian two-body problem: a = −G m r̂ / r². A symplectic integrator preserves phase-space volume, so its energy error oscillates instead of drifting.",
    refs: ["Hairer, Lubich & Wanner, Geometric Numerical Integration (2006)", "Aarseth, Gravitational N-Body Simulations (2003), ch. 2"],
  },
  figure8: {
    summary: "Three equal masses chase each other on a figure-eight",
    see: "A periodic solution of the three-body problem: the bodies follow each other along one figure-eight curve, returning to the start every 6.33 time units.",
    try: [
      "Watch it with leapfrog, then RK4 at the same step: the orbit is stable, but integration errors still slowly shift it.",
      "Set a large dt: the choreography breaks up into chaos.",
    ],
    physics: "Found numerically by Moore (1993) and proved to exist by Chenciner & Montgomery (2000). It is linearly stable, which is why it survives integration errors.",
    refs: ["Chenciner & Montgomery, Annals of Mathematics 152, 881 (2000)", "Simó, in Celestial Mechanics (2002)"],
  },
  pythagorean: {
    summary: "Burrau's 3-4-5 problem: chaos, then an ejection",
    see: "Masses 3, 4 and 5 start at rest at the corners of a 3-4-5 right triangle. They fall together, swing through dozens of close encounters, and finally the two heaviest form a tight binary while the lightest is flung away.",
    try: [
      "Loosen the accuracy η: the outcome changes, a hallmark of chaos.",
      "Follow the mass-3 star with the camera as it escapes.",
    ],
    physics: "Close encounters need tiny steps: the adaptive Hermite integrator shrinks dt by Aarseth's criterion near pericenters. Energy is conserved, so the binary's binding energy pays for the ejection.",
    refs: ["Burrau, Astron. Nachr. 195, 113 (1913)", "Szebehely & Peters, AJ 72, 876 (1967)"],
  },
  triple: {
    summary: "A stable hierarchical triple",
    see: "A tight binary with a distant third star on an inclined orbit. The outer star's pull makes the inner orbit precess and wobble, but the system holds together.",
    try: [
      "Watch the inner eccentricity and the mutual inclination in the stats: they oscillate slowly.",
      "Compare integrators at the same step size.",
    ],
    physics: "Hierarchical triples are stable when the outer pericenter is far enough out compared with the inner orbit (Mardling & Aarseth 2001); then the outer star acts as a slowly varying tidal perturbation.",
    refs: ["Mardling & Aarseth, MNRAS 321, 398 (2001)"],
  },
  kozai: {
    summary: "Kozai–Lidov cycles trade inclination for eccentricity",
    see: "A planet on a nearly circular orbit, with a distant companion on a tilted orbit. The planet's eccentricity grows to about 0.84 and back while its inclination drops and recovers, over and over.",
    try: [
      "Watch 'inner e' and 'mutual incl.': when e peaks, the inclination is lowest.",
      "Note that the semi-major axis barely changes: the tide exchanges angular momentum, not energy.",
    ],
    physics: "Averaged over both orbits, the quadrupole tide conserves √(1 − e²) cos i. Starting at i₀ above 39.2°, e reaches √(1 − 5/3 cos² i₀).",
    refs: ["Kozai, AJ 67, 591 (1962)", "Lidov, Planet. Space Sci. 9, 719 (1962)", "Naoz, ARA&A 54, 441 (2016)"],
  },
  circumbinary: {
    summary: "Planets around a binary star: one stable, one not",
    see: "Two planets orbit both stars of an eccentric binary, like Kepler-16b. The inner one, too close to the binary, is soon scattered or thrown out; the outer one keeps orbiting.",
    try: [
      "Follow the inner planet to see the moment it gets kicked.",
      "Count how long the inner planet lasts with different integrators.",
    ],
    physics: "Holman & Wiegert (1999) fit the critical radius for circumbinary orbits at about 2–4 binary separations, depending on mass ratio and eccentricity.",
    refs: ["Holman & Wiegert, AJ 117, 621 (1999)", "Doyle et al., Science 333, 1602 (2011)"],
  },
  cluster: {
    summary: "A small cluster forms a binary and ejects stars",
    see: "Twelve stars with a range of masses. The heaviest sink to the center (mass segregation), pair up into a hard binary, and the binary's encounters fling lighter stars out.",
    try: [
      "Follow the heaviest (bluest) stars to watch the binary form.",
      "Run it for a long time: the cluster loses members one by one.",
    ],
    physics: "Two-body relaxation drives equipartition: heavy stars lose kinetic energy to light ones and sink. Hard binaries get harder in encounters (Heggie's law), heating the cluster.",
    refs: ["Heggie, MNRAS 173, 729 (1975)", "Binney & Tremaine, Galactic Dynamics (2008), ch. 7"],
  },
  plummer: {
    summary: "A star cluster in equilibrium on the GPU",
    see: "Thousands to millions of stars in a Plummer sphere, coloured by speed. In equilibrium it simply holds its shape: that is the test that the forces and integrator are right.",
    try: [
      "Watch 2K/|W| stay near 1 (the virial theorem).",
      "Turn on the Barnes–Hut tree and raise the particle count to a million.",
      "Watch the Lagrangian radii plot: flat lines mean nothing is changing.",
    ],
    physics: "ρ(r) ∝ (1 + r²/a²)^(−5/2). In Hénon units (G = M = 1, E = −1/4) the scale radius is a = 3π/16. Velocities are drawn from the distribution function f(E) ∝ (−E)^(7/2).",
    refs: ["Plummer, MNRAS 71, 460 (1911)", "Aarseth, Hénon & Wielen, A&A 37, 183 (1974)"],
  },
  hernquist: {
    summary: "A cuspy galaxy model sampled from its distribution function",
    see: "The Hernquist profile, used for elliptical galaxies and bulges: dense at the center (ρ ∝ 1/r) and steeply falling far out (ρ ∝ 1/r⁴). Sampled from its distribution function, it stays put.",
    try: [
      "Compare the Lagrangian radii with the Plummer sphere: the inner ones sit much closer in.",
      "Lower the softening and watch the cusp sharpen.",
    ],
    physics: "ρ(r) = M a / (2π r (r + a)³). The distribution function comes from Eddington's formula, f(E) ∝ d/dE ∫ (d²ρ/dΨ²) dΨ / √(E − Ψ), evaluated numerically.",
    refs: ["Hernquist, ApJ 356, 359 (1990)", "Binney & Tremaine, Galactic Dynamics (2008), § 4.3"],
  },
  collapse: {
    summary: "Cold collapse and violent relaxation",
    see: "A uniform ball of stars released almost at rest falls in on itself, bounces, and settles into a dense core with a halo. The colours mark starting shells, so you can see the layers mix.",
    try: [
      "Watch the Lagrangian radii plot: they plunge at t ≈ 1.1, overshoot and settle.",
      "Watch 2K/|W| swing from 0.05 past 1 and settle near 1.",
    ],
    physics: "Free-fall time t_ff = π/2 · √(R³/2GM). The rapidly changing potential redistributes energy between stars (violent relaxation), much faster than two-body encounters.",
    refs: ["Lynden-Bell, MNRAS 136, 101 (1967)", "van Albada, MNRAS 201, 939 (1982)"],
  },
  galaxy: {
    summary: "A disk galaxy with a live dark-matter halo",
    see: "A rotating stellar disk with a bulge, inside a halo of dark matter (dim violet). Below Toomre Q ≈ 1.5 the disk is unstable to its own gravity: spiral arms and a bar grow out of noise.",
    try: [
      "Set Toomre Q to 1.0, then 2.5, and compare.",
      "Hide the dark matter to see the disk alone, or brighten it to see the halo.",
    ],
    physics: "Toomre's Q = σ_R κ / (3.36 G Σ) measures how well random motions resist collapse. The disk's velocities come from the Jeans equations in the total potential.",
    refs: ["Toomre, ApJ 139, 1217 (1964)", "Hernquist, ApJS 86, 389 (1993)", "Binney & Tremaine, Galactic Dynamics (2008), ch. 6"],
  },
  toomre: {
    summary: "Toomre & Toomre: tidal tails and bridges",
    see: "Two galaxies pass each other. Each is just a point mass with a disk of test particles, as in the 1972 paper that first explained tidal tails: the near side of each disk is pulled into a bridge, the far side flung into a tail.",
    try: [
      "Change the pericenter: closer passages make longer tails.",
      "Flip a disk's tilt to make the encounter retrograde: the tails all but vanish.",
    ],
    physics: "Restricted N-body: only the two masses gravitate. The tails form where the companion's tide acts in resonance with the disk's rotation, so prograde encounters are far more destructive.",
    refs: ["Toomre & Toomre, ApJ 178, 623 (1972)"],
  },
  antennae: {
    summary: "A restricted model of the Antennae galaxies",
    see: "Two disks on a near-parabolic orbit, tilted so the two long tidal tails cross, like NGC 4038/4039.",
    try: [
      "Rotate the view to find the angle where the tails look like an insect's antennae.",
      "Raise the particle count to a million: restricted runs cost O(N).",
    ],
    physics: "The same restricted N-body model as Toomre & Toomre (1972), with orientations close to their Antennae model.",
    refs: ["Toomre & Toomre, ApJ 178, 623 (1972)", "Hibbard et al., AJ 122, 2969 (2001)"],
  },
  merger: {
    summary: "Two live galaxies merge",
    see: "Two full galaxies (disk, bulge and halo, all self-gravitating) on a parabolic orbit. Tails form at first passage; dynamical friction between the halos drains the orbit, the galaxies fall back, and after a few passages they become one spheroidal remnant.",
    try: [
      "Watch the Lagrangian radii: the outer ones grow as tails fly out.",
      "Use the tree and 1M particles; follow one galaxy center with the camera.",
    ],
    physics: "Dynamical friction (Chandrasekhar 1943): a massive body moving through a sea of stars builds a wake that pulls it back. Mergers of disks make elliptical-like remnants.",
    refs: ["Barnes & Hernquist, ARA&A 30, 705 (1992)", "Chandrasekhar, ApJ 97, 255 (1943)"],
  },
  "minor-merger": {
    summary: "A small galaxy falls into a large one",
    see: "A satellite a tenth the mass of its host spirals in. Its stars are stripped into streams and the host's disk is thickened and warped.",
    try: ["Follow the satellite as it is torn apart.", "Compare with the major merger: the host disk survives."],
    physics: "Tidal stripping removes the satellite's stars outside its tidal radius, r_t ≈ D (m / 3M)^(1/3); friction shrinks its orbit.",
    refs: ["Quinn, Hernquist & Fullagar, ApJ 403, 74 (1993)"],
  },
  "smbh-merger": {
    summary: "Galaxy merger with a black hole in each nucleus",
    see: "The galaxy merger, with a supermassive black hole (violet-white) at the center of each galaxy. As the galaxies merge, the holes sink to the center and pair up into a binary.",
    try: [
      "Follow either black hole from the menu, and watch their separation in the stats.",
      "Raise the black hole mass: heavier holes feel more friction and sink faster.",
    ],
    physics: "Friction sinks each hole on a timescale ∝ 1/m. Here the binary stalls at about the softening length; real binaries keep hardening by slinging stars away until gravitational waves take over (the 'final parsec problem').",
    refs: ["Begelman, Blandford & Rees, Nature 287, 307 (1980)", "Milosavljević & Merritt, ApJ 563, 34 (2001)"],
  },
  tde: {
    summary: "A star torn apart by a black hole",
    see: "A self-gravitating star on a parabolic orbit passes inside the tidal radius of a black hole 1000 times heavier and is stretched into a long stream. Half the debris is bound and falls back; half escapes.",
    try: [
      "Set the penetration factor to 2 or 3: the star is shredded completely.",
      "Switch gravity to Newtonian: without the relativistic precession the returning stream retraces its path instead of crossing itself.",
    ],
    physics: "Tidal radius r_t = R (M_bh / m)^(1/3). The Paczyński–Wiita potential −GM / (r − r_s) mimics general relativity's innermost stable orbit (3 r_s) and capture (2 r_s), so orbits near the hole precess.",
    refs: ["Rees, Nature 333, 523 (1988)", "Paczyński & Wiita, A&A 88, 23 (1980)", "Gezari, ARA&A 59, 21 (2021)"],
  },
  "s-stars": {
    summary: "S-stars orbiting Sgr A*, with relativistic precession",
    see: "The real stars closest to the Milky Way's central black hole, on their measured orbits, seen as from Earth. S2 completes an orbit every 16 years, passing 120 AU from the hole at 7700 km/s.",
    try: [
      "Watch the pericenter shift readout: S2's orbit turns by about 12′ per orbit, as general relativity predicts.",
      "Lower 'speed of light ×' to 0.1: the precession grows a hundredfold into a visible rosette.",
      "Switch gravity to Newtonian: the orbits close exactly.",
    ],
    physics: "At first post-Newtonian order an orbit advances by Δϖ = 6πGM / (c² a (1 − e²)) per revolution, measured for S2 by the GRAVITY collaboration in 2020.",
    refs: ["GRAVITY Collaboration, A&A 636, L5 (2020)", "Gillessen et al., ApJ 837, 30 (2017)", "Will, Living Rev. Relativ. 17, 4 (2014)"],
  },
  bbh: {
    summary: "Two black holes spiral in and merge",
    see: "Two black holes on an eccentric orbit, with the speed of light lowered so relativity acts quickly. The orbit swings into a rosette, then gravitational waves carry away energy and angular momentum until the holes merge.",
    try: [
      "Watch e fall and a shrink in the orbital elements plot: radiation reaction circularises the orbit.",
      "Switch gravity to 1PN only: the rosette remains but nothing spirals in.",
    ],
    physics: "The 2.5PN radiation-reaction force drains energy at the rate of Peters & Mathews (1963); a and e then shrink together along the Peters (1964) track.",
    refs: ["Peters, Phys. Rev. 136, B1224 (1964)", "Blanchet, Living Rev. Relativ. 17, 2 (2014)", "LIGO/Virgo, PRL 116, 061102 (2016)"],
  },
  "lensed-merger": {
    summary: "A galaxy merger seen through a spinning black hole",
    see: "A live galaxy merger sits far behind a Kerr black hole. Its light is bent around the hole into arcs, an Einstein ring, and a faint second image inside the ring.",
    try: [
      "Drag sideways to move the hole off the line of sight: the ring breaks into an arc and a counter-image.",
      "Switch light bending to the thin lens: almost no change this far from the hole.",
      "Move closer (scroll) to see where the full geodesics matter.",
    ],
    physics: "A point lens of mass M bends light by α = 4GM / (c² b), making an Einstein ring of angular radius θ_E = √(4GM D_ls / (c² D_l D_s)). The merger is rendered into a cube map around the hole, which each ray looks up where it escapes.",
    refs: ["Schneider, Ehlers & Falco, Gravitational Lenses (1992)", "James et al., CQG 32, 065001 (2015)"],
  },
  kerr: {
    summary: "A spinning black hole and its accretion disk",
    see: "A thin disk of hot gas around a black hole spinning at a = 0.9, seen almost edge-on. Light from the far side of the disk is bent over and under the hole; the side moving toward you is brighter and bluer.",
    try: [
      "Drag up and down to change the inclination; scroll to move in.",
      "Raise the spin to 0.998: the disk's inner edge creeps in towards the horizon.",
      "Set the sky to the grid to see how strongly space is lensed.",
    ],
    physics: "Photons follow null geodesics of the Kerr metric, integrated backwards from the camera. Brightness scales as g⁴ (g = observed / emitted frequency): Doppler beaming plus gravitational redshift.",
    refs: ["Luminet, A&A 75, 228 (1979)", "Bardeen, Press & Teukolsky, ApJ 178, 347 (1972)", "Page & Thorne, ApJ 191, 499 (1974)"],
  },
  schwarzschild: {
    summary: "A non-rotating black hole: the round shadow",
    see: "Without spin, everything is symmetric: the shadow is a circle of radius √27 M (seen from far away) and the disk's inner edge sits at 6 M.",
    try: ["Compare the shadow size readout with 2√27 ≈ 10.39 M.", "Look from nearly face-on (inclination 5°)."],
    physics: "Circular photon orbits at r = 3M: rays with impact parameter below √27 M spiral in. The innermost stable circular orbit is at 6M.",
    refs: ["Synge, MNRAS 131, 463 (1966)", "Luminet, A&A 75, 228 (1979)"],
  },
  "kerr-retrograde": {
    summary: "A disk orbiting against the hole's spin",
    see: "The same hole, with the disk orbiting the other way. Its inner edge moves out to 8.7 M, so there is a wide gap between the disk and the shadow.",
    try: ["Compare the ISCO readout with the prograde scene (2.32 M).", "Look for the shadow's flattened side: it is now on the right."],
    physics: "Frame dragging helps prograde orbits and hinders retrograde ones, so the ISCO moves from 6 M (a = 0) to 2.32 M prograde and 8.72 M retrograde at a = 0.9.",
    refs: ["Bardeen, Press & Teukolsky, ApJ 178, 347 (1972)"],
  },
  "kerr-shadow": {
    summary: "The D-shaped shadow of a near-extremal hole",
    see: "No disk, just a coordinate grid on the sky behind a hole spinning at a = 0.998, seen edge-on. The shadow is flattened on one side and shifted, because photons orbiting with the spin can come much closer.",
    try: ["Compare the shadow's width and height in the stats.", "Lower the spin to 0 and watch the D become a circle."],
    physics: "The shadow's outline is Bardeen's critical curve: the impact parameters of the unstable spherical photon orbits, between r = 1.07 M and 4.0 M at a = 0.998.",
    refs: ["Bardeen, in Black Holes (Les Houches, 1973)", "EHT Collaboration, ApJL 875, L1 (2019)"],
  },
};
