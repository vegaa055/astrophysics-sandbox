//! Large-N scenes integrated on the GPU by `sim-gpu`: star clusters,
//! galaxies and galaxy encounters.
//!
//! Each preset declares its adjustable parameters ([`ParamSpec`]); the
//! front ends build their controls from that list and scenario files store
//! the values, so adding a parameter needs no UI code.

use glam::Vec3;
use render::{ColorMode, Gpu, ParticleSource, Renderer, wgpu};
use sim_core::ic::disk::ExponentialDisk;
use sim_core::ic::galaxy::{self, Galaxies, GalaxyModel, Orbit, Population, Restricted, Spin};
use sim_core::ic::spherical::{self, Hernquist};
use sim_core::{Particles, ic};
use sim_gpu::{CentralMass, Energies, GpuNBody, MAX_TREE_PARTICLES, NBodyParams, Solver};

/// An adjustable scene parameter: an initial condition of a GPU scene
/// (changing one rebuilds the initial conditions and restarts the run) or
/// a setting of a black hole view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub min: f64,
    pub max: f64,
    pub step: f64,
    pub default: f64,
    /// Names of the values 0, 1, … when the parameter is a choice (shown
    /// as a menu); empty for a number.
    pub choices: &'static [&'static str],
}

pub(crate) const fn spec(
    key: &'static str,
    label: &'static str,
    min: f64,
    max: f64,
    step: f64,
    default: f64,
) -> ParamSpec {
    ParamSpec {
        key,
        label,
        min,
        max,
        step,
        default,
        choices: &[],
    }
}

/// Which force solver a GPU run uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SolverChoice {
    /// The tree for large self-gravitating systems, else direct summation.
    #[default]
    Auto,
    Direct,
    Tree,
}

impl SolverChoice {
    pub const ALL: [SolverChoice; 3] = [Self::Auto, Self::Direct, Self::Tree];

    pub fn id(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Direct => "direct",
            Self::Tree => "tree",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.id() == id)
    }
}

/// Default Barnes–Hut opening angle.
pub const DEFAULT_THETA: f64 = 0.5;
/// `SolverChoice::Auto` uses the tree from this many gravitating bodies.
pub const AUTO_TREE_SOURCES: usize = 65_536;
/// Direct summation is refused above this many gravitating bodies (the
/// tree is used instead): one force dispatch at 10⁶ takes seconds, long
/// enough for the operating system to reset the GPU.
pub const MAX_DIRECT_SOURCES: usize = 262_144;

/// Parameter values in the order of a preset's specs.
pub struct Params<'a> {
    specs: &'a [ParamSpec],
    values: &'a [f64],
}

impl Params<'_> {
    /// The value of `key`. Panics if the preset does not declare it (a bug
    /// in the preset table).
    pub fn get(&self, key: &str) -> f64 {
        let i = self
            .specs
            .iter()
            .position(|s| s.key == key)
            .unwrap_or_else(|| panic!("preset has no parameter {key:?}"));
        self.values[i]
    }

    fn degrees(&self, key: &str) -> f64 {
        self.get(key).to_radians()
    }
}

/// Initial conditions as built by a preset.
pub struct Built {
    pub particles: Particles,
    /// Colour tags in [0, 1]; negative marks dark matter.
    pub tags: Option<Vec<f32>>,
    /// Particles the camera can follow, with labels.
    pub tracked: Vec<(&'static str, usize)>,
    /// A fixed black hole at the origin, if any.
    pub central: CentralMass,
}

impl Built {
    fn plain(particles: Particles) -> Self {
        Self {
            particles,
            tags: None,
            tracked: Vec::new(),
            central: CentralMass::default(),
        }
    }
}

/// Colour tag of black holes (drawn as larger violet-white sprites; a
/// massless one marks a fixed central mass and stays put).
pub const BLACK_HOLE_TAG: f32 = 2.0;

/// A large-N scene: initial conditions plus integration defaults.
pub struct GpuPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    /// Particle counts offered in menus; the first is the default.
    pub counts: &'static [usize],
    pub dt: f64,
    pub softening: f64,
    pub steps_per_frame: u32,
    pub view_distance: f64,
    pub color_mode: ColorMode,
    /// Speed mapped to the hottest colour in `ColorMode::Speed`.
    pub speed_scale: f32,
    pub params: &'static [ParamSpec],
    /// Test particles around a few point masses: forces cost O(N), so
    /// large counts stay cheap.
    pub restricted: bool,
    /// Build `n` particles from `seed` and the parameter values.
    pub build: fn(usize, u64, &Params) -> Built,
}

impl GpuPreset {
    pub fn default_count(&self) -> usize {
        self.counts[0]
    }

    pub fn default_params(&self) -> Vec<f64> {
        self.params.iter().map(|p| p.default).collect()
    }

    /// Steps per frame for `count` particles: one above 256k, where a tree
    /// step takes tens of milliseconds, else the preset's choice.
    pub fn default_steps(&self, count: usize) -> u32 {
        if count > 262_144 && !self.restricted {
            1
        } else {
            self.steps_per_frame
        }
    }
}

/// Particle counts offered for self-gravitating scenes, default first.
const COUNTS: &[usize] = &[
    32_768, 4_096, 8_192, 16_384, 65_536, 131_072, 262_144, 524_288, 1_048_576,
];
/// Test-particle counts for restricted encounters (forces cost O(N)).
const RESTRICTED_COUNTS: &[usize] = &[131_072, 16_384, 32_768, 65_536, 262_144, 524_288, 1_048_576];
/// Softening of the point masses in restricted encounters.
const RESTRICTED_SOFTENING: f64 = 0.02;

const GALAXY_PARAMS: &[ParamSpec] = &[
    spec("toomre_q", "Toomre Q", 0.6, 3.0, 0.05, 1.2),
    spec("bulge_mass", "bulge mass", 0.0, 1.0, 0.01, 1.0 / 3.0),
    spec("halo_mass", "halo mass", 0.0, 15.0, 0.1, 6.0),
];

macro_rules! encounter_params {
    ($q:expr, $peri:expr, $e:expr, $sep:expr, $ia:expr, $wa:expr, $ib:expr, $wb:expr, $peri_max:expr, $sep_min:expr, $sep_max:expr) => {
        &[
            spec("mass_ratio", "mass ratio B/A", 0.1, 1.0, 0.05, $q),
            spec("pericenter", "pericenter", 0.25, $peri_max, 0.05, $peri),
            spec("eccentricity", "eccentricity", 0.5, 1.5, 0.05, $e),
            spec(
                "separation",
                "start distance",
                $sep_min,
                $sep_max,
                0.5,
                $sep,
            ),
            spec("incl_a", "tilt A (°)", 0.0, 180.0, 5.0, $ia),
            spec("arg_a", "tilt dir A (°)", -180.0, 180.0, 5.0, $wa),
            spec("incl_b", "tilt B (°)", 0.0, 180.0, 5.0, $ib),
            spec("arg_b", "tilt dir B (°)", -180.0, 180.0, 5.0, $wb),
        ]
    };
}

pub static GPU_PRESETS: &[GpuPreset] = &[
    GpuPreset {
        id: "plummer",
        label: "Plummer sphere",
        description: "A star cluster in virial equilibrium (Hénon units: G = M = 1, \
                      E = −1/4), integrated with all-pairs softened gravity on the GPU. \
                      It should hold its shape, with 2K/|W| staying near 1. Coloured by speed.",
        counts: COUNTS,
        dt: 0.01,
        softening: 0.05,
        steps_per_frame: 1,
        view_distance: 4.0,
        color_mode: ColorMode::Speed,
        speed_scale: 1.2,
        params: &[],
        restricted: false,
        build: |n, seed, _| Built::plain(ic::plummer_sphere(n, seed)),
    },
    GpuPreset {
        id: "hernquist",
        label: "Hernquist sphere",
        description: "A Hernquist (1990) sphere, the classic model of elliptical galaxies \
                      and bulges (ρ ∝ 1/r near the center, 1/r⁴ far out), sampled from its \
                      distribution function by numerical Eddington inversion. Like the \
                      Plummer sphere it should stay in equilibrium; its cusp makes the \
                      center much denser. Coloured by speed.",
        counts: COUNTS,
        dt: 0.01,
        softening: 0.05,
        steps_per_frame: 1,
        view_distance: 12.0,
        color_mode: ColorMode::Speed,
        speed_scale: 0.9,
        params: &[],
        restricted: false,
        build: |n, seed, _| Built::plain(spherical::hernquist_sphere(n, seed)),
    },
    GpuPreset {
        id: "collapse",
        label: "Cold collapse",
        description: "A uniform sphere released almost at rest (2K/|W| = 0.05). It falls \
                      in on itself in about one free-fall time (t ≈ 1.1), bounces and \
                      settles into a dense core with an extended halo: violent relaxation. \
                      Colour marks each star's starting shell (inner orange to outer \
                      blue, equal mass per colour step), so you can watch the layers mix.",
        counts: COUNTS,
        dt: 0.005,
        softening: 0.05,
        steps_per_frame: 1,
        view_distance: 4.5,
        color_mode: ColorMode::Tag,
        speed_scale: 2.0,
        params: &[],
        restricted: false,
        build: |n, seed, _| {
            let p = ic::uniform_sphere(n, seed, 1.0, 0.05);
            // Mass fraction inside the starting radius, (r/R)³, so the
            // colours split the stars evenly rather than crowding at the rim.
            let tags = p.pos.iter().map(|x| x.length().powi(3) as f32).collect();
            Built {
                particles: p,
                tags: Some(tags),
                ..Built::plain(Particles::default())
            }
        },
    },
    GpuPreset {
        id: "galaxy",
        label: "Disk galaxy",
        description: "An exponential stellar disk (blue) with a Hernquist bulge (white) in \
                      a live Hernquist dark-matter halo (dim violet), all in equilibrium: \
                      the spheroids sampled from their distribution functions in the total \
                      potential, the disk from the Jeans equations at the chosen Toomre Q. \
                      Below Q ≈ 1.5 the disk grows spiral arms and a bar on its own. \
                      Units: disk mass and scale length 1; one turn at R = 2 takes about 14.",
        counts: COUNTS,
        dt: 0.015,
        softening: 0.05,
        steps_per_frame: 2,
        view_distance: 16.0,
        color_mode: ColorMode::Tag,
        speed_scale: 1.0,
        params: GALAXY_PARAMS,
        restricted: false,
        build: |n, seed, p| {
            let model = galaxy_model(
                p.get("toomre_q"),
                p.get("bulge_mass"),
                p.get("halo_mass"),
                1.0,
            );
            labelled(model.build(n, seed, 1.0), &["galaxy center"])
        },
    },
    GpuPreset {
        id: "toomre",
        label: "Restricted encounter: tails and bridge",
        description: "Toomre & Toomre (1972) in miniature: two point masses on a parabolic \
                      orbit, each carrying a disk of massless test particles. On this \
                      prograde passage the near side of each disk is pulled into a bridge \
                      and the far side flung out into a long tidal tail. Test particles \
                      feel only the two masses, so a million of them are cheap. Try a \
                      retrograde disk (tilt 180°): it barely notices.",
        counts: RESTRICTED_COUNTS,
        dt: 0.002,
        softening: RESTRICTED_SOFTENING,
        steps_per_frame: 16,
        view_distance: 10.0,
        color_mode: ColorMode::Tag,
        speed_scale: 1.0,
        params: encounter_params!(1.0, 1.0, 1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 3.0, 2.0, 10.0),
        restricted: true,
        build: build_restricted,
    },
    GpuPreset {
        id: "antennae",
        label: "Restricted encounter: Antennae",
        description: "Toomre & Toomre's model of the Antennae (NGC 4038/9): equal masses on \
                      a bound orbit (e = 0.5) with both disks tilted 60°. Their crossing \
                      tidal tails resemble the real pair's long curved antennae. Restricted: \
                      test particles feel only the two point masses.",
        counts: RESTRICTED_COUNTS,
        dt: 0.002,
        softening: RESTRICTED_SOFTENING,
        steps_per_frame: 16,
        view_distance: 10.0,
        color_mode: ColorMode::Tag,
        speed_scale: 1.0,
        params: encounter_params!(1.0, 1.0, 0.5, 4.0, 60.0, -30.0, 60.0, -30.0, 3.0, 2.0, 10.0),
        restricted: true,
        build: build_restricted,
    },
    GpuPreset {
        id: "merger",
        label: "Galaxy merger",
        description: "Two live disk galaxies (disk, bulge and dark halo, all \
                      self-gravitating) on a parabolic orbit. Dynamical friction between \
                      the halos turns the flyby into a merger: tidal tails and a bridge \
                      form at first passage, the galaxies fall back, and after a few more \
                      passages they settle into one spheroidal remnant. Galaxy A's disk is \
                      blue, B's orange; halos are dim violet.",
        counts: COUNTS,
        dt: 0.015,
        softening: 0.05,
        steps_per_frame: 2,
        view_distance: 40.0,
        color_mode: ColorMode::Tag,
        speed_scale: 1.0,
        params: encounter_params!(1.0, 3.0, 1.0, 20.0, 20.0, 0.0, 45.0, 90.0, 10.0, 8.0, 60.0),
        restricted: false,
        build: build_merger,
    },
    GpuPreset {
        id: "minor-merger",
        label: "Minor merger",
        description: "A satellite with a third of the mass falls into a disk galaxy on a \
                      prograde orbit. It is stripped into streams as it sinks, and the \
                      big disk is heated and warped but survives.",
        counts: COUNTS,
        dt: 0.015,
        softening: 0.05,
        steps_per_frame: 2,
        view_distance: 40.0,
        color_mode: ColorMode::Tag,
        speed_scale: 1.0,
        params: encounter_params!(0.3, 4.0, 0.8, 20.0, 30.0, 0.0, 0.0, 0.0, 10.0, 8.0, 60.0),
        restricted: false,
        build: build_merger,
    },
    GpuPreset {
        id: "smbh-merger",
        label: "Merger with black holes",
        description: "The galaxy merger with a supermassive black hole (violet-white) at \
                      the heart of each galaxy. As the galaxies merge, dynamical friction \
                      (the wake of stars each hole drags behind it) drains the holes' \
                      orbital energy and they sink to the centre of the remnant and pair \
                      up as a binary. Here they stall at about the softening length, where \
                      the simulation can no longer resolve them; real binaries keep \
                      shrinking by slinging stars out until gravitational waves take over \
                      (see the black hole binary inspiral). Follow either hole from the \
                      menu; their separation is shown below.",
        counts: COUNTS,
        dt: 0.015,
        softening: 0.05,
        steps_per_frame: 2,
        view_distance: 40.0,
        color_mode: ColorMode::Tag,
        speed_scale: 1.0,
        params: SMBH_PARAMS,
        restricted: false,
        build: build_smbh_merger,
    },
    GpuPreset {
        id: "tde",
        label: "Tidal disruption of a star",
        description: "A star (a self-gravitating ball of particles, mass and radius 1) on a \
                      parabolic orbit past a black hole 1000 times heavier. Inside the tidal \
                      radius r_t = R (M_bh/M)^⅓ the hole's tide beats the star's gravity: it \
                      is torn into a long stream. The half nearer the hole at pericenter \
                      (orange) is left bound and falls back; the far half (blue) escapes. \
                      With Paczyński–Wiita gravity the returning debris precesses near the \
                      hole, so the stream swings round and crashes into itself, the first \
                      step in forming an accretion flow; in Newtonian gravity it retraces \
                      its path. Particles that come within 2 r_s are swallowed.",
        counts: TDE_COUNTS,
        dt: 0.002,
        softening: 0.02,
        steps_per_frame: 32,
        // The most bound debris swings out to ~2 r_t²/R = 100 before it
        // falls back (from t ≈ 70 on).
        view_distance: 180.0,
        color_mode: ColorMode::Tag,
        speed_scale: 1.0,
        params: TDE_PARAMS,
        restricted: false,
        build: build_tde,
    },
];

const SMBH_PARAMS: &[ParamSpec] = &[
    spec("bh_mass", "black hole / disk mass", 0.005, 0.2, 0.005, 0.05),
    spec("mass_ratio", "mass ratio B/A", 0.1, 1.0, 0.05, 1.0),
    spec("pericenter", "pericenter", 0.25, 10.0, 0.05, 3.0),
    spec("eccentricity", "eccentricity", 0.5, 1.5, 0.05, 1.0),
    spec("separation", "start distance", 8.0, 60.0, 0.5, 20.0),
    spec("incl_a", "tilt A (°)", 0.0, 180.0, 5.0, 20.0),
    spec("arg_a", "tilt dir A (°)", -180.0, 180.0, 5.0, 0.0),
    spec("incl_b", "tilt B (°)", 0.0, 180.0, 5.0, 45.0),
    spec("arg_b", "tilt dir B (°)", -180.0, 180.0, 5.0, 90.0),
];

/// Star particle counts for tidal disruptions.
const TDE_COUNTS: &[usize] = &[16_384, 4_096, 8_192, 32_768, 65_536, 131_072];

const TDE_PARAMS: &[ParamSpec] = &[
    spec(
        "bh_mass",
        "black hole / star mass",
        100.0,
        10000.0,
        100.0,
        1000.0,
    ),
    spec("beta", "penetration r_t / r_p", 0.5, 3.0, 0.05, 1.0),
    ParamSpec {
        choices: &["Newtonian", "Paczyński–Wiita"],
        ..spec("gravity", "gravity", 0.0, 1.0, 1.0, 1.0)
    },
    spec("peri_rg", "pericenter / (GM/c²)", 8.0, 200.0, 1.0, 20.0),
];

pub fn find(id: &str) -> Option<&'static GpuPreset> {
    GPU_PRESETS.iter().find(|p| p.id == id)
}

/// The default galaxy, with a few structural knobs, scaled in mass by
/// `mass` and in size by √mass (constant surface density).
fn galaxy_model(q: f64, bulge_mass: f64, halo_mass: f64, mass: f64) -> GalaxyModel {
    let base = GalaxyModel::default();
    let size = mass.sqrt();
    GalaxyModel {
        disk: ExponentialDisk {
            mass,
            scale_length: base.disk.scale_length * size,
            scale_height: base.disk.scale_height * size,
            toomre_q: q,
            r_max: base.disk.r_max * size,
        },
        bulge: Hernquist {
            mass: bulge_mass * mass,
            scale: base.bulge.scale * size,
        },
        halo: Hernquist {
            mass: halo_mass * mass,
            scale: base.halo.scale * size,
        },
        halo_r_max: base.halo_r_max * size,
        bulge_r_max: base.bulge_r_max * size,
        disk_fraction: if halo_mass > 0.0 {
            base.disk_fraction
        } else {
            0.8
        },
        bulge_fraction: if bulge_mass > 0.0 {
            base.bulge_fraction
        } else {
            0.0
        },
    }
}

fn orbit_and_spins(p: &Params) -> (Orbit, [Spin; 2]) {
    let orbit = Orbit {
        pericenter: p.get("pericenter"),
        eccentricity: p.get("eccentricity"),
        separation: p.get("separation"),
    };
    let spins = [
        Spin {
            inclination: p.degrees("incl_a"),
            argument: p.degrees("arg_a"),
        },
        Spin {
            inclination: p.degrees("incl_b"),
            argument: p.degrees("arg_b"),
        },
    ];
    (orbit, spins)
}

fn build_restricted(n: usize, seed: u64, p: &Params) -> Built {
    let (orbit, spins) = orbit_and_spins(p);
    let setup = Restricted {
        mass_ratio: p.get("mass_ratio"),
        orbit,
        spins,
        inner_radius: 0.2,
        outer_radius: 0.7,
        softening: RESTRICTED_SOFTENING,
    };
    let g = galaxy::restricted_encounter(&setup, n.saturating_sub(2).max(1), seed, 1.0);
    labelled(g, &["galaxy A", "galaxy B"])
}

fn build_smbh_merger(n: usize, seed: u64, p: &Params) -> Built {
    let q = p.get("mass_ratio");
    let (orbit, spins) = orbit_and_spins(p);
    let n = n.max(4);
    let n_b = ((n as f64 * q / (1.0 + q)).round() as usize).clamp(1, n - 3);
    let mut a = galaxy_model(1.5, 1.0 / 3.0, 6.0, 1.0).build(n - n_b - 2, seed, 1.0);
    let mut b = galaxy_model(1.5, 1.0 / 3.0, 6.0, q).build(n_b, seed.wrapping_add(1), 1.0);
    a.add_central_black_hole(p.get("bh_mass"));
    b.add_central_black_hole(p.get("bh_mass") * q);
    let g = galaxy::encounter(&a, spins[0], &b, spins[1], &orbit, 1.0);
    labelled(g, &["black hole A", "black hole B"])
}

/// A Plummer-sphere star (M = 1, virial radius 1) on a parabolic orbit in
/// the xy plane past a black hole at the origin, starting 3 tidal radii
/// out; plus a massless marker for the hole (index 0).
fn build_tde(n: usize, seed: u64, p: &Params) -> Built {
    let m_bh = p.get("bh_mass");
    let r_t = m_bh.cbrt();
    let r_p = r_t / p.get("beta");
    let r_s = if p.get("gravity") >= 0.5 {
        2.0 * r_p / p.get("peri_rg")
    } else {
        0.0
    };
    // Parabolic (E = 0) in Φ = −M/(r − r_s): v² = 2M/(r − r_s), with the
    // angular momentum of the pericenter, L = r_p v_p.
    let r0 = 3.0 * r_t;
    let l = r_p * (2.0 * m_bh / (r_p - r_s)).sqrt();
    let v0 = (2.0 * m_bh / (r0 - r_s)).sqrt();
    let vt = l / r0;
    let vr = -(v0 * v0 - vt * vt).max(0.0).sqrt();
    // Orbital phase at r0: integrate dφ/dr = (L/r²)/|v_r| from r_p, so the
    // pericenter lies along +x.
    let steps = 4000;
    let mut phi = 0.0;
    let u = |r: f64| {
        let v2 = 2.0 * m_bh / (r - r_s);
        let vt = l / r;
        (l / (r * r)) / (v2 - vt * vt).max(1e-300).sqrt()
    };
    // Substitute r = r_p + s² to remove the 1/√(r − r_p) singularity.
    let s_max = (r0 - r_p).sqrt();
    for k in 0..steps {
        let s = (k as f64 + 0.5) / steps as f64 * s_max;
        phi += u(r_p + s * s) * 2.0 * s * s_max / steps as f64;
    }
    let (sin, cos) = (-phi).sin_cos();
    let radial = sim_core::DVec3::new(cos, sin, 0.0);
    let tangential = sim_core::DVec3::new(-sin, cos, 0.0);
    let (x0, v_star) = (r0 * radial, vr * radial + vt * tangential);

    let star = ic::plummer_sphere(n.saturating_sub(1).max(1), seed);
    let mut particles = Particles::with_capacity(star.len() + 1);
    particles.push(0.0, sim_core::DVec3::ZERO, sim_core::DVec3::ZERO);
    particles.extend_shifted(&star, x0, v_star);
    // Near side at pericenter (towards the hole, −x) ends up bound.
    let mut tags = vec![BLACK_HOLE_TAG];
    tags.extend(
        star.pos
            .iter()
            .map(|x| (0.5 + 0.5 * x.x.clamp(-1.0, 1.0)) as f32),
    );
    Built {
        particles,
        tags: Some(tags),
        tracked: vec![("black hole", 0), ("star", 1)],
        central: CentralMass {
            mass: m_bh as f32,
            r_s: r_s as f32,
        },
    }
}

fn build_merger(n: usize, seed: u64, p: &Params) -> Built {
    let q = p.get("mass_ratio");
    let (orbit, spins) = orbit_and_spins(p);
    // Equal particle masses across the two galaxies.
    let n_b = ((n as f64 * q / (1.0 + q)).round() as usize).clamp(1, n - 1);
    let a = galaxy_model(1.5, 1.0 / 3.0, 6.0, 1.0).build(n - n_b, seed, 1.0);
    let b = galaxy_model(1.5, 1.0 / 3.0, 6.0, q).build(n_b, seed.wrapping_add(1), 1.0);
    let g = galaxy::encounter(&a, spins[0], &b, spins[1], &orbit, 1.0);
    labelled(g, &["galaxy A", "galaxy B"])
}

/// Colour tags: galaxy A's disk blue, B's orange, shading from pale near
/// the center to saturated at the edge; bulges and nuclei warm white;
/// dark matter negative.
fn labelled(g: Galaxies, names: &[&'static str]) -> Built {
    let p = &g.particles;
    let center = |k: usize| g.nuclei.get(k).map_or(sim_core::DVec3::ZERO, |&i| p.pos[i]);
    // 90th-percentile disk radius per galaxy, to normalise the shading.
    let extent: Vec<f64> = (0..2u8)
        .map(|k| {
            let mut r: Vec<f64> = (0..g.len())
                .filter(|&i| {
                    g.member[i] == k
                        && matches!(g.population[i], Population::Disk | Population::Test)
                })
                .map(|i| (p.pos[i] - center(k as usize)).length())
                .collect();
            r.sort_by(f64::total_cmp);
            r.get(r.len() * 9 / 10).copied().unwrap_or(1.0).max(1e-6)
        })
        .collect();
    let tags = (0..g.len())
        .map(|i| {
            let k = g.member[i] as usize;
            match g.population[i] {
                Population::Halo => -1.0,
                Population::Bulge | Population::Nucleus => 0.5,
                Population::BlackHole => BLACK_HOLE_TAG,
                Population::Disk | Population::Test => {
                    let s = ((p.pos[i] - center(k)).length() / extent[k]).min(1.0) as f32;
                    if k == 0 {
                        0.62 + 0.38 * s
                    } else {
                        0.38 - 0.38 * s
                    }
                }
            }
        })
        .collect();
    let tracked = g
        .nuclei
        .iter()
        .zip(names)
        .map(|(&i, &name)| (name, i))
        .collect();
    Built {
        particles: g.particles,
        tags: Some(tags),
        tracked,
        central: CentralMass::default(),
    }
}

/// A GPU scene: the initial conditions on the CPU, and the live system on
/// the GPU once a device is available.
pub struct GpuRun {
    pub preset: &'static GpuPreset,
    pub seed: u64,
    pub steps_per_frame: u32,
    count: usize,
    values: Vec<f64>,
    /// dt, softening, and the solver resolved from `solver` and `theta`.
    params: NBodyParams,
    solver: SolverChoice,
    theta: f64,
    built: Built,
    /// Gravitating particles: the first `sources` (the rest are massless).
    sources: usize,
    nbody: Option<GpuNBody>,
    /// `params` changed since they were last uploaded.
    params_dirty: bool,
    /// The renderer's particle source points at stale buffers.
    rebind: bool,
}

impl GpuRun {
    /// `count` 0 means the preset's default; `values` (in spec order)
    /// `None` means the defaults.
    pub fn new(
        preset: &'static GpuPreset,
        count: usize,
        seed: u64,
        values: Option<Vec<f64>>,
    ) -> Self {
        let count = if count == 0 {
            preset.default_count()
        } else {
            count
        };
        let values = values
            .filter(|v| v.len() == preset.params.len())
            .unwrap_or_else(|| preset.default_params());
        let built = (preset.build)(
            count,
            seed,
            &Params {
                specs: preset.params,
                values: &values,
            },
        );
        let mut run = Self {
            preset,
            seed,
            steps_per_frame: preset.default_steps(count),
            count,
            values,
            params: NBodyParams {
                central: built.central,
                ..NBodyParams::direct(preset.dt as f32, preset.softening as f32)
            },
            solver: SolverChoice::Auto,
            theta: DEFAULT_THETA,
            sources: built
                .particles
                .mass
                .iter()
                .rposition(|&m| m != 0.0)
                .map_or(0, |i| i + 1),
            built,
            nbody: None,
            params_dirty: false,
            rebind: true,
        };
        run.set_solver(SolverChoice::Auto, DEFAULT_THETA);
        run
    }

    /// Particles (including any point masses of a restricted encounter).
    pub fn count(&self) -> usize {
        self.built.particles.len()
    }

    /// The initial conditions (on the CPU).
    pub fn initial_particles(&self) -> &Particles {
        &self.built.particles
    }

    /// The particle count the run was asked for (menu value).
    pub fn requested_count(&self) -> usize {
        self.count
    }

    pub fn params(&self) -> NBodyParams {
        self.params
    }

    /// Initial-condition parameter values, in the order of `preset.params`.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Set initial-condition parameter `key` (clamped to its range) and
    /// rebuild; returns false for an unknown key.
    pub fn set_value(&mut self, key: &str, value: f64) -> bool {
        let Some(i) = self.preset.params.iter().position(|s| s.key == key) else {
            return false;
        };
        let s = self.preset.params[i];
        self.values[i] = value.clamp(s.min, s.max);
        let keep = (self.steps_per_frame, self.params, self.solver, self.theta);
        *self = Self::new(
            self.preset,
            self.count,
            self.seed,
            Some(self.values.clone()),
        );
        (self.steps_per_frame, self.params) = (keep.0, keep.1);
        self.set_solver(keep.2, keep.3);
        true
    }

    /// Choose the force solver and the tree's opening angle θ (clamped to
    /// 0.05–1); takes effect at the next frame without restarting. Direct
    /// summation of more than [`MAX_DIRECT_SOURCES`] bodies uses the tree.
    pub fn set_solver(&mut self, choice: SolverChoice, theta: f64) {
        self.solver = choice;
        self.theta = theta.clamp(0.05, 1.0);
        let tree_ok = (2..=MAX_TREE_PARTICLES as usize).contains(&self.count());
        let tree = match choice {
            SolverChoice::Auto => {
                tree_ok && !self.is_restricted() && self.sources >= AUTO_TREE_SOURCES
            }
            SolverChoice::Direct => tree_ok && self.sources > MAX_DIRECT_SOURCES,
            SolverChoice::Tree => tree_ok,
        };
        self.params.solver = if tree {
            Solver::Tree {
                theta: self.theta as f32,
            }
        } else {
            Solver::Direct
        };
        self.params_dirty = true;
    }

    pub fn solver_choice(&self) -> SolverChoice {
        self.solver
    }

    pub fn theta(&self) -> f64 {
        self.theta
    }

    /// The solver in use.
    pub fn solver(&self) -> Solver {
        self.params.solver
    }

    /// Change dt and softening without restarting (uploaded at the next frame).
    pub fn set_params(&mut self, dt: f64, softening: f64) {
        self.params.dt = dt as f32;
        self.params.softening = softening.max(1e-4) as f32;
        self.params_dirty = true;
    }

    /// Restart from the initial conditions (the GPU system is rebuilt next frame).
    pub fn reset(&mut self) {
        self.nbody = None;
    }

    pub fn time(&self) -> f64 {
        self.nbody.as_ref().map_or(0.0, GpuNBody::time)
    }

    pub fn steps(&self) -> u64 {
        self.nbody.as_ref().map_or(0, GpuNBody::steps)
    }

    /// Gravitating particles (the rest are massless test particles).
    pub fn sources(&self) -> usize {
        self.sources
    }

    /// Test particles orbit a few point masses (a restricted encounter).
    pub fn is_restricted(&self) -> bool {
        self.sources < self.count()
    }

    /// The first and the most recent GPU energy measurements.
    pub fn energies(&self) -> Option<(Energies, Energies)> {
        let nb = self.nbody.as_ref()?;
        Some((nb.baseline()?, nb.latest()?))
    }

    /// Labels of the particles the camera can follow.
    pub fn tracked_labels(&self) -> Vec<&'static str> {
        self.built.tracked.iter().map(|t| t.0).collect()
    }

    /// Distance between the two tracked black holes, when the scene has
    /// two (as of the latest readback).
    pub fn black_hole_separation(&self) -> Option<f64> {
        let holes: Vec<usize> = (0..self.built.tracked.len())
            .filter(|&k| self.built.tracked[k].0.starts_with("black hole "))
            .collect();
        let [a, b] = holes[..] else {
            return None;
        };
        Some(
            self.tracked_position(a)?
                .distance(self.tracked_position(b)?) as f64,
        )
    }

    /// Latest known position of tracked particle `k`: from the GPU once a
    /// readback has landed, else the initial position.
    pub fn tracked_position(&self, k: usize) -> Option<Vec3> {
        let gpu = self
            .nbody
            .as_ref()
            .and_then(|nb| nb.tracked_positions().get(k).copied())
            .map(Vec3::from_array);
        gpu.or_else(|| {
            let &(_, i) = self.built.tracked.get(k)?;
            Some(self.built.particles.pos[i].as_vec3())
        })
    }

    /// Make sure the system lives on the GPU with the current parameters;
    /// true if its buffers are new (so whatever draws them must rebind).
    pub(crate) fn ensure(&mut self, gpu: &Gpu) -> bool {
        let mut created = false;
        if self.nbody.is_none() {
            let mut nb = GpuNBody::new(
                &gpu.device,
                &self.built.particles,
                self.built.tags.as_deref(),
                self.params,
            );
            let indices: Vec<usize> = self.built.tracked.iter().map(|t| t.1).collect();
            nb.set_tracked(&gpu.device, &indices);
            self.nbody = Some(nb);
            self.params_dirty = false;
            created = true;
        }
        if self.params_dirty {
            if let Some(nb) = &mut self.nbody {
                nb.set_params(&gpu.device, &gpu.queue, self.params);
            }
            self.params_dirty = false;
        }
        created
    }

    /// The live particles, once [`ensure`](Self::ensure) has put them on the GPU.
    pub(crate) fn particle_source(&self) -> Option<ParticleSource<'_>> {
        self.nbody.as_ref().map(|nb| ParticleSource {
            pos: nb.pos_buffer(),
            vel: nb.vel_buffer(),
            count: nb.len(),
        })
    }

    /// Make sure the system lives on the GPU and the renderer draws it.
    pub(crate) fn sync(&mut self, renderer: &mut Renderer, gpu: &Gpu) {
        self.rebind |= self.ensure(gpu);
        if self.rebind {
            renderer.set_particle_source(gpu, self.particle_source());
            self.rebind = false;
        }
    }

    /// The renderer was pointed elsewhere; re-attach on the next sync.
    pub(crate) fn detach(&mut self) {
        self.rebind = true;
    }

    /// Encode this frame's steps; returns how many were encoded.
    pub(crate) fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> u32 {
        self.nbody
            .as_mut()
            .map_or(0, |nb| nb.encode(encoder, steps, timestamps))
    }

    pub(crate) fn after_submit(&mut self) {
        if let Some(nb) = &mut self.nbody {
            nb.after_submit();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_gpu_preset_builds_with_its_defaults() {
        for preset in GPU_PRESETS {
            let run = GpuRun::new(preset, 2048, 1, None);
            assert!(run.count() >= 2048, "{}", preset.id);
            let p = &run.built.particles;
            assert!(
                p.pos.iter().chain(&p.vel).all(|x| x.is_finite()),
                "{}",
                preset.id
            );
            if let Some(tags) = &run.built.tags {
                assert_eq!(tags.len(), run.count());
            }
            for s in preset.params {
                assert!(
                    (s.min..=s.max).contains(&s.default),
                    "{}.{}",
                    preset.id,
                    s.key
                );
            }
        }
    }

    #[test]
    fn restricted_presets_have_two_sources_and_two_followable_nuclei() {
        let run = GpuRun::new(find("toomre").unwrap(), 4096, 1, None);
        assert_eq!(run.sources(), 2);
        assert_eq!(run.tracked_labels(), vec!["galaxy A", "galaxy B"]);
        let merger = GpuRun::new(find("merger").unwrap(), 4096, 1, None);
        assert_eq!(merger.sources(), merger.count());
        assert_eq!(merger.tracked_labels().len(), 2);
    }

    #[test]
    fn auto_solver_uses_the_tree_only_for_large_self_gravitating_runs() {
        let small = GpuRun::new(find("plummer").unwrap(), 4096, 1, None);
        assert_eq!(small.solver(), Solver::Direct);
        let big = GpuRun::new(find("plummer").unwrap(), AUTO_TREE_SOURCES, 1, None);
        assert_eq!(big.solver(), Solver::Tree { theta: 0.5 });
        let restricted = GpuRun::new(find("toomre").unwrap(), 1 << 20, 1, None);
        assert_eq!(
            restricted.solver(),
            Solver::Direct,
            "two sources: direct is O(N)"
        );
        let mut huge = GpuRun::new(find("plummer").unwrap(), MAX_DIRECT_SOURCES + 1, 1, None);
        huge.set_solver(SolverChoice::Direct, 0.5);
        assert!(
            matches!(huge.solver(), Solver::Tree { .. }),
            "direct refused"
        );

        let mut run = GpuRun::new(find("galaxy").unwrap(), 4096, 1, None);
        run.set_solver(SolverChoice::Tree, 0.7);
        assert_eq!(run.solver(), Solver::Tree { theta: 0.7 });
        run.set_value("toomre_q", 2.0);
        assert_eq!(
            run.solver_choice(),
            SolverChoice::Tree,
            "kept across rebuilds"
        );
        assert_eq!(run.theta(), 0.7);
    }

    #[test]
    fn changing_a_parameter_rebuilds_and_clamps() {
        let mut run = GpuRun::new(find("toomre").unwrap(), 4096, 1, None);
        let before = run.built.particles.pos[0];
        assert!(run.set_value("pericenter", 99.0));
        assert_eq!(run.values()[1], 3.0, "clamped to max");
        assert_ne!(run.built.particles.pos[0], before);
        assert!(!run.set_value("nope", 1.0));
    }
}
