//! Static description of a simulated world: a kinematic tree of bodies, joints, geoms, actuators.

use crate::hull::Hull;
use crate::math::*;
use crate::tree::{Tree, COAST};
use crate::terrain::Terrain;
use std::sync::Arc;

pub const WORLD: usize = 0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JointKind {
    /// 6 dof. qpos = position + quaternion (wxyz), qvel = world linear + world angular.
    Free,
    Hinge,
    Slide,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Joint {
    pub kind: JointKind,
    pub body: usize,
    /// Unit axis in the body frame.
    pub axis: V3,
    /// Rotation center in the body frame (hinge only).
    pub anchor: V3,
    pub limit: Option<(f64, f64)>,
    pub damping: f64,
    pub stiffness: f64,
    /// Position at which the spring is relaxed.
    pub rest: f64,
    /// Dry friction: the force or torque that holds the joint, and slows it down once it moves.
    pub friction: f64,
    /// Reflected rotor inertia, added to the mass matrix diagonal.
    pub armature: f64,
    pub qadr: usize,
    pub vadr: usize,
}

impl Joint {
    fn base(kind: JointKind, axis: V3) -> Joint {
        Joint {
            kind,
            body: 0,
            axis: axis.unit_or(V3::Z),
            anchor: V3::ZERO,
            limit: None,
            damping: 0.0,
            stiffness: 0.0,
            rest: 0.0,
            friction: 0.0,
            armature: 0.0,
            qadr: 0,
            vadr: 0,
        }
    }
    pub fn free() -> Joint {
        Joint::base(JointKind::Free, V3::Z)
    }
    pub fn hinge(axis: V3) -> Joint {
        Joint::base(JointKind::Hinge, axis)
    }
    pub fn slide(axis: V3) -> Joint {
        Joint::base(JointKind::Slide, axis)
    }
    pub fn anchor(mut self, p: V3) -> Joint {
        self.anchor = p;
        self
    }
    pub fn limit(mut self, lo: f64, hi: f64) -> Joint {
        self.limit = Some((lo, hi));
        self
    }
    pub fn damping(mut self, d: f64) -> Joint {
        self.damping = d;
        self
    }
    pub fn stiffness(mut self, k: f64) -> Joint {
        self.stiffness = k;
        self
    }
    pub fn rest(mut self, q: f64) -> Joint {
        self.rest = q;
        self
    }
    pub fn friction(mut self, f: f64) -> Joint {
        self.friction = f;
        self
    }
    pub fn armature(mut self, a: f64) -> Joint {
        self.armature = a;
        self
    }
    pub fn nq(&self) -> usize {
        if self.kind == JointKind::Free { 7 } else { 1 }
    }
    pub fn nv(&self) -> usize {
        if self.kind == JointKind::Free { 6 } else { 1 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    /// Infinite plane, normal +Z in the geom frame. World body only.
    Plane,
    /// The model's height field, in world coordinates. World body only.
    Terrain,
    Sphere { r: f64 },
    /// Segment along local Z from -half to +half, inflated by r.
    Capsule { r: f64, half: f64 },
    Box { half: V3 },
    /// Convex solid around the points of a mesh; see `Geom::hull`.
    Hull(Arc<Hull>),
}

impl Shape {
    /// (volume, principal inertia per unit mass)
    fn mass_properties(&self) -> (f64, V3) {
        use std::f64::consts::PI;
        match *self {
            Shape::Plane | Shape::Terrain => (0.0, V3::ZERO),
            Shape::Sphere { r } => {
                let i = 0.4 * r * r;
                (4.0 / 3.0 * PI * r * r * r, v3(i, i, i))
            }
            Shape::Capsule { r, half } => {
                let h = 2.0 * half;
                let vc = PI * r * r * h;
                let vs = 4.0 / 3.0 * PI * r * r * r;
                let vol = vc + vs;
                let (mc, ms) = (vc / vol, vs / vol);
                let axial = mc * 0.5 * r * r + ms * 0.4 * r * r;
                let side = mc * (r * r / 4.0 + h * h / 12.0)
                    + ms * (0.4 * r * r + half * half + 0.75 * half * r);
                (vol, v3(side, side, axial))
            }
            Shape::Box { half: h } => (
                8.0 * h.x * h.y * h.z,
                v3(h.y * h.y + h.z * h.z, h.x * h.x + h.z * h.z, h.x * h.x + h.y * h.y)
                    * (1.0 / 3.0),
            ),
            Shape::Hull(ref h) => (h.volume, h.inertia),
        }
    }
    pub fn bounding_radius(&self) -> f64 {
        match *self {
            Shape::Plane | Shape::Terrain => f64::INFINITY,
            Shape::Sphere { r } => r,
            Shape::Capsule { r, half } => r + half,
            Shape::Box { half } => half.norm(),
            Shape::Hull(ref h) => h.radius,
        }
    }

    /// Radius of a ball around the origin that fits in.
    pub(crate) fn inner_radius(&self) -> f64 {
        match *self {
            Shape::Plane | Shape::Terrain => f64::INFINITY,
            Shape::Sphere { r } | Shape::Capsule { r, .. } => r,
            Shape::Box { half } => half.x.min(half.y).min(half.z),
            Shape::Hull(ref h) => h.inner,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Geom {
    pub body: usize,
    pub shape: Shape,
    pub local: Pose,
    pub mass: f64,
    pub friction: f64,
    /// Share of the impact speed kept after a hit; the bouncier of two shapes decides.
    pub bounce: f64,
    pub collide: bool,
    pub color: [f32; 3],
}

impl Geom {
    pub fn new(shape: Shape, mass: f64) -> Geom {
        Geom {
            body: 0,
            shape,
            local: Pose::default(),
            mass,
            friction: 0.8,
            bounce: 0.0,
            collide: true,
            color: [0.7, 0.7, 0.72],
        }
    }
    /// Capsule between two points of the body frame.
    pub fn capsule_between(a: V3, b: V3, r: f64, mass: f64) -> Geom {
        let d = b - a;
        let mut g = Geom::new(Shape::Capsule { r, half: 0.5 * d.norm() }, mass);
        g.local = Pose { p: (a + b) * 0.5, q: Quat::z_to(d.unit_or(V3::Z)) };
        g
    }
    /// Convex hull of points in the body frame, with at most `most` corners.
    pub fn hull(points: &[V3], most: usize, mass: f64) -> Result<Geom, String> {
        let (hull, local) = Hull::new(points, most)?;
        let mut g = Geom::new(Shape::Hull(Arc::new(hull)), mass);
        g.local = local;
        Ok(g)
    }
    pub fn at(mut self, p: V3) -> Geom {
        self.local.p = p;
        self
    }
    pub fn rotated(mut self, q: Quat) -> Geom {
        self.local.q = q;
        self
    }
    pub fn friction(mut self, mu: f64) -> Geom {
        self.friction = mu;
        self
    }
    pub fn bounce(mut self, e: f64) -> Geom {
        self.bounce = e;
        self
    }
    pub fn color(mut self, c: [f32; 3]) -> Geom {
        self.color = c;
        self
    }
    pub fn visual_only(mut self) -> Geom {
        self.collide = false;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub parent: usize,
    /// Pose in the parent frame when all joints are zero.
    pub local: Pose,
    pub mass: f64,
    pub com: V3,
    /// Inertia about the center of mass, body axes.
    pub inertia: M3,
    /// Mass properties were given explicitly, so geoms do not define them.
    pub explicit_mass: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Drive {
    /// force = gear * ctrl
    Force { gear: f64 },
    /// force = kp * (ctrl - q). Pair with joint damping, which is integrated implicitly.
    Position { kp: f64 },
}

/// A joint whose spring and servos may be too stiff for the time step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shaky {
    pub joint: usize,
    /// Stiffness times the time step squared. 0 if it is never too stiff.
    pub pull: f64,
    pub tree: usize,
    /// From where on its tree looks ahead: `MOST`, or `VARIED` of it if the inertia changes with the pose.
    pub most: f64,
    /// What it may have of `most` once that is used up: the same for all in its tree.
    pub share: f64,
}

impl Shaky {
    /// Steps are stable up to 4.
    pub const MOST: f64 = 3.0;
    pub const VARIED: f64 = 1.0 / 3.0;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Actuator {
    pub joint: usize,
    pub drive: Drive,
    pub max_force: f64,
    /// Force against the speed of the joint, per unit of speed. Together with the rest it stays within `max_force`.
    pub damping: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Integrator {
    /// First order, with implicit damping and springs. Fast and stable with stiff drives.
    #[default]
    SemiImplicit,
    /// Fourth order while no contact or joint limit is active, semi-implicit otherwise.
    /// Damping is explicit, so stiff drives need a small `dt`.
    Rk4,
}

/// Joints that turn less than the first of these in a step need no look at what their motion does to them, and those that
/// turn further than the second always do. In rad.
pub const SLOW: f64 = 0.02;
pub const HURRY: f64 = 0.25;

/// The parts of robots and what they hit are looked at within a step if they are thinner than the way at this speed. In m/s.
const RUSH: f64 = 50.0;

/// Are two geoms looked at again where a step ends, if they move fast?
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Flies {
    No,
    /// Only if something made them faster within the step. A ball or a capsule meets a plane where it seems to.
    WhenHit,
    Yes,
}

/// A free body that carries no joints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spin {
    pub joint: usize,
    pub com: V3,
    /// Principal axes of its inertia.
    pub axes: Quat,
    /// Change of each speed per product of the other two (Euler's equations): (I2 - I3) / I1, and so on. Zero
    /// where all moments are equal.
    pub rates: V3,
}

/// A free body with others on joints, which fly together. With an armature on it they have more inertia than mass, and no
/// center that flies by itself.
#[derive(Clone, Debug, PartialEq)]
pub struct Floater {
    /// Its first coordinate.
    pub root: usize,
    pub per_mass: f64,
    /// What damping adds to its rows of the mass matrix.
    pub drag: f64,
    pub bodies: Vec<usize>,
    /// Coordinates, and how many of the first three of the free body are above each.
    pub dofs: Vec<(usize, usize)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub dt: f64,
    pub gravity: V3,
    pub integrator: Integrator,
    /// At most so many sweeps over all contacts in a time step. Heaps, where most bodies do not rest on whole
    /// faces, may take twice as many on the CPU: there sweeps are cheap, and a few steps need them.
    pub solver_iterations: usize,
    /// Loose bodies that stay slower than this (m/s, with the speed that turning gives their surface) for
    /// `sleep_time` seconds fall asleep, alone or all that touch each other together: they stay where they are
    /// and cost no collisions and no contacts until something touches or pushes them. 0: never.
    pub sleep_speed: f64,
    pub sleep_time: f64,
    /// Allow contacts between bodies of the same kinematic tree.
    pub self_collision: bool,
    pub bodies: Vec<Body>,
    pub joints: Vec<Joint>,
    pub geoms: Vec<Geom>,
    pub actuators: Vec<Actuator>,
    pub terrain: Option<Arc<Terrain>>,
    /// The only pairs of geoms that collide, with their friction, instead of all that could.
    pub own_pairs: Option<Vec<(usize, usize, f64)>>,
    // Derived by `finalize`.
    pub body_joints: Vec<std::ops::Range<usize>>,
    pub body_last_dof: Vec<Option<usize>>,
    pub dof_parent: Vec<Option<usize>>,
    pub dof_body: Vec<usize>,
    /// Range (start, length) of coordinates that can influence each coordinate.
    pub(crate) dof_block: Vec<(usize, usize)>,
    /// For each coordinate, itself and its ancestors from the root outward: `row_dofs` between
    /// `row_at[d]` and `row_at[d + 1]`. The mass matrix has its entries at the same places.
    pub(crate) row_at: Vec<usize>,
    pub(crate) row_dofs: Vec<u32>,
    /// Which tree of joints each coordinate belongs to, and the number of trees.
    pub(crate) dof_tree: Vec<u32>,
    /// Joints with springs or servos that may be too stiff for the time step in some pose: see `Tree::hold`.
    pub shaky: Vec<Shaky>,
    pub(crate) trees: usize,
    /// Free joints of bodies that carry no other joint.
    pub loose: Vec<usize>,
    /// Centers of mass of those bodies, with all parts that are fixed to them.
    pub loose_com: Vec<V3>,
    /// How those bodies turn by themselves, and which bodies are parts of them.
    pub spins: Vec<Spin>,
    pub spinning: Vec<bool>,
    /// Is there any joint behind another one? What turns about a single one keeps its speed by itself.
    pub chained: bool,
    /// Its coordinates that turn, and the squares of `SLOW` and `HURRY` as speeds.
    pub turning: Vec<usize>,
    /// Free bodies with others on joints.
    pub floaters: Vec<Floater>,
    pub(crate) slow: f64,
    pub(crate) hurry: f64,
    /// The one of `COAST` that this world gets.
    pub coast: f64,
    /// For the geoms of these bodies: which of `spins`, and the pose in its first body.
    pub(crate) geom_flight: Vec<Option<(usize, Pose)>>,
    /// Coordinates of the joints with dry friction, which always take part in the solver. Then where
    /// the row of each starts if they are stored one after the other, and the coordinates there. At
    /// last how many ancestors, or they themselves, each two of them have in common.
    pub(crate) dry: Vec<usize>,
    pub(crate) dry_at: Vec<usize>,
    pub(crate) dry_dofs: Vec<u32>,
    pub(crate) dry_shared: Vec<usize>,
    pub pairs: Vec<(usize, usize)>,
    /// Friction of each entry of `pairs`.
    pub pair_friction: Vec<f64>,
    /// Square of the distance between the centers beyond which the pair cannot touch.
    pub(crate) pair_reach: Vec<f64>,
    /// Geoms that can touch something and move.
    pub(crate) live_geoms: Vec<usize>,
    /// Of each pair: do both have edges, and are they on free bodies? One may be a plane, or stand still.
    pub(crate) pair_flies: Vec<Flies>,
    /// Geoms on joints that a loose body may meet: geom, and how far its points are from its middle.
    pub(crate) links: Vec<(usize, f64)>,
    /// The square of the speed of any part of `links` is at most this times twice the kinetic energy.
    pub(crate) links_agile: f64,
    /// The bodies they are on, and all that carry those, from the root on.
    pub(crate) link_bodies: Vec<usize>,
    /// For each geom, its pairs that do not say `Flies::No`.
    pub(crate) pairs_of: Vec<Vec<u32>>,
    /// Those that say `Flies::WhenHit`.
    pub(crate) pairs_when_hit: Vec<u32>,
    /// The moving geoms of those pairs, and those that can touch a plane: which of `spins` they belong to, and the largest distance of their points
    /// from the center of mass.
    pub(crate) flying: Vec<(usize, usize, f64)>,
    pub nq: usize,
    pub nv: usize,
}

impl Default for Model {
    fn default() -> Self {
        Model::new()
    }
}

impl Model {
    pub fn new() -> Model {
        Model {
            dt: 0.002,
            gravity: v3(0.0, 0.0, -9.81),
            integrator: Integrator::default(),
            solver_iterations: 50,
            sleep_speed: 0.0,
            sleep_time: 0.5,
            self_collision: false,
            bodies: vec![Body {
                parent: 0,
                local: Pose::default(),
                mass: 0.0,
                com: V3::ZERO,
                inertia: M3::default(),
                explicit_mass: false,
            }],
            joints: vec![],
            geoms: vec![],
            actuators: vec![],
            terrain: None,
            own_pairs: None,
            body_joints: vec![],
            body_last_dof: vec![],
            dof_parent: vec![],
            dof_body: vec![],
            dof_block: vec![],
            row_at: vec![],
            dof_tree: vec![],
            shaky: vec![],
            trees: 0,
            loose: vec![],
            loose_com: vec![],
            spins: vec![],
            spinning: vec![],
            chained: false,
            turning: vec![],
            floaters: vec![],
            slow: 0.0,
            hurry: 0.0,
            coast: COAST[0],
            geom_flight: vec![],
            row_dofs: vec![],
            dry: vec![],
            dry_at: vec![],
            dry_dofs: vec![],
            dry_shared: vec![],
            pairs: vec![],
            pair_friction: vec![],
            pair_reach: vec![],
            live_geoms: vec![],
            pair_flies: vec![],
            links: vec![],
            links_agile: 0.0,
            link_bodies: vec![],
            pairs_of: vec![],
            pairs_when_hit: vec![],
            flying: vec![],
            nq: 0,
            nv: 0,
        }
    }

    pub fn body(&mut self, parent: usize, p: V3) -> usize {
        assert!(parent < self.bodies.len(), "parent body {parent} does not exist");
        self.bodies.push(Body {
            parent,
            local: Pose { p, q: Quat::IDENTITY },
            mass: 0.0,
            com: V3::ZERO,
            inertia: M3::default(),
            explicit_mass: false,
        });
        self.bodies.len() - 1
    }

    /// Set mass, center of mass, and inertia about it (body axes) instead of using geoms.
    pub fn set_mass(&mut self, body: usize, mass: f64, com: V3, inertia: M3) {
        assert!(body != WORLD && body < self.bodies.len(), "body {body} does not exist");
        assert!(mass >= 0.0 && mass.is_finite(), "mass must be zero or positive");
        let b = &mut self.bodies[body];
        (b.mass, b.com, b.inertia, b.explicit_mass) = (mass, com, inertia, true);
    }

    /// Joints on one body act in insertion order, outermost first.
    pub fn joint(&mut self, body: usize, mut j: Joint) -> usize {
        assert!(body != WORLD, "the world body cannot have joints");
        assert!(body < self.bodies.len(), "body {body} does not exist");
        assert!(
            self.joints.last().is_none_or(|last| last.body <= body),
            "joints must be added in body order"
        );
        j.body = body;
        self.joints.push(j);
        self.joints.len() - 1
    }

    pub fn geom(&mut self, body: usize, mut g: Geom) -> usize {
        let fixed = matches!(g.shape, Shape::Plane | Shape::Terrain);
        assert!(!fixed || body == WORLD, "planes and terrain must be static");
        assert!(body < self.bodies.len(), "body {body} does not exist");
        g.body = body;
        self.geoms.push(g);
        self.geoms.len() - 1
    }

    pub fn ground(&mut self) -> usize {
        self.geom(WORLD, Geom::new(Shape::Plane, 0.0).color([0.32, 0.36, 0.42]))
    }

    /// Add a height field. It is shared, so many models can use one terrain.
    pub fn add_terrain(&mut self, terrain: Arc<Terrain>) -> usize {
        assert!(self.terrain.is_none(), "a model holds one terrain");
        self.terrain = Some(terrain);
        self.geom(WORLD, Geom::new(Shape::Terrain, 0.0).color([0.45, 0.42, 0.36]))
    }

    pub fn actuator(&mut self, joint: usize, drive: Drive, max_force: f64) -> usize {
        assert!(joint < self.joints.len(), "joint {joint} does not exist");
        assert!(self.joints[joint].kind != JointKind::Free, "free joints cannot be actuated");
        self.actuators.push(Actuator { joint, drive, max_force, damping: 0.0 });
        self.actuators.len() - 1
    }

    /// Let these two geoms collide. After the first call, only pairs given this way do.
    pub fn pair(&mut self, a: usize, b: usize, friction: f64) {
        assert!(a < self.geoms.len() && b < self.geoms.len(), "geom {} does not exist", a.max(b));
        assert!(self.geoms[a].body != self.geoms[b].body, "both geoms belong to one body");
        let flat = |g: usize| matches!(self.geoms[g].shape, Shape::Plane | Shape::Terrain);
        assert!(!(flat(a) && flat(b)), "planes and terrain do not collide with each other");
        self.own_pairs.get_or_insert_default().push((a.min(b), a.max(b), friction));
    }

    /// Coordinates that move `body`, from the root outward.
    pub(crate) fn chain(&self, body: usize) -> &[u32] {
        self.body_last_dof[body].map_or(&[], |d| &self.row_dofs[self.row_at[d]..self.row_at[d + 1]])
    }

    pub fn root_of(&self, mut b: usize) -> usize {
        while self.bodies[b].parent != WORLD {
            b = self.bodies[b].parent;
        }
        b
    }

    /// Is this a body without joints, attached directly to the world?
    pub fn stands_still(&self, body: usize) -> bool {
        body != WORLD
            && body < self.bodies.len()
            && self.bodies[body].parent == WORLD
            && self.body_joints[body].is_empty()
    }

    /// Compute masses, addresses, and collision pairs. Call once after building.
    pub fn finalize(mut self) -> Model {
        for b in 1..self.bodies.len() {
            if self.bodies[b].explicit_mass {
                continue;
            }
            let geoms: Vec<&Geom> = self.geoms.iter().filter(|g| g.body == b).collect();
            let mass: f64 = geoms.iter().map(|g| g.mass).sum();
            let mut com = V3::ZERO;
            for g in &geoms {
                com += g.local.p * g.mass;
            }
            if mass > 0.0 {
                com = com * (1.0 / mass);
            }
            let mut inertia = M3::default();
            for g in &geoms {
                let (_, unit) = g.shape.mass_properties();
                inertia = inertia
                    + M3::diag(unit * g.mass).rotated(g.local.q.matrix())
                    + M3::point_inertia(g.mass, g.local.p - com);
            }
            let body = &mut self.bodies[b];
            body.mass = mass;
            body.com = com;
            body.inertia = inertia;
        }

        self.body_joints = vec![0..0; self.bodies.len()];
        self.body_last_dof = vec![None; self.bodies.len()];
        self.dof_parent.clear();
        self.dof_body.clear();
        self.nq = 0;
        self.nv = 0;
        let mut next = 0;
        for b in 1..self.bodies.len() {
            let start = next;
            let mut last = self.body_last_dof[self.bodies[b].parent];
            while next < self.joints.len() && self.joints[next].body == b {
                let j = &mut self.joints[next];
                if j.kind == JointKind::Free {
                    assert!(
                        self.bodies[b].parent == WORLD && next == start,
                        "a free joint must be the first joint of a root body"
                    );
                }
                j.qadr = self.nq;
                j.vadr = self.nv;
                self.nq += j.nq();
                for _ in 0..j.nv() {
                    self.dof_parent.push(last);
                    self.dof_body.push(b);
                    last = Some(self.nv);
                    self.nv += 1;
                }
                next += 1;
            }
            self.body_joints[b] = start..next;
            self.body_last_dof[b] = last;
        }

        self.row_at = vec![0];
        self.row_dofs.clear();
        for d in 0..self.nv {
            if let Some(p) = self.dof_parent[d] {
                self.row_dofs.extend_from_within(self.row_at[p]..self.row_at[p + 1]);
            }
            self.row_dofs.push(d as u32);
            self.row_at.push(self.row_dofs.len());
        }
        self.loose = (0..self.joints.len())
            .filter(|&i| self.joints[i].kind == JointKind::Free && !self.dof_parent.contains(&Some(self.joints[i].vadr + 5)))
            .collect();
        self.spinning = vec![false; self.bodies.len()];
        self.geom_flight = vec![None; self.geoms.len()];
        let mut flown = 0;
        self.loose_com.clear();
        self.spins = self.loose.clone().into_iter().filter_map(|i| {
            let spin = self.find_spin(i, flown);
            flown += spin.is_some() as usize;
            spin
        }).collect();
        let rubs = |j: &&Joint| j.kind != JointKind::Free && j.friction > 0.0;
        self.dry = self.joints.iter().filter(rubs).map(|j| j.vadr).collect();
        (self.dry_at, self.dry_dofs) = (vec![0], vec![]);
        for &d in &self.dry {
            self.dry_dofs.extend_from_slice(&self.row_dofs[self.row_at[d]..self.row_at[d + 1]]);
            self.dry_at.push(self.dry_dofs.len());
        }
        let row = |i: usize| self.dry_dofs[self.dry_at[i]..self.dry_at[i + 1]].iter();
        let n = self.dry.len();
        self.dry_shared = (0..n * n).map(|k| row(k / n).zip(row(k % n)).take_while(|(a, b)| a == b).count()).collect();

        // Trees whose coordinates interleave share one block: a block starts where no later
        // coordinate belongs to an earlier tree.
        let mut root: Vec<usize> = (0..self.nv).collect();
        for d in 0..self.nv {
            if let Some(p) = self.dof_parent[d] {
                root[d] = root[p];
            }
        }
        (self.dof_tree, self.trees) = (vec![], 0);
        for d in 0..self.nv {
            let new = root[d] == d;
            self.dof_tree.push(if new { self.trees as u32 } else { self.dof_tree[root[d]] });
            self.trees += new as usize;
        }
        self.dof_block = vec![(0, 0); self.nv];
        let (mut earliest, mut end) = (self.nv, self.nv);
        for d in (0..self.nv).rev() {
            earliest = earliest.min(root[d]);
            if earliest == d {
                self.dof_block[d..end].fill((d, end - d));
                end = d;
            }
        }

        // A moving subtree without mass has no defined acceleration.
        let mut subtree: Vec<f64> = self.bodies.iter().map(|b| b.mass).collect();
        for b in (1..self.bodies.len()).rev() {
            let m = subtree[b];
            subtree[self.bodies[b].parent] += m;
        }
        for j in &self.joints {
            let ok = subtree[j.body] > 0.0 || (j.armature > 0.0 && j.kind != JointKind::Free);
            assert!(ok, "body {} moves but has no mass; give a geom mass or set that of the body", j.body);
        }
        self.find_shaky();
        if let Some(d) = Tree::<f64>::idle_coordinate(&self) {
            panic!(
                "body {} has a joint that moves nothing on its own; remove a joint that repeats another, or give the \
                 body some inertia or the joint armature",
                self.dof_body[d]
            );
        }
        self.pairs.clear();
        self.pair_friction.clear();
        if let Some(own) = &mut self.own_pairs {
            own.sort_by_key(|p| (p.0, p.1));
            own.dedup_by_key(|p| (p.0, p.1));
            // Two bodies that nothing lets move have nothing to solve.
            let moving = |geom: usize| self.body_last_dof[self.geoms[geom].body].is_some();
            own.retain(|p| moving(p.0) || moving(p.1));
            self.pairs.extend(own.iter().map(|p| (p.0, p.1)));
            self.pair_friction.extend(own.iter().map(|p| p.2));
        self.find_reach();
            return self;
        }
        for a in 0..self.geoms.len() {
            for b in a + 1..self.geoms.len() {
                let (ga, gb) = (&self.geoms[a], &self.geoms[b]);
                if !ga.collide || !gb.collide || ga.body == gb.body {
                    continue;
                }
                let moving = |body: usize| self.body_last_dof[body].is_some();
                if !moving(ga.body) && !moving(gb.body) {
                    continue;
                }
                if ga.body != WORLD && gb.body != WORLD {
                    let related = self.bodies[ga.body].parent == gb.body
                        || self.bodies[gb.body].parent == ga.body;
                    let same_tree = self.root_of(ga.body) == self.root_of(gb.body);
                    if related || (same_tree && !self.self_collision) {
                        continue;
                    }
                }
                self.pairs.push((a, b));
                self.pair_friction.push((ga.friction * gb.friction).sqrt());
            }
        }
        self.find_reach();
        self
    }

    fn find_spin(&mut self, joint: usize, place: usize) -> Option<Spin> {
        let j = self.joints[joint];
        let mut parts = vec![(j.body, Pose::default())];
        let mut at = 0;
        while let Some(&(b, pose)) = parts.get(at) {
            let below = (b + 1..self.bodies.len()).filter(|&c| self.bodies[c].parent == b);
            parts.extend(below.map(|c| (c, pose * self.bodies[c].local)));
            at += 1;
        }
        let mass: f64 = parts.iter().map(|(b, _)| self.bodies[*b].mass).sum();
        let com = parts.iter().fold(V3::ZERO, |s, (b, p)| s + p.apply(self.bodies[*b].com) * self.bodies[*b].mass) * (1.0 / mass);
        self.loose_com.push(com);
        let inertia = parts.iter().fold(M3::default(), |s, (b, p)| {
            let b = &self.bodies[*b];
            s + b.inertia.rotated(p.q.matrix()) + M3::point_inertia(b.mass, p.apply(b.com) - com)
        });
        let (axes, m) = inertia.principal();
        let (least, most) = (m.x.min(m.y).min(m.z), m.x.max(m.y).max(m.z));
        if !(j.armature == 0.0 && least > 1e-9 * most && com.dot(com).is_finite()) {
            return None;
        }
        for (b, pose) in &parts {
            self.spinning[*b] = true;
            for (g, to) in self.geoms.iter().zip(&mut self.geom_flight).filter(|(g, _)| g.body == *b) {
                *to = Some((place, *pose * g.local));
            }
        }
        let rates = v3((m.y - m.z) / m.x, (m.z - m.x) / m.y, (m.x - m.y) / m.z);
        // All speeds stay as they are where all moments are equal.
        let round = most - least <= 1e-14 * most;
        Some(Spin { joint, com, axes, rates: if round { V3::ZERO } else { rates } })
    }

    /// Are there geoms that are looked at again where a step ends, if they move fast?
    pub(crate) fn any_fast(&self) -> bool {
        !self.flying.is_empty() || !self.links.is_empty()
    }

    /// Could two geoms, neither of them loose, get through each other within a step? Not if they are thicker than the way at
    /// `RUSH`. The parts of one robot are not looked at, nor is the ground below it.
    pub fn robots_may_pass(&self, a: usize, b: usize) -> bool {
        let tree = |g: usize| self.body_last_dof[self.geoms[g].body].map(|d| self.dof_tree[d]);
        let [sa, sb] = [a, b].map(|g| &self.geoms[g].shape);
        let solid = |s: &Shape| !matches!(s, Shape::Plane | Shape::Terrain);
        solid(sa) && solid(sb) && tree(a) != tree(b) && 2.0 * (sa.inner_radius() + sb.inner_radius()) < RUSH * self.dt
    }

    /// Does the second geom, one on joints, bounce off the first one, a plane?
    pub fn robot_bounces(&self, a: usize, b: usize) -> bool {
        let (ga, gb) = (&self.geoms[a], &self.geoms[b]);
        matches!(ga.shape, Shape::Plane) && ga.bounce.max(gb.bounce) > 0.0 && !self.spinning[gb.body] && !(ga.body == WORLD && self.stays_level(gb.body, ga.local.q.rotate(V3::Z)))
    }

    /// The same for anything that stands still. Where gravity gives a body no speed, there is none to take back.
    pub fn robot_bounces_off(&self, a: usize, b: usize) -> bool {
        let (ga, gb) = (&self.geoms[a], &self.geoms[b]);
        let solid = !matches!(ga.shape, Shape::Plane | Shape::Terrain);
        self.robot_bounces(a, b)
            || solid && ga.bounce.max(gb.bounce) > 0.0 && self.body_last_dof[ga.body].is_none()
                && self.body_last_dof[gb.body].is_some() && !self.spinning[gb.body] && !self.stays_level(gb.body, self.gravity)
    }

    /// Does a body only slide across this direction, so that its height never changes?
    fn stays_level(&self, body: usize, up: V3) -> bool {
        // From the body to the world: each axis turns with the poses of the bodies that it hangs on.
        let (mut axes, mut b) = (vec![], body);
        while b != WORLD {
            for j in self.joints.iter().filter(|j| j.body == b) {
                if j.kind != JointKind::Slide {
                    return false;
                }
                axes.push(j.axis);
            }
            axes.iter_mut().for_each(|x| *x = self.bodies[b].local.q.rotate(*x));
            b = self.bodies[b].parent;
        }
        axes.iter().all(|x| x.dot(up).abs() < 1e-9)
    }

    /// See `Tree::coast`.
    fn find_turning(&mut self) {
        self.floaters = self.joints.iter().filter(|j| j.kind == JointKind::Free && !self.spinning[j.body] && j.armature == 0.0).map(|j| {
            let own = |d: usize| self.tree_of(d) == self.tree_of(j.vadr);
            let bodies: Vec<usize> = (1..self.bodies.len()).filter(|&b| self.body_last_dof[b].is_some_and(own)).collect();
            Floater {
                root: j.vadr,
                drag: self.dt * j.damping,
                per_mass: 1.0 / bodies.iter().map(|&b| self.bodies[b].mass).sum::<f64>(),
                dofs: (0..self.nv).filter(|&d| own(d)).map(|d| (d, (d - j.vadr).min(3))).collect(),
                bodies,
            }
        }).collect();
        self.turning = (0..self.nv).filter(|&d| !self.spinning[self.dof_body[d]] && self.turns(d)).collect();
        // The joints that let a loose or planar body move have no damping: its robot loses energy in the others.
        let base = |j: &Joint| {
            let slides = self.joints.iter().any(|k| k.body == j.body && k.kind != JointKind::Hinge);
            self.bodies[j.body].parent == WORLD && slides
        };
        let loses = |j: &Joint| base(j) || j.damping > 0.0 || j.friction > 0.0;
        self.coast = COAST[!self.joints.iter().all(loses) as usize];
        (self.slow, self.hurry) = ((SLOW / self.dt).powi(2), (HURRY / self.dt).powi(2));
    }

    /// Is this the coordinate of a hinge, or of the turn of a free joint?
    fn turns(&self, dof: usize) -> bool {
        self.joints.iter().any(|j| match j.kind {
            JointKind::Free => (j.vadr + 3..j.vadr + 6).contains(&dof),
            JointKind::Hinge => j.vadr == dof,
            JointKind::Slide => false,
        })
    }

    /// The tree that a coordinate belongs to.
    pub fn tree_of(&self, d: usize) -> usize {
        self.dof_tree[d] as usize
    }

    fn find_shaky(&mut self) {
        let kp = |a: &Actuator| if let Drive::Position { kp } = a.drive { kp.max(0.0) } else { 0.0 };
        let square = self.dt * self.dt;
        let mut all: Vec<Shaky> = vec![];
        for (joint, j) in self.joints.iter().enumerate().filter(|(_, j)| j.kind != JointKind::Free) {
            let pull = square * (j.stiffness.max(0.0) + self.actuators.iter().filter(|a| a.joint == joint).map(kp).sum::<f64>());
            let damped = self.actuators.iter().any(|a| a.joint == joint && a.damping > 0.0);
            if pull > 0.0 || damped {
                all.push(Shaky { joint, pull, tree: self.dof_tree[j.vadr] as usize, most: 0.0, share: 0.0 });
            }
        }
        // Armature and damping alone may be enough in every pose: the mass matrix less those is never negative.
        let mut most = vec![0.0; self.trees];
        let mut count = vec![0; self.trees];
        for s in &all {
            let j = &self.joints[s.joint];
            if s.pull > 0.0 {
                most[s.tree] += s.pull / (j.armature + 0.5 * self.dt * j.damping).abs();
                count[s.tree] += 1;
            }
        }
        // Whether a damped motor reaches its limit depends on what it moves, too.
        let damped = |s: &Shaky| self.actuators.iter().any(|a| a.joint == s.joint && a.damping > 0.0);
        let mut from = vec![Shaky::MOST; self.trees];
        for b in 1..self.bodies.len() {
            let chain = self.chain(b);
            if chain.len() > 1 && !self.spinning[b] && chain.iter().any(|&d| self.turns(d as usize)) {
                from[self.dof_tree[chain[0] as usize] as usize] = Shaky::VARIED * Shaky::MOST;
            }
        }
        all.retain(|s| most[s.tree] > from[s.tree] || damped(s));
        for s in &mut all {
            s.most = from[s.tree];
            s.share = s.most / count[s.tree].max(1) as f64;
            if most[s.tree] <= s.most {
                s.pull = 0.0;  // Only its motor needs a look.
            }
        }
        self.shaky = all;
    }

    fn find_reach(&mut self) {
        self.find_turning();
        self.chained = (1..self.bodies.len()).any(|b| {
            let chain = self.chain(b);
            chain.len() > 1 && !self.spinning[b] && chain.iter().any(|&d| self.turns(d as usize))
        });
        // Planes come first: what looks for contacts with them relies on that.
        let flat = |g: usize| matches!(self.geoms[g].shape, Shape::Plane);
        let mut pairs: Vec<_> = self.pairs.iter().zip(&self.pair_friction)
            .map(|(&(a, b), &f)| if flat(b) && !flat(a) { ((b, a), f) } else { ((a, b), f) })
            .collect();
        pairs.sort_by_key(|p| p.0);
        self.pairs = pairs.iter().map(|p| p.0).collect();
        self.pair_friction = pairs.iter().map(|p| p.1).collect();
        let radius = |g: usize| self.geoms[g].shape.bounding_radius();
        self.pair_reach =
            self.pairs.iter().map(|&(a, b)| radius(a) + radius(b) + crate::sim::MARGIN).collect();
        let mut live: Vec<usize> = self.pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
        live.retain(|&g| self.geoms[g].body != WORLD);
        live.sort_unstable();
        live.dedup();
        let edged = |g: usize| matches!(self.geoms[g].shape, Shape::Box { .. } | Shape::Hull(_));
        let flies = |g: usize| self.geom_flight[g].is_some();
        let solid = |g: usize| !matches!(self.geoms[g].shape, Shape::Plane | Shape::Terrain);
        let known = |g: usize| solid(g) && (flies(g) || self.geoms[g].body == WORLD || self.stands_still(self.geoms[g].body));
        let flat = |g: usize| matches!(self.geoms[g].shape, Shape::Plane);
        let hilly = |g: usize| matches!(self.geoms[g].shape, Shape::Terrain);
        let of = |(a, b): (usize, usize)| match () {
            _ if flat(a) && flies(b) && !edged(b) => Flies::WhenHit,
            _ if (flat(a) || known(a)) && known(b) && (flies(a) || flies(b)) => Flies::Yes,
            _ if solid(a) && solid(b) && (flies(a) || flies(b)) => Flies::Yes,
            _ if self.robots_may_pass(a, b) => Flies::Yes,
            _ if hilly(a) && flies(b) || hilly(b) && flies(a) => Flies::Yes,
            _ => Flies::No,
        };
        let jointed: Vec<bool> = (0..self.geoms.len()).map(|g| solid(g) && !known(g)).collect();
        let pair_flies = self.pairs.iter().map(|&pair| of(pair)).collect();
        self.pair_flies = pair_flies;
        self.pairs_of = vec![vec![]; self.geoms.len()];
        for (i, &(a, b)) in self.pairs.iter().enumerate().filter(|(i, _)| self.pair_flies[*i] != Flies::No) {
            self.pairs_of[a].push(i as u32);
            self.pairs_of[b].push(i as u32);
        }
        self.pairs_when_hit = (0..self.pairs.len()).filter(|&i| self.pair_flies[i] == Flies::WhenHit).map(|i| i as u32).collect();
        self.flying = (0..self.geoms.len())
            .filter(|&g| {
                let of = |(&(a, b), &x): (&(usize, usize), &Flies)| x != Flies::No && (a == g || b == g);
                self.pairs.iter().zip(&self.pair_flies).any(of)
            })
            .filter_map(|g| {
                let (k, pose) = self.geom_flight[g]?;
                Some((g, k, (pose.p - self.spins[k].com).norm() + radius(g)))
            })
            .collect();
        self.links = (0..self.geoms.len())
            .filter(|&g| jointed[g])
            .filter(|&g| {
                // What bounces off a plane has to find it before it is there.
                let bounces = |a: usize, b: usize| b == g && self.robot_bounces(a, b);
                self.pairs.iter().zip(&self.pair_flies).any(|(&(a, b), &x)| x == Flies::Yes && (a == g || b == g) || bounces(a, b))
            })
            .map(|g| (g, radius(g)))
            .collect();
        self.links_agile = self.links.iter().map(|&(g, r)| {
            let (g, b) = (&self.geoms[g], &self.bodies[self.geoms[g].body]);
            let i = b.inertia.principal().1;
            let arm = (g.local.p - b.com).norm() + crate::tree::SPIN_SPARE * r;
            // (u + w arm)^2 <= (1 / m + arm^2 / I) (m u^2 + I w^2)
            1.0 / b.mass + arm * arm / i.x.min(i.y).min(i.z)
        }).fold(0.0, f64::max);
        let mut on = vec![false; self.bodies.len()];
        for &(g, _) in &self.links {
            let mut b = self.geoms[g].body;
            while b != WORLD {
                on[b] = true;
                b = self.bodies[b].parent;
            }
        }
        self.link_bodies = (0..self.bodies.len()).filter(|&b| on[b]).collect();
        self.live_geoms = live;
    }
}
