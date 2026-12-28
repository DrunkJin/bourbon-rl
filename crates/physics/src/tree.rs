//! Motion of the kinematic trees without contacts: the part of a step that goes the same way in
//! every world. Generic over `Real`, so that it can work on several worlds at once.

use crate::lanes::Real;
use crate::math::*;
use crate::model::*;
use crate::sim::MARGIN;

/// Velocities or accelerations (linear, angular) of the still bodies.
type Rates<'a> = &'a [(V3, V3)];

/// State of the trees and all that follows from it.
#[derive(Clone)]
pub struct Tree<T = f64> {
    pub q: Vec<T>,
    pub v: Vec<T>,
    pub ctrl: Vec<T>,
    /// External generalized force, persistent until changed.
    pub qfrc: Vec<T>,
    /// External world-frame (force, torque about the center of mass) per body.
    pub xfrc: Vec<(V3<T>, V3<T>)>,
    pub pose: Vec<Pose<T>>,
    /// Poses of the geoms that can touch something. All others are at `pose[g.body] * g.local`.
    pub(crate) geom_pose: Vec<Pose<T>>,
    /// Rotation of each body as a matrix.
    pub(crate) turn: Vec<M3<T>>,
    /// Pose of each body in its parent when all joints are zero; starts as in the model.
    pub(crate) local: Vec<Pose<T>>,
    pub(crate) s: Vec<Sv<T>>,
    pub(crate) body_v: Vec<Sv<T>>,
    pub(crate) body_a: Vec<Sv<T>>,
    pub(crate) inertia: Vec<SpatialInertia<T>>,
    composite: Vec<SpatialInertia<T>>,
    force: Vec<Sv<T>>,
    /// Mass matrix, later its factors, see `Model::row_at`.
    pub(crate) mass: Vec<T>,
    /// Inverse of the diagonal D of the factored mass matrix.
    pub(crate) inv_diag: Vec<T>,
    /// Square roots of D, and their inverses.
    pub(crate) root: Vec<T>,
    pub(crate) inv_root: Vec<T>,
    /// Velocities as the contact solver sees them: `v` times sqrt(D) L.
    pub(crate) free_w: Vec<T>,
    /// What an impulse on each joint with dry friction does to those, see `Model::dry`, and what it
    /// does to the speeds of all such joints.
    pub(crate) dry_column: Vec<T>,
    pub(crate) dry_influence: Vec<T>,
    pub(crate) bias: Vec<T>,
    /// How far any point of a geom with edges goes in this step, at most.
    pub(crate) way: Vec<T>,
    /// See `find_twists`.
    pub(crate) twists: Vec<Sv<T>>,
    /// One for each of `Model::spins`.
    pub(crate) flights: Vec<Flight<T>>,
    /// Twice the kinetic energy that `compute_bias` found, without armatures. With `flies` that is of the bodies on joints.
    moving: T,
    /// See `coast`.
    pub(crate) coasting: bool,
    /// For each tree whether it hangs on a base that moves in this step; empty if none moves. The motion by itself is then the
    /// one that joints see, from such a base: what its turns and changes of speed do to a chain counts as forces.
    pub(crate) carried: Vec<bool>,
    /// What the motion by itself changed of the velocities, if `coasting`.
    pub(crate) own: Vec<T>,
    /// What springs and servos that look ahead added to the inertia of each coordinate in this step; empty if none may.
    pub(crate) held: Vec<T>,
    /// The mass matrix before it is factored, for `hold`.
    whole: Vec<T>,
    /// How far each joint looks into the step, as a share of it.
    looks: Vec<T>,
    budget: Option<Box<Budget<T>>>,
    pub(crate) budgeting: bool,
    /// Velocity of the center of mass of trees that are free, where some joint turns: see `remember_flight`.
    pub(crate) flight: Vec<V3<T>>,
    /// Momentum that the motion by itself seems to take from these trees in a step, as the pose changes, and which `coast` moved.
    lag: Vec<V3<T>>,
    coasted: u32,
    arc: Vec<T>,
    scratch: Option<Box<Tree<T>>>,
}

/// What `Tree::limit` has to know of the start of the step. Energies are doubled, as in `energy_of_trees`.
#[derive(Clone, Default)]
struct Budget<T> {
    q: Vec<T>,
    /// Velocities at the end of the step without impulses.
    free: Vec<T>,
    /// Energy of each tree, and the kinetic part.
    energy: Vec<T>,
    /// What gravity loads on each joint with a spring while the others give way.
    lean: Vec<T>,
    /// For each coordinate the pull of its springs, less the part that looks ahead, and of all else, times the time step.
    pull: Vec<T>,
    /// For each coordinate the force of motors and from outside.
    outer: Vec<T>,
    /// The same of gravity.
    weight: Vec<T>,
    /// The trees and lanes that moved fast, and those that forces make fast unless contacts stop them.
    fast: Vec<u32>,
    soon: Vec<u32>,
}

/// Where a free body is at the end of a time step if nothing touches it: its center of mass, rotation, and the
/// velocities of both.
#[derive(Clone, Copy)]
pub(crate) struct Flight<T = f64> {
    pub com: V3<T>,
    pub q: Quat<T>,
    pub speed: V3<T>,
    pub w: V3<T>,
    /// Angular velocity after the forces of the step, before the body turns by itself.
    pub kick: V3<T>,
    /// From the origin of the body to its center of mass when the step begins.
    pub arm: V3<T>,
}

impl<T: Real> Flight<T> {
    pub(crate) fn lane(&self, i: usize) -> Flight {
        let at = |x: V3<T>| x.lane(i);
        Flight { com: at(self.com), q: self.q.lane(i), speed: at(self.speed), w: at(self.w), kick: at(self.kick), arm: at(self.arm) }
    }
}

/// A tumbling body may turn faster in the middle of a step than at both ends of it. By 1 % at most in 300,000 random
/// steps of flat and long bodies.
pub(crate) const SPIN_SPARE: f64 = 1.03;
/// From this turn in a step on (rad), contacts see only the velocity before the flight. Less of it for smaller ones.
const FAST_TURN: f64 = 0.1;

impl Tree {
    /// Where the first body of `model.spins[k]` comes to at the end of the step with the present velocities, its
    /// velocity, and how far the center of mass goes.
    pub(crate) fn landed(&self, model: &Model, k: usize) -> Landed {
        let (f, spin) = (&self.flights[k], &model.spins[k]);
        let j = &model.joints[spin.joint];
        let (from, v) = (&self.q[j.qadr..j.qadr + 3], &self.v[j.vadr..j.vadr + 6]);
        let (from, u, w) = (v3(from[0], from[1], from[2]), v3(v[0], v[1], v[2]), v3(v[3], v[4], v[5]));
        let pose = Quat { w: self.q[j.qadr + 3], v: v3(self.q[j.qadr + 4], self.q[j.qadr + 5], self.q[j.qadr + 6]) };
        let (q, _) = spin.fly(pose, f.kick + w - f.w, model.dt);
        let com = f.com + (u + w.cross(f.arm) - f.speed) * model.dt;
        Landed { pose: Pose { p: com - q.rotate(spin.com), q }, v: Sv { a: w, l: u - w.cross(from) }, from: from + f.arm, way: com - from - f.arm }
    }
}

impl Tree {
    /// Coordinates and velocities of that body after a part `t` of the step.
    pub(crate) fn stopped(&self, model: &Model, k: usize, t: f64) -> ([f64; 7], [f64; 6]) {
        let (f, spin) = (&self.flights[k], &model.spins[k]);
        let j = &model.joints[spin.joint];
        let (q, v) = (&self.q[j.qadr..j.qadr + 7], &self.v[j.vadr..j.vadr + 6]);
        let w = v3(v[3], v[4], v[5]);
        let speed = v3(v[0], v[1], v[2]) + w.cross(f.arm);
        let from = v3(q[0], q[1], q[2]) + f.arm;
        let com = from + (f.com + (speed - f.speed) * model.dt - from) * t;
        let (new, w) = spin.fly(Quat { w: q[3], v: v3(q[4], q[5], q[6]) }.unit(), f.kick + w - f.w, model.dt * t);
        // What it did not fall gives no speed.
        let g = model.gravity.norm();
        let down = if g > 0.0 { model.gravity * (1.0 / g) } else { V3::ZERO };
        let speed = speed - down * (g * model.dt * (1.0 - t)).min(speed.dot(down).max(0.0));
        let arm = new.rotate(spin.com);
        let (p, u) = (com - arm, speed - w.cross(arm));
        ([p.x, p.y, p.z, new.w, new.v.x, new.v.y, new.v.z], [u.x, u.y, u.z, w.x, w.y, w.z])
    }

    /// Orientation of that body after a part `t` of the step.
    pub(crate) fn turned(&self, model: &Model, k: usize, t: f64) -> Quat {
        let (f, spin) = (&self.flights[k], &model.spins[k]);
        let j = &model.joints[spin.joint];
        let (q, v) = (&self.q[j.qadr + 3..j.qadr + 7], &self.v[j.vadr + 3..j.vadr + 6]);
        spin.fly(Quat { w: q[0], v: v3(q[1], q[2], q[3]) }, f.kick + v3(v[0], v[1], v[2]) - f.w, model.dt * t).0
    }
}

/// See `Tree::landed`.
#[derive(Clone, Copy, Default)]
pub(crate) struct Landed {
    pub pose: Pose,
    pub v: Sv,
    /// Where the center of mass was, and how far it goes.
    pub from: V3,
    pub way: V3,
}

/// tan(z) / z * dt / 2 for z^2 = `y`, up to z = 1.2: a body that turns by dt w has the quaternion (1, w times that).
#[inline(always)]
fn half_turn<T: Real>(y: T, dt: f64) -> T {
    let over = T::of(10395.0) - y * (T::of(4725.0) - y * (T::of(210.0) - y));
    T::of(0.5 * dt) * (T::of(10395.0) - y * (T::of(1260.0) - y * T::of(21.0))) * over.recip()
}

impl Spin {
    /// Rotation and angular velocity of a free body after it turned by itself for `dt`.
    #[inline(always)]
    fn fly<T: Real>(&self, pose: Quat<T>, w: V3<T>, dt: f64) -> (Quat<T>, V3<T>) {
        let old = pose * self.axes.all();
        let (turn, after) = self.turn(old.conj().rotate(w), dt);
        let new = old * turn;
        (new * self.axes.conj().all(), if self.rates == V3::ZERO { w } else { new.rotate(after) })
    }

    /// Turn by itself for `dt`, from the angular velocity `w` about the principal axes. Returns the turn, and the
    /// velocity after it.
    ///
    /// Euler's equations are solved by the midpoint rule, x = w + h/2 (I x) x x / I, which keeps energy and
    /// momentum of the spin to the last bits: for x = (w + w') / 2 it says I w' - I w = h (I x) x x, whose products
    /// with x and with I x are zero. The turn that goes with it has the quaternion (1, h x / 2). Any h will do, so
    /// take the one with which a body that spins about one axis turns by exactly dt w.
    #[inline(always)]
    fn turn<T: Real>(&self, w: V3<T>, dt: f64) -> (Quat<T>, V3<T>) {
        let (mut turn, mut after, failed) = self.midpoint(w, dt);
        if failed != 0 {
            let mut alone = [(Quat::IDENTITY, V3::ZERO); 8];
            for i in (0..T::N).filter(|i| failed >> i & 1 != 0) {
                alone[i] = self.many_turns(w.lane(i), dt);
            }
            let pick = |old: T, f: &dyn Fn(&(Quat, V3)) -> f64| T::from_lanes(|i| if failed >> i & 1 != 0 { f(&alone[i]) } else { old.lane(i) });
            turn = Quat { w: pick(turn.w, &|x| x.0.w), v: v3(pick(turn.v.x, &|x| x.0.v.x), pick(turn.v.y, &|x| x.0.v.y), pick(turn.v.z, &|x| x.0.v.z)) };
            after = v3(pick(after.x, &|x| x.1.x), pick(after.y, &|x| x.1.y), pick(after.z, &|x| x.1.z));
        }
        (turn, after)
    }

    /// The same in one go. Also returns in which worlds that is not good enough.
    #[inline(always)]
    fn midpoint<T: Real>(&self, w: V3<T>, dt: f64) -> (Quat<T>, V3<T>, u32) {
        let (one, square) = (T::of(1.0), w.dot(w));
        let (y, round) = (square * T::of(0.25 * dt * dt), self.rates == V3::ZERO);
        // The matrix below can only be singular from tan(z) = 1 on.
        let mut failed = y.above(T::of(if round { 1.44 } else { 0.36 }));
        let half = half_turn(y.clamp(T::of(0.0), T::of(1.44)), dt);
        let mut x = w;
        if !round {
            let a = self.rates.all() * half;
            x = w + v3(a.x * w.y * w.z, a.y * w.z * w.x, a.z * w.x * w.y);
            let mut d = V3::default();
            for _ in 0..3 {
                let f = v3(w.x + a.x * x.y * x.z - x.x, w.y + a.y * x.z * x.x - x.y, w.z + a.z * x.x * x.y - x.z);
                // Newton's method: rows of the matrix are (1, -p.z, -p.y), (-q.z, 1, -q.x), (-r.y, -r.x, 1).
                let (p, q, r) = (x * a.x, x * a.y, x * a.z);
                let c = v3(one - q.x * r.x, q.z + q.x * r.y, q.z * r.x + r.y);
                let inv = (c.x - p.z * c.y - p.y * c.z).recip();
                d = v3(
                    f.x * c.x + f.y * (p.z + p.y * r.x) + f.z * (p.y + p.z * q.x),
                    f.x * c.y + f.y * (one - p.y * r.y) + f.z * (q.x + p.y * q.z),
                    f.x * c.z + f.y * (r.x + p.z * r.y) + f.z * (one - p.z * q.z),
                ) * inv;
                x += d;
            }
            // The error is squared in each step, and the right root is not far away.
            let far = x - w;
            failed |= d.dot(d).above(square * T::of(1e-15)) | far.dot(far).above(square * T::of(0.25));
        }
        (Quat { w: one, v: x * half }.unit(), x + x - w, failed)
    }

    /// In many small steps, for what spins too fast for one.
    #[cold]
    fn many_turns(&self, w: V3, dt: f64) -> (Quat, V3) {
        'more: for parts in [2, 4, 8, 16, 32, 64] {
            let (mut turn, mut at) = (Quat::IDENTITY, w);
            for _ in 0..parts {
                let (next, after, failed) = self.midpoint(at, dt / parts as f64);
                if failed != 0 {
                    continue 'more;
                }
                (turn, at) = (turn * next, after);
            }
            return (turn.normalized(), at);
        }
        // Thousands of turns in a second. Keep the energy at least.
        (Quat::from_rotvec(w * dt), w)
    }
}


/// Entries of row `d` of L left of the diagonal, and their coordinates.
#[inline(always)]
pub(crate) fn row<'a, T: Real>(mass: &'a [T], model: &'a Model, d: usize) -> impl Iterator<Item = (T, usize)> + 'a {
    let range = model.row_at[d]..model.row_at[d + 1] - 1;
    mass[range.clone()].iter().zip(&model.row_dofs[range]).map(|(l, i)| (*l, *i as usize))
}

/// What an impulse on coordinate `d` alone does to the velocities of the contact solver. `x` has
/// one entry for each coordinate in the row of `d`.
#[inline(always)]
pub(crate) fn unit_impulse<T: Real>(mass: &[T], inv_root: &[T], model: &Model, d: usize, x: &mut [T]) {
    let chain = &model.row_dofs[model.row_at[d]..model.row_at[d + 1]];
    x.fill(T::of(0.0));
    x[chain.len() - 1] = T::of(1.0);
    for (i, &d) in chain.iter().enumerate().rev() {
        let (before, own) = x.split_at_mut(i);
        for (to, l) in before.iter_mut().zip(&mass[model.row_at[d as usize]..]) {
            *to = (-*l).madd(own[0], *to);
        }
        own[0] = own[0] * inv_root[d as usize];
    }
}

/// See `Tree::coast`: energy that a step may add to that of the motion, for each second, if all joints lose some, and if there are
/// joints without damping and friction, where it adds up. Then how close to it the energy has to stay where the motion is
/// followed, and the square of the part of its velocity that a step may change before that is looked at.
pub const COAST: [f64; 2] = [0.1, 1e-3];
pub const CLOSE: f64 = 0.1;
pub const MUCH: f64 = 2e-3;

/// How often `Tree::hold` goes through the motors at most to find those at their limit.
pub const LIMITED: usize = 64;

impl<T: Real> Tree<T> {
    pub(crate) fn new(model: &Model) -> Tree<T> {
        let (nb, nv, zero) = (model.bodies.len(), model.nv, T::of(0.0));
        Tree {
            q: vec![zero; model.nq],
            v: vec![zero; nv],
            ctrl: vec![zero; model.actuators.len()],
            qfrc: vec![zero; nv],
            xfrc: vec![Default::default(); nb],
            pose: vec![Pose::default(); nb],
            geom_pose: model.geoms.iter().map(|g| Pose { p: g.local.p.all(), q: g.local.q.all() }).collect(),
            turn: vec![Quat::IDENTITY.all().matrix(); nb],
            local: vec![Pose::default(); nb],
            s: vec![Sv::default(); nv],
            body_v: vec![Sv::default(); nb],
            body_a: vec![Sv::default(); nb],
            inertia: vec![SpatialInertia::default(); nb],
            composite: vec![SpatialInertia::default(); nb],
            force: vec![Sv::default(); nb],
            mass: vec![zero; model.row_dofs.len()],
            inv_diag: vec![zero; nv],
            root: vec![zero; nv],
            inv_root: vec![zero; nv],
            free_w: vec![zero; nv],
            dry_column: vec![zero; model.dry_dofs.len()],
            dry_influence: vec![zero; model.dry.len().pow(2)],
            bias: vec![zero; nv],
            way: vec![zero; model.geoms.len()],
            twists: vec![Sv::default(); nb],
            moving: zero,
            coasting: false,
            carried: vec![],
            own: vec![zero; nv],
            held: vec![],
            whole: vec![],
            looks: vec![],
            budget: None,
            budgeting: false,
            flight: vec![],
            lag: vec![],
            coasted: 0,
            arc: vec![zero; nv],
            scratch: None,
            flights: {
                let (o, q) = (V3::ZERO.all(), Quat::IDENTITY.all());
                vec![Flight { com: o, q, speed: o, w: o, kick: o, arm: o }; model.spins.len()]
            },
        }
    }

    /// Recompute poses and body velocities from `q` and `v`. `bases` has the velocities and
    /// accelerations of still bodies that are being moved.
    pub(crate) fn forward(&mut self, model: &Model, bases: Option<(Rates, Rates)>) {
        let zero = V3::ZERO.all::<T>();
        for b in 1..model.bodies.len() {
            let body = &model.bodies[b];
            let (parent, local) = (self.pose[body.parent], self.local[b]);
            let mut turn = self.turn[body.parent];
            let mut pose = Pose { p: parent.p + turn * local.p, q: parent.q };
            if local.q != Quat::IDENTITY.all() {
                pose.q = parent.q * local.q;
                turn = pose.q.matrix();
            }
            let mut vel = self.body_v[body.parent];
            let mut acc = self.body_a[body.parent];
            if let (Some((glide, surge)), WORLD) = (bases, body.parent) {
                let ((lin, ang), (a, alpha)) = (glide[b], surge[b]);
                let (lin, ang, a, alpha) = (lin.all(), ang.all(), a.all(), alpha.all());
                vel = Sv { a: ang, l: lin + pose.p.cross(ang) };
                acc = Sv { a: alpha, l: a + pose.p.cross(alpha) + lin.cross(ang) };
            }
            for j in &model.joints[model.body_joints[b].clone()] {
                let (qa, va) = (j.qadr, j.vadr);
                match j.kind {
                    JointKind::Free => {
                        let q = &self.q[qa..qa + 7];
                        pose = Pose {
                            p: v3(q[0], q[1], q[2]),
                            q: Quat { w: q[3], v: v3(q[4], q[5], q[6]) }.normalized(),
                        };
                        turn = pose.q.matrix();
                        for (k, e) in [V3::X, V3::Y, V3::Z].into_iter().enumerate() {
                            let e = e.all();
                            self.s[va + k] = Sv { a: zero, l: e };
                            self.s[va + 3 + k] = Sv { a: e, l: pose.p.cross(e) };
                        }
                        let v = &self.v[va..va + 6];
                        let (lin, ang) = (v3(v[0], v[1], v[2]), v3(v[3], v[4], v[5]));
                        vel = Sv { a: ang, l: lin + pose.p.cross(ang) };
                        acc = acc + Sv { a: zero, l: lin.cross(ang) };
                    }
                    JointKind::Hinge => {
                        let (at, along) = (j.anchor.all(), j.axis.all());
                        let anchor = pose.p + turn * at;
                        let axis = turn * along;
                        pose.q = (pose.q * Quat::axis_angle(along, self.q[qa])).normalized();
                        turn = pose.q.matrix();
                        pose.p = anchor - turn * at;
                        let s = Sv { a: axis, l: anchor.cross(axis) };
                        self.s[va] = s;
                        let sv = s * self.v[va];
                        acc = acc + vel.cross_motion(sv);
                        vel = vel + sv;
                    }
                    JointKind::Slide => {
                        let axis = turn * j.axis.all();
                        pose.p += axis * self.q[qa];
                        let s = Sv { a: zero, l: axis };
                        self.s[va] = s;
                        let sv = s * self.v[va];
                        acc = acc + vel.cross_motion(sv);
                        vel = vel + sv;
                    }
                }
            }
            self.pose[b] = pose;
            self.turn[b] = turn;
            self.body_v[b] = vel;
            self.body_a[b] = acc;
            self.inertia[b] = SpatialInertia::new(
                T::of(body.mass),
                pose.p + turn * body.com.all(),
                S3::rotated(&body.inertia, &turn),
            );
        }
        for &g in &model.live_geoms {
            let Geom { body, local, .. } = &model.geoms[g];
            let pose = &self.pose[*body];
            self.geom_pose[g] = Pose {
                p: pose.p + self.turn[*body] * local.p.all(),
                q: if local.q == Quat::IDENTITY { pose.q } else { pose.q * local.q.all() },
            };
        }
    }

    /// Bias forces (Coriolis, gravity, external wrenches): M qdd + bias = tau. With `flies`, those that `fly`
    /// takes care of are left out.
    /// Without `forces` only what the motion itself needs.
    #[inline(always)]
    pub(crate) fn compute_bias(&mut self, model: &Model, flies: bool, forces: bool) {
        let zero = V3::ZERO.all::<T>();
        let gravity = Sv { a: zero, l: if forces { (-model.gravity).all() } else { zero } };
        let mut moving = T::of(0.0);
        for b in 1..model.bodies.len() {
            let i = &self.inertia[b];
            let v = self.body_v[b];
            let mut f = if flies && model.spinning[b] {
                i.apply(gravity)
            } else {
                let momentum = i.apply(v);
                if model.body_last_dof[b].is_some() {
                    moving += v.dot(momentum);
                }
                i.apply(self.body_a[b] + gravity) + v.cross_force(momentum)
            };
            let (force, torque) = self.xfrc[b];
            if forces && (force, torque) != (zero, zero) {
                let com = self.pose[b].apply(model.bodies[b].com.all());
                f = f - Sv { a: torque + com.cross(force), l: force };
            }
            self.force[b] = f;
        }
        self.moving = moving;
        for b in (1..model.bodies.len()).rev() {
            for j in &model.joints[model.body_joints[b].clone()] {
                for d in j.vadr..j.vadr + j.nv() {
                    self.bias[d] = self.s[d].dot(self.force[b]);
                }
            }
            let f = self.force[b];
            let parent = model.bodies[b].parent;
            if parent != WORLD {
                self.force[parent] = self.force[parent] + f;
            }
        }
    }

    /// Lower triangle of the joint-space mass matrix, along ancestor chains only.
    pub(crate) fn compute_mass(&mut self, model: &Model) {
        self.composite.copy_from_slice(&self.inertia);
        for b in (1..model.bodies.len()).rev() {
            let parent = model.bodies[b].parent;
            if parent != WORLD {
                let c = self.composite[b];
                self.composite[parent] += c;
            }
        }
        for j in &model.joints {
            for d in j.vadr..j.vadr + j.nv() {
                let f = self.composite[model.dof_body[d]].apply(self.s[d]);
                let row = model.row_at[d]..model.row_at[d + 1];
                for (m, &i) in self.mass[row.clone()].iter_mut().zip(&model.row_dofs[row.clone()]) {
                    *m = self.s[i as usize].dot(f);
                }
                self.mass[row.end - 1] += T::of(j.armature);
            }
        }
    }

    /// In-place sparse factorization M = L^T D L. The ancestors of an ancestor are the first
    /// entries of the row itself, so all work is on stretches of memory without gaps.
    pub(crate) fn factor(&mut self, model: &Model) {
        let (row_at, row_dofs) = (&model.row_at, &model.row_dofs);
        for k in (0..self.inv_diag.len()).rev() {
            let (at, last) = (row_at[k], row_at[k + 1] - 1);
            let (above, row) = self.mass.split_at_mut(at);
            let row = &mut row[..last - at + 1];
            let inv = row[last - at].recip();
            self.inv_diag[k] = inv;
            for i in (0..last - at).rev() {
                let a = row[i] * inv;
                let to = row_at[row_dofs[at + i] as usize];
                for (to, x) in above[to..to + i + 1].iter_mut().zip(&row[..i + 1]) {
                    *to = (-a).madd(*x, *to);
                }
                row[i] = a;
            }
        }
    }

    /// A coordinate whose motion others can undo in every pose, or that moves no inertia, so that the
    /// mass matrix has no inverse.
    pub(crate) fn idle_coordinate(model: &Model) -> Option<usize> {
        let mut found = None;
        // Joints may line up in one pose and not in others.
        for pose in 0..3 {
            let mut t = Tree::<f64>::new(model);
            for j in &model.joints {
                if j.kind == JointKind::Free {
                    t.q[j.qadr + 3] = 1.0;
                }
            }
            for (b, body) in model.bodies.iter().enumerate() {
                t.local[b] = body.local;
            }
            let turn: Vec<f64> = (0..model.nv).map(|d| pose as f64 * (0.3 + 0.17 * (d % 7) as f64)).collect();
            Tree::advance(&mut t.q, &turn, model, 1.0);
            t.forward(model, None);
            t.compute_mass(model);
            for j in &model.joints {
                for d in j.vadr..j.vadr + j.nv() {
                    t.mass[model.row_at[d + 1] - 1] += model.dt * (j.damping + model.dt * j.stiffness);
                }
            }
            let whole: Vec<f64> = (0..model.nv).map(|d| t.mass[model.row_at[d + 1] - 1]).collect();
            t.factor(model);
            found = (0..model.nv).find(|&d| {
                let left = t.mass[model.row_at[d + 1] - 1];
                !(left > 1e-13 * whole[d] && t.inv_diag[d].is_finite())
            });
            found?;
        }
        found
    }

    /// Solve M x = f with the factored mass matrix, in place.
    pub(crate) fn solve(&self, model: &Model, x: &mut [T]) {
        for d in (0..x.len()).rev() {
            let own = x[d];
            row(&self.mass, model, d).for_each(|(l, i)| x[i] = (-l).madd(own, x[i]));
        }
        for d in 0..x.len() {
            let own = x[d] * self.inv_diag[d];
            x[d] = row(&self.mass, model, d).fold(own, |v, (l, i)| (-l).madd(x[i], v));
        }
    }

    /// Velocities after a step without contacts. Leaves the factored mass matrix.
    pub(crate) fn predict(&mut self, model: &Model, coasts: bool) {
        self.compute_bias(model, true, true);
        self.compute_mass(model);
        self.lag.clear();
        for f in &model.floaters {
            let mut sum = v3(self.bias[f.root], self.bias[f.root + 1], self.bias[f.root + 2]) + model.gravity.all() * T::of(1.0 / f.per_mass);
            f.bodies.iter().for_each(|&b| sum = sum + self.xfrc[b].0);
            self.lag.push(sum * T::of(model.dt));
        }
        self.coasted = 0;
        // Applied forces. Damping is implicit; springs and servos are where they have to be: see `hold`.
        let dt = model.dt;
        let mut dv = std::mem::take(&mut self.bias);
        for (d, f) in dv.iter_mut().enumerate() {
            *f = (self.qfrc[d] - *f) * T::of(dt);
        }
        for j in &model.joints {
            let drag = dt * j.damping;
            if drag != 0.0 {
                for d in j.vadr..j.vadr + j.nv() {
                    self.mass[model.row_at[d + 1] - 1] += T::of(drag);
                    dv[d] -= T::of(drag) * self.v[d];
                }
            }
            if j.kind != JointKind::Free && j.stiffness != 0.0 {
                dv[j.vadr] -= T::of(dt * j.stiffness) * (self.q[j.qadr] - T::of(j.rest));
            }
        }
        self.add_drives(model, &mut dv, dt);
        if model.shaky.is_empty() {
            self.factor(model);
            self.solve(model, &mut dv);
        } else {
            self.hold(model, &mut dv);
        }
        self.coasting = false;
        if coasts && model.chained {
            let (mut fast, mut hurried) = (0, 0);
            for &d in &model.turning {
                let square = self.v[d] * self.v[d];
                fast |= square.above(T::of(model.slow));
                hurried |= square.above(T::of(model.hurry));
            }
            if model.shaky.iter().any(|s| s.pull > 0.0) {
                self.start_budget(model, &dv);
            }
            if fast != 0 {
                self.coast(model, &mut dv, fast, hurried);
            }
        }
        for (v, d) in self.v.iter_mut().zip(&dv) {
            *v += *d;
        }
        if self.budgeting {
            let b = self.budget.as_mut().unwrap();
            b.free.clone_from(&self.v);
        }
        self.bias = dv;
        self.fly(model);
    }

    /// Joints that turn fast bend the way of what they carry so much in a step that its velocity at the start does not tell
    /// the forces of that: energy would grow, up to where numbers end. Where damping does not take it away again, the
    /// motion without forces is followed with fourth order. `dv` gets the difference that makes, and `arc` how much further
    /// it leads than the velocities at its end. Forces and contacts change the velocity at the start of the step as before.
    #[cold]
    #[inline(never)]
    fn coast(&mut self, model: &Model, dv: &mut [T], mut fast: u32, hurried: u32) {
        let dt = model.dt;
        let chained = |j: &Joint| !model.spinning[j.body];
        // Twice the energy that damping takes in a step.
        let mut lost = T::of(0.0);
        for j in model.joints.iter().filter(|j| chained(j) && j.kind != JointKind::Free) {
            lost += self.v[j.vadr] * self.v[j.vadr] * T::of(2.0 * dt * j.damping);
        }
        // The change comes from what turns: more than some times the turn in a step it hardly is of the velocity. That spares
        // most robots the sums below.
        let mut t = self.scratch.take().unwrap_or_else(|| Box::new(Tree::new(model)));
        let bases = self.carried.contains(&true);
        if bases {
            t.local.copy_from_slice(&self.local);
            t.q.copy_from_slice(&self.q);
            t.v.copy_from_slice(&self.v);
            t.forward(model, None);
        }
        let energy = if bases { t.moving_energy(model) } else { self.with_armatures(model, self.moving) };
        let mut turn = T::of(0.0);
        for b in (1..model.bodies.len()).filter(|&b| !model.spinning[b] && model.body_last_dof[b].is_some()) {
            let w = if bases { t.body_v[b].a } else { self.body_v[b].a };
            turn = turn.clamp(w.dot(w), T::of(f64::INFINITY));
        }
        let enough = energy * T::of(model.coast * dt) + lost;
        fast &= (turn * energy * T::of(4.0 * dt * dt)).above(enough) | hurried;
        if fast == 0 {
            self.scratch = Some(t);
            return;
        }
        // What the step takes for the change by the motion itself.
        let of = if bases { &mut *t } else { &mut *self };
        of.bias.resize(model.nv, T::of(0.0));
        of.compute_bias(model, true, false);
        let mut first = of.bias.clone();
        for x in &mut first {
            *x = *x * T::of(-dt);
        }
        let mut work = T::of(0.0);
        let force = first.clone();
        self.solve(model, &mut first);
        for (x, f) in first.iter().zip(&force) {
            work += *x * *f;
        }
        fast &= work.above(enough) | hurried;
        if fast == 0 {
            self.bias = first;
            self.scratch = Some(t);
            return;
        }
        t.local.copy_from_slice(&self.local);
        self.arc.fill(T::of(0.0));
        self.own.fill(T::of(0.0));
        self.coasting = true;
        self.coasted = fast;
        // The energy at its end tells whether a step that changes much was followed closely enough.
        let close = |t: &Tree<T>| {
            let (off, most) = (t.moving_energy(model) - energy, energy * T::of(CLOSE * dt));
            most.above(off) & most.above(-off)
        };
        // Most need only one look at the middle of the step.
        for (to, (v, a)) in t.v.iter_mut().zip(self.v.iter().zip(&first)) {
            *to = *v + *a * T::of(0.5);
        }
        t.q.copy_from_slice(&self.q);
        Tree::advance(&mut t.q, &self.v, model, 0.5 * dt);
        t.forward(model, None);
        let a = t.own_acceleration(model);
        let middle = t.v.clone();
        let mut good = !work.above(energy * T::of(MUCH)) & !hurried;
        if fast & !good != 0 {
            t.q.copy_from_slice(&self.q);
            Tree::advance(&mut t.q, &middle, model, dt);
            for (to, (v, a)) in t.v.iter_mut().zip(self.v.iter().zip(&a)) {
                *to = *v + *a * T::of(dt);
            }
            t.forward(model, None);
            good |= close(&t);
        }
        for j in model.joints.iter().filter(|j| chained(j)) {
            for d in j.vadr..j.vadr + j.nv() {
                let change = a[d] * T::of(dt);
                let (more, arc) = (change - first[d], middle[d] - self.v[d] - change);
                for i in (0..T::N).filter(|i| (fast & good) >> i & 1 == 1) {
                    dv[d].set_lane(i, dv[d].lane(i) + more.lane(i));
                    self.own[d].set_lane(i, first[d].lane(i) + more.lane(i));
                    self.arc[d].set_lane(i, arc.lane(i));
                }
            }
        }
        t.bias = a;
        fast &= !good;
        let mut parts = 1;
        while fast != 0 {
            t.q.copy_from_slice(&self.q);
            t.v.copy_from_slice(&self.v);
            for _ in 0..parts {
                t.drift(model, dt / parts as f64);
            }
            t.forward(model, None);
            let good = close(&t);
            let take = fast & good;
            for j in model.joints.iter().filter(|j| chained(j)) {
                for d in j.vadr..j.vadr + j.nv() {
                    // How far the joint went, over the time.
                    let way = match j.kind {
                        JointKind::Free if d >= j.vadr + 3 => {
                            let q = |x: &[T], i| Quat { w: x[j.qadr + 3], v: v3(x[j.qadr + 4], x[j.qadr + 5], x[j.qadr + 6]) }.lane(i).normalized();
                            T::from_lanes(|i| (q(&t.q, i) * q(&self.q, i).conj()).to_rotvec().array()[d - j.vadr - 3])
                        }
                        JointKind::Free => t.q[j.qadr + d - j.vadr] - self.q[j.qadr + d - j.vadr],
                        _ => t.q[j.qadr] - self.q[j.qadr],
                    } * T::of(1.0 / dt);
                    let (more, arc) = (t.v[d] - self.v[d] - first[d], way - t.v[d]);
                    for i in (0..T::N).filter(|i| take >> i & 1 == 1) {
                        dv[d].set_lane(i, dv[d].lane(i) + more.lane(i));
                        self.own[d].set_lane(i, first[d].lane(i) + more.lane(i));
                        self.arc[d].set_lane(i, arc.lane(i));
                    }
                }
            }
            fast &= !take;
            if parts >= 64 {
                break;
            }
            parts *= 4;
        }
        if fast != 0 {
            // What cannot be followed at all goes on with the velocities of its joints. In another pose these have another
            // energy, up to hundreds of times as much, so that they are scaled to the one from before.
            t.q.copy_from_slice(&self.q);
            t.v.copy_from_slice(&self.v);
            Tree::advance(&mut t.q, &self.v, model, dt);
            t.forward(model, None);
            let has = t.moving_energy(model);
            for j in model.joints.iter().filter(|j| chained(j)) {
                for d in j.vadr..j.vadr + j.nv() {
                    for i in (0..T::N).filter(|i| fast >> i & 1 == 1) {
                        let v = self.v[d].lane(i);
                        let less = v - v * (energy.lane(i) / has.lane(i)).sqrt();
                        dv[d].set_lane(i, dv[d].lane(i) - less - first[d].lane(i));
                        self.own[d].set_lane(i, -less);
                        self.arc[d].set_lane(i, less);
                    }
                }
            }
        }
        self.scratch = Some(t);
        self.bias = first;
    }

    /// Twice the potential energy of each tree, added to `e`, and the pull of its springs.
    fn potential(&self, model: &Model, e: &mut [T], pull: &mut Vec<T>) {
        pull.clear();
        pull.resize(model.nv, T::of(0.0));
        self.springs(model, &self.q, e, pull);
        for (b, inertia) in self.inertia.iter().enumerate().skip(1) {
            if let Some(d) = model.body_last_dof[b] {
                e[model.tree_of(d)] -= T::of(2.0) * inertia.mc.dot(model.gravity.all());
            }
        }
    }

    /// The part of springs and servos in that.
    fn springs(&self, model: &Model, q: &[T], e: &mut [T], pull: &mut [T]) {
        for s in &model.shaky {
            let j = &model.joints[s.joint];
            let x = q[j.qadr] - T::of(j.rest);
            e[s.tree] += T::of(j.stiffness) * x * x;
            pull[j.vadr] += T::of(j.stiffness) * x;
        }
        for (a, &ctrl) in model.actuators.iter().zip(&self.ctrl) {
            if let Drive::Position { kp } = a.drive {
                if kp > 0.0 {
                    // Beyond the largest force it grows linearly.
                    let j = &model.joints[a.joint];
                    let x = q[j.qadr] - ctrl;
                    let y = x.clamp(T::of(-a.max_force / kp), T::of(a.max_force / kp));
                    e[model.tree_of(j.vadr)] += T::of(kp) * y * (T::of(2.0) * x - y);
                    pull[j.vadr] += T::of(kp) * y;
                }
            }
        }
    }

    /// The part of the force on each coordinate of springs that does not look ahead, times the time step.
    fn slack(&self, model: &Model, pull: &mut [T]) {
        pull.iter_mut().for_each(|p| *p = *p * T::of(model.dt));
        for s in &model.shaky {
            let p = &mut pull[model.joints[s.joint].vadr];
            *p = *p * (T::of(1.0) - self.looks[s.joint]);
        }
    }

    /// The forces on each coordinate from outside and of motors without a spring, without gravity if `alone`.
    fn outer(&self, model: &Model, alone: bool) -> Vec<T> {
        let mut out = self.qfrc.clone();
        for (b, &(f, torque)) in self.xfrc.iter().enumerate().skip(1) {
            let com = self.pose[b].apply(model.bodies[b].com.all());
            let f = if alone { f } else { f + model.gravity.all() * T::of(model.bodies[b].mass) };
            let torque = torque + com.cross(f);
            let mut at = model.body_last_dof[b];
            while let Some(d) = at {
                out[d] += self.s[d].a.dot(torque) + self.s[d].l.dot(f);
                at = model.dof_parent[d];
            }
        }
        for (a, &ctrl) in model.actuators.iter().zip(&self.ctrl) {
            if let Drive::Force { gear } = a.drive {
                out[model.joints[a.joint].vadr] += (T::of(gear) * ctrl).clamp(T::of(-a.max_force), T::of(a.max_force));
            }
        }
        out
    }

    /// Remember the energy at the start of the step. Expects `self.v` as it was then.
    #[inline(never)]
    fn start_budget(&mut self, model: &Model, dv: &[T]) {
        let mut b = self.budget.take().unwrap_or_default();
        b.fast.clear();
        b.fast.resize(model.trees, 0);
        b.soon.clear();
        b.soon.resize(model.trees, 0);
        // The motion of a base does work on what hangs on it, which nothing here counts.
        let carried = |t: usize| self.carried.get(t).is_some_and(|c| *c);
        for s in model.shaky.iter().filter(|s| s.pull > 0.0 && !carried(s.tree)) {
            let sprung = model.joints[s.joint].vadr;
            for d in model.turning.iter().copied().filter(|&d| model.tree_of(d) == s.tree).chain([sprung]) {
                let (v, w) = (self.v[d], self.v[d] + dv[d]);
                b.fast[s.tree] |= (v * v).above(T::of(model.slow));
                b.soon[s.tree] |= (w * w).above(T::of(model.slow));
            }
        }
        if b.fast.iter().chain(&b.soon).all(|&m| m == 0) {
            self.budget = Some(b);
            return;
        }
        b.q.clone_from(&self.q);
        b.energy.clear();
        b.energy.resize(model.trees, T::of(0.0));
        self.energy_of_trees(model, &mut b.energy);
        self.potential(model, &mut b.energy, &mut b.pull);
        b.outer = self.outer(model, true);
        // Gravity and forces from outside pull as springs do. A spring that looks ahead swings about where it balances them,
        // so they count as far as its own pull does.
        b.weight = self.outer(model, false);
        for (d, w) in b.weight.iter_mut().enumerate() {
            b.pull[d] -= *w;
            *w -= b.outer[d];
        }
        self.slack(model, &mut b.pull);
        // What falls by itself does not lean on the springs that carry it.
        let all: Vec<T> = b.weight.iter().zip(&b.outer).map(|(w, f)| *w + *f).collect();
        b.lean = self.load(model, all.clone());
        for s in &model.shaky {
            let d = model.joints[s.joint].vadr;
            b.pull[d] += T::of(model.dt) * self.looks[s.joint] * (b.lean[d] - all[d]);
            b.lean[d] -= b.outer[d];
        }
        // Steps like these do not keep the energy but that less half the work of a step: with the energy itself every swing
        // would lose some.
        for (d, p) in b.pull.iter().enumerate() {
            b.energy[model.tree_of(d)] -= *p * self.v[d];
        }
        self.budget = Some(b);
        self.budgeting = true;
    }

    /// Chains with stiff springs gain no energy but by the work of forces and impulses. `hold` finds springs that are
    /// stable in the pose at the start of the step. What `coast` adds to the way of a fast chain, and what moves bodies out of
    /// each other, can wind them up without any work. `work` tells twice that of the impulses on a tree, and `push` how far
    /// each coordinate was moved out of an overlap, which may load springs.
    /// Only trees that were fast, or that forces made fast, are looked at: others may be moved out of what they overlap, against a spring.
    /// Expects `forward` of the state at the end of the step, and tells whether it changed that.
    #[inline(never)]
    pub(crate) fn limit(&mut self, model: &Model, work: impl Fn(usize) -> T, push: Option<Vec<T>>) -> bool {
        let mut b = self.budget.take().unwrap();
        self.budgeting = false;
        let mut active = b.fast.clone();
        for s in model.shaky.iter().filter(|s| s.pull > 0.0) {
            for d in model.turning.iter().copied().filter(|&d| model.tree_of(d) == s.tree).chain([model.joints[s.joint].vadr]) {
                active[s.tree] |= b.soon[s.tree] & (self.v[d] * self.v[d]).above(T::of(model.slow));
            }
        }
        if active.iter().all(|&m| m == 0) {
            self.budget = Some(b);
            return false;
        }
        for t in 0..model.trees {
            b.energy[t] += work(t);
        }
        let dt = T::of(model.dt);
        if let Some(push) = push {
            let zero = vec![T::of(0.0); model.trees];
            let (mut then, mut now, mut pull) = (zero.clone(), zero, vec![T::of(0.0); model.nv]);
            self.springs(model, &self.q, &mut now, &mut pull);
            let mut q = self.q.clone();
            for s in &model.shaky {
                q[model.joints[s.joint].qadr] -= push[model.joints[s.joint].vadr];
            }
            self.springs(model, &q, &mut then, &mut pull);
            for (d, way) in push.iter().enumerate() {
                now[model.tree_of(d)] -= T::of(2.0) * b.weight[d] * *way;
            }
            for t in 0..model.trees {
                b.energy[t] += T::from_lanes(|i| (now[t] - then[t]).lane(i).max(0.0));
            }
        }
        for (d, p) in b.pull.iter().enumerate() {
            b.energy[model.tree_of(d)] += *p * (self.v[d] - b.free[d]) + T::of(2.0) * dt * b.outer[d] * self.v[d];
        }
        let measure = |tree: &Tree<T>| {
            let zero = vec![T::of(0.0); model.trees];
            let (mut kinetic, mut potential, mut cross, mut pull) = (zero.clone(), zero.clone(), zero, vec![]);
            tree.energy_of_trees(model, &mut kinetic);
            tree.potential(model, &mut potential, &mut pull);
            pull.iter_mut().zip(&b.outer).for_each(|(p, f)| *p -= *f);
            tree.slack(model, &mut pull);
            for (d, p) in pull.iter().enumerate() {
                cross[model.tree_of(d)] += *p * tree.v[d];
            }
            for s in &model.shaky {
                let d = model.joints[s.joint].vadr;
                cross[s.tree] += dt * tree.looks[s.joint] * b.lean[d] * tree.v[d];
            }
            for (body, inertia) in tree.inertia.iter().enumerate().skip(1) {
                if let Some(d) = model.body_last_dof[body] {
                    let v = tree.body_v[body];
                    cross[model.tree_of(d)] -= dt * model.gravity.all().dot(v.l * inertia.m + v.a.cross(inertia.mc));
                }
            }
            // Weight is what it was at the start of the step, near enough for the share of a part of the motion.
            for (d, p) in pull.iter_mut().enumerate() {
                *p -= dt * b.weight[d];
            }
            for s in &model.shaky {
                let d = model.joints[s.joint].vadr;
                pull[d] += dt * tree.looks[s.joint] * b.lean[d];
            }
            (kinetic, potential, cross, pull)
        };
        let (mut kinetic, mut potential, mut cross, mut pull) = measure(self);
        for (t, m) in active.iter_mut().enumerate() {
            let has = kinetic[t] + potential[t] - cross[t];
            *m &= (has - b.energy[t]).above(T::of(0.0));
        }
        if active.iter().all(|&m| m == 0) {
            self.budget = Some(b);
            return false;
        }
        let (mut part, mut own) = self.part_of_joints(model, false);
        // Twice the energy that this part must keep to, its kinetic energy, and half of its share of `cross`.
        let split = |t: usize, i: usize, part: &[T], own: &[T], now: (&[T], &[T], &[T], &[T])| {
            let (kinetic, potential, cross, pull) = now;
            let c = (0..model.nv).filter(|&d| model.tree_of(d) == t).map(|d| pull[d].lane(i) * part[d].lane(i)).sum::<f64>();
            let rest = kinetic[t].lane(i) - own[t].lane(i) - (cross[t].lane(i) - c);
            (b.energy[t].lane(i) - potential[t].lane(i) - rest, own[t].lane(i), 0.5 * c)
        };
        // Other velocities cannot take back what is in the springs by now. Along the way from the old pose their energy is
        // convex.
        let mut then = self.q.clone();
        for j in model.shaky.iter().filter(|s| s.pull > 0.0).map(|s| &model.joints[s.joint]) {
            then[j.qadr] = b.q[j.qadr];
        }
        let loaded = |tree: &Tree<T>, q: &[T]| {
            let mut e = vec![T::of(0.0); model.trees];
            tree.springs(model, q, &mut e, &mut vec![T::of(0.0); model.nv]);
            for j in model.shaky.iter().filter(|s| s.pull > 0.0).map(|s| &model.joints[s.joint]) {
                e[model.tree_of(j.vadr)] -= T::of(2.0) * b.weight[j.vadr] * q[j.qadr];
            }
            e
        };
        let old = loaded(self, &then);
        for again in 0..3 {
            let now = loaded(self, &self.q);
            let mut back = vec![T::of(0.0); model.trees];
            let mut moved = 0;
            for t in 0..model.trees {
                for i in (0..T::N).filter(|i| active[t] >> i & 1 != 0) {
                    let (left, k, c) = split(t, i, &part, &own, (&kinetic, &potential, &cross, &pull));
                    let over = -left - c * c / k.max(1e-300);
                    let gain = (now[t] - old[t]).lane(i);
                    if over > 1e-9 * b.energy[t].lane(i).abs() && gain > 0.0 {
                        // A little more than that, so that some speed is left.
                        let x = if again == 2 { 1.0 } else { (over / gain).min(1.0) };
                        back[t].set_lane(i, x * (1.0 + (1.0 - x) * k / (gain + k)));
                        moved |= 1 << i;
                    }
                }
            }
            if moved == 0 {
                break;
            }
            for s in model.shaky.iter().filter(|s| s.pull > 0.0) {
                let q = model.joints[s.joint].qadr;
                self.q[q] = self.q[q] + back[s.tree] * (then[q] - self.q[q]);
            }
            self.forward(model, None);
            self.restore_flight(model, moved);
            (kinetic, potential, cross, pull) = measure(self);
            (part, own) = self.part_of_joints(model, false);
        }
        // The largest share of that part that keeps to the energy. Where even none of it is not enough, all joints give.
        // In steps so coarse that the whole chain turns far, forces of springs leave another energy in the pose at the end than
        // in the one where they act. No joint can take that back, so then all but the flight of the center of mass gives.
        for level in 0..3 {
            let mut short = vec![0; model.trees];
            for t in 0..model.trees {
                for i in (0..T::N).filter(|i| active[t] >> i & 1 != 0) {
                    let (left, k, c) = split(t, i, &part, &own, (&kinetic, &potential, &cross, &pull));
                    if k > 0.0 && k - 2.0 * c > left {
                        let share = ((c + (c * c + k * left).max(0.0).sqrt()) / k).clamp(-1.0, 1.0);
                        for d in (0..model.nv).filter(|&d| model.tree_of(d) == t) {
                            let v = self.v[d].lane(i) - (1.0 - share) * part[d].lane(i);
                            self.v[d].set_lane(i, v);
                        }
                    }
                    let lacks = left + c * c / k.max(1e-300) < -1e-9 * b.energy[t].lane(i).abs();
                    short[t] |= (lacks as u32) << i;
                }
            }
            if level == 2 || short.iter().all(|&m| m == 0) {
                break;
            }
            active = short;
            self.forward(model, None);
            (kinetic, potential, cross, pull) = measure(self);
            (part, own) = if level == 0 { self.part_of_joints(model, true) } else { self.part_about_center(model, &kinetic) };
        }
        self.budget = Some(b);
        true
    }

    /// What `forces` pull on the joints with springs while the other joints give way. Expects `forward`.
    fn load(&mut self, model: &Model, mut forces: Vec<T>) -> Vec<T> {
        let factors = (self.mass.clone(), self.inv_diag.clone());
        self.compute_mass(model);
        let mass = self.mass.clone();
        let mut sprung = vec![false; model.nv];
        model.shaky.iter().filter(|s| s.pull > 0.0).for_each(|s| sprung[model.joints[s.joint].vadr] = true);
        let mut way = forces.clone();
        for d in (0..model.nv).filter(|&d| sprung[d]) {
            way[d] = T::of(0.0);
            self.mass[model.row_at[d + 1] - 1] = T::of(f64::INFINITY);
        }
        self.factor(model);
        self.solve(model, &mut way);
        for d in 0..model.nv {
            for (m, i) in row(&mass, model, d) {
                match (sprung[d], sprung[i]) {
                    (true, false) => forces[d] -= m * way[i],
                    (false, true) => forces[i] -= m * way[d],
                    _ => (),
                }
            }
        }
        (self.mass, self.inv_diag) = factors;
        forces
    }

    /// The part of the velocities that impulses in the joints with springs, or in `all` joints, could take away until these
    /// joints rest, and twice its energy for each tree. What is left moves as if they were rods: such impulses change no
    /// momentum, and nothing that does not move with these joints. Both parts have separate energies. Expects `forward`, and
    /// writes over the mass matrix.
    fn part_of_joints(&mut self, model: &Model, all: bool) -> (Vec<T>, Vec<T>) {
        self.compute_mass(model);
        let mut sprung = vec![false; model.nv];
        model.shaky.iter().filter(|s| s.pull > 0.0).for_each(|s| sprung[model.joints[s.joint].vadr] = true);
        if all {
            model.joints.iter().filter(|j| j.kind != JointKind::Free).for_each(|j| sprung[j.vadr] = true);
        }
        let zero = T::of(0.0);
        let mut part = vec![zero; model.nv];
        for d in 0..model.nv {
            for (m, i) in row(&self.mass, model, d) {
                match (sprung[d], sprung[i]) {
                    (true, false) => part[i] -= m * self.v[d],
                    (false, true) => part[d] -= m * self.v[i],
                    _ => (),
                }
            }
        }
        let mass = self.mass.clone();
        // Without end: these joints do not move.
        (0..model.nv).filter(|&d| sprung[d]).for_each(|d| self.mass[model.row_at[d + 1] - 1] = T::of(f64::INFINITY));
        self.factor(model);
        self.solve(model, &mut part);
        (0..model.nv).filter(|&d| sprung[d]).for_each(|d| part[d] = self.v[d]);
        let mut own = vec![zero; model.trees];
        for d in 0..model.nv {
            let e = &mut own[model.tree_of(d)];
            *e += mass[model.row_at[d + 1] - 1] * part[d] * part[d];
            row(&mass, model, d).for_each(|(m, i)| *e += T::of(2.0) * m * part[d] * part[i]);
        }
        (part, own)
    }

    /// Joints keep the momentum of a chain that flies, but the same velocities of joints have another momentum in another
    /// pose. So remember it in the one where all forces and impulses acted. Expects that pose, and the new velocities.
    fn remember_flight(&mut self, model: &Model) {
        self.flight.clear();
        for (f, lag) in model.floaters.iter().zip(&self.lag) {
            // The mass matrix M = L' D L times v is the momentum in the rows of a free body, also with what other joints add to its diagonal.
            let mut sum = [T::of(0.0); 3];
            for &(d, up) in &f.dofs {
                let mut y = self.v[d];
                for (l, i) in row(&self.mass, model, d) {
                    y = l.madd(self.v[i], y);
                }
                if self.coasting {
                    // What the motion does by itself changes no momentum either.
                    y -= self.own[d];
                    for (l, i) in row(&self.mass, model, d) {
                        y -= l * self.own[i];
                    }
                }
                y = y * self.mass[model.row_at[d + 1] - 1];
                // Rows start with the coordinates of the free body.
                for (sum, l) in sum.iter_mut().zip(&self.mass[model.row_at[d]..][..up]) {
                    *sum += *l * y;
                }
                if up < 3 {
                    sum[up] += y;
                }
            }
            for (k, sum) in sum.iter_mut().enumerate() {
                *sum -= self.v[f.root + k] * T::of(f.drag);
            }
            let lag = [lag.x, lag.y, lag.z].map(|x| T::from_lanes(|i| if self.coasted >> i & 1 == 1 { 0.0 } else { x.lane(i) }));
            self.flight.push(v3(sum[0] + lag[0], sum[1] + lag[1], sum[2] + lag[2]) * T::of(f.per_mass));
        }
    }

    /// Give it back to `lanes` in the pose at the end of the step. Expects `forward`, and keeps it. Twice is not the same as
    /// once to the last bit, so what happens to one lane must not reach the others.
    pub(crate) fn restore_flight(&mut self, model: &Model, lanes: u32) {
        if model.floaters.is_empty() {
            return;
        }
        for (f, flight) in model.floaters.iter().zip(&self.flight) {
            let mut sum = V3::<T>::default();
            for &b in &f.bodies {
                // As in `SpatialInertia::apply`.
                let (i, v) = (&self.inertia[b], &self.body_v[b]);
                sum = sum + v.l * i.m + v.a.cross(i.mc);
            }
            let lacks = *flight - sum * T::of(f.per_mass);
            let only = |x: T| T::from_lanes(|i| if lanes >> i & 1 == 1 { x.lane(i) } else { 0.0 });
            let lacks = v3(only(lacks.x), only(lacks.y), only(lacks.z));
            for (k, x) in [lacks.x, lacks.y, lacks.z].into_iter().enumerate() {
                self.v[f.root + k] += x;
            }
        }
        // The same sums as in `forward`, to the last bit: whoever calls that again finds the same motion.
        for &b in model.floaters.iter().flat_map(|f| &f.bodies) {
            let parent = model.bodies[b].parent;
            let (mut vel, mut acc) = (self.body_v[parent], self.body_a[parent]);
            for j in &model.joints[model.body_joints[b].clone()] {
                if j.kind == JointKind::Free {
                    let v = &self.v[j.vadr..j.vadr + 6];
                    let (lin, ang) = (v3(v[0], v[1], v[2]), v3(v[3], v[4], v[5]));
                    vel = Sv { a: ang, l: lin + self.pose[b].p.cross(ang) };
                    acc = acc + Sv { a: V3::ZERO.all(), l: lin.cross(ang) };
                } else {
                    let sv = self.s[j.vadr] * self.v[j.vadr];
                    acc = acc + vel.cross_motion(sv);
                    vel = vel + sv;
                }
            }
            (self.body_v[b], self.body_a[b]) = (vel, acc);
        }
    }

    /// The part of the velocities about the center of mass of each tree, if it is free, and twice its energy. The flight of
    /// the center holds the rest. Expects `forward`, and twice the kinetic energy of each tree.
    pub(crate) fn part_about_center(&self, model: &Model, kinetic: &[T]) -> (Vec<T>, Vec<T>) {
        let (mut part, mut own) = (self.v.clone(), kinetic.to_vec());
        for f in &model.floaters {
            let t = model.tree_of(f.root);
            let momentum = f.bodies.iter().fold(V3::<T>::default(), |sum, &b| sum + self.inertia[b].apply(self.body_v[b]).l);
            let flight = momentum * T::of(f.per_mass);
            for (k, x) in [flight.x, flight.y, flight.z].into_iter().enumerate() {
                part[f.root + k] -= x;
            }
            own[t] -= momentum.dot(flight);
        }
        (part, own)
    }

    /// Twice the kinetic energy of the bodies on joints.
    fn moving_energy(&self, model: &Model) -> T {
        let mut moving = T::of(0.0);
        for b in 1..model.bodies.len() {
            if !model.spinning[b] {
                moving += self.body_v[b].dot(self.inertia[b].apply(self.body_v[b]));
            }
        }
        self.with_armatures(model, moving)
    }

    fn with_armatures(&self, model: &Model, mut energy: T) -> T {
        for j in model.joints.iter().filter(|j| !model.spinning[j.body] && j.armature != 0.0) {
            for d in j.vadr..j.vadr + j.nv() {
                energy += self.v[d] * self.v[d] * T::of(j.armature);
            }
        }
        energy
    }

    /// The same for each tree, added to `out`.
    pub(crate) fn energy_of_trees(&self, model: &Model, out: &mut [T]) {
        for b in 1..model.bodies.len() {
            if let Some(d) = model.body_last_dof[b].filter(|_| !model.spinning[b]) {
                out[model.dof_tree[d] as usize] += self.body_v[b].dot(self.inertia[b].apply(self.body_v[b]));
            }
        }
        for j in model.joints.iter().filter(|j| !model.spinning[j.body] && j.armature != 0.0) {
            for d in j.vadr..j.vadr + j.nv() {
                out[model.dof_tree[d] as usize] += self.v[d] * self.v[d] * T::of(j.armature);
            }
        }
    }

    /// Acceleration without any force. Expects `forward`. Takes the place of `bias`.
    #[inline(never)]
    fn own_acceleration(&mut self, model: &Model) -> Vec<T> {
        self.compute_bias(model, true, false);
        self.compute_mass(model);
        self.factor(model);
        let mut a = std::mem::take(&mut self.bias);
        a.iter_mut().for_each(|x| *x = -*x);
        self.solve(model, &mut a);
        a
    }

    /// Move on for `dt` without any force, with fourth order, as in `Sim::step_rk4`.
    fn drift(&mut self, model: &Model, dt: f64) {
        let (q0, v0) = (self.q.clone(), self.v.clone());
        let zero = vec![T::of(0.0); model.nv];
        let (mut way, mut change, mut offset) = (zero.clone(), zero.clone(), zero);
        // (weight of this stage, time of the next one)
        for (weight, next) in [(1.0, 0.5), (2.0, 0.5), (2.0, 1.0), (1.0, 0.0)] {
            self.forward(model, None);
            let a = self.own_acceleration(model);
            let mut rate = self.v.clone();
            for j in model.joints.iter().filter(|j| j.kind == JointKind::Free) {
                let r = j.vadr + 3;
                let (th, w) = (v3(offset[r], offset[r + 1], offset[r + 2]), v3(rate[r], rate[r + 1], rate[r + 2]));
                let c = th.cross(w);
                let fixed = w - c * T::of(0.5) + th.cross(c) * T::of(1.0 / 12.0);
                (rate[r], rate[r + 1], rate[r + 2]) = (fixed.x, fixed.y, fixed.z);
            }
            for d in 0..model.nv {
                way[d] += rate[d] * T::of(weight / 6.0);
                change[d] += a[d] * T::of(weight / 6.0 * dt);
                if next > 0.0 {
                    offset[d] = rate[d] * T::of(next * dt);
                    self.v[d] = v0[d] + a[d] * T::of(next * dt);
                }
            }
            self.bias = a;
            self.q.copy_from_slice(&q0);
            Tree::advance(&mut self.q, if next > 0.0 { &rate } else { &way }, model, if next > 0.0 { next * dt } else { dt });
        }
        for (v, (v0, change)) in self.v.iter_mut().zip(v0.iter().zip(&change)) {
            *v = *v0 + *change;
        }
    }

    /// All that the contact solver needs whatever touches. Expects the factored mass matrix.
    pub(crate) fn prepare(&mut self, model: &Model) {
        for d in 0..model.nv {
            self.root[d] = self.mass[model.row_at[d + 1] - 1].root();
            self.inv_root[d] = self.root[d] * self.inv_diag[d];
            let x = row(&self.mass, model, d).fold(self.v[d], |x, (l, i)| l.madd(self.v[i], x));
            self.free_w[d] = x * self.root[d];
        }
        let n = model.dry.len();
        for a in 0..n {
            let (at, end) = (model.dry_at[a], model.dry_at[a + 1]);
            let (before, x) = self.dry_column[..end].split_at_mut(at);
            unit_impulse(&self.mass, &self.inv_root, model, model.dry[a], x);
            let own = x.iter().fold(T::of(0.0), |sum, x| x.madd(*x, sum));
            self.dry_influence[a * n + a] = own;
            for b in 0..a {
                let y = &before[model.dry_at[b]..][..model.dry_shared[a * n + b]];
                let sum = y.iter().zip(&*x).fold(T::of(0.0), |sum, (y, x)| y.madd(*x, sum));
                self.dry_influence[a * n + b] = sum;
                self.dry_influence[b * n + a] = sum;
            }
        }
    }

    /// Add actuator forces times `scale`.
    pub(crate) fn add_drives(&self, model: &Model, out: &mut [T], scale: f64) {
        for (a, &ctrl) in model.actuators.iter().zip(&self.ctrl) {
            let j = &model.joints[a.joint];
            let f = match a.drive {
                Drive::Force { gear } => T::of(gear) * ctrl,
                Drive::Position { kp } => T::of(kp) * (ctrl - self.q[j.qadr]),
            };
            let f = if a.damping > 0.0 { f - T::of(a.damping) * self.v[j.vadr] } else { f };
            out[j.vadr] += T::of(scale) * f.clamp(T::of(-a.max_force), T::of(a.max_force));
        }
    }

    /// Let springs and servos that are too stiff for the time step act with a force from later in the step.
    ///
    /// One that acts with its force at the start of the step, and moves with the new velocity, damps nothing. That is
    /// stable as long as M - K dt^2 / 4 is positive, with the mass matrix M (and half of what damping adds to it) and the
    /// stiffness K of all joints. The sum of z = k dt^2 (M^-1)_dd over the joints is at least the largest eigenvalue of
    /// M^-1 K dt^2, so a sum below 4 is enough. Where it is above 3 in the present pose, joints with z above the share h
    /// of 3 that each may have look the part a = 1 - h / z of the step ahead. Then (1 - 2 a) z is at most h, so that the
    /// sum over all (of the positive ones) is below 4 again. Between 3 and 3.5 that fades in, so that rounding changes little.
    ///
    /// Near that limit a swing has up to 14 times the energy in one state that it has in another of the same swing. Where
    /// the inertia changes with the pose, it goes from one swing to another, and the budget of `limit` holds little. There
    /// joints look ahead from a third of it on, whatever their speed: what turns on and off with a swing drives it.
    ///
    /// Motors that act through this never give more than their largest force: all are solved together, and then again with
    /// those at their limit that would have needed more. Contacts come later and are not in that.
    ///
    /// Expects the mass matrix with damping, not factored. Leaves it factored, and turns the impulses `out` into changes of
    /// the velocities.
    #[inline(never)]
    fn hold(&mut self, model: &Model, out: &mut [T]) {
        let zero = T::of(0.0);
        let dt = model.dt;
        let mut whole = std::mem::take(&mut self.whole);
        whole.clone_from(&self.mass);
        let mut looks = std::mem::take(&mut self.looks);
        looks.clear();
        looks.resize(model.joints.len(), zero);
        if model.shaky.iter().any(|s| s.pull > 0.0) {
            self.look_ahead(model, &mut looks);
        }
        let force = |t: &Tree<T>, a: &Actuator, ctrl: T| {
            let j = &model.joints[a.joint];
            match a.drive {
                Drive::Position { kp } => (kp, T::of(kp) * (ctrl - t.q[j.qadr])),
                Drive::Force { gear } => (0.0, T::of(gear) * ctrl),
            }
        };
        let mut held = std::mem::take(&mut self.held);
        // Motors that act through this, with the slope of their force over the speed; and what they gave to `out`.
        let mut motors: Vec<(usize, T, u32, T)> = vec![];
        for s in &model.shaky {
            let (j, look) = (&model.joints[s.joint], looks[s.joint]);
            out[j.vadr] -= look * T::of(dt * dt * j.stiffness) * self.v[j.vadr];
            for (i, a) in model.actuators.iter().enumerate().filter(|(_, a)| a.joint == s.joint) {
                let (kp, own) = force(self, a, self.ctrl[i]);
                if kp > 0.0 || a.damping > 0.0 {
                    let start = if a.damping > 0.0 { own - T::of(a.damping) * self.v[j.vadr] } else { own };
                    out[j.vadr] -= T::of(dt) * start.clamp(T::of(-a.max_force), T::of(a.max_force));
                    motors.push((i, look * T::of(dt * kp) + T::of(a.damping), 0, zero));
                }
            }
        }
        let base = out.to_vec();
        for pass in 0..3 {
            self.mass.clone_from(&whole);
            out.copy_from_slice(&base);
            held.clear();
            held.resize(model.nv, zero);
            for s in &model.shaky {
                held[model.joints[s.joint].vadr] = looks[s.joint] * T::of(dt * dt * model.joints[s.joint].stiffness);
            }
            for &(i, slows, full, most) in &motors {
                let a = &model.actuators[i];
                let d = model.joints[a.joint].vadr;
                let ahead = force(self, a, self.ctrl[i]).1 - slows * self.v[d];
                out[d] += T::of(dt) * T::from_lanes(|k| if full >> k & 1 == 1 { most.lane(k) } else { ahead.lane(k) });
                held[d] += T::of(dt) * T::from_lanes(|k| if full >> k & 1 == 1 { 0.0 } else { slows.lane(k) });
            }
            (0..model.nv).for_each(|d| self.mass[model.row_at[d + 1] - 1] += held[d]);
            self.factor(model);
            self.solve(model, out);
            let over = |&(i, slows, full, _): &(usize, T, u32, T)| {
                let a = &model.actuators[i];
                let d = model.joints[a.joint].vadr;
                let end = force(self, a, self.ctrl[i]).1 - slows * (self.v[d] + out[d]);
                (0..T::N).filter(|&k| full >> k & 1 == 0 && end.lane(k).abs() > a.max_force * (1.0 + 1e-6)).fold(0u32, |m, k| m | 1 << k)
            };
            if pass == 2 {
                break;
            }
            let over = motors.iter().map(over).fold(0, |m, x| m | x);
            if over == 0 {
                break;
            }
            if pass == 1 {
                // The search did not end in time. What it found for all motors is within their limits.
                motors.iter_mut().for_each(|m| m.2 |= over);
                continue;
            }
            // Some would need more than they have. Which ones is a convex problem: one motor after the other gives what it needs
            // against all others, within its limit. Those that end at it do so for the step.
            self.mass.clone_from(&whole);
            for s in &model.shaky {
                let j = &model.joints[s.joint];
                self.mass[model.row_at[j.vadr + 1] - 1] += looks[s.joint] * T::of(dt * dt * j.stiffness);
            }
            self.factor(model);
            out.copy_from_slice(&base);
            self.solve(model, out);
            let n = motors.len();
            let at: Vec<usize> = motors.iter().map(|m| model.joints[model.actuators[m.0].joint].vadr).collect();
            let mut pull = vec![zero; n * n];
            for (a, &d) in at.iter().enumerate() {
                let mut x = vec![zero; model.nv];
                x[d] = T::of(dt);
                self.solve(model, &mut x);
                (0..n).for_each(|b| pull[a * n + b] = x[at[b]]);
            }
            let own: Vec<T> = motors.iter().map(|m| force(self, &model.actuators[m.0], self.ctrl[m.0]).1).collect();
            // Only where it is needed, so that copies do not depend on each other.
            for k in (0..T::N).filter(|k| over >> k & 1 == 1) {
                let mut v: Vec<f64> = at.iter().map(|&d| (self.v[d] + out[d]).lane(k)).collect();
                let mut f = vec![0.0f64; n];
                let mut full = vec![false; n];
                let mut same = 0;
                for _ in 0..LIMITED {
                    let (mut differs, mut change_of, mut most_of) = (false, 0.0f64, 0.0f64);
                    for (a, m) in motors.iter().enumerate() {
                        let (slows, most) = (m.1.lane(k), model.actuators[m.0].max_force);
                        let need = (own[a].lane(k) - slows * (v[a] - pull[a * n + a].lane(k) * f[a])) / (1.0 + slows * pull[a * n + a].lane(k));
                        let new = need.max(-most).min(most);
                        differs |= full[a] != (need.abs() > most);
                        full[a] = need.abs() > most;
                        let change = new - f[a];
                        f[a] = new;
                        (change_of, most_of) = (change_of.max(change.abs()), most_of.max(new.abs()));
                        (0..n).for_each(|b| v[b] += pull[a * n + b].lane(k) * change);
                    }
                    same = if differs { 0 } else { same + 1 };
                    if same >= 8 && change_of <= 1e-4 * most_of {
                        break;
                    }
                }
                for (a, m) in motors.iter_mut().enumerate() {
                    m.2 |= (full[a] as u32) << k;
                    m.3.set_lane(k, f[a]);
                }
            }
        }
        self.whole = whole;
        self.held = held;
        self.looks = looks;
    }

    /// How far each joint looks into the step, as a share of it. Changes the mass matrix.
    fn look_ahead(&mut self, model: &Model, looks: &mut [T]) {
        let zero = T::of(0.0);
        for j in &model.joints {
            let half = T::of(0.5 * model.dt * j.damping);
            (j.vadr..j.vadr + j.nv()).for_each(|d| self.mass[model.row_at[d + 1] - 1] -= half);
        }
        self.factor(model);
        // For each joint its diagonal entry of the inverse mass matrix.
        let mut gives = vec![zero; model.shaky.len()];
        let mut sums = vec![[0.0f64; 8]; model.trees];
        let mut x = vec![zero; model.nv];
        for (g, s) in gives.iter_mut().zip(&model.shaky) {
            let d = model.joints[s.joint].vadr;
            let chain = &model.row_dofs[model.row_at[d]..model.row_at[d + 1]];
            x[d] = T::of(1.0);
            for &i in chain.iter().rev() {
                let own = std::mem::replace(&mut x[i as usize], zero);
                *g = (own * own).madd(self.inv_diag[i as usize], *g);
                row(&self.mass, model, i as usize).for_each(|(l, k)| x[k] = (-l).madd(own, x[k]));
            }
            // Without inertia of its own: as stiff as can be.
            let lanes = *g;
            *g = T::from_lanes(|i| if lanes.lane(i) > 0.0 && lanes.lane(i).is_finite() { lanes.lane(i) } else { 1e30 });
            (0..T::N).for_each(|i| sums[s.tree][i] += s.pull * g.lane(i));
        }
        for (g, s) in gives.iter().zip(&model.shaky) {
            let sum = &sums[s.tree];
            looks[s.joint] = T::from_lanes(|i| {
                let need = (2.0 * (sum[i] - s.most)).clamp(0.0, 1.0);
                if s.pull > 0.0 && need > 0.0 { need * (1.0 - s.share / (s.pull * g.lane(i))).max(0.0) } else { 0.0 }
            });
        }
    }

    /// Move `q` along velocity `v` for `dt`.
    pub(crate) fn advance(q: &mut [T], v: &[T], model: &Model, dt: f64) {
        model.joints.iter().for_each(|j| Tree::advance_joint(q, v, j, dt));
    }

    #[inline(always)]
    fn advance_joint(q: &mut [T], v: &[T], j: &Joint, dt: f64) {
        let (qa, va) = (j.qadr, j.vadr);
        if j.kind != JointKind::Free {
            q[qa] += T::of(dt) * v[va];
            return;
        }
        for k in 0..3 {
            q[qa + k] += T::of(dt) * v[va + k];
        }
        let mut new = [Quat::IDENTITY; 8];
        for (i, new) in new[..T::N].iter_mut().enumerate() {
            let w = v3(v[va + 3], v[va + 4], v[va + 5]).lane(i);
            let q = &q[qa + 3..qa + 7];
            let old = Quat { w: q[0], v: v3(q[1], q[2], q[3]) }.lane(i);
            *new = (Quat::from_rotvec(w * dt) * old).normalized();
        }
        q[qa + 3] = T::from_lanes(|i| new[i].w);
        q[qa + 4] = T::from_lanes(|i| new[i].v.x);
        q[qa + 5] = T::from_lanes(|i| new[i].v.y);
        q[qa + 6] = T::from_lanes(|i| new[i].v.z);
    }

    /// Let free bodies turn by themselves for a time step. Afterwards `v` holds their velocities at its end, and
    /// `flights` where they are then. Contacts start from there, and `land` adds what they change.
    fn fly(&mut self, model: &Model) {
        let dt = T::of(model.dt);
        for (spin, flight) in model.spins.iter().zip(&mut self.flights) {
            let j = &model.joints[spin.joint];
            let (q, v) = (&self.q[j.qadr..j.qadr + 7], &mut self.v[j.vadr..j.vadr + 6]);
            let kick = v3(v[3], v[4], v[5]);
            let pose = Quat { w: q[3], v: v3(q[4], q[5], q[6]) }.normalized();
            let (new, after) = spin.fly(pose, kick, model.dt);
            // Contacts see the velocity after the flight, so that what rolls keeps rolling at its end. But their impulses
            // act before it: where a body turns far in a step, that would add energy, and they see the one before it.
            let part = (T::of(1.0) - kick.dot(kick) * T::of(model.dt * model.dt / (FAST_TURN * FAST_TURN))).clamp(T::of(0.0), T::of(1.0));
            let w = kick + (after - kick) * part;
            // The center of mass moves straight on.
            let arm = pose.rotate(spin.com.all());
            let speed = v3(v[0], v[1], v[2]) + kick.cross(arm);
            let at = v3(q[0], q[1], q[2]) + arm + speed * dt;
            *flight = Flight { com: at, q: new, speed, w, kick, arm };
            let u = speed - w.cross(arm);
            v.copy_from_slice(&[u.x, u.y, u.z, w.x, w.y, w.z]);
        }
        for &(g, k, radius) in &model.flying {
            let Flight { speed, w, kick, .. } = &self.flights[k];
            let spin = w.dot(*w).clamp(kick.dot(*kick), T::of(f64::INFINITY)).root();
            self.way[g] = (speed.dot(*speed).root() + spin * T::of(SPIN_SPARE * radius)) * dt;
        }
        // Most robots are slow, as their velocities before this step tell: then contacts within the margin are enough.
        let (mut hasty, most) = (0, T::of((0.5 * crate::sim::MARGIN / model.dt).powi(2)));
        for &(g, radius) in &model.links {
            let v = self.body_v[model.geoms[g].body];
            let u = v.velocity_at(self.geom_pose[g].p);
            let fast = (u.dot(u) + v.a.dot(v.a) * T::of((SPIN_SPARE * radius).powi(2))).above(most);
            hasty |= fast;
            self.way[g] = T::from_lanes(|i| (fast >> i & 1) as f64);
        }
        if hasty != 0 {
            self.find_twists(model, |b, body_v| body_v[b]);
            for &(g, radius) in &model.links {
                self.way[g] = self.way[g] * self.link_course(model, g, radius).0;
            }
        }
    }

    /// Velocities of the bodies that `Model::links` are on, from those of the joints now, about the origin of the world.
    /// `base` knows those of bodies without joints.
    pub(crate) fn find_twists(&mut self, model: &Model, base: impl Fn(usize, &[Sv<T>]) -> Sv<T>) {
        for &b in &model.link_bodies {
            if model.chain(b).is_empty() {
                self.twists[b] = base(b, &self.body_v);
                continue;
            }
            let up = model.bodies[b].parent;
            let mut v = if up == WORLD { Sv { a: V3::ZERO.all(), l: V3::ZERO.all() } } else { self.twists[up] };
            for j in &model.joints[model.body_joints[b].clone()] {
                for d in j.vadr..j.vadr + j.nv() {
                    v = v + self.s[d] * self.v[d];
                }
            }
            self.twists[b] = v;
        }
    }

    /// How far a geom on joints goes in this step, and that in the two parts of `Sim::course`.
    pub(crate) fn link_course(&self, model: &Model, g: usize, radius: f64) -> (T, (V3<T>, T)) {
        let (v, dt) = (self.twists[model.geoms[g].body], T::of(model.dt));
        let way = v.velocity_at(self.geom_pose[g].p) * dt;
        let (far, turn) = (way.dot(way).root(), v.a.dot(v.a).root() * dt);
        // It goes along an arc.
        let more = turn * (T::of(SPIN_SPARE * radius) + far * T::of(0.125));
        (far + more, (way, more))
    }

    /// Move `q` along `v` to the end of the time step. With the velocities before it, along their mean, which is
    /// second-order accurate where forces hardly change.
    pub(crate) fn land(&mut self, model: &Model, start: Option<&[T]>) {
        self.remember_flight(model);
        let (dt, half) = (model.dt, T::of(0.5));
        let mean: Option<Vec<T>> = start.map(|v0| v0.iter().zip(&self.v).map(|(a, b)| half * (*a + *b)).collect());
        let bent: Option<Vec<T>> = self.coasting.then(|| self.v.iter().zip(&self.arc).map(|(v, a)| *v + *a).collect());
        let along = mean.as_deref().or(bent.as_deref()).unwrap_or(&self.v);
        for j in model.joints.iter().filter(|j| !(j.kind == JointKind::Free && model.spinning[j.body])) {
            Tree::advance_joint(&mut self.q, along, j, dt);
        }
        for (spin, f) in model.spins.iter().zip(&self.flights) {
            let j = &model.joints[spin.joint];
            let (q, v) = (&mut self.q[j.qadr..j.qadr + 7], &mut self.v[j.vadr..j.vadr + 6]);
            let w = v3(v[3], v[4], v[5]);
            let speed = v3(v[0], v[1], v[2]) + w.cross(f.arm);
            let (mut shift, mut turn) = (speed - f.speed, w - f.w);
            if let Some(v0) = start {
                let v0 = &v0[j.vadr..j.vadr + 6];
                let w0 = v3(v0[3], v0[4], v0[5]);
                shift = (shift - (f.speed - v3(v0[0], v0[1], v0[2]) - w0.cross(f.arm))) * half;
                turn = (turn - (f.kick - w0)) * half;
            }
            // Impulses change the angular momentum at the start of the step. From there the body turns by itself: to add
            // the change of the velocity to the one at the end would change the momentum of the turned body, and for a
            // thin rod the energy many times.
            let pose = Quat { w: q[3], v: v3(q[4], q[5], q[6]) }.unit();
            let (new, w) = if start.is_some() {
                (spin.fly(pose, f.kick + turn, dt).0, spin.fly(pose, f.kick + (w - f.w), dt).1)
            } else {
                spin.fly(pose, f.kick + turn, dt)
            };
            let com = f.com + shift * T::of(dt);
            let arm = new.rotate(spin.com.all());
            let (p, u) = (com - arm, speed - w.cross(arm));
            q.copy_from_slice(&[p.x, p.y, p.z, new.w, new.v.x, new.v.y, new.v.z]);
            v.copy_from_slice(&[u.x, u.y, u.z, w.x, w.y, w.z]);
        }
    }

    /// Call `found(world, pair)` for the pairs of geoms that are close enough to look at.
    pub(crate) fn near_pairs(&self, model: &Model, mut found: impl FnMut(usize, u32)) {
        let all = (1u32 << T::N) - 1;
        for (k, (&(a, b), &reach)) in model.pairs.iter().zip(&model.pair_reach).enumerate() {
            let (pa, pb) = (&self.geom_pose[a], &self.geom_pose[b]);
            let d = pb.p - pa.p;
            let way = if model.pair_flies[k] == Flies::Yes { self.way[a] + self.way[b] } else { T::of(0.0) };
            let reach = T::of(reach) + way;
            let mut far = d.dot(d).above(reach * reach);
            if far == all {
                continue;
            }
            if let Shape::Plane = model.geoms[a].shape {
                let r = model.geoms[b].shape.bounding_radius();
                far |= d.dot(pa.q.rotate(V3::Z.all())).above(T::of(r + MARGIN) + self.way[b]);
            }
            for i in (0..T::N).filter(|i| far >> i & 1 == 0) {
                found(i, k as u32);
            }
        }
    }
}
