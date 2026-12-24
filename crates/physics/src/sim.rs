//! Articulated rigid-body dynamics in generalized coordinates.
//!
//! One step: forward kinematics, mass matrix (composite rigid body), bias forces
//! (recursive Newton-Euler), sparse LTDL factorization, collision detection,
//! projected Gauss-Seidel on contacts and joint limits, semi-implicit Euler.

use std::sync::Arc;

use crate::collide::{collide, Hit};
use crate::math::*;
use crate::model::*;

/// Fraction of position error corrected per step.
const ERP: f64 = 0.2;
/// Slower impacts do not bounce (m/s).
const BOUNCE_SPEED: f64 = 0.2;
/// Penetration left uncorrected so resting contacts persist.
const SLOP: f64 = 5e-4;
/// Cap on the separation speed used to correct penetration (m/s).
const MAX_PUSH: f64 = 1.0;
/// Contacts are solved once a pass changes no contact speed by more than this part of what gravity
/// adds in a step.
const SOLVED: f64 = 1e-5;
/// Passes over the contacts before Newton steps take over.
const SWEEPS: usize = 3;
/// How hard contacts push back in Newton steps, relative to what stops one body.
const STIFF: f64 = 1e3;
/// Contacts are created slightly before touching.
pub(crate) const MARGIN: f64 = 0.01;

#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub geom_a: usize,
    pub geom_b: usize,
    pub p: V3,
    /// Unit normal from A to B.
    pub n: V3,
    pub gap: f64,
    pub friction: f64,
    pub bounce: f64,
    /// Impulse of the last step: normal, tangent 1, tangent 2 (N s).
    pub impulse: [f64; 3],
    /// How fast the surfaces approached each other before the last step (m/s).
    pub approach: f64,
    feature: u32,
}

#[derive(Clone)]
pub struct Sim {
    pub model: Arc<Model>,
    pub time: f64,
    pub q: Vec<f64>,
    pub v: Vec<f64>,
    pub ctrl: Vec<f64>,
    /// External generalized force, persistent until changed.
    pub qfrc: Vec<f64>,
    /// External world-frame (force, torque about the center of mass) per body.
    pub xfrc: Vec<(V3, V3)>,
    pub pose: Vec<Pose>,
    /// Poses of the geoms that can touch something. All others are at `pose[g.body] * g.local`.
    geom_pose: Vec<Pose>,
    /// Rotation of each body as a matrix.
    turn: Vec<M3>,
    /// Pose of each body in its parent when all joints are zero; starts as in the model.
    local: Vec<Pose>,
    /// Velocity (of the origin, angular) of still bodies that are being moved, now and wanted.
    glide: Vec<(V3, V3)>,
    glide_next: Vec<(V3, V3)>,
    /// Their acceleration during the current step.
    surge: Vec<(V3, V3)>,
    /// Is any of those nonzero?
    gliding: bool,
    pub contacts: Vec<Contact>,

    s: Vec<Sv>,
    body_v: Vec<Sv>,
    body_a: Vec<Sv>,
    inertia: Vec<SpatialInertia>,
    composite: Vec<SpatialInertia>,
    force: Vec<Sv>,
    /// Mass matrix, later its factors, see `Model::row_at`.
    mass: Vec<f64>,
    /// Inverse of the diagonal D of the factored mass matrix.
    inv_diag: Vec<f64>,
    bias: Vec<f64>,
    hits: Vec<Hit>,
    old_contacts: Vec<Contact>,
    /// Limits and dry friction of joints, and the numbers of their rows.
    limits: Vec<Row>,
    column: Vec<f64>,
    column_dof: Vec<u32>,
    /// Contacts as the solver sees them, and the numbers of their rows.
    touches: Vec<Touch>,
    packed: Vec<[f64; 4]>,
    packed_dof: Vec<u32>,
    /// Impulses of the last step on each joint: dry friction, lower limit, upper limit.
    joint_impulse: Vec<[f64; 3]>,
    /// Square roots of the diagonal of the factored mass matrix, and their inverses.
    root: Vec<f64>,
    inv_root: Vec<f64>,
    /// Velocities as the solver sees them, see `solve_constraints`. Then: before it, their
    /// conjugate search direction, and before the current sweep.
    w: Vec<f64>,
    free_w: Vec<f64>,
    search_w: Vec<f64>,
    start_w: Vec<f64>,
    newton: Newton,
    /// `q` and `v` of the last `forward`, and whether anything else changed since.
    seen: (Vec<f64>, Vec<f64>),
    stale: bool,
}

/// One contact in the solver: a normal and two tangents. The fourth lanes are padding, so that
/// vector units fit.
#[derive(Clone, Copy)]
struct Touch {
    /// First entry in `packed`, and their number.
    at: usize,
    len: usize,
    friction: f64,
    lambda: [f64; 4],
    /// Desired velocities.
    target: [f64; 4],
    /// Velocity change per impulse, and its inverse.
    diag: [f64; 4],
    inv_diag: [f64; 4],
    /// Effect of the normal impulse on the two tangent velocities.
    cross: [f64; 2],
    /// What the last sweep added to `lambda`, and the conjugate search direction.
    step: [f64; 4],
    search: [f64; 4],
}

/// a * b + c, fused where that is a single instruction.
#[inline(always)]
fn madd(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

impl Touch {
    /// Velocity along the normal and the tangents.
    #[inline(always)]
    fn velocity(&self, packed: &[[f64; 4]], dofs: &[u32], w: &[f64]) -> [f64; 4] {
        let (packed, dofs) = (&packed[self.at..self.at + self.len], &dofs[self.at..self.at + self.len]);
        // Two sums side by side, as each addition has to wait for the one before.
        let mut sum = [[0.0; 4]; 2];
        let half = self.len / 2;
        let ((p0, p1), (d0, d1)) = (packed.split_at(half), dofs.split_at(half));
        for ((a, &i), (b, &j)) in p0.iter().zip(d0).zip(p1.iter().zip(d1)) {
            let (x, y) = (w[i as usize], w[j as usize]);
            for k in 0..4 {
                sum[0][k] = madd(a[k], x, sum[0][k]);
                sum[1][k] = madd(b[k], y, sum[1][k]);
            }
        }
        if self.len % 2 == 1 {
            let (a, x) = (packed[self.len - 1], w[dofs[self.len - 1] as usize]);
            for k in 0..4 {
                sum[0][k] = madd(a[k], x, sum[0][k]);
            }
        }
        std::array::from_fn(|k| sum[0][k] + sum[1][k])
    }
    /// Apply three impulses to the velocities.
    #[inline(always)]
    fn push(&self, d: [f64; 4], packed: &[[f64; 4]], dofs: &[u32], w: &mut [f64]) {
        let range = self.at..self.at + self.len;
        for (p, &i) in packed[range.clone()].iter().zip(&dofs[range]) {
            let w = &mut w[i as usize];
            *w = madd(p[0], d[0], madd(p[1], d[1], madd(p[2], d[2], *w)));
        }
    }
}

/// Work space of the Newton steps of the contact solver.
#[derive(Clone, Default)]
struct Newton {
    /// Whether this step may use it.
    useful: bool,
    /// Steps to go without, and how many the last failure cost.
    rest: u32,
    failed: u32,
    /// Lower triangle by rows; row `i` starts to be nonzero at column `first[i]`.
    h: Vec<f64>,
    first: Vec<usize>,
    x: Vec<f64>,
    plans: Vec<Option<Plan>>,
    /// Impulses and velocities before the step.
    lambda: Vec<[f64; 4]>,
    limit_lambda: Vec<f64>,
    v: Vec<f64>,
}

/// A joint limit or dry friction in the solver.
#[derive(Clone, Copy)]
struct Row {
    /// First entry in `column`, and their number.
    at: usize,
    len: usize,
    /// Direction in which it pushes.
    sign: f64,
    diag: f64,
    inv_diag: f64,
    /// Desired velocity.
    target: f64,
    lambda: f64,
    /// Dry friction pushes either way, up to this impulse. 0 for limits: those only push.
    bound: f64,
    step: f64,
    search: f64,
    /// Where `joint_impulse` keeps its impulse.
    joint: usize,
    kind: usize,
}

impl Sim {
    pub fn new(model: Arc<Model>) -> Sim {
        assert!(!model.body_joints.is_empty(), "call Model::finalize before simulating");
        let (nb, nv) = (model.bodies.len(), model.nv);
        let mut sim = Sim {
            time: 0.0,
            q: vec![0.0; model.nq],
            v: vec![0.0; nv],
            ctrl: vec![0.0; model.actuators.len()],
            qfrc: vec![0.0; nv],
            xfrc: vec![(V3::ZERO, V3::ZERO); nb],
            pose: vec![Pose::default(); nb],
            geom_pose: model.geoms.iter().map(|g| g.local).collect(),
            turn: vec![Quat::IDENTITY.matrix(); nb],
            local: vec![Pose::default(); nb],
            glide: vec![(V3::ZERO, V3::ZERO); nb],
            glide_next: vec![(V3::ZERO, V3::ZERO); nb],
            surge: vec![(V3::ZERO, V3::ZERO); nb],
            gliding: false,
            contacts: vec![],
            s: vec![Sv::default(); nv],
            body_v: vec![Sv::default(); nb],
            body_a: vec![Sv::default(); nb],
            inertia: vec![SpatialInertia::default(); nb],
            composite: vec![SpatialInertia::default(); nb],
            force: vec![Sv::default(); nb],
            mass: vec![0.0; model.row_dofs.len()],
            inv_diag: vec![0.0; nv],
            bias: vec![0.0; nv],
            hits: vec![],
            old_contacts: vec![],
            limits: vec![],
            column: vec![],
            column_dof: vec![],
            touches: vec![],
            packed: vec![],
            packed_dof: vec![],
            joint_impulse: vec![[0.0; 3]; model.joints.len()],
            root: vec![0.0; nv],
            inv_root: vec![0.0; nv],
            w: vec![0.0; nv],
            free_w: vec![0.0; nv],
            search_w: vec![0.0; nv],
            start_w: vec![0.0; nv],
            newton: Newton::default(),
            seen: (vec![], vec![]),
            stale: true,
            model,
        };
        sim.reset();
        sim
    }

    /// The model, without holding a borrow of `self`. Cloning the Arc instead would make all
    /// threads fight over its reference count in every step.
    fn shared_model<'a>(&self) -> &'a Model {
        // SAFETY: private, and callers do not replace `self.model` while they use the result, so
        // the Arc keeps the model alive. A Model behind an Arc is never changed.
        unsafe { &*Arc::as_ptr(&self.model) }
    }

    /// Return to the model's default configuration at rest.
    pub fn reset(&mut self) {
        let model = self.shared_model();
        self.time = 0.0;
        self.q.fill(0.0);
        self.v.fill(0.0);
        self.ctrl.fill(0.0);
        self.qfrc.fill(0.0);
        self.xfrc.fill((V3::ZERO, V3::ZERO));
        self.contacts.clear();
        self.joint_impulse.fill([0.0; 3]);
        (self.newton.rest, self.newton.failed) = (0, 0);
        for (own, b) in self.local.iter_mut().zip(&model.bodies) {
            *own = b.local;
        }
        for x in [&mut self.glide, &mut self.glide_next, &mut self.surge] {
            x.fill((V3::ZERO, V3::ZERO));
        }
        self.gliding = false;
        for j in &model.joints {
            if j.kind == JointKind::Free {
                let local = model.bodies[j.body].local;
                self.set_free(j, local);
            }
        }
        self.forward();
    }

    fn set_free(&mut self, j: &Joint, pose: Pose) {
        let (p, q) = (pose.p, pose.q);
        self.q[j.qadr..j.qadr + 7].copy_from_slice(&[p.x, p.y, p.z, q.w, q.v.x, q.v.y, q.v.z]);
    }

    /// Place a free body. Call `forward` afterwards to refresh derived poses.
    pub fn set_free_pose(&mut self, joint: usize, pose: Pose) {
        let j = self.model.joints[joint];
        assert!(j.kind == JointKind::Free, "joint {joint} is not free");
        self.set_free(&j, pose);
    }

    /// Move a body that has no joints and is attached to the world, along with everything
    /// attached to it, until the next `reset`. Call `forward` afterwards.
    pub fn place(&mut self, body: usize, pose: Pose) {
        assert!(self.model.stands_still(body), "body {body} is not a still body of the world");
        self.local[body] = pose;
        self.stale = true;
    }

    /// Move a still body (see `place`) with this velocity of its origin and angular velocity,
    /// both in the world frame, until changed. Nothing it touches or carries slows it down.
    pub fn glide(&mut self, body: usize, linear: V3, angular: V3) {
        assert!(self.model.stands_still(body), "body {body} is not a still body of the world");
        self.glide_next[body] = (linear, angular);
        self.gliding |= self.glide_next[body] != (V3::ZERO, V3::ZERO);
    }

    /// Velocity that the point `p` of `body` has from the moving base it is attached to: its mean
    /// over the coming step, so that turning bases do not fling their load outward.
    fn base_velocity(&self, body: usize, p: V3) -> V3 {
        if body == WORLD {
            return V3::ZERO;
        }
        let root = self.model.root_of(body);
        let (linear, angular) = self.glide[root];
        if angular == V3::ZERO {
            return linear;
        }
        let (r, dt) = (p - self.pose[root].p, self.model.dt);
        linear + (Quat::from_rotvec(angular * dt).rotate(r) - r) * (1.0 / dt)
    }

    /// Carry moving bases along for `dt`.
    fn advance_bases(&mut self, dt: f64) {
        if self.gliding {
            for (pose, (linear, angular)) in self.local.iter_mut().zip(&self.glide) {
                pose.p += *linear * dt;
                if *angular != V3::ZERO {
                    pose.q = (Quat::from_rotvec(*angular * dt) * pose.q).normalized();
                }
            }
        }
    }

    pub fn joint_q(&self, joint: usize) -> f64 {
        self.q[self.model.joints[joint].qadr]
    }
    pub fn joint_v(&self, joint: usize) -> f64 {
        self.v[self.model.joints[joint].vadr]
    }
    pub fn angular_velocity(&self, body: usize) -> V3 {
        self.body_v[body].a
    }
    /// World velocity of a world point attached to `body`.
    pub fn velocity_at(&self, body: usize, p: V3) -> V3 {
        self.body_v[body].velocity_at(p)
    }

    /// Recompute poses and body velocities from `q` and `v`.
    pub fn forward(&mut self) {
        let model = &*self.model;
        for b in 1..model.bodies.len() {
            let body = &model.bodies[b];
            let (parent, local) = (self.pose[body.parent], self.local[b]);
            let mut turn = self.turn[body.parent];
            let mut pose = Pose { p: parent.p + turn * local.p, q: parent.q };
            if local.q != Quat::IDENTITY {
                pose.q = parent.q * local.q;
                turn = pose.q.matrix();
            }
            let mut vel = self.body_v[body.parent];
            let mut acc = self.body_a[body.parent];
            if self.gliding && body.parent == WORLD {
                let ((lin, ang), (a, alpha)) = (self.glide[b], self.surge[b]);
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
                            self.s[va + k] = Sv { a: V3::ZERO, l: e };
                            self.s[va + 3 + k] = Sv { a: e, l: pose.p.cross(e) };
                        }
                        let v = &self.v[va..va + 6];
                        let (lin, ang) = (v3(v[0], v[1], v[2]), v3(v[3], v[4], v[5]));
                        vel = Sv { a: ang, l: lin + pose.p.cross(ang) };
                        acc = acc + Sv { a: V3::ZERO, l: lin.cross(ang) };
                    }
                    JointKind::Hinge => {
                        let anchor = pose.p + turn * j.anchor;
                        let axis = turn * j.axis;
                        pose.q = (pose.q * Quat::axis_angle(j.axis, self.q[qa])).normalized();
                        turn = pose.q.matrix();
                        pose.p = anchor - turn * j.anchor;
                        let s = Sv { a: axis, l: anchor.cross(axis) };
                        self.s[va] = s;
                        let sv = s * self.v[va];
                        acc = acc + vel.cross_motion(sv);
                        vel = vel + sv;
                    }
                    JointKind::Slide => {
                        let axis = turn * j.axis;
                        pose.p += axis * self.q[qa];
                        let s = Sv { a: V3::ZERO, l: axis };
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
                body.mass,
                pose.p + turn * body.com,
                S3::rotated(&body.inertia, &turn),
            );
        }
        for &g in &model.live_geoms {
            let Geom { body, local, .. } = model.geoms[g];
            let (pose, q) = (&self.pose[body], &local.q);
            self.geom_pose[g] = Pose {
                p: pose.p + self.turn[body] * local.p,
                q: if *q == Quat::IDENTITY { pose.q } else { pose.q * *q },
            };
        }
        self.seen.0.clone_from(&self.q);
        self.seen.1.clone_from(&self.v);
        self.stale = false;
    }

    /// Bias forces (Coriolis, gravity, external wrenches): M qdd + bias = tau.
    fn compute_bias(&mut self) {
        let model = &*self.model;
        let gravity = Sv { a: V3::ZERO, l: -model.gravity };
        for b in 1..model.bodies.len() {
            let i = &self.inertia[b];
            let v = self.body_v[b];
            let mut f = i.apply(self.body_a[b] + gravity) + v.cross_force(i.apply(v));
            let (force, torque) = self.xfrc[b];
            if (force, torque) != (V3::ZERO, V3::ZERO) {
                let com = self.pose[b].apply(model.bodies[b].com);
                f = f - Sv { a: torque + com.cross(force), l: force };
            }
            self.force[b] = f;
        }
        for b in (1..model.bodies.len()).rev() {
            for j in &model.joints[model.body_joints[b].clone()] {
                for d in j.vadr..j.vadr + j.nv() {
                    self.bias[d] = self.s[d].dot(self.force[b]);
                }
            }
            let f = self.force[b];
            let parent = model.bodies[b].parent;
            self.force[parent] = if parent == WORLD { Sv::default() } else { self.force[parent] + f };
        }
    }

    /// Lower triangle of the joint-space mass matrix, along ancestor chains only.
    #[inline(never)]
    fn compute_mass(&mut self) {
        let model = &*self.model;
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
                self.mass[row.end - 1] += j.armature;
            }
        }
    }

    /// In-place sparse factorization M = L^T D L. The ancestors of an ancestor are the first
    /// entries of the row itself, so all work is on stretches of memory without gaps.
    fn factor(&mut self) {
        let Model { row_at, row_dofs, .. } = &*self.model;
        for k in (0..self.inv_diag.len()).rev() {
            let (at, last) = (row_at[k], row_at[k + 1] - 1);
            let (above, row) = self.mass.split_at_mut(at);
            let row = &mut row[..last - at + 1];
            let inv = 1.0 / row[last - at];
            self.inv_diag[k] = inv;
            for i in (0..last - at).rev() {
                let a = row[i] * inv;
                let to = row_at[row_dofs[at + i] as usize];
                for (to, x) in above[to..to + i + 1].iter_mut().zip(&row[..i + 1]) {
                    *to = madd(-a, *x, *to);
                }
                row[i] = a;
            }
        }
    }

    /// Entries of row `d` of L left of the diagonal, and their coordinates.
    #[inline(always)]
    fn row<'a>(mass: &'a [f64], model: &'a Model, d: usize) -> impl Iterator<Item = (f64, usize)> + 'a {
        let range = model.row_at[d]..model.row_at[d + 1] - 1;
        mass[range.clone()].iter().zip(&model.row_dofs[range]).map(|(l, i)| (*l, *i as usize))
    }

    /// Solve M x = f with the factored mass matrix, in place.
    fn solve(&self, x: &mut [f64]) {
        for d in (0..x.len()).rev() {
            let own = x[d];
            if own != 0.0 {
                Self::row(&self.mass, &self.model, d).for_each(|(l, i)| x[i] = madd(-l, own, x[i]));
            }
        }
        for d in 0..x.len() {
            let own = x[d] * self.inv_diag[d];
            x[d] = Self::row(&self.mass, &self.model, d).fold(own, |v, (l, i)| madd(-l, x[i], v));
        }
    }

    pub fn step(&mut self) {
        let model = self.shared_model();
        let dt = model.dt;
        // A new velocity of a moving base is reached within this step, by steady acceleration.
        let steady = !self.gliding || self.glide == self.glide_next;
        if !steady {
            for (a, (new, old)) in self.surge.iter_mut().zip(self.glide_next.iter().zip(&self.glide)) {
                *a = ((new.0 - old.0) * (1.0 / dt), (new.1 - old.1) * (1.0 / dt));
            }
        }
        // The last step ended with this, so it is needed only after a change from outside.
        if self.stale || self.gliding || self.q != self.seen.0 || self.v != self.seen.1 {
            self.forward();
        }
        if model.integrator == Integrator::Rk4 && steady {
            self.detect();
            if self.contacts.is_empty() && !self.near_limit() {
                self.step_rk4();
                return;
            }
        }
        // The mean velocity used there would lag behind a turning base.
        let turning = self.gliding && self.glide.iter().any(|g| g.1 != V3::ZERO);
        let start = (model.integrator == Integrator::Rk4 && steady && !turning).then(|| self.v.clone());
        self.compute_bias();
        self.compute_mass();

        // Applied forces. Damping and springs are implicit, so stiff gains stay stable.
        let mut dv = std::mem::take(&mut self.bias);
        for (d, f) in dv.iter_mut().enumerate() {
            *f = (self.qfrc[d] - *f) * dt;
        }
        for j in &model.joints {
            for d in j.vadr..j.vadr + j.nv() {
                self.mass[model.row_at[d + 1] - 1] += dt * (j.damping + dt * j.stiffness);
                dv[d] -= dt * (j.damping + dt * j.stiffness) * self.v[d];
            }
            if j.kind != JointKind::Free {
                dv[j.vadr] -= dt * j.stiffness * (self.q[j.qadr] - j.rest);
            }
        }
        self.add_drives(&mut dv, dt);
        // Only loads that pass from one moving thing to another are worth a Newton step. The
        // contacts are still those of the last step, but piles last longer than that.
        let block = |g: usize| model.body_last_dof[model.geoms[g].body].map(|d| model.dof_block[d].0);
        self.newton.useful = self.contacts.iter().any(|c| {
            let (a, b) = (block(c.geom_a), block(c.geom_b));
            a.is_some() && b.is_some() && a != b
        });
        self.factor();
        self.solve(&mut dv);
        for (v, d) in self.v.iter_mut().zip(&dv) {
            *v += d;
        }
        self.bias = dv;
        if !steady {
            self.glide.copy_from_slice(&self.glide_next);
            self.surge.fill((V3::ZERO, V3::ZERO));
            self.gliding = self.glide.iter().any(|g| *g != (V3::ZERO, V3::ZERO));
        }

        self.detect();
        self.solve_constraints();
        let v = std::mem::take(&mut self.v);
        match start {
            Some(v0) if self.is_smooth(&v0, &v) => {
                // Forces are nearly constant over the step, so the mean velocity makes the
                // position second-order accurate.
                let mean: Vec<f64> = v0.iter().zip(&v).map(|(a, b)| 0.5 * (a + b)).collect();
                self.advance(&mean, dt);
            }
            _ => self.advance(&v, dt),
        }
        self.advance_bases(dt);
        self.v = v;
        self.time += dt;
        self.forward();
    }

    /// No contact or limit changed its normal speed by more than steady forces would, so the
    /// step holds no impact.
    fn is_smooth(&self, v0: &[f64], v1: &[f64]) -> bool {
        let limit = 40.0 * self.model.dt;
        let quiet = |lambda: f64, a: f64, b: f64| lambda == 0.0 || (a - b).abs() < limit;
        let (mut w0, mut w1) = (v0.to_vec(), v1.to_vec());
        self.whiten(&mut w0);
        self.whiten(&mut w1);
        let speed = |t: &Touch, w: &[f64]| t.velocity(&self.packed, &self.packed_dof, w)[0];
        self.touches.iter().all(|t| quiet(t.lambda[0], speed(t, &w0), speed(t, &w1)))
            && self.limits.iter().all(|r| {
                let speed = |w: &[f64]| r.velocity(&self.column, &self.column_dof, w);
                quiet(r.lambda, speed(&w0), speed(&w1))
            })
    }

    /// Add actuator forces times `scale`.
    fn add_drives(&self, out: &mut [f64], scale: f64) {
        for (a, &ctrl) in self.model.actuators.iter().zip(&self.ctrl) {
            let j = &self.model.joints[a.joint];
            let f = match a.drive {
                Drive::Force { gear } => gear * ctrl,
                Drive::Position { kp } => kp * (ctrl - self.q[j.qadr]),
            };
            out[j.vadr] += scale * f.clamp(-a.max_force, a.max_force);
        }
    }

    /// Constraint-free acceleration at the current state. Expects fresh kinematics.
    fn acceleration(&mut self) -> Vec<f64> {
        self.compute_bias();
        self.compute_mass();
        let mut f: Vec<f64> = self.qfrc.iter().zip(&self.bias).map(|(a, b)| a - b).collect();
        for j in &self.model.joints {
            for d in j.vadr..j.vadr + j.nv() {
                f[d] -= j.damping * self.v[d];
            }
            if j.kind != JointKind::Free {
                f[j.vadr] -= j.stiffness * (self.q[j.qadr] - j.rest);
            }
        }
        self.add_drives(&mut f, 1.0);
        self.factor();
        self.solve(&mut f);
        f
    }

    /// Could any joint limit act within this step, or does any joint have dry friction?
    fn near_limit(&self) -> bool {
        self.model.joints.iter().any(|j| {
            j.kind != JointKind::Free
                && (j.friction > 0.0
                    || j.limit.is_some_and(|(lo, hi)| {
                        let (q, reach) = (self.q[j.qadr], 2.0 * self.model.dt * self.v[j.vadr].abs());
                        q - lo < 1e-3 + reach || hi - q < 1e-3 + reach
                    }))
        })
    }

    fn step_rk4(&mut self) {
        let dt = self.model.dt;
        let (q0, v0) = (self.q.clone(), self.v.clone());
        let bases = self.gliding.then(|| self.local.clone());
        let (mut dq, mut dv) = (vec![0.0; v0.len()], vec![0.0; v0.len()]);
        let mut offset = vec![0.0; v0.len()];
        // (weight of this stage, time offset of the next stage)
        for (w, next) in [(1.0, 0.5), (2.0, 0.5), (2.0, 1.0), (1.0, 0.0)] {
            let a = self.acceleration();
            // Rates of the displacement coordinates; rotations do not commute, so free
            // joints need the inverse exponential-map derivative to keep fourth order.
            let mut rate = std::mem::replace(&mut self.v, v0.clone());
            for j in self.model.joints.iter().filter(|j| j.kind == JointKind::Free) {
                let r = j.vadr + 3..j.vadr + 6;
                let get = |x: &[f64]| v3(x[r.start], x[r.start + 1], x[r.start + 2]);
                let (th, w) = (get(&offset), get(&rate));
                let c = th.cross(w);
                let fixed = w - c * 0.5 + th.cross(c) * (1.0 / 12.0);
                rate[r].copy_from_slice(&fixed.array());
            }
            axpy(w / 6.0, &rate, &mut dq);
            axpy(w / 6.0, &a, &mut dv);
            if next > 0.0 {
                axpy(next * dt, &a, &mut self.v);
                offset.fill(0.0);
                axpy(next * dt, &rate, &mut offset);
                self.q.copy_from_slice(&q0);
                self.advance(&rate, next * dt);
                if let Some(bases) = &bases {
                    self.local.copy_from_slice(bases);
                    self.advance_bases(next * dt);
                }
                self.forward();
            }
        }
        self.q.copy_from_slice(&q0);
        self.advance(&dq, dt);
        if let Some(bases) = &bases {
            self.local.copy_from_slice(bases);
            self.advance_bases(dt);
        }
        self.v = v0;
        axpy(dt, &dv, &mut self.v);
        self.time += dt;
        self.forward();
    }

    #[inline(never)]
    fn detect(&mut self) {
        let model = &*self.model;
        std::mem::swap(&mut self.contacts, &mut self.old_contacts);
        self.contacts.clear();
        let mut old = 0; // Both lists follow the order of `pairs`.
        for ((&(a, b), &friction), &reach) in model.pairs.iter().zip(&model.pair_friction).zip(&model.pair_reach) {
            let (pa, pb) = (&self.geom_pose[a], &self.geom_pose[b]);
            let d = pb.p - pa.p;
            if d.dot(d) > reach {
                continue;
            }
            let (ga, gb) = (&model.geoms[a], &model.geoms[b]);
            if let Shape::Plane = ga.shape {
                if d.dot(pa.q.rotate(V3::Z)) > gb.shape.bounding_radius() + MARGIN {
                    continue;
                }
            }
            self.hits.clear();
            match (&model.terrain, &ga.shape, &gb.shape) {
                (Some(t), Shape::Terrain, other) => t.collide(other, pb, MARGIN, &mut self.hits),
                (Some(t), other, Shape::Terrain) => {
                    t.collide(other, pa, MARGIN, &mut self.hits);
                    self.hits.iter_mut().for_each(|h| h.n = -h.n);
                }
                _ => collide(&ga.shape, pa, &gb.shape, pb, MARGIN, &mut self.hits),
            }
            if self.hits.is_empty() {
                continue;
            }
            while self.old_contacts.get(old).is_some_and(|c| (c.geom_a, c.geom_b) < (a, b)) {
                old += 1;
            }
            for h in &self.hits {
                let impulse = self.old_contacts[old..]
                    .iter()
                    .take_while(|c| c.geom_a == a && c.geom_b == b)
                    .find(|c| c.feature == h.feature)
                    .map_or([0.0; 3], |c| c.impulse);
                self.contacts.push(Contact {
                    geom_a: a,
                    geom_b: b,
                    p: h.p,
                    n: h.n,
                    gap: h.gap,
                    friction,
                    bounce: ga.bounce.max(gb.bounce),
                    impulse,
                    approach: 0.0,
                    feature: h.feature,
                });
            }
        }
    }

    /// Velocities as the solver sees them: w = sqrt(D) L v, with the mass matrix M = L^T D L.
    #[inline(never)]
    fn whiten(&self, v: &mut [f64]) {
        for d in (0..v.len()).rev() {
            let x = Self::row(&self.mass, &self.model, d).fold(v[d], |x, (l, i)| madd(l, v[i], x));
            v[d] = x * self.root[d];
        }
    }

    /// Append what an impulse at the point `p` of `body` along `dirs` does to the solver's
    /// velocities. It only reaches the coordinates that move the body.
    fn pack(&mut self, body: usize, p: V3, dirs: &[V3; 3], sign: f64) {
        let model = self.shared_model();
        let (chain, at) = (model.chain(body), self.packed.len());
        for &d in chain {
            let v = self.s[d as usize].velocity_at(p) * sign;
            self.packed.push([dirs[0].dot(v), dirs[1].dot(v), dirs[2].dot(v), 0.0]);
        }
        self.packed_dof.extend_from_slice(chain);
        let x = &mut self.packed[at..];
        for (i, &d) in chain.iter().enumerate().rev() {
            let (before, own) = x.split_at_mut(i);
            let (own, d) = (&mut own[0], d as usize);
            for (to, l) in before.iter_mut().zip(&self.mass[model.row_at[d]..]) {
                for k in 0..4 {
                    to[k] = madd(-l, own[k], to[k]);
                }
            }
            *own = own.map(|x| x * self.inv_root[d]);
        }
    }

    /// Append the rows for the relative velocity of B against A along `dirs` at `p`. Returns
    /// the part of that velocity that comes from moving bases, which the rows do not see.
    #[inline(never)]
    fn touch(&mut self, body_a: usize, body_b: usize, p: V3, dirs: [V3; 3], friction: f64, impulse: [f64; 3]) -> [f64; 3] {
        let at = self.packed.len();
        self.pack(body_a, p, &dirs, -1.0);
        let middle = self.packed.len();
        self.pack(body_b, p, &dirs, 1.0);
        // Bodies of one tree share the coordinates nearest to its root.
        let (a, b) = self.packed_dof[at..].split_at(middle - at);
        let shared = a.iter().zip(b).take_while(|(a, b)| a == b).count();
        if shared > 0 {
            let (a, b) = self.packed[at..].split_at_mut(middle - at);
            for (a, b) in a.iter_mut().zip(&b[..shared]) {
                for k in 0..4 {
                    a[k] += b[k];
                }
            }
            self.packed.drain(middle..middle + shared);
            self.packed_dof.drain(middle..middle + shared);
        }
        let (mut diag, mut cross) = ([0.0; 4], [0.0; 2]);
        for x in &self.packed[at..] {
            for k in 0..4 {
                diag[k] = madd(x[k], x[k], diag[k]);
            }
            cross[0] = madd(x[1], x[0], cross[0]);
            cross[1] = madd(x[2], x[0], cross[1]);
        }
        let mut drift = [0.0; 3];
        if self.gliding {
            let v = self.base_velocity(body_b, p) - self.base_velocity(body_a, p);
            drift = dirs.map(|d| d.dot(v));
        }
        self.touches.push(Touch {
            at,
            len: self.packed.len() - at,
            friction,
            lambda: [impulse[0], impulse[1], impulse[2], 0.0],
            target: [-drift[0], -drift[1], -drift[2], 0.0],
            diag,
            inv_diag: diag.map(|d| if d > 1e-12 { 1.0 / d } else { 0.0 }),
            cross,
            step: [0.0; 4],
            search: [0.0; 4],
        });
        drift
    }

    /// Append what an impulse on coordinate `d` alone does to the solver's velocities.
    /// Returns where it starts, its length, and the velocity change of `d` per impulse.
    #[inline(never)]
    fn joint_column(&mut self, d: usize) -> (usize, usize, f64) {
        let model = self.shared_model();
        let at = self.column.len();
        let chain = &model.row_dofs[model.row_at[d]..model.row_at[d + 1]];
        self.column_dof.extend_from_slice(chain);
        self.column.resize(at + chain.len(), 0.0);
        let x = &mut self.column[at..];
        x[chain.len() - 1] = 1.0;
        let mut diag = 0.0;
        for (i, &d) in chain.iter().enumerate().rev() {
            let (before, own) = x.split_at_mut(i);
            for (to, l) in before.iter_mut().zip(&self.mass[model.row_at[d as usize]..]) {
                *to = madd(-l, own[0], *to);
            }
            own[0] *= self.inv_root[d as usize];
            diag += own[0] * own[0];
        }
        (at, x.len(), diag)
    }

    /// Find the impulses of contacts, joint limits, and dry friction, and apply them to `v`.
    ///
    /// The solver works on w = sqrt(D) L v, where M = L^T D L is the factored mass matrix. There
    /// the mass matrix is the identity: the same numbers tell how fast the velocities move a
    /// contact and what its impulse does to them, and only the coordinates between a contact and
    /// the root of its tree take part.
    #[inline(never)]
    fn solve_constraints(&mut self) {
        let model = self.shared_model();
        let dt = model.dt;
        self.limits.clear();
        self.column.clear();
        self.column_dof.clear();
        self.touches.clear();
        self.packed.clear();
        self.packed_dof.clear();
        for d in 0..model.nv {
            self.root[d] = self.mass[model.row_at[d + 1] - 1].sqrt();
            self.inv_root[d] = self.root[d] * self.inv_diag[d];
        }

        // Positive gap: may close it exactly this step. Negative gap: push out gently.
        let target = |gap: f64| {
            if gap >= 0.0 {
                -gap / dt
            } else {
                (ERP * (-gap - SLOP).max(0.0) / dt).min(MAX_PUSH)
            }
        };
        for (joint, j) in model.joints.iter().enumerate() {
            if j.kind == JointKind::Free {
                continue;
            }
            let old = std::mem::take(&mut self.joint_impulse[joint]);
            let mut column = None;
            let mut row = |sim: &mut Sim, kind: usize, sign: f64, target: f64, bound: f64| {
                let (at, len, diag) = *column.get_or_insert_with(|| sim.joint_column(j.vadr));
                let inv_diag = if diag > 1e-12 { 1.0 / diag } else { 0.0 };
                let lambda = if bound > 0.0 { old[kind].clamp(-bound, bound) } else { old[kind] };
                sim.limits.push(Row {
                    at, len, sign, diag, inv_diag, target, lambda, bound, step: 0.0, search: 0.0, joint, kind,
                });
            };
            if j.friction > 0.0 {
                row(self, 0, 1.0, 0.0, j.friction * dt);
            }
            let Some((lo, hi)) = j.limit else { continue };
            let q = self.q[j.qadr];
            for (kind, gap, sign) in [(1, q - lo, 1.0), (2, hi - q, -1.0)] {
                // Only rows that could activate this step.
                if gap + sign * self.v[j.vadr] * dt < 0.05 {
                    row(self, kind, sign, target(gap), 0.0);
                }
            }
        }
        if self.limits.is_empty() && self.contacts.is_empty() {
            return;
        }
        let mut w = std::mem::take(&mut self.w);
        w.copy_from_slice(&self.v);
        self.whiten(&mut w);
        self.w = w;
        self.free_w.copy_from_slice(&self.w);
        for i in 0..self.contacts.len() {
            let c = self.contacts[i];
            let (a, b) = (model.geoms[c.geom_a].body, model.geoms[c.geom_b].body);
            let (t1, t2) = c.n.tangents();
            let drift = self.touch(a, b, c.p, [c.n, t1, t2], c.friction, c.impulse)[0];
            let t = &mut self.touches[i];
            t.target[0] += target(c.gap);
            let speed = t.velocity(&self.packed, &self.packed_dof, &self.w)[0] + drift;
            self.contacts[i].approach = -speed;
            // Hits this step, and fast enough to leave again: resting contacts stay quiet.
            if c.bounce > 0.0 && c.gap + speed * dt < 0.0 && speed < -BOUNCE_SPEED {
                t.target[0] = t.target[0].max(-c.bounce * speed - drift);
            }
        }

        // Start from the impulses of the last step.
        for t in &self.touches {
            if t.lambda[0] != 0.0 {
                t.push(t.lambda, &self.packed, &self.packed_dof, &mut self.w);
            }
        }
        for r in &self.limits {
            if r.lambda != 0.0 {
                r.push(r.lambda, &self.column, &self.column_dof, &mut self.w);
            }
        }
        self.iterate();
        for (c, t) in self.contacts.iter_mut().zip(&self.touches) {
            c.impulse = [t.lambda[0], t.lambda[1], t.lambda[2]];
        }
        for r in &self.limits {
            self.joint_impulse[r.joint][r.kind] = r.lambda;
        }

        // Back to the velocities of the coordinates. Those that nothing touched stay as they were.
        for i in 0..model.nv {
            let x = (self.w[i] - self.free_w[i]) * self.inv_root[i];
            let x = Self::row(&self.mass, model, i).fold(x, |x, (l, j)| madd(-l, self.free_w[j], x));
            self.free_w[i] = x;
            self.v[i] += x;
        }
    }

    /// Projected Gauss-Seidel sweeps, accelerated by a nonlinear conjugate gradient step
    /// between them (Silcowitz et al. 2010). Plain sweeps need far more iterations to carry
    /// weight through tall stacks or large mass ratios.
    #[inline(never)]
    fn iterate(&mut self) {
        let model = self.shared_model();
        let mut last_energy = f64::INFINITY;
        let tolerance = SOLVED * (model.gravity.norm() * model.dt).max(1e-3);
        self.search_w.fill(0.0);
        self.start_w.copy_from_slice(&self.w);
        let mut last_newton = f64::INFINITY;
        let mut helped = false;
        let mut stuck = 0;
        // Number of sweeps at which the next Newton step comes.
        let mut due = if self.newton.useful && self.newton.rest == 0 { SWEEPS } else { usize::MAX };
        self.newton.rest = self.newton.rest.saturating_sub(1);
        for k in 0..model.solver_iterations {
            let (energy, change) = self.sweep();
            // Nothing will come of constraints that contradict each other, like a body stuck in a gap
            // that is too small: each sweep pushes as hard as the one before.
            stuck = if (energy - last_energy).abs() < 1e-9 * energy { stuck + 1 } else { 0 };
            // The last operation must be a sweep, which leaves every impulse in its cone.
            if change <= tolerance || k + 1 == model.solver_iterations || stuck == 3 {
                if helped && due != usize::MAX && change <= tolerance {
                    self.newton.failed = 0;
                }
                break;
            }
            if k + 1 >= due {
                // Worth its price only while each step takes most of the error away. Otherwise the
                // contacts are changing state: leave them to the sweeps, for some time steps too.
                if energy > 0.3 * last_newton {
                    due = usize::MAX;
                    let w = &mut self.newton;
                    w.failed = (2 * w.failed).clamp(1, 8);
                    w.rest = w.failed;
                } else {
                    last_newton = energy;
                    if self.newton_step() > 0.0 {
                        helped = true;
                        last_energy = f64::INFINITY;
                        self.touches.iter_mut().for_each(|t| t.search = [0.0; 4]);
                        self.limits.iter_mut().for_each(|r| r.search = 0.0);
                        self.search_w.fill(0.0);
                        self.start_w.copy_from_slice(&self.w);
                        continue;
                    }
                }
            }
            let beta = energy / last_energy;
            last_energy = energy;
            let beta = if k > 0 && beta <= 1.0 { beta } else { 0.0 };
            let keep = if k > 0 && beta == 0.0 { 0.0 } else { 1.0 };
            for t in &mut self.touches {
                for k in 0..4 {
                    let jump = beta * t.search[k];
                    t.lambda[k] += jump;
                    t.search[k] = keep * (jump + t.step[k]);
                }
            }
            for r in &mut self.limits {
                let jump = beta * r.search;
                r.lambda += jump;
                r.search = keep * (jump + r.step);
            }
            for ((v, p), old) in self.w.iter_mut().zip(&mut self.search_w).zip(&mut self.start_w) {
                let (step, jump) = (*v - *old, beta * *p);
                *v += jump;
                *p = keep * (jump + step);
                *old = *v;
            }
        }
    }

    /// Solve for all contacts together, supposing that each keeps its state: open, sticking, or
    /// sliding. This is a semismooth Newton step on the augmented Lagrangian of the contact
    /// problem; its fixed points are those of the sweeps. Sweeps pass a load on from contact to
    /// contact, while this step sees a whole stack at once.
    /// Returns which part of the step was taken.
    #[inline(never)]
    fn newton_step(&mut self) -> f64 {
        let n = self.model.nv;
        let (packed, dofs) = (&self.packed, &self.packed_dof);
        let (column, column_dof) = (&self.column, &self.column_dof);
        let w = &mut self.newton;
        w.lambda.clear();
        w.lambda.extend(self.touches.iter().map(|t| t.lambda));
        w.limit_lambda.clear();
        w.limit_lambda.extend(self.limits.iter().map(|r| r.lambda));
        w.v.clone_from(&self.w);
        w.first.clear();
        w.first.extend(0..n);
        let spans = self.touches.iter().map(|t| &dofs[t.at..t.at + t.len]);
        for dofs in spans.chain(self.limits.iter().map(|r| &column_dof[r.at..r.at + r.len])) {
            let low = dofs.iter().copied().min().unwrap_or(0) as usize;
            for &d in dofs {
                let f = &mut w.first[d as usize];
                *f = low.min(*f);
            }
        }
        // The mass matrix is the identity here.
        w.h.resize(n * n, 0.0);
        for i in 0..n {
            w.h[i * n + w.first[i]..i * n + i].fill(0.0);
            w.h[i * n + i] = 1.0;
        }
        w.x.clear();
        w.x.resize(n, 0.0);

        w.plans.clear();
        let stiff = STIFF;
        for t in &self.touches {
            let speed = t.velocity(packed, dofs, &self.w);
            let plan = Plan::new(t, stiff, speed);
            w.plans.push(plan);
            let Some(plan) = plan else { continue };
            let force = plan.change(t, speed);
            let (packed, dofs) = (&packed[t.at..t.at + t.len], &dofs[t.at..t.at + t.len]);
            let (kn, [k11, k12, k22]) = (plan.normal, plan.tangent);
            for (p, &gi) in packed.iter().zip(dofs) {
                w.x[gi as usize] += p[0] * force[0] + p[1] * force[1] + p[2] * force[2];
                let y = [kn * p[0], k11 * p[1] + k12 * p[2], k12 * p[1] + k22 * p[2]];
                let row = &mut w.h[gi as usize * n..(gi as usize + 1) * n];
                for (q, &gj) in packed.iter().zip(dofs) {
                    if gj <= gi {
                        let h = &mut row[gj as usize];
                        *h = madd(y[0], q[0], madd(y[1], q[1], madd(y[2], q[2], *h)));
                    }
                }
            }
        }
        for r in self.limits.iter().filter(|r| r.holds()) {
            let k = stiff * r.inv_diag;
            let force = -k * (r.velocity(column, column_dof, &self.w) - r.target);
            let (column, dofs) = (&column[r.at..r.at + r.len], &column_dof[r.at..r.at + r.len]);
            for (i, (p, &gi)) in column.iter().zip(dofs).enumerate() {
                w.x[gi as usize] += r.sign * p * force;
                for (q, &gj) in column[..=i].iter().zip(dofs) {
                    w.h[gi as usize * n + gj as usize] += k * p * q;
                }
            }
        }

        // Factor H = L L^T within the envelope, then solve.
        for i in 0..n {
            let fi = w.first[i];
            let (above, row) = w.h.split_at_mut(i * n);
            let mut sum = row[i];
            for j in fi..i {
                let from = fi.max(w.first[j]);
                let other = &above[j * n..j * n + j + 1];
                let x = if from < j { row[j] - wide_dot(&row[from..j], &other[from..j]) } else { row[j] };
                let x = x * other[j]; // Diagonals hold their inverse.
                row[j] = x;
                sum -= x * x;
            }
            row[i] = 1.0 / sum.max(1e-300).sqrt();
            let x = w.x[i] - dot(&row[fi..i], &w.x[fi..i]);
            w.x[i] = x * row[i];
        }
        for i in (0..n).rev() {
            let row = &w.h[i * n..i * n + i + 1];
            let x = w.x[i] * row[i];
            w.x[i] = x;
            let fi = w.first[i];
            axpy(-x, &row[fi..i], &mut w.x[fi..i]);
        }

        // Impulses at the new velocities, and the velocities that belong to exactly those.
        for (x, v) in w.x.iter_mut().zip(&w.v) {
            *x += v;
        }
        // Open contacts stay open: if they close now, the next sweep finds out.
        for (t, plan) in self.touches.iter_mut().zip(&w.plans) {
            let Some(plan) = plan else { continue };
            let new = plan.impulse(t, t.velocity(packed, dofs, &w.x));
            let d = std::array::from_fn(|k| new[k] - t.lambda[k]);
            t.lambda = new;
            if d != [0.0; 4] {
                t.push(d, packed, dofs, &mut self.w);
            }
        }
        for r in self.limits.iter_mut().filter(|r| r.holds()) {
            let speed = r.velocity(column, column_dof, &w.x);
            let new = r.clip(r.lambda - stiff * r.inv_diag * (speed - r.target));
            r.set(new, column, column_dof, &mut self.w);
        }

        // All impulses between the old and the new ones are allowed too, as friction cones are
        // convex. Go as far as the energy that the impulses minimize keeps falling.
        for (x, (new, old)) in w.x.iter_mut().zip(self.w.iter().zip(&w.v)) {
            *x = new - old;
        }
        let (mut slope, mut curve) = (0.0, 0.0);
        for (t, old) in self.touches.iter().zip(&w.lambda) {
            let (v, dv) = (t.velocity(packed, dofs, &w.v), t.velocity(packed, dofs, &w.x));
            for k in 0..3 {
                let d = t.lambda[k] - old[k];
                slope += d * (v[k] - t.target[k]);
                curve += d * dv[k];
            }
        }
        for (r, old) in self.limits.iter().zip(&w.limit_lambda) {
            let d = r.lambda - old;
            slope += d * (r.velocity(column, column_dof, &w.v) - r.target);
            curve += d * r.velocity(column, column_dof, &w.x);
        }
        let part = if curve > 0.0 { (-slope / curve).clamp(0.0, 1.0) } else { 0.0 };
        if part < 1.0 {
            for (t, old) in self.touches.iter_mut().zip(&w.lambda) {
                t.lambda = std::array::from_fn(|k| old[k] + part * (t.lambda[k] - old[k]));
            }
            for (r, old) in self.limits.iter_mut().zip(&w.limit_lambda) {
                r.lambda = old + part * (r.lambda - old);
            }
            for (v, (old, d)) in self.w.iter_mut().zip(w.v.iter().zip(&w.x)) {
                *v = old + part * d;
            }
        }
        part
    }

    /// One Gauss-Seidel pass: joint limits and dry friction, then each contact with its friction
    /// cone. Returns the energy it moved, and the largest change of a velocity (m/s).
    #[inline(never)]
    fn sweep(&mut self) -> (f64, f64) {
        let (mut energy, mut change) = (0.0, 0.0f64);
        for r in &mut self.limits {
            let speed = r.velocity(&self.column, &self.column_dof, &self.w);
            let old = r.lambda;
            let new = r.clip(old + (r.target - speed) * r.inv_diag);
            r.set(new, &self.column, &self.column_dof, &mut self.w);
            r.step = new - old;
            energy += r.step * r.step * r.diag;
            change = change.max((r.step * r.diag).abs());
        }
        for t in &mut self.touches {
            let speed = t.velocity(&self.packed, &self.packed_dof, &self.w);
            let normal = (t.lambda[0] + (t.target[0] - speed[0]) * t.inv_diag[0]).max(0.0);
            let dn = normal - t.lambda[0];
            // Friction: solve both tangents, then project onto the cone.
            let mut t1 = t.lambda[1] + (t.target[1] - speed[1] - t.cross[0] * dn) * t.inv_diag[1];
            let mut t2 = t.lambda[2] + (t.target[2] - speed[2] - t.cross[1] * dn) * t.inv_diag[2];
            let (square, max) = (t1 * t1 + t2 * t2, t.friction * normal);
            if square > max * max {
                let s = max / square.sqrt();
                t1 *= s;
                t2 *= s;
            }
            let d = [dn, t1 - t.lambda[1], t2 - t.lambda[2], 0.0];
            t.lambda = [normal, t1, t2, 0.0];
            t.step = d;
            if d != [0.0; 4] {
                t.push(d, &self.packed, &self.packed_dof, &mut self.w);
                for k in 0..3 {
                    let speed = d[k] * t.diag[k];
                    energy += d[k] * speed;
                    change = change.max(speed.abs());
                }
            }
        }
        (energy, change)
    }

    /// Move `q` along velocity `v` for `dt`.
    #[inline(never)]
    fn advance(&mut self, v: &[f64], dt: f64) {
        let model = &*self.model;
        for j in &model.joints {
            let (qa, va) = (j.qadr, j.vadr);
            if j.kind == JointKind::Free {
                for k in 0..3 {
                    self.q[qa + k] += dt * v[va + k];
                }
                let w = v3(v[va + 3], v[va + 4], v[va + 5]);
                let q = &mut self.q[qa + 3..qa + 7];
                let old = Quat { w: q[0], v: v3(q[1], q[2], q[3]) };
                let new = (Quat::from_rotvec(w * dt) * old).normalized();
                q.copy_from_slice(&[new.w, new.v.x, new.v.y, new.v.z]);
            } else {
                self.q[qa] += dt * v[va];
            }
        }
    }

    /// Kinetic plus gravitational energy (armature and springs excluded).
    pub fn energy(&self) -> f64 {
        (1..self.model.bodies.len())
            .map(|b| {
                let v = self.body_v[b];
                let i = &self.inertia[b];
                0.5 * v.dot(i.apply(v)) - self.model.gravity.dot(i.mc)
            })
            .sum()
    }

    /// Total linear momentum and angular momentum about the world origin.
    pub fn momentum(&self) -> (V3, V3) {
        let h = (1..self.model.bodies.len())
            .fold(Sv::default(), |s, b| s + self.inertia[b].apply(self.body_v[b]));
        (h.l, h.a)
    }

    pub fn is_finite(&self) -> bool {
        self.q.iter().chain(&self.v).all(|x| x.is_finite())
    }
}

/// What a Newton step supposes about a pushing contact: as if springs held it to its target
/// velocity, `stiff` times harder than needed to stop one body. A sliding contact is only held
/// across its direction of sliding.
#[derive(Clone, Copy)]
struct Plan {
    normal: f64,
    /// Symmetric 2x2 matrix over the tangents.
    tangent: [f64; 3],
    slides: bool,
}

impl Plan {
    /// None for an open contact. The state is that of the last sweep.
    #[inline(always)]
    fn new(t: &Touch, stiff: f64, speed: [f64; 4]) -> Option<Plan> {
        if t.lambda[0] <= 0.0 {
            return None;
        }
        let normal = stiff * t.inv_diag[0];
        let k = stiff * t.inv_diag[1].min(t.inv_diag[2]);
        let (t1, t2, max) = (t.lambda[1], t.lambda[2], t.friction * t.lambda[0]);
        let size = (t1 * t1 + t2 * t2).sqrt();
        if size < max * (1.0 - 1e-9) {
            return Some(Plan { normal, tangent: [k, 0.0, k], slides: false });
        }
        // The force keeps its size and turns against the velocity.
        let (v1, v2) = (speed[1] - t.target[1], speed[2] - t.target[2]);
        let k = k.min(max / (v1 * v1 + v2 * v2).sqrt().max(1e-12));
        let (u1, u2) = if size > 0.0 { (t1 / size, t2 / size) } else { (0.0, 0.0) };
        Some(Plan { normal, tangent: [k * u2 * u2, -k * u1 * u2, k * u1 * u1], slides: true })
    }
    /// Change of the impulses at the given velocities.
    #[inline(always)]
    fn change(&self, t: &Touch, speed: [f64; 4]) -> [f64; 3] {
        let v = [speed[0] - t.target[0], speed[1] - t.target[1], speed[2] - t.target[2]];
        let [k11, k12, k22] = self.tangent;
        [-self.normal * v[0], -(k11 * v[1] + k12 * v[2]), -(k12 * v[1] + k22 * v[2])]
    }
    /// Allowed impulses closest to what the plan gives at these velocities.
    #[inline(always)]
    fn impulse(&self, t: &Touch, speed: [f64; 4]) -> [f64; 4] {
        let d = self.change(t, speed);
        let normal = t.lambda[0] + d[0];
        if normal <= 0.0 {
            return [0.0; 4];
        }
        let grow = if self.slides { normal / t.lambda[0] } else { 1.0 };
        let (t1, t2) = (t.lambda[1] * grow + d[1], t.lambda[2] * grow + d[2]);
        let (size, max) = ((t1 * t1 + t2 * t2).sqrt(), t.friction * normal);
        let s = if size > max { max / size } else { 1.0 };
        [normal, t1 * s, t2 * s, 0.0]
    }
}

impl Row {
    #[inline(always)]
    fn velocity(&self, column: &[f64], dofs: &[u32], w: &[f64]) -> f64 {
        let range = self.at..self.at + self.len;
        let mut sum = 0.0;
        for (x, &i) in column[range.clone()].iter().zip(&dofs[range]) {
            sum = madd(*x, w[i as usize], sum);
        }
        self.sign * sum
    }
    /// Apply impulse `d` to the velocities.
    #[inline(always)]
    fn push(&self, d: f64, column: &[f64], dofs: &[u32], w: &mut [f64]) {
        let (range, d) = (self.at..self.at + self.len, self.sign * d);
        for (x, &i) in column[range.clone()].iter().zip(&dofs[range]) {
            let w = &mut w[i as usize];
            *w = madd(*x, d, *w);
        }
    }
    #[inline]
    fn clip(&self, lambda: f64) -> f64 {
        if self.bound > 0.0 { lambda.clamp(-self.bound, self.bound) } else { lambda.max(0.0) }
    }
    /// Does it keep the target velocity, instead of being open or sliding?
    #[inline]
    fn holds(&self) -> bool {
        if self.bound > 0.0 { self.lambda.abs() < self.bound } else { self.lambda > 0.0 }
    }
    #[inline(always)]
    fn set(&mut self, lambda: f64, column: &[f64], dofs: &[u32], w: &mut [f64]) {
        let d = lambda - self.lambda;
        self.lambda = lambda;
        if d != 0.0 {
            self.push(d, column, dofs, w);
        }
    }
}

/// `dot` for longer vectors: four sums side by side.
#[inline(always)]
fn wide_dot(a: &[f64], b: &[f64]) -> f64 {
    let (ca, cb) = (a.chunks_exact(4), b.chunks_exact(4));
    let rest = dot(ca.remainder(), cb.remainder());
    let mut s = [0.0; 4];
    for (a, b) in ca.zip(cb) {
        for k in 0..4 {
            s[k] = madd(a[k], b[k], s[k]);
        }
    }
    s[0] + s[1] + s[2] + s[3] + rest
}
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
fn axpy(s: f64, x: &[f64], y: &mut [f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += s * x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pendulum mounted off-center on a turntable: a base spun by a heavy flywheel joint, or
    /// a still body that is moved.
    fn turntable(moved: bool, dt: f64, integrator: Integrator) -> f64 {
        let mut m = Model::new();
        (m.dt, m.integrator) = (dt, integrator);
        let base = m.body(WORLD, V3::ZERO);
        if !moved {
            m.joint(base, Joint::hinge(V3::Z));
            m.geom(base, Geom::new(Shape::Sphere { r: 1.0 }, 1e9).visual_only());
        }
        let rod = m.body(base, v3(0.5, 0.0, 0.0));
        m.joint(rod, Joint::hinge(V3::Y));
        let end = v3(0.0, 0.0, -0.4);
        m.geom(rod, Geom::capsule_between(V3::ZERO, end, 0.03, 1.0).visual_only());
        let mut s = Sim::new(Arc::new(m.finalize()));
        let spin = 3.0;
        if moved {
            s.glide(base, V3::ZERO, V3::Z * spin);
            s.glide.copy_from_slice(&s.glide_next); // Already spinning at the start.
        } else {
            s.v[0] = spin;
        }
        s.forward();
        for _ in 0..(1.5 / dt).round() as usize {
            s.step();
        }
        assert!((s.pose[base].q.rotate(V3::X) - v3(4.5f64.cos(), 4.5f64.sin(), 0.0)).norm() < 1e-6);
        *s.q.last().unwrap()
    }

    #[test]
    fn parts_on_a_spinning_base_feel_its_motion() {
        let truth = turntable(false, 1e-3, Integrator::Rk4);
        assert!(truth.abs() > 0.05, "the pendulum should swing outward: {truth}");
        let rk4 = turntable(true, 4e-3, Integrator::Rk4);
        assert!((rk4 - truth).abs() < 1e-7, "rk4 {rk4} vs {truth}");
        let simple = turntable(true, 1e-3, Integrator::SemiImplicit);
        assert!((simple - truth).abs() < 3e-3, "semi-implicit {simple} vs {truth}");
    }
}
