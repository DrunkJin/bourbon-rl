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
const MARGIN: f64 = 0.01;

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
    pub geom_pose: Vec<Pose>,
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
    mass: Vec<f64>,
    bias: Vec<f64>,
    hits: Vec<Hit>,
    old_contacts: Vec<Contact>,
    // The same for joint limits, which have single rows.
    jac: Vec<f64>,
    mij: Vec<f64>,
    rows: Vec<Row>,
    /// Jacobian and M^-1 J^T of the contacts, one entry per coordinate a contact can touch.
    packed: Vec<Packed>,
    triples: Vec<Triple>,
    /// Conjugate search direction of the contact solver, one entry per row.
    search: Vec<f64>,
    before: Vec<f64>,
    /// Mass matrix before factorization, for Newton steps: lower triangle within blocks.
    whole_mass: Vec<f64>,
    newton: Newton,
}

/// One coordinate of a contact. The fourth lane is padding, so that vector units fit.
#[derive(Clone, Copy)]
struct Packed {
    jac: [f64; 4],
    mij: [f64; 4],
}

/// The three rows of one contact.
#[derive(Clone, Copy)]
struct Triple {
    /// First entry in `packed`.
    at: usize,
    spans: [(usize, usize); 2],
    /// Effect of the normal impulse on the two tangent velocities.
    cross: [f64; 2],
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

impl Triple {
    /// Velocity along the normal and the tangents.
    #[inline(always)]
    fn velocity(&self, packed: &[Packed], v: &[f64]) -> [f64; 4] {
        let [(a, na), (b, nb)] = self.spans;
        let (pa, pb) = packed[self.at..self.at + na + nb].split_at(na);
        let mut out = [0.0; 4];
        for (p, v) in pa.iter().zip(&v[a..a + na]).chain(pb.iter().zip(&v[b..b + nb])) {
            for k in 0..4 {
                out[k] = madd(p.jac[k], *v, out[k]);
            }
        }
        out
    }
    /// Apply three impulses to the velocities.
    #[inline(always)]
    fn push(&self, d: [f64; 3], packed: &[Packed], v: &mut [f64]) {
        let [(a, na), (b, nb)] = self.spans;
        let (pa, pb) = packed[self.at..self.at + na + nb].split_at(na);
        for (p, v) in pa.iter().zip(&mut v[a..a + na]) {
            *v = madd(p.mij[0], d[0], madd(p.mij[1], d[1], madd(p.mij[2], d[2], *v)));
        }
        for (p, v) in pb.iter().zip(&mut v[b..b + nb]) {
            *v = madd(p.mij[0], d[0], madd(p.mij[1], d[1], madd(p.mij[2], d[2], *v)));
        }
    }
}

/// Work space of the Newton steps of the contact solver.
#[derive(Clone, Default)]
struct Newton {
    /// Whether this step may use it, and has kept the mass matrix.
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
    lambda: Vec<f64>,
    v: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Row {
    /// First entry in `jac` and `mij`; unused for contacts, whose numbers are in `packed`.
    at: usize,
    /// Blocks of coordinates (start, length); the second is empty for one tree.
    spans: [(usize, usize); 2],
    inv_diag: f64,
    /// Desired constraint-space velocity.
    target: f64,
    lambda: f64,
    /// Dry friction pushes either way, up to this impulse. 0 for all other rows: those only push.
    bound: f64,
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
            geom_pose: vec![Pose::default(); model.geoms.len()],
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
            mass: vec![0.0; nv * nv],
            bias: vec![0.0; nv],
            hits: vec![],
            old_contacts: vec![],
            jac: vec![],
            mij: vec![],
            rows: vec![],
            packed: vec![],
            triples: vec![],
            search: vec![],
            before: vec![],
            whole_mass: vec![0.0; nv * nv],
            newton: Newton::default(),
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
            let mut pose = self.pose[body.parent] * self.local[b];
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
                        let anchor = pose.apply(j.anchor);
                        let axis = pose.q.rotate(j.axis);
                        pose.q = (pose.q * Quat::axis_angle(j.axis, self.q[qa])).normalized();
                        pose.p = anchor - pose.q.rotate(j.anchor);
                        let s = Sv { a: axis, l: anchor.cross(axis) };
                        self.s[va] = s;
                        let sv = s * self.v[va];
                        acc = acc + vel.cross_motion(sv);
                        vel = vel + sv;
                    }
                    JointKind::Slide => {
                        let axis = pose.q.rotate(j.axis);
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
            self.body_v[b] = vel;
            self.body_a[b] = acc;
            self.inertia[b] = SpatialInertia::new(
                body.mass,
                pose.apply(body.com),
                body.inertia.rotated(pose.q.matrix()),
            );
        }
        for (g, out) in model.geoms.iter().zip(&mut self.geom_pose) {
            *out = self.pose[g.body] * g.local;
        }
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
            let com = self.pose[b].apply(model.bodies[b].com);
            f = f - Sv { a: torque + com.cross(force), l: force };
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
    fn compute_mass(&mut self) {
        let model = &*self.model;
        let nv = model.nv;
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
                let mut k = Some(d);
                while let Some(i) = k {
                    self.mass[d * nv + i] = self.s[i].dot(f);
                    k = model.dof_parent[i];
                }
                self.mass[d * nv + d] += j.armature;
            }
        }
    }

    /// In-place sparse factorization M = L^T D L.
    fn factor(&mut self) {
        let n = self.model.nv;
        let parent = &self.model.dof_parent;
        let h = &mut self.mass;
        for k in (0..n).rev() {
            let inv = 1.0 / h[k * n + k];
            let mut i = parent[k];
            while let Some(ii) = i {
                let a = h[k * n + ii] * inv;
                let mut j = i;
                while let Some(jj) = j {
                    h[ii * n + jj] -= a * h[k * n + jj];
                    j = parent[jj];
                }
                h[k * n + ii] = a;
                i = parent[ii];
            }
        }
    }

    fn solve(h: &[f64], parent: &[Option<usize>], x: &mut [f64]) {
        Self::solve_block(h, parent, x, 0);
    }

    /// Solve for the coordinates `first..first + x.len()`, which must be whole trees.
    fn solve_block(h: &[f64], parent: &[Option<usize>], x: &mut [f64], first: usize) {
        let n = parent.len();
        for i in (0..x.len()).rev() {
            let xi = x[i];
            if xi != 0.0 {
                let row = &h[(first + i) * n..(first + i + 1) * n];
                let mut j = parent[first + i];
                while let Some(jj) = j {
                    x[jj - first] -= row[jj] * xi;
                    j = parent[jj];
                }
            }
        }
        for i in 0..x.len() {
            let row = &h[(first + i) * n..(first + i + 1) * n];
            let mut v = x[i] / row[first + i];
            let mut j = parent[first + i];
            while let Some(jj) = j {
                v -= row[jj] * x[jj - first];
                j = parent[jj];
            }
            x[i] = v;
        }
    }

    /// `solve_block` for the three rows of a contact at once.
    fn solve_packed(h: &[f64], parent: &[Option<usize>], x: &mut [Packed], first: usize) {
        let n = parent.len();
        for i in (0..x.len()).rev() {
            let xi = x[i].mij;
            let row = &h[(first + i) * n..(first + i + 1) * n];
            let mut j = parent[first + i];
            while let Some(jj) = j {
                let to = &mut x[jj - first].mij;
                for k in 0..4 {
                    to[k] -= row[jj] * xi[k];
                }
                j = parent[jj];
            }
        }
        for i in 0..x.len() {
            let row = &h[(first + i) * n..(first + i + 1) * n];
            let inv = 1.0 / row[first + i];
            let mut v = x[i].mij.map(|v| v * inv);
            let mut j = parent[first + i];
            while let Some(jj) = j {
                let from = &x[jj - first].mij;
                for k in 0..4 {
                    v[k] -= row[jj] * from[k];
                }
                j = parent[jj];
            }
            x[i].mij = v;
        }
    }

    pub fn step(&mut self) {
        let model = self.shared_model();
        let (dt, nv) = (model.dt, model.nv);
        // A new velocity of a moving base is reached within this step, by steady acceleration.
        let steady = !self.gliding || self.glide == self.glide_next;
        if !steady {
            for (a, (new, old)) in self.surge.iter_mut().zip(self.glide_next.iter().zip(&self.glide)) {
                *a = ((new.0 - old.0) * (1.0 / dt), (new.1 - old.1) * (1.0 / dt));
            }
        }
        self.forward();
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
                self.mass[d * nv + d] += dt * (j.damping + dt * j.stiffness);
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
        for d in 0..if self.newton.useful { nv } else { 0 } {
            let r = d * nv + model.dof_block[d].0..d * nv + d + 1;
            self.whole_mass[r.clone()].copy_from_slice(&self.mass[r]);
        }
        self.factor();
        Self::solve(&self.mass, &model.dof_parent, &mut dv);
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
        let contacts = 3 * self.contacts.len();
        let quiet = |row: &Row, a: f64, b: f64| row.lambda == 0.0 || (a - b).abs() < limit;
        self.triples.iter().zip(self.rows.chunks_exact(3)).all(|(t, r)| {
            quiet(&r[0], t.velocity(&self.packed, v0)[0], t.velocity(&self.packed, v1)[0])
        }) && self.rows[contacts..]
            .iter()
            .all(|r| quiet(r, r.dot(&self.jac, v0), r.dot(&self.jac, v1)))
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
        Self::solve(&self.mass, &self.model.dof_parent, &mut f);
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

    fn detect(&mut self) {
        let model = &*self.model;
        std::mem::swap(&mut self.contacts, &mut self.old_contacts);
        self.contacts.clear();
        let mut old = 0; // Both lists follow the order of `pairs`.
        for (&(a, b), &friction) in model.pairs.iter().zip(&model.pair_friction) {
            let (ga, gb) = (&model.geoms[a], &model.geoms[b]);
            let (pa, pb) = (self.geom_pose[a], self.geom_pose[b]);
            if ga.shape.bounding_radius() + gb.shape.bounding_radius() < f64::INFINITY {
                let reach = ga.shape.bounding_radius() + gb.shape.bounding_radius() + MARGIN;
                let d = pa.p - pb.p;
                if d.dot(d) > reach * reach {
                    continue;
                }
            }
            self.hits.clear();
            match (&model.terrain, ga.shape, gb.shape) {
                (Some(t), Shape::Terrain, other) => t.collide(&other, &pb, MARGIN, &mut self.hits),
                (Some(t), other, Shape::Terrain) => {
                    t.collide(&other, &pa, MARGIN, &mut self.hits);
                    self.hits.iter_mut().for_each(|h| h.n = -h.n);
                }
                _ => collide(&ga.shape, &pa, &gb.shape, &pb, MARGIN, &mut self.hits),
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

    /// Append the three rows for the relative velocity of B against A along `dirs` at `p`. Returns
    /// the part of that velocity that comes from moving bases, which the rows do not see.
    fn contact_rows(&mut self, body_a: usize, body_b: usize, p: V3, dirs: [V3; 3], lambda: [f64; 3]) -> [f64; 3] {
        let last = [self.model.body_last_dof[body_a], self.model.body_last_dof[body_b]];
        let mut spans = last.map(|d| d.map_or((0, 0), |d| self.model.dof_block[d]));
        if spans[0] == spans[1] || spans[0].1 == 0 {
            spans = [spans[1], (0, 0)];
        }
        let (at, zero) = (self.packed.len(), Packed { jac: [0.0; 4], mij: [0.0; 4] });
        self.packed.resize(at + spans[0].1 + spans[1].1, zero);
        let packed = &mut self.packed[at..];
        for (mut d, sign) in last.into_iter().zip([-1.0, 1.0]) {
            while let Some(i) = d {
                let (first, len) = spans[0];
                let local = if i >= first && i < first + len { i - first } else { len + i - spans[1].0 };
                let v = self.s[i].velocity_at(p) * sign;
                for (x, dir) in packed[local].jac.iter_mut().zip(dirs) {
                    *x += dir.dot(v);
                }
                d = self.model.dof_parent[i];
            }
        }
        let (a, b) = packed.split_at_mut(spans[0].1);
        for (x, (first, _)) in [(a, spans[0]), (b, spans[1])] {
            x.iter_mut().for_each(|x| x.mij = x.jac);
            Self::solve_packed(&self.mass, &self.model.dof_parent, x, first);
        }
        let (mut diag, mut cross) = ([0.0; 3], [0.0; 2]);
        for x in packed.iter() {
            for k in 0..3 {
                diag[k] += x.jac[k] * x.mij[k];
            }
            cross[0] += x.jac[1] * x.mij[0];
            cross[1] += x.jac[2] * x.mij[0];
        }
        self.triples.push(Triple { at, spans, cross });
        let mut drift = [0.0; 3];
        if self.gliding {
            let v = self.base_velocity(body_b, p) - self.base_velocity(body_a, p);
            drift = dirs.map(|d| d.dot(v));
        }
        for k in 0..3 {
            let inv_diag = if diag[k] > 1e-12 { 1.0 / diag[k] } else { 0.0 };
            self.rows.push(Row { at: 0, spans, inv_diag, target: -drift[k], lambda: lambda[k], bound: 0.0 });
        }
        drift
    }

    /// Append a row that acts on coordinate `d` alone, in the direction of `sign`.
    fn joint_row(&mut self, d: usize, sign: f64, target: f64, bound: f64) {
        let (at, block) = (self.jac.len(), self.model.dof_block[d]);
        self.jac.resize(at + block.1, 0.0);
        self.jac[at + d - block.0] = sign;
        let spans = [block, (0, 0)];
        self.mij.extend_from_slice(&self.jac[at..]);
        let (a, b) = self.mij[at..].split_at_mut(spans[0].1);
        for (x, (first, _)) in [(a, spans[0]), (b, spans[1])] {
            Self::solve_block(&self.mass, &self.model.dof_parent, x, first);
        }
        let diag = dot(&self.jac[at..], &self.mij[at..]);
        let inv_diag = if diag > 1e-12 { 1.0 / diag } else { 0.0 };
        self.rows.push(Row { at, spans, inv_diag, target, lambda: 0.0, bound });
    }

    fn solve_constraints(&mut self) {
        let model = self.shared_model();
        let dt = model.dt;
        self.jac.clear();
        self.mij.clear();
        self.rows.clear();
        self.packed.clear();
        self.triples.clear();

        // Positive gap: may close it exactly this step. Negative gap: push out gently.
        let target = |gap: f64| {
            if gap >= 0.0 {
                -gap / dt
            } else {
                (ERP * (-gap - SLOP).max(0.0) / dt).min(MAX_PUSH)
            }
        };
        for i in 0..self.contacts.len() {
            let c = self.contacts[i];
            let (a, b) = (model.geoms[c.geom_a].body, model.geoms[c.geom_b].body);
            let (t1, t2) = c.n.tangents();
            let row = self.rows.len();
            let drift = self.contact_rows(a, b, c.p, [c.n, t1, t2], c.impulse)[0];
            self.rows[row].target += target(c.gap);
            let speed = self.triples[i].velocity(&self.packed, &self.v)[0] + drift;
            self.contacts[i].approach = -speed;
            // Hits this step, and fast enough to leave again: resting contacts stay quiet.
            if c.bounce > 0.0 && c.gap + speed * dt < 0.0 && speed < -BOUNCE_SPEED {
                self.rows[row].target = self.rows[row].target.max(-c.bounce * speed - drift);
            }
        }
        let first_limit = self.rows.len();
        for j in &model.joints {
            if j.kind == JointKind::Free {
                continue;
            }
            if j.friction > 0.0 {
                self.joint_row(j.vadr, 1.0, 0.0, j.friction * dt);
            }
            let Some((lo, hi)) = j.limit else { continue };
            let q = self.q[j.qadr];
            for (gap, sign) in [(q - lo, 1.0), (hi - q, -1.0)] {
                // Only rows that could activate this step.
                if gap + sign * self.v[j.vadr] * dt < 0.05 {
                    self.joint_row(j.vadr, sign, target(gap), 0.0);
                }
            }
        }

        // Warm start.
        for (t, r) in self.triples.iter().zip(self.rows.chunks_exact(3)) {
            if r[0].lambda != 0.0 {
                t.push([r[0].lambda, r[1].lambda, r[2].lambda], &self.packed, &mut self.v);
            }
        }
        // Projected Gauss-Seidel sweeps, accelerated by a nonlinear conjugate gradient step
        // between them (Silcowitz et al. 2010). Plain sweeps need far more iterations to carry
        // weight through tall stacks or large mass ratios.
        let n = self.rows.len();
        self.search.clear();
        self.search.resize(n, 0.0);
        let mut last_energy = f64::INFINITY;
        let tolerance = SOLVED * (model.gravity.norm() * dt).max(1e-3);
        // Velocity change that belongs to `search`, and velocities before the current sweep.
        let mut search_v = vec![0.0; self.v.len()];
        let mut start_v = self.v.clone();
        let mut last_newton = f64::INFINITY;
        let mut helped = false;
        // Number of sweeps at which the next Newton step comes.
        let mut due = if self.newton.useful && self.newton.rest == 0 { SWEEPS } else { usize::MAX };
        self.newton.rest = self.newton.rest.saturating_sub(1);
        for k in 0..model.solver_iterations {
            self.before.clear();
            self.before.extend(self.rows.iter().map(|r| r.lambda));
            self.sweep(first_limit);
            let (mut energy, mut change) = (0.0, 0.0f64);
            for (row, old) in self.rows.iter().zip(&self.before) {
                if row.inv_diag > 0.0 {
                    let d = row.lambda - old;
                    let speed = d / row.inv_diag; // What this pass changed at this contact (m/s).
                    energy += d * speed;
                    change = change.max(speed.abs());
                }
            }
            // The last operation must be a sweep, which leaves every impulse in its cone.
            if change <= tolerance || k + 1 == model.solver_iterations {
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
                    if self.newton_step(first_limit) > 0.0 {
                        helped = true;
                        last_energy = f64::INFINITY;
                        self.search.fill(0.0);
                        search_v.fill(0.0);
                        start_v.copy_from_slice(&self.v);
                        continue;
                    }
                }
            }
            let beta = energy / last_energy;
            last_energy = energy;
            let beta = if k > 0 && beta <= 1.0 { beta } else { 0.0 };
            let restart = k > 0 && beta == 0.0;
            for ((row, p), old) in self.rows.iter_mut().zip(&mut self.search).zip(&self.before) {
                let (step, jump) = (row.lambda - old, beta * *p);
                row.lambda += jump;
                *p = if restart { 0.0 } else { jump + step };
            }
            for ((v, p), old) in self.v.iter_mut().zip(&mut search_v).zip(&mut start_v) {
                let (step, jump) = (*v - *old, beta * *p);
                *v += jump;
                *p = if restart { 0.0 } else { jump + step };
                *old = *v;
            }
        }
        for (c, r) in self.contacts.iter_mut().zip(self.rows.chunks_exact(3)) {
            c.impulse = [r[0].lambda, r[1].lambda, r[2].lambda];
        }
    }

    /// Solve for all contacts together, supposing that each keeps its state: open, sticking, or
    /// sliding. This is a semismooth Newton step on the augmented Lagrangian of the contact
    /// problem; its fixed points are those of the sweeps. Sweeps pass a load on from contact to
    /// contact, while this step sees a whole stack at once.
    /// Returns which part of the step was taken.
    #[inline(never)]
    fn newton_step(&mut self, first_limit: usize) -> f64 {
        let model = self.shared_model();
        let n = model.nv;
        let w = &mut self.newton;
        w.lambda.clear();
        w.lambda.extend(self.rows.iter().map(|r| r.lambda));
        w.v.clear();
        w.v.extend_from_slice(&self.v);
        w.first.clear();
        w.first.extend(model.dof_block.iter().map(|b| b.0));
        for t in &self.triples {
            let [a, b] = t.spans;
            if b.1 > 0 {
                let (low, high) = if a.0 < b.0 { (a, b) } else { (b, a) };
                for f in &mut w.first[high.0..high.0 + high.1] {
                    *f = low.0.min(*f);
                }
            }
        }
        w.h.resize(n * n, 0.0);
        for i in 0..n {
            let start = model.dof_block[i].0;
            w.h[i * n + w.first[i]..i * n + start].fill(0.0);
            w.h[i * n + start..=i * n + i].copy_from_slice(&self.whole_mass[i * n + start..=i * n + i]);
        }
        w.x.clear();
        w.x.resize(n, 0.0);

        w.plans.clear();
        let stiff = STIFF;
        for ((t, r), c) in self.triples.iter().zip(self.rows.chunks_exact(3)).zip(&self.contacts) {
            let speed = t.velocity(&self.packed, &self.v);
            let plan = Plan::new(r, c.friction, stiff, speed);
            w.plans.push(plan);
            let Some(plan) = plan else { continue };
            let force = plan.change(r, speed);
            let [(a, na), (b, nb)] = t.spans;
            let packed = &self.packed[t.at..t.at + na + nb];
            let at = |i: usize| if i < na { a + i } else { b + i - na };
            for (i, p) in packed.iter().enumerate() {
                w.x[at(i)] += p.jac[0] * force[0] + p.jac[1] * force[1] + p.jac[2] * force[2];
            }
            let (kn, [k11, k12, k22]) = (plan.normal, plan.tangent);
            for (i, p) in packed.iter().enumerate() {
                let y = [
                    kn * p.jac[0],
                    k11 * p.jac[1] + k12 * p.jac[2],
                    k12 * p.jac[1] + k22 * p.jac[2],
                ];
                let gi = at(i);
                // The part of row `gi` left of the diagonal, in either span.
                for (from, start, len) in [(0, a, na), (na, b, nb)] {
                    if start > gi {
                        continue;
                    }
                    let len = len.min(gi + 1 - start);
                    let row = &mut w.h[gi * n + start..gi * n + start + len];
                    for (h, q) in row.iter_mut().zip(&packed[from..from + len]) {
                        *h = madd(y[0], q.jac[0], madd(y[1], q.jac[1], madd(y[2], q.jac[2], *h)));
                    }
                }
            }
        }
        for r in &self.rows[first_limit..] {
            if !r.holds() {
                continue;
            }
            let k = stiff * r.inv_diag;
            let force = -k * (r.dot(&self.jac, &self.v) - r.target);
            let (start, len) = r.spans[0];
            let i = self.jac[r.at..r.at + len].iter().position(|j| *j != 0.0).unwrap_or(0);
            let (d, sign) = (start + i, self.jac[r.at + i]);
            w.x[d] += sign * force;
            w.h[d * n + d] += k;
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
        let contacts = self.triples.iter().zip(self.rows.chunks_exact_mut(3)).zip(&self.contacts);
        for (((t, r), c), plan) in contacts.zip(&w.plans) {
            let Some(plan) = plan else { continue };
            let new = plan.impulse(r, c.friction, t.velocity(&self.packed, &w.x));
            let d = [new[0] - r[0].lambda, new[1] - r[1].lambda, new[2] - r[2].lambda];
            (r[0].lambda, r[1].lambda, r[2].lambda) = (new[0], new[1], new[2]);
            if d != [0.0; 3] {
                t.push(d, &self.packed, &mut self.v);
            }
        }
        for r in self.rows[first_limit..].iter_mut().filter(|r| r.holds()) {
            let new = r.clip(r.lambda - stiff * r.inv_diag * (r.dot(&self.jac, &w.x) - r.target));
            r.set(new, &self.mij, &mut self.v);
        }

        // All impulses between the old and the new ones are allowed too, as friction cones are
        // convex. Go as far as the energy that the impulses minimize keeps falling.
        for (x, (new, old)) in w.x.iter_mut().zip(self.v.iter().zip(&w.v)) {
            *x = new - old;
        }
        let (mut slope, mut curve) = (0.0, 0.0);
        let rows = self.rows[..first_limit].chunks_exact(3).zip(w.lambda.chunks_exact(3));
        for (t, (r, old)) in self.triples.iter().zip(rows) {
            let (v, dv) = (t.velocity(&self.packed, &w.v), t.velocity(&self.packed, &w.x));
            for k in 0..3 {
                let d = r[k].lambda - old[k];
                slope += d * (v[k] - r[k].target);
                curve += d * dv[k];
            }
        }
        for (r, old) in self.rows[first_limit..].iter().zip(&w.lambda[first_limit..]) {
            let d = r.lambda - old;
            slope += d * (r.dot(&self.jac, &w.v) - r.target);
            curve += d * r.dot(&self.jac, &w.x);
        }
        let part = if curve > 0.0 { (-slope / curve).clamp(0.0, 1.0) } else { 0.0 };
        if part < 1.0 {
            for (r, old) in self.rows.iter_mut().zip(&w.lambda) {
                r.lambda = old + part * (r.lambda - old);
            }
            for (v, (old, d)) in self.v.iter_mut().zip(w.v.iter().zip(&w.x)) {
                *v = old + part * d;
            }
        }
        part
    }

    /// One Gauss-Seidel pass: joint limits and dry friction, then each contact with its friction cone.
    fn sweep(&mut self, first_limit: usize) {
        let (jac, mij, v) = (&self.jac, &self.mij, &mut self.v);
        let (contacts, limits) = self.rows.split_at_mut(first_limit);
        for row in limits {
            let new = row.clip(row.wanted(jac, v));
            row.set(new, mij, v);
        }
        let contacts = self.contacts.iter().zip(contacts.chunks_exact_mut(3)).zip(&self.triples);
        for ((c, rows), t) in contacts {
            let speed = t.velocity(&self.packed, v);
            let want = |r: &Row, speed: f64| r.lambda + (r.target - speed) * r.inv_diag;
            let normal = want(&rows[0], speed[0]).max(0.0);
            let dn = normal - rows[0].lambda;
            // Friction: solve both tangents, then project onto the cone.
            let mut t1 = want(&rows[1], speed[1] + t.cross[0] * dn);
            let mut t2 = want(&rows[2], speed[2] + t.cross[1] * dn);
            let (len, max) = ((t1 * t1 + t2 * t2).sqrt(), c.friction * normal);
            if len > max {
                let s = max / len;
                t1 *= s;
                t2 *= s;
            }
            let d = [dn, t1 - rows[1].lambda, t2 - rows[2].lambda];
            (rows[0].lambda, rows[1].lambda, rows[2].lambda) = (normal, t1, t2);
            if d != [0.0; 3] {
                t.push(d, &self.packed, v);
            }
        }
    }

    /// Move `q` along velocity `v` for `dt`.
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
    fn new(r: &[Row], friction: f64, stiff: f64, speed: [f64; 4]) -> Option<Plan> {
        if r[0].lambda <= 0.0 {
            return None;
        }
        let normal = stiff * r[0].inv_diag;
        let k = stiff * r[1].inv_diag.min(r[2].inv_diag);
        let (t1, t2, max) = (r[1].lambda, r[2].lambda, friction * r[0].lambda);
        let size = (t1 * t1 + t2 * t2).sqrt();
        if size < max * (1.0 - 1e-9) {
            return Some(Plan { normal, tangent: [k, 0.0, k], slides: false });
        }
        // The force keeps its size and turns against the velocity.
        let (v1, v2) = (speed[1] - r[1].target, speed[2] - r[2].target);
        let k = k.min(max / (v1 * v1 + v2 * v2).sqrt().max(1e-12));
        let (u1, u2) = if size > 0.0 { (t1 / size, t2 / size) } else { (0.0, 0.0) };
        Some(Plan { normal, tangent: [k * u2 * u2, -k * u1 * u2, k * u1 * u1], slides: true })
    }
    /// Change of the impulses at the given velocities.
    #[inline(always)]
    fn change(&self, r: &[Row], speed: [f64; 4]) -> [f64; 3] {
        let v = [speed[0] - r[0].target, speed[1] - r[1].target, speed[2] - r[2].target];
        let [k11, k12, k22] = self.tangent;
        [-self.normal * v[0], -(k11 * v[1] + k12 * v[2]), -(k12 * v[1] + k22 * v[2])]
    }
    /// Allowed impulses closest to what the plan gives at these velocities.
    #[inline(always)]
    fn impulse(&self, r: &[Row], friction: f64, speed: [f64; 4]) -> [f64; 3] {
        let d = self.change(r, speed);
        let normal = r[0].lambda + d[0];
        if normal <= 0.0 {
            return [0.0; 3];
        }
        let grow = if self.slides { normal / r[0].lambda } else { 1.0 };
        let (t1, t2) = (r[1].lambda * grow + d[1], r[2].lambda * grow + d[2]);
        let (size, max) = ((t1 * t1 + t2 * t2).sqrt(), friction * normal);
        let s = if size > max { max / size } else { 1.0 };
        [normal, t1 * s, t2 * s]
    }
}

impl Row {
    #[inline]
    fn dot(&self, jac: &[f64], v: &[f64]) -> f64 {
        let [(a, na), (b, nb)] = self.spans;
        let j = &jac[self.at..self.at + na + nb];
        dot(&j[..na], &v[a..a + na]) + dot(&j[na..], &v[b..b + nb])
    }
    /// Apply impulse `d` to the velocities.
    #[inline]
    fn push(&self, d: f64, mij: &[f64], v: &mut [f64]) {
        let [(a, na), (b, nb)] = self.spans;
        let m = &mij[self.at..self.at + na + nb];
        axpy(d, &m[..na], &mut v[a..a + na]);
        axpy(d, &m[na..], &mut v[b..b + nb]);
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
    /// The impulse that meets the target velocity, ignoring bounds.
    #[inline]
    fn wanted(&self, jac: &[f64], v: &[f64]) -> f64 {
        self.lambda + (self.target - self.dot(jac, v)) * self.inv_diag
    }
    #[inline]
    fn set(&mut self, lambda: f64, mij: &[f64], v: &mut [f64]) {
        let d = lambda - self.lambda;
        self.lambda = lambda;
        if d != 0.0 {
            self.push(d, mij, v);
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
