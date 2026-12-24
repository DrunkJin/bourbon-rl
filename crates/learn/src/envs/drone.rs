//! Quadrotor: fly to a random target and hover, with motor lag and drag.

use crate::env::*;
use crate::rng::Rng;
use physics::*;
use std::sync::Arc;

const ARM: f64 = 0.12;
/// Yaw torque per newton of thrust (m).
const YAW: f64 = 0.016;
const MOTOR_LAG: f64 = 0.04;
/// Rotor offsets (units of ARM) and spin directions.
const ROTORS: [(f64, f64, f64); 4] =
    [(1.0, 1.0, 1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0), (1.0, -1.0, -1.0)];

pub struct Drone {
    sim: Sim,
    body: usize,
    hover: f64,
    thrust: [f64; 4],
    /// Last actions.
    command: [f64; 4],
    target: V3,
    steps: usize,
}

impl Drone {
    pub fn new() -> Self {
        let mut m = Model::new();
        m.dt = 0.005;
        m.ground();
        let b = m.body(WORLD, v3(0.0, 0.0, 1.5));
        m.joint(b, Joint::free());
        let hull = Shape::Box { half: v3(0.07, 0.05, 0.025) };
        m.geom(b, Geom::new(hull, 0.4).color([0.15, 0.17, 0.2]));
        for (i, (x, y, _)) in ROTORS.into_iter().enumerate() {
            let p = v3(x * ARM, y * ARM, 0.01);
            let boom = Geom::capsule_between(V3::ZERO, p, 0.01, 0.02);
            m.geom(b, boom.color([0.6, 0.6, 0.65]).visual_only());
            // Front rotors are red so heading is visible.
            let front = i == 0 || i == 3;
            let color = if front { [0.9, 0.25, 0.2] } else { [0.2, 0.5, 0.9] };
            let disc = Shape::Box { half: v3(0.06, 0.06, 0.006) };
            m.geom(b, Geom::new(disc, 0.03).at(p + v3(0.0, 0.0, 0.015)).color(color));
        }
        let m = m.finalize();
        let hover = m.bodies[b].mass * 9.81 / 4.0;
        Drone {
            sim: Sim::new(Arc::new(m)),
            body: b,
            hover,
            thrust: [hover; 4],
            command: [0.0; 4],
            target: V3::ZERO,
            steps: 0,
        }
    }
    fn error(&self) -> V3 {
        self.target - self.sim.pose[self.body].p
    }
    fn velocity(&self) -> V3 {
        v3(self.sim.v[0], self.sim.v[1], self.sim.v[2])
    }
}

impl Env for Drone {
    fn obs_dim(&self) -> usize {
        22
    }
    fn act_dim(&self) -> usize {
        4
    }
    fn reset(&mut self, rng: &mut Rng) {
        self.sim.reset();
        self.steps = 0;
        self.thrust = [self.hover; 4];
        let mut r = |s: f64| v3(rng.range(-s, s), rng.range(-s, s), rng.range(-s, s));
        let p = v3(0.0, 0.0, 2.0) + r(0.8);
        self.target = v3(0.0, 0.0, 2.0) + r(1.0);
        self.sim.set_free_pose(0, Pose { p, q: Quat::from_rotvec(r(0.4)) });
        let (lin, ang) = (r(0.5), r(0.5));
        self.sim.v.copy_from_slice(&[lin.x, lin.y, lin.z, ang.x, ang.y, ang.z]);
        self.sim.forward();
    }
    fn act(&mut self, a: &[f32]) {
        self.command = std::array::from_fn(|i| (a[i] as f64).clamp(-1.0, 1.0));
    }
    fn advance(&mut self) {
        let dt = self.sim.model.dt;
        for _ in 0..self.substeps() {
            let (mut f, mut t) = (V3::ZERO, V3::ZERO);
            for (i, (x, y, spin)) in ROTORS.into_iter().enumerate() {
                let command = self.hover * (1.0 + 0.9 * self.command[i]);
                self.thrust[i] += (command - self.thrust[i]) * dt / MOTOR_LAG;
                let lift = v3(0.0, 0.0, self.thrust[i]);
                f += lift;
                t += v3(x * ARM, y * ARM, 0.0).cross(lift) + V3::Z * (spin * YAW * self.thrust[i]);
            }
            let q = self.sim.pose[self.body].q;
            let drag = self.velocity() * -0.1;
            let spin_drag = self.sim.angular_velocity(self.body) * -0.002;
            self.sim.xfrc[self.body] = (q.rotate(f) + drag, q.rotate(t) + spin_drag);
            self.sim.step();
        }
    }
    /// Thrust and drag change with every physics step.
    fn plain(&self) -> bool {
        false
    }
    fn finish(&mut self, _: &mut Rng) -> Outcome {
        self.steps += 1;
        let effort = self.command.iter().fold(0.0, |sum, u| sum + u * u);
        let d = self.error().norm();
        let q = self.sim.pose[self.body].q;
        let up = q.rotate(V3::Z).z;
        let w = self.sim.angular_velocity(self.body).norm();
        let reward = (-d).exp() + (-(d / 0.15).powi(2)).exp() + 0.2 * up
            - 0.03 * w.min(20.0)
            - 0.02 * self.velocity().norm()
            - 0.01 * effort;
        let crashed = d > 4.0 || self.sim.pose[self.body].p.z < 0.15 || up < -0.3;
        let end = match (crashed, self.steps >= 400) {
            (true, _) => End::Failed,
            (_, true) => End::TimeLimit,
            _ => End::No,
        };
        Outcome { reward: reward as f32, end }
    }
    fn observe(&self, obs: &mut [f32]) {
        let q = self.sim.pose[self.body].q;
        let to_body = |v: V3| q.conj().rotate(v);
        let r = q.matrix();
        let mut w = ObsWriter::new(obs);
        w.v(to_body(self.error())).v(to_body(self.velocity()));
        w.v(to_body(self.sim.angular_velocity(self.body)) * 0.2);
        w.v(r.c[0]).v(r.c[1]).v(r.c[2]);
        for t in self.thrust {
            w.f(t / self.hover - 1.0);
        }
        w.done();
    }
    fn sim(&self) -> &Sim {
        &self.sim
    }
    fn sim_mut(&mut self) -> &mut Sim {
        &mut self.sim
    }
    fn substeps(&self) -> usize {
        4
    }
    fn control_dt(&self) -> f64 {
        0.02
    }
    fn goal(&self) -> Option<V3> {
        Some(self.target)
    }
    fn focus(&self) -> V3 {
        self.sim.pose[self.body].p
    }
    fn metric(&self) -> (&'static str, f64) {
        ("target distance (m)", self.error().norm())
    }
}
