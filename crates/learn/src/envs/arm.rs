//! Four-joint arm: bring the fingertip to a random target.

use crate::env::*;
use crate::rng::Rng;
use physics::*;
use std::sync::Arc;

const LIMITS: [(f64, f64); 4] = [(-2.8, 2.8), (-1.6, 1.6), (-2.4, 2.4), (-1.8, 1.8)];
const START: [f64; 4] = [0.0, 0.4, 1.0, 0.6];
const TIP: V3 = v3(0.0, 0.0, 0.15);

pub struct Arm {
    sim: Sim,
    /// Used only to find reachable targets.
    probe: Sim,
    hand: usize,
    target: V3,
    last: [f64; 4],
    /// Costs of the last actions.
    effort: f64,
    jerk: f64,
    steps: usize,
}

impl Arm {
    pub fn new() -> Self {
        let mut m = Model::new();
        m.dt = 0.004;
        m.ground();
        let dark = [0.25, 0.27, 0.3];
        let orange = [0.95, 0.5, 0.15];
        let base = Shape::Capsule { r: 0.08, half: 0.05 };
        m.geom(WORLD, Geom::new(base, 0.0).at(v3(0.0, 0.0, 0.08)).color(dark).visual_only());

        let turret = m.body(WORLD, v3(0.0, 0.0, 0.2));
        let j0 = Joint::hinge(V3::Z).damping(6.0).armature(0.05).limit(LIMITS[0].0, LIMITS[0].1);
        m.joint(turret, j0);
        m.geom(turret, Geom::new(Shape::Sphere { r: 0.07 }, 1.0).color(dark).visual_only());
        let mut parent = turret;
        let mut offset = v3(0.0, 0.0, 0.05);
        for (i, (len, r, mass, damping)) in
            [(0.35, 0.045, 1.5, 6.0), (0.3, 0.04, 1.0, 4.0), (0.15, 0.03, 0.4, 1.5)]
                .into_iter()
                .enumerate()
        {
            let b = m.body(parent, offset);
            let (lo, hi) = LIMITS[i + 1];
            m.joint(b, Joint::hinge(V3::Y).damping(damping).armature(0.02).limit(lo, hi));
            let end = v3(0.0, 0.0, len);
            m.geom(b, Geom::capsule_between(V3::ZERO, end, r, mass).color(orange));
            parent = b;
            offset = end;
        }
        for (j, kp) in [120.0, 120.0, 80.0, 30.0].into_iter().enumerate() {
            m.actuator(j, Drive::Position { kp }, 60.0);
        }
        let sim = Sim::new(Arc::new(m.finalize()));
        Arm { probe: sim.clone(), sim, hand: parent, target: V3::ZERO, last: [0.0; 4], effort: 0.0, jerk: 0.0, steps: 0 }
    }
    fn tip(&self) -> V3 {
        self.sim.pose[self.hand].apply(TIP)
    }
    fn sample_target(&mut self, rng: &mut Rng) {
        loop {
            for (q, (lo, hi)) in self.probe.q.iter_mut().zip(LIMITS) {
                *q = rng.range(0.85 * lo, 0.85 * hi);
            }
            self.probe.forward();
            let p = self.probe.pose[self.hand].apply(TIP);
            if p.z > 0.1 && (p.x * p.x + p.y * p.y).sqrt() > 0.2 {
                self.target = p;
                return;
            }
        }
    }
}

impl Env for Arm {
    fn obs_dim(&self) -> usize {
        25
    }
    fn act_dim(&self) -> usize {
        4
    }
    fn reset(&mut self, rng: &mut Rng) {
        self.sim.reset();
        self.steps = 0;
        for i in 0..4 {
            let q = START[i] + rng.range(-0.3, 0.3);
            self.sim.q[i] = q;
            self.sim.ctrl[i] = q;
        }
        self.sim.forward();
        self.last = [0.0; 4];
        self.sample_target(rng);
    }
    fn act(&mut self, a: &[f32]) {
        (self.effort, self.jerk) = (0.0, 0.0);
        for i in 0..4 {
            let u = (a[i] as f64).clamp(-1.0, 1.0);
            self.effort += u * u;
            self.jerk += (u - self.last[i]).powi(2);
            self.last[i] = u;
            // Actions move the joint setpoint by up to 3 rad/s, kept near the actual angle.
            let q = self.sim.q[i];
            let goal = (self.sim.ctrl[i] + 0.06 * u).clamp(q - 0.4, q + 0.4);
            self.sim.ctrl[i] = goal.clamp(LIMITS[i].0, LIMITS[i].1);
        }
    }
    fn finish(&mut self, _: &mut Rng) -> Outcome {
        self.steps += 1;
        let d = (self.tip() - self.target).norm();
        let reward = 0.5 * (-d / 0.2).exp() + (-(d / 0.04).powi(2)).exp() - 0.3 * d
            - 0.01 * self.effort
            - 0.01 * self.jerk;
        let end = if self.steps >= 200 { End::TimeLimit } else { End::No };
        Outcome { reward: reward as f32, end }
    }
    fn observe(&self, obs: &mut [f32]) {
        let mut w = ObsWriter::new(obs);
        for i in 0..4 {
            let q = self.sim.q[i];
            w.f(q.sin()).f(q.cos()).f(0.2 * self.sim.v[i]).f(self.sim.ctrl[i] - q);
        }
        let tip = self.tip();
        w.v(tip).v(self.target).v(self.target - tip).done();
    }
    fn sim(&self) -> &Sim {
        &self.sim
    }
    fn sim_mut(&mut self) -> &mut Sim {
        &mut self.sim
    }
    fn substeps(&self) -> usize {
        5
    }
    fn control_dt(&self) -> f64 {
        0.02
    }
    fn goal(&self) -> Option<V3> {
        Some(self.target)
    }
    fn focus(&self) -> V3 {
        v3(0.0, 0.0, 0.45)
    }
    fn metric(&self) -> (&'static str, f64) {
        ("tip distance (m)", (self.tip() - self.target).norm())
    }
}
