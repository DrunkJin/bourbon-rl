//! Balance a pole on a sliding cart.

use crate::env::*;
use crate::rng::Rng;
use physics::*;
use std::sync::Arc;

pub struct CartPole {
    sim: Sim,
    steps: usize,
}

impl CartPole {
    pub fn new() -> Self {
        let mut m = Model::new();
        m.dt = 0.005;
        let rail = Shape::Capsule { r: 0.02, half: 2.6 };
        let along_x = Quat::z_to(V3::X);
        m.geom(WORLD, Geom::new(rail, 0.0).at(v3(0.0, 0.0, 1.0)).rotated(along_x).visual_only());
        m.geom(WORLD, Geom::new(Shape::Plane, 0.0).color([0.32, 0.36, 0.42]).visual_only());
        let cart = m.body(WORLD, v3(0.0, 0.0, 1.0));
        let slide = m.joint(cart, Joint::slide(V3::X).damping(0.1));
        let cart_shape = Shape::Box { half: v3(0.2, 0.12, 0.08) };
        m.geom(cart, Geom::new(cart_shape, 1.0).color([0.2, 0.45, 0.85]).visual_only());
        let pole = m.body(cart, V3::ZERO);
        m.joint(pole, Joint::hinge(V3::Y).damping(0.002));
        let tip = v3(0.0, 0.0, 1.0);
        let rod = Geom::capsule_between(V3::ZERO, tip, 0.03, 0.1);
        m.geom(pole, rod.color([0.95, 0.6, 0.2]).visual_only());
        m.actuator(slide, Drive::Force { gear: 15.0 }, 15.0);
        CartPole { sim: Sim::new(Arc::new(m.finalize())), steps: 0 }
    }
}

impl Env for CartPole {
    fn obs_dim(&self) -> usize {
        5
    }
    fn act_dim(&self) -> usize {
        1
    }
    fn reset(&mut self, rng: &mut Rng) {
        self.sim.reset();
        self.steps = 0;
        self.sim.q[0] = rng.range(-1.0, 1.0);
        self.sim.q[1] = rng.range(-0.2, 0.2);
        self.sim.v[0] = rng.range(-0.3, 0.3);
        self.sim.v[1] = rng.range(-0.3, 0.3);
        self.sim.forward();
    }
    fn act(&mut self, a: &[f32]) {
        self.sim.ctrl[0] = (a[0] as f64).clamp(-1.0, 1.0);
    }
    fn finish(&mut self, _: &mut Rng) -> Outcome {
        let u = self.sim.ctrl[0];
        self.steps += 1;
        let (x, th) = (self.sim.q[0], self.sim.q[1]);
        let failed = x.abs() > 2.4 || th.abs() > 0.6;
        let reward = th.cos() - 0.1 * x * x - 0.01 * u * u;
        let end = match (failed, self.steps >= 500) {
            (true, _) => End::Failed,
            (_, true) => End::TimeLimit,
            _ => End::No,
        };
        Outcome { reward: reward as f32, end }
    }
    fn observe(&self, obs: &mut [f32]) {
        let (q, v) = (&self.sim.q, &self.sim.v);
        ObsWriter::new(obs).f(q[0]).f(q[1].sin()).f(q[1].cos()).f(v[0]).f(v[1]).done();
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
    fn focus(&self) -> V3 {
        v3(0.0, 0.0, 1.2)
    }
    fn metric(&self) -> (&'static str, f64) {
        ("pole angle (rad)", self.sim.q[1].abs())
    }
}
