//! Legged locomotion shared by all walking robots: track a commanded planar velocity
//! and yaw rate, on flat ground or on the training ground with a difficulty curriculum.

use super::ground;
use crate::env::*;
use crate::rng::Rng;
use physics::*;
use std::sync::Arc;

pub struct Foot {
    pub body: usize,
    pub geom: usize,
    /// Sole center in the foot body frame.
    pub sole: V3,
}

/// Alternating step clock, for robots that do not find a gait by themselves.
pub struct Gait {
    pub period: f64,
    /// Fraction of the cycle each foot stays down.
    pub stance: f64,
    pub clearance: f64,
}

pub struct Weights {
    pub track: f64,
    pub track_width: f64,
    pub turn: f64,
    pub alive: f64,
    pub air_time: f64,
    pub vertical: f64,
    pub wobble: f64,
    pub tilt: f64,
    pub height: f64,
    pub rate: f64,
    pub torque: f64,
    pub slip: f64,
}

/// A robot description. Joint 0 must be the free joint of `trunk`, followed by the
/// actuated hinges in actuator order.
pub struct Robot {
    pub model: Model,
    pub trunk: usize,
    pub feet: Vec<Foot>,
    /// Geoms that end the episode when they touch anything.
    pub fragile: Vec<usize>,
    pub stance: Vec<f64>,
    /// Penalty on leaving the stance, per joint.
    pub pose_weight: Vec<f64>,
    pub action_scale: f64,
    pub height: f64,
    pub min_height: f64,
    pub min_foot_gap: f64,
    /// Command limits: forward (lo, hi), lateral, yaw rate.
    pub speed: (f64, f64),
    pub lateral: f64,
    pub yaw_rate: f64,
    /// Size of random velocity kicks, m/s.
    pub push: f64,
    pub gait: Option<Gait>,
    pub weights: Weights,
}

const SCAN_X: [f64; 7] = [-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8];
const SCAN_Y: [f64; 5] = [-0.3, -0.15, 0.0, 0.15, 0.3];
const EPISODE: usize = 1000;
const COMMAND_STEPS: usize = 250;

pub struct Walker {
    robot: Robot,
    sim: Sim,
    terrain: Option<Arc<Terrain>>,
    command: V3,
    last: Vec<f64>,
    /// How much the last actions differ from those before.
    rate: f64,
    air_time: Vec<f64>,
    phase: f64,
    steps: usize,
    level: usize,
    adaptive: bool,
    /// Sum of the velocity tracking score over the episode.
    tracked: f64,
}

impl Walker {
    /// `build` receives a model that already holds the ground.
    pub fn new(build: impl Fn(Model) -> Robot, rough: bool) -> Walker {
        let mut m = Model::new();
        let terrain = rough.then(ground::shared);
        match &terrain {
            Some(t) => m.add_terrain(t.clone()),
            None => m.ground(),
        };
        let robot = build(m);
        let n = robot.stance.len();
        assert_eq!(robot.model.actuators.len(), n);
        assert_eq!(robot.model.nv, 6 + n);
        assert_eq!(robot.pose_weight.len(), n);
        Walker {
            sim: Sim::new(Arc::new(robot.model.clone())),
            terrain,
            command: V3::ZERO,
            last: vec![0.0; n],
            rate: 0.0,
            air_time: vec![0.0; robot.feet.len()],
            phase: 0.0,
            steps: 0,
            level: 0,
            adaptive: false,
            tracked: 0.0,
            robot,
        }
    }

    fn ground(&self, p: V3) -> f64 {
        self.terrain.as_ref().map_or(0.0, |t| t.height(p.x, p.y))
    }
    fn sample_command(&mut self, rng: &mut Rng) {
        let r = &self.robot;
        self.command = if rng.unit() < 0.1 {
            V3::ZERO
        } else {
            v3(
                rng.range(r.speed.0, r.speed.1),
                rng.range(-r.lateral, r.lateral),
                rng.range(-r.yaw_rate, r.yaw_rate),
            )
        };
    }
    fn moving(&self) -> bool {
        self.command.norm() > 0.1
    }
    fn body_frame(&self, v: V3) -> V3 {
        self.sim.pose[self.robot.trunk].q.conj().rotate(v)
    }
    /// Trunk velocity in the trunk frame.
    fn velocity(&self) -> V3 {
        self.body_frame(v3(self.sim.v[0], self.sim.v[1], self.sim.v[2]))
    }
    fn heading(&self) -> (V3, V3) {
        let f = self.sim.pose[self.robot.trunk].q.rotate(V3::X);
        let f = v3(f.x, f.y, 0.0).unit_or(V3::X);
        (f, v3(-f.y, f.x, 0.0))
    }
    fn touching(&self, geom: usize) -> bool {
        self.sim
            .contacts
            .iter()
            .any(|c| (c.geom_a == geom || c.geom_b == geom) && c.impulse[0] > 0.0)
    }
    /// Position of foot `k` in its step cycle, 0..1.
    fn foot_phase(&self, k: usize) -> f64 {
        (self.phase + k as f64 / self.robot.feet.len() as f64).fract()
    }

    /// Curriculum: harder after good tracking, easier after an early fall.
    fn choose_level(&mut self, rng: &mut Rng) {
        if self.terrain.is_none() {
            return;
        }
        if !self.adaptive {
            self.level = rng.below(ground::LEVELS);
            return;
        }
        if self.steps == 0 {
            // Fresh start, or a level restored from a checkpoint.
            return;
        }
        let score = self.tracked / EPISODE as f64;
        if score > 0.65 {
            self.level += 1;
            // Solved everything: replay any level so easy ones are not forgotten.
            if self.level == ground::LEVELS {
                self.level = rng.below(ground::LEVELS);
            }
        } else if score < 0.35 {
            self.level = self.level.saturating_sub(1);
        }
    }

    fn feet_reward(&mut self) -> f64 {
        let dt = self.control_dt();
        let moving = self.moving();
        let w = &self.robot.weights;
        let mut reward = 0.0;
        for (k, foot) in self.robot.feet.iter().enumerate() {
            let down = self.touching(foot.geom);
            let sole = self.sim.pose[foot.body].apply(foot.sole);
            if down {
                let v = self.sim.velocity_at(foot.body, sole);
                reward -= w.slip * (v.x * v.x + v.y * v.y).min(4.0);
                if self.air_time[k] > 0.0 && moving {
                    reward += w.air_time * (self.air_time[k] - 0.25).min(0.15);
                }
                self.air_time[k] = 0.0;
            } else {
                self.air_time[k] += dt;
            }
            if let Some(g) = &self.robot.gait {
                let phase = self.foot_phase(k);
                let want_down = !moving || phase < g.stance;
                reward += if want_down == down { 0.2 } else { -0.2 };
                if !want_down {
                    let swing = (phase - g.stance) / (1.0 - g.stance);
                    let goal = g.clearance * (std::f64::consts::PI * swing).sin();
                    let low = (goal - (sole.z - self.ground(sole))).clamp(0.0, 0.2);
                    reward -= 40.0 * low * low;
                }
            }
        }
        if let [a, b] = &self.robot.feet[..] {
            let (_, left) = self.heading();
            let gap = (self.sim.pose[a.body].p - self.sim.pose[b.body].p).dot(left);
            reward -= 5.0 * (self.robot.min_foot_gap - gap).clamp(0.0, 0.3);
        }
        reward
    }
}

impl Env for Walker {
    fn obs_dim(&self) -> usize {
        let clock = if self.robot.gait.is_some() { 2 } else { 0 };
        let scan = if self.terrain.is_some() { SCAN_X.len() * SCAN_Y.len() } else { 0 };
        12 + 3 * self.robot.stance.len() + clock + scan
    }
    fn act_dim(&self) -> usize {
        self.robot.stance.len()
    }
    fn reset(&mut self, rng: &mut Rng) {
        self.choose_level(rng);
        self.sim.reset();
        self.steps = 0;
        self.tracked = 0.0;
        self.phase = rng.unit();
        self.last.fill(0.0);
        self.air_time.fill(0.0);
        let ground =
            if self.terrain.is_some() { ground::start(self.level, rng) } else { V3::ZERO };
        let q = Quat::axis_angle(V3::Z, rng.range(0.0, std::f64::consts::TAU));
        let p = ground + V3::Z * (self.robot.height + 0.02);
        self.sim.set_free_pose(0, Pose { p, q });
        for (i, &s) in self.robot.stance.iter().enumerate() {
            self.sim.q[7 + i] = s + rng.range(-0.08, 0.08);
            self.sim.ctrl[i] = s;
        }
        for v in &mut self.sim.v[..6] {
            *v = rng.range(-0.2, 0.2);
        }
        self.sim.forward();
        self.sample_command(rng);
    }
    fn act(&mut self, a: &[f32]) {
        let n = self.robot.stance.len();
        self.rate = 0.0;
        for i in 0..n {
            let u = (a[i] as f64).clamp(-4.0, 4.0);
            self.rate += (u - self.last[i]).powi(2);
            self.last[i] = u;
            self.sim.ctrl[i] = self.robot.stance[i] + self.robot.action_scale * u;
        }
    }
    fn finish(&mut self, rng: &mut Rng) -> Outcome {
        self.steps += 1;
        if let Some(g) = &self.robot.gait {
            self.phase = (self.phase + self.control_dt() / g.period).fract();
        }

        let feet = self.feet_reward();
        let v = self.velocity();
        let w = self.body_frame(self.sim.angular_velocity(self.robot.trunk));
        let up = self.body_frame(V3::Z);
        let trunk = self.sim.pose[self.robot.trunk].p;
        let height = trunk.z - self.ground(trunk);
        let error = (v.x - self.command.x).powi(2) + (v.y - self.command.y).powi(2);
        let turn = (w.z - self.command.z).powi(2);
        let (mut torque, mut pose) = (0.0, 0.0);
        for (i, act) in self.robot.model.actuators.iter().enumerate() {
            let q = self.sim.q[7 + i];
            let Drive::Position { kp } = act.drive else { continue };
            let damping = self.robot.model.joints[act.joint].damping;
            let f = kp * (self.sim.ctrl[i] - q) - damping * self.sim.v[6 + i];
            torque += (f / act.max_force).powi(2);
            pose += self.robot.pose_weight[i] * (q - self.robot.stance[i]).powi(2);
        }
        let k = &self.robot.weights;
        let tracking = (-error / k.track_width).exp();
        self.tracked += tracking;
        let reward = k.track * tracking + k.turn * (-turn / 0.25).exp() + k.alive + feet
            - k.vertical * v.z.powi(2)
            - k.wobble * (w.x * w.x + w.y * w.y)
            - k.tilt * (up.x * up.x + up.y * up.y)
            - k.height * (height - self.robot.height).powi(2)
            - k.rate * self.rate
            - k.torque * torque
            - pose;
        let fell = up.z < 0.5
            || height < self.robot.min_height
            || self.robot.fragile.iter().any(|&g| self.touching(g));
        let end = match (fell, self.steps >= EPISODE) {
            (true, _) => End::Failed,
            (_, true) => End::TimeLimit,
            _ => End::No,
        };
        if end == End::No {
            if self.steps.is_multiple_of(COMMAND_STEPS) {
                self.sample_command(rng);
            }
            if self.robot.push > 0.0 && rng.unit() < 0.004 {
                let p = self.robot.push;
                self.sim.v[0] += rng.range(-p, p);
                self.sim.v[1] += rng.range(-p, p);
                self.sim.forward();
            }
        }
        // Clipping at zero keeps early penalties from rewarding a quick fall.
        Outcome { reward: reward.max(0.0) as f32, end }
    }
    fn observe(&self, obs: &mut [f32]) {
        let n = self.robot.stance.len();
        let mut w = ObsWriter::new(obs);
        w.v(self.velocity());
        w.v(self.body_frame(self.sim.angular_velocity(self.robot.trunk)) * 0.25);
        w.v(self.body_frame(V3::Z)).v(self.command);
        for i in 0..n {
            w.f(self.sim.q[7 + i] - self.robot.stance[i]);
        }
        for i in 0..n {
            w.f(self.sim.v[6 + i] * 0.05);
        }
        for &a in &self.last {
            w.f(a);
        }
        if self.robot.gait.is_some() {
            let (s, c) = (std::f64::consts::TAU * self.phase).sin_cos();
            w.f(s).f(c);
        }
        if let Some(t) = &self.terrain {
            let p = self.sim.pose[self.robot.trunk].p;
            let (fwd, left) = self.heading();
            for x in SCAN_X {
                for y in SCAN_Y {
                    let at = p + fwd * x + left * y;
                    let below = p.z - t.height(at.x, at.y) - self.robot.height;
                    w.f(4.0 * below.clamp(-0.6, 0.6));
                }
            }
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
        5
    }
    fn control_dt(&self) -> f64 {
        5.0 * self.sim.model.dt
    }
    fn focus(&self) -> V3 {
        self.sim.pose[self.robot.trunk].p
    }
    fn metric(&self) -> (&'static str, f64) {
        let v = self.velocity();
        let e = v3(v.x - self.command.x, v.y - self.command.y, 0.0);
        ("velocity error (m/s)", e.norm())
    }
    fn set_adaptive(&mut self, on: bool) {
        self.adaptive = on;
    }
    fn set_level(&mut self, level: usize) {
        self.level = level.min(ground::LEVELS - 1);
    }
    fn level(&self) -> Option<usize> {
        self.terrain.as_ref().map(|_| self.level)
    }
}
