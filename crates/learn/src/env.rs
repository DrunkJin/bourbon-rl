//! Environment interface shared by training and viewing.

use crate::rng::Rng;
use physics::{Sim, Team, V3};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum End {
    /// The episode continues.
    No,
    /// A real terminal state (fall, crash): no future value.
    Failed,
    /// Time ran out: the future value is bootstrapped.
    TimeLimit,
}

#[derive(Clone, Copy, Debug)]
pub struct Outcome {
    pub reward: f32,
    pub end: End,
}

pub trait Env: Send {
    fn obs_dim(&self) -> usize;
    fn act_dim(&self) -> usize;
    fn reset(&mut self, rng: &mut Rng);
    /// Actions are unbounded policy outputs, nominally in [-1, 1].
    fn step(&mut self, action: &[f32], rng: &mut Rng) -> Outcome {
        self.act(action);
        self.advance();
        self.finish(rng)
    }
    /// The first part of `step`: take the actions.
    fn act(&mut self, action: &[f32]);
    /// The second part: move the bodies. `advance_all` does it for several environments at once.
    fn advance(&mut self) {
        for _ in 0..self.substeps() {
            self.sim_mut().step();
        }
    }
    /// The last part: judge what happened.
    fn finish(&mut self, rng: &mut Rng) -> Outcome;
    /// Physics steps in one `step`.
    fn substeps(&self) -> usize;
    /// Does `advance` do nothing but physics steps?
    fn plain(&self) -> bool {
        true
    }
    /// Write exactly `obs_dim` values.
    fn observe(&self, obs: &mut [f32]);
    fn sim(&self) -> &Sim;
    fn sim_mut(&mut self) -> &mut Sim;
    /// Seconds of simulated time per `step`.
    fn control_dt(&self) -> f64;
    /// Goal position to draw, if any.
    fn goal(&self) -> Option<V3> {
        None
    }
    /// Point the camera should follow.
    fn focus(&self) -> V3;
    /// Adapt difficulty to performance (training). Otherwise levels are drawn uniformly.
    fn set_adaptive(&mut self, _on: bool) {}
    /// Current difficulty level, for tasks that have one.
    fn level(&self) -> Option<usize> {
        None
    }
    fn set_level(&mut self, _level: usize) {}
    /// Task-specific quality measure of the current state, with its name.
    fn metric(&self) -> (&'static str, f64);
}

/// `Env::advance` for all of `envs`, several at a time if they are copies. Same results, sooner.
pub fn advance_all(team: &mut Team, envs: &mut [&mut dyn Env]) {
    let Some(first) = envs.first() else { return };
    let (model, steps) = (first.sim().model.clone(), first.substeps());
    if envs.iter().all(|e| e.plain() && e.substeps() == steps && Arc::ptr_eq(&e.sim().model, &model)) {
        let mut sims: Vec<&mut Sim> = envs.iter_mut().map(|e| e.sim_mut()).collect();
        team.step(&mut sims, steps, |_, _| {});
    } else {
        envs.iter_mut().for_each(|e| e.advance());
    }
}

/// Let `env` use the model of `other` if it has an equal one, for `advance_all`.
pub fn share_model(env: &mut dyn Env, other: &dyn Env) {
    let model = &other.sim().model;
    if *env.sim().model == **model {
        env.sim_mut().model = model.clone();
    }
}

/// Sequential writer for observation vectors.
pub struct ObsWriter<'a> {
    out: &'a mut [f32],
    at: usize,
}

impl<'a> ObsWriter<'a> {
    pub fn new(out: &'a mut [f32]) -> Self {
        ObsWriter { out, at: 0 }
    }
    pub fn f(&mut self, x: f64) -> &mut Self {
        self.out[self.at] = x as f32;
        self.at += 1;
        self
    }
    pub fn v(&mut self, v: V3) -> &mut Self {
        self.f(v.x).f(v.y).f(v.z)
    }
    pub fn done(&self) {
        assert_eq!(self.at, self.out.len(), "observation size mismatch");
    }
}
