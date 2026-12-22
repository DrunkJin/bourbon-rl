//! Environment interface shared by training and viewing.

use crate::rng::Rng;
use physics::{Sim, V3};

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
    fn step(&mut self, action: &[f32], rng: &mut Rng) -> Outcome;
    /// Write exactly `obs_dim` values.
    fn observe(&self, obs: &mut [f32]);
    fn sim(&self) -> &Sim;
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
