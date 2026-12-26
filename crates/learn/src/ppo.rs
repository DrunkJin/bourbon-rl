//! Proximal policy optimization with threaded rollouts and data-parallel gradients.

use crate::env::{advance_all, share_model, End, Env};
use crate::nn::{Adam, Tape};
use crate::policy::{self, Policy, TrainingState};
use crate::rng::Rng;
use physics::{parallel, Team, WIDTH};
use std::io;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Config {
    pub envs: usize,
    /// Control steps per environment and iteration.
    pub horizon: usize,
    pub epochs: usize,
    pub minibatches: usize,
    pub gamma: f32,
    pub lambda: f32,
    pub clip: f32,
    pub lr: f32,
    /// The learning rate adapts to keep the policy KL near this value.
    pub target_kl: f32,
    pub entropy: f32,
    pub hidden: Vec<usize>,
    pub threads: usize,
    pub seed: u64,
}

impl Config {
    pub fn for_env(name: &str) -> Config {
        let base = Config {
            envs: 64,
            horizon: 64,
            epochs: 5,
            minibatches: 4,
            gamma: 0.99,
            lambda: 0.95,
            clip: 0.2,
            lr: 1e-3,
            target_kl: 0.01,
            entropy: 0.0,
            hidden: vec![64, 64],
            threads: std::thread::available_parallelism().map_or(4, |n| n.get()),
            seed: 1,
        };
        match name {
            "arm" | "drone" => Config { envs: 256, hidden: vec![64, 64], ..base },
            "quadruped" | "quadruped-rough" | "biped" | "biped-rough" => Config {
                envs: 1024,
                horizon: 24,
                entropy: 0.003,
                hidden: vec![128, 128],
                ..base
            },
            _ => base,
        }
    }
    /// Iterations that solve the built-in task with default settings.
    pub fn default_iterations(name: &str) -> usize {
        match name {
            "cartpole" => 60,
            "arm" => 200,
            "drone" => 300,
            "quadruped-rough" => 1000,
            "biped" => 1000,
            "biped-rough" => 2000,
            _ => 500,
        }
    }
}

struct Slot {
    env: Box<dyn Env>,
    rng: Rng,
    ret: f32,
    len: usize,
}

#[derive(Default)]
struct Batch {
    obs: Vec<f32>,
    act: Vec<f32>,
    logp: Vec<f32>,
    adv: Vec<f32>,
    ret: Vec<f32>,
    raw_obs: Vec<f32>,
    rewards: Vec<f32>,
    /// (return, length) of each finished episode.
    episodes: Vec<(f32, usize)>,
}

#[derive(Clone, Debug)]
pub struct Stats {
    pub iteration: usize,
    pub total_steps: usize,
    /// Mean over episodes finished this iteration; NaN when none finished.
    pub mean_return: f32,
    pub mean_length: f32,
    pub reward_per_step: f32,
    pub kl: f32,
    pub lr: f32,
    pub std: f32,
    /// Mean difficulty level, for tasks with a curriculum.
    pub level: Option<f32>,
    pub rollout_seconds: f64,
    pub update_seconds: f64,
}

/// The learning half of PPO. It never calls an environment, so any language can drive it:
/// `act`, step your own environments, `record`, and `learn` after `horizon` steps.
pub struct Learner {
    pub policy: Policy,
    pub config: Config,
    adam: Adam,
    lr: f32,
    rng: Rng,
    iteration: usize,
    total_steps: usize,
    buffer: Buffer,
    updater: Option<Box<dyn Updater>>,
}

/// One round of learning from a rollout, for hardware other than the CPU.
pub struct Update<'a> {
    pub policy: &'a mut Policy,
    pub adam: &'a mut Adam,
    pub lr: &'a mut f32,
    pub config: &'a Config,
    /// Normalized observations.
    pub obs: &'a [f32],
    pub act: &'a [f32],
    pub logp: &'a [f32],
    /// Advantages with mean 0 and deviation 1.
    pub adv: &'a [f32],
    pub ret: &'a [f32],
    /// The order of samples in each epoch, one after another.
    pub orders: &'a [u32],
}

pub trait Updater: Send {
    /// Learn, and return the KL divergence at the last minibatch. Must leave everything as it was
    /// when it fails.
    fn update(&mut self, u: Update) -> Result<f32, String>;
}

/// Transitions collected through `act` and `record`, time-major.
#[derive(Default)]
struct Buffer {
    batch: Batch,
    values: Vec<f32>,
    shaped: Vec<f32>,
    ended: Vec<bool>,
    returns: Vec<f32>,
    lengths: Vec<usize>,
    /// `act` was called and its rewards are still missing.
    waiting: bool,
    since: Option<Instant>,
}

/// Built-in environments plus a learner, with rollouts entirely inside worker threads.
pub struct Trainer {
    pub learner: Learner,
    slots: Vec<Slot>,
}

/// Work is split into this many pieces regardless of the thread count, so results do not
/// depend on it, and fast cores take more pieces than efficiency cores.
pub const JOBS: usize = 32;

impl Learner {
    pub fn new(obs_dim: usize, act_dim: usize, config: Config) -> Learner {
        assert!(config.envs > 0 && config.horizon > 0 && config.threads > 0);
        let mut rng = Rng::new(config.seed);
        let policy = Policy::new(obs_dim, act_dim, &config.hidden, &mut rng);
        Learner::with(policy, rng, config)
    }

    /// Learn to pick one option from each of `choices`. Actions are option indices.
    pub fn with_choices(obs_dim: usize, choices: &[usize], config: Config) -> Learner {
        assert!(config.envs > 0 && config.horizon > 0 && config.threads > 0);
        let mut rng = Rng::new(config.seed);
        let policy = Policy::with_choices(obs_dim, choices, &config.hidden, &mut rng);
        Learner::with(policy, rng, config)
    }

    fn with(policy: Policy, rng: Rng, config: Config) -> Learner {
        let n = policy.actor.params.len() + policy.critic.params.len() + policy.log_std.len();
        Learner {
            adam: Adam::new(n),
            lr: config.lr,
            policy,
            rng,
            config,
            iteration: 0,
            total_steps: 0,
            buffer: Buffer::default(),
            updater: None,
        }
    }

    /// Learn elsewhere from now on. The result is the same up to rounding.
    pub fn learn_on(&mut self, updater: Box<dyn Updater>) {
        self.updater = Some(updater);
    }

    pub fn iteration(&self) -> usize {
        self.iteration
    }

    /// Steps recorded since the last `learn`.
    pub fn recorded(&self) -> usize {
        self.buffer.shaped.len() / self.config.envs
    }

    /// Sample an exploration action for every environment. `obs` is envs x obs_dim.
    pub fn act(&mut self, obs: &[f32], actions: &mut [f32]) -> Result<(), String> {
        let (n, no, na) = (self.config.envs, self.policy.norm.mean.len(), self.policy.act_dim());
        check_len("observations", obs.len(), n * no)?;
        check_len("actions", actions.len(), n * na)?;
        check_finite("observations", obs)?;
        if self.buffer.waiting {
            return Err("call record before the next act".into());
        }
        if self.recorded() == self.config.horizon {
            return Err("the rollout is full: call update (rl_learner_update)".into());
        }
        self.buffer.since.get_or_insert_with(Instant::now);
        let (mean, values, x) = self.forward(obs);
        let b = &mut self.buffer;
        for (out, act) in
            mean.chunks_exact(self.policy.out_dim()).zip(actions.chunks_exact_mut(na))
        {
            b.batch.logp.push(self.policy.sample(out, &mut self.rng, act));
        }
        b.batch.raw_obs.extend_from_slice(obs);
        b.batch.obs.extend(x);
        b.batch.act.extend_from_slice(actions);
        b.values.extend(values);
        b.waiting = true;
        Ok(())
    }

    /// Record the result of the last `act`. When any environment is `truncated`, row i of
    /// `final_obs` must hold its last observation before the reset; other rows are ignored.
    pub fn record(
        &mut self,
        rewards: &[f32],
        terminated: &[u8],
        truncated: &[u8],
        final_obs: Option<&[f32]>,
    ) -> Result<(), String> {
        let (n, no) = (self.config.envs, self.policy.norm.mean.len());
        check_len("rewards", rewards.len(), n)?;
        check_len("terminated", terminated.len(), n)?;
        check_len("truncated", truncated.len(), n)?;
        check_finite("rewards", rewards)?;
        if !self.buffer.waiting {
            return Err("call act before record".into());
        }
        let mut shaped = rewards.to_vec();
        let cut: Vec<usize> =
            (0..n).filter(|&i| truncated[i] != 0 && terminated[i] == 0).collect();
        if !cut.is_empty() {
            let f = final_obs.ok_or("truncated environments need final observations")?;
            check_len("final observations", f.len(), n * no)?;
            let mut rows = Vec::with_capacity(cut.len() * no);
            for &i in &cut {
                rows.extend_from_slice(&f[i * no..(i + 1) * no]);
            }
            check_finite("final observations", &rows)?;
            self.policy.norm.apply(&mut rows);
            let mut tape = Tape::default();
            self.policy.critic.forward(&rows, cut.len(), &mut tape);
            for (&i, v) in cut.iter().zip(tape.output()) {
                shaped[i] += self.config.gamma * v;
            }
        }
        let b = &mut self.buffer;
        b.returns.resize(n, 0.0);
        b.lengths.resize(n, 0);
        for i in 0..n {
            b.returns[i] += rewards[i];
            b.lengths[i] += 1;
            let ended = terminated[i] != 0 || truncated[i] != 0;
            if ended {
                b.batch.episodes.push((b.returns[i], b.lengths[i]));
                b.returns[i] = 0.0;
                b.lengths[i] = 0;
            }
            b.ended.push(ended);
        }
        b.batch.rewards.extend_from_slice(rewards);
        b.shaped.extend(shaped);
        b.waiting = false;
        Ok(())
    }

    /// Update the policy from the recorded steps. `obs` is the current observation.
    pub fn learn(&mut self, obs: &[f32]) -> Result<Stats, String> {
        let n = self.config.envs;
        check_len("observations", obs.len(), n * self.policy.norm.mean.len())?;
        check_finite("observations", obs)?;
        if self.buffer.waiting || self.recorded() == 0 {
            return Err("nothing to learn from: call act and record first".into());
        }
        let last = self.forward(obs).1;
        let b = &mut self.buffer;
        b.values.extend(last);
        let mut batch = std::mem::take(&mut b.batch);
        let c = &self.config;
        (batch.adv, batch.ret) = advantages(&b.shaped, &b.ended, &b.values, n, c.gamma, c.lambda);
        b.values.clear();
        b.shaped.clear();
        b.ended.clear();
        let seconds = b.since.take().map_or(0.0, |t| t.elapsed().as_secs_f64());
        self.finish(batch, seconds)
    }

    /// Batched forward pass on raw observations: means, values, normalized observations.
    fn forward(&self, obs: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let no = self.policy.norm.mean.len();
        let rows = self.config.envs.div_ceil(JOBS) * no;
        let policy = &self.policy;
        let parts = parallel(obs.chunks(rows), self.config.threads, |o| {
            let mut x = o.to_vec();
            policy.norm.apply(&mut x);
            let (mut actor, mut critic) = (Tape::default(), Tape::default());
            policy.actor.forward(&x, x.len() / no, &mut actor);
            policy.critic.forward(&x, x.len() / no, &mut critic);
            (actor.output().to_vec(), critic.output().to_vec(), x)
        });
        let mut out = (vec![], vec![], vec![]);
        for (m, v, x) in parts {
            out.0.extend(m);
            out.1.extend(v);
            out.2.extend(x);
        }
        out
    }

    fn finish(&mut self, b: Batch, rollout_seconds: f64) -> Result<Stats, String> {
        let t = Instant::now();
        let kl = self.update(&b)?;
        // Normalizer changes only between iterations, so stored log-probs stay valid.
        self.policy.norm.update(&b.raw_obs);
        self.iteration += 1;
        self.total_steps += b.logp.len();
        let n = b.episodes.len() as f32;
        let (sum, len) = b.episodes.iter().fold((0.0, 0), |(r, l), e| (r + e.0, l + e.1));
        Ok(Stats {
            iteration: self.iteration,
            total_steps: self.total_steps,
            mean_return: sum / n,
            mean_length: len as f32 / n,
            reward_per_step: b.rewards.iter().sum::<f32>() / b.rewards.len() as f32,
            kl,
            lr: self.lr,
            std: self.policy.log_std.iter().map(|x| x.exp()).sum::<f32>()
                / self.policy.log_std.len() as f32,
            level: None,
            rollout_seconds,
            update_seconds: t.elapsed().as_secs_f64(),
        })
    }

    fn state(&self, levels: Vec<u32>) -> TrainingState {
        TrainingState {
            adam: self.adam.clone(),
            lr: self.lr,
            iteration: self.iteration as u64,
            total_steps: self.total_steps as u64,
            rng: self.rng.state(),
            levels,
        }
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        policy::save_checkpoint(path, &self.policy, &self.state(vec![]))
    }

    /// Continue from a file. A plain policy restarts the optimizer; a checkpoint does not.
    pub fn resume(&mut self, path: &Path) -> io::Result<Vec<u32>> {
        let (p, state) = policy::load(path)?;
        if p.actor.sizes != self.policy.actor.sizes || p.choices != self.policy.choices {
            let (old, new) = (&p.actor.sizes, &self.policy.actor.sizes);
            let ends = |s: &[usize]| (s[0], s[s.len() - 1]);
            let m = if ends(old) != ends(new) {
                format!(
                    "it is for another task: it takes {} observations and gives {} outputs, but this task has {} and {}",
                    old[0], old[old.len() - 1], new[0], new[new.len() - 1]
                )
            } else if old != new {
                let hidden = |s: &[usize]| {
                    let s: Vec<_> = s[1..s.len() - 1].iter().map(|n| n.to_string()).collect();
                    format!("({}{})", s.join(", "), if s.len() == 1 { "," } else { "" })
                };
                format!("its network has hidden={}, not {}: train with the same", hidden(old), hidden(new))
            } else {
                format!("it chooses among {:?}, but this task among {:?}", p.choices, self.policy.choices)
            };
            return Err(io::Error::new(io::ErrorKind::InvalidData, m));
        }
        self.policy = p;
        self.buffer = Buffer::default();
        let Some(s) = state else { return Ok(vec![]) };
        self.adam = s.adam;
        self.lr = s.lr;
        self.iteration = s.iteration as usize;
        self.total_steps = s.total_steps as usize;
        self.rng = Rng::from_state(s.rng);
        Ok(s.levels)
    }

    fn update(&mut self, b: &Batch) -> Result<f32, String> {
        let n = b.logp.len();
        let mean = b.adv.iter().sum::<f32>() / n as f32;
        let var = b.adv.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / n as f32;
        let adv: Vec<f32> = b.adv.iter().map(|a| (a - mean) / (var.sqrt() + 1e-8)).collect();
        let mut order: Vec<usize> = (0..n).collect();
        if let Some(updater) = &mut self.updater {
            let mut orders = Vec::with_capacity(n * self.config.epochs);
            for _ in 0..self.config.epochs {
                self.rng.shuffle(&mut order);
                orders.extend(order.iter().map(|i| *i as u32));
            }
            return updater.update(Update {
                policy: &mut self.policy,
                adam: &mut self.adam,
                lr: &mut self.lr,
                config: &self.config,
                obs: &b.obs,
                act: &b.act,
                logp: &b.logp,
                adv: &adv,
                ret: &b.ret,
                orders: &orders,
            });
        }
        let size = n.div_ceil(self.config.minibatches);
        let (na, nc) = (self.policy.actor.params.len(), self.policy.critic.params.len());
        let mut last_kl = 0.0;
        for _ in 0..self.config.epochs {
            self.rng.shuffle(&mut order);
            for batch in order.chunks(size) {
                let (policy, config) = (&self.policy, &self.config);
                let jobs = batch.chunks(batch.len().div_ceil(JOBS));
                let parts = parallel(jobs, config.threads, |idx| {
                    gradients(policy, config, b, &adv, idx, batch.len())
                });
                let mut grads = vec![0.0f32; na + nc + self.policy.log_std.len()];
                let mut kl = 0.0;
                for (g, k) in &parts {
                    grads.iter_mut().zip(g).for_each(|(a, b)| *a += b);
                    kl += k;
                }
                last_kl = kl;
                if kl > 2.0 * config.target_kl {
                    self.lr = (self.lr / 1.5).max(1e-5);
                } else if kl < 0.5 * config.target_kl {
                    self.lr = (self.lr * 1.5).min(3e-3);
                }
                let norm = grads.iter().map(|g| g * g).sum::<f32>().sqrt();
                if !norm.is_finite() {
                    continue;
                }
                if norm > 1.0 {
                    grads.iter_mut().for_each(|g| *g /= norm);
                }
                let p = &mut self.policy;
                let mut flat = [&p.actor.params[..], &p.critic.params, &p.log_std].concat();
                self.adam.step(&mut flat, &grads, self.lr);
                p.actor.params.copy_from_slice(&flat[..na]);
                p.critic.params.copy_from_slice(&flat[na..na + nc]);
                for (l, x) in p.log_std.iter_mut().zip(&flat[na + nc..]) {
                    *l = x.clamp(-3.0, 0.5);
                }
            }
        }
        Ok(last_kl)
    }
}

impl Trainer {
    pub fn new(make: impl Fn() -> Box<dyn Env>, config: Config) -> Trainer {
        let env = make();
        let mut learner = Learner::new(env.obs_dim(), env.act_dim(), config);
        let slots: Vec<Slot> = (0..learner.config.envs)
            .map(|_| {
                let rng = Rng::new(learner.rng.u64());
                let mut slot = Slot { env: make(), rng, ret: 0.0, len: 0 };
                share_model(&mut *slot.env, &*env);
                slot.env.set_adaptive(true);
                slot.env.reset(&mut slot.rng);
                slot
            })
            .collect();
        Trainer { learner, slots }
    }

    pub fn policy(&self) -> &Policy {
        &self.learner.policy
    }

    pub fn iterate(&mut self) -> Stats {
        let t0 = Instant::now();
        let (policy, config) = (&self.learner.policy, &self.learner.config);
        // Whole teams wherever possible.
        let chunk = self.slots.len().div_ceil(JOBS).next_multiple_of(WIDTH);
        let jobs = self.slots.chunks_mut(chunk);
        let batches = parallel(jobs, config.threads, |slots| rollout(policy, config, slots));
        let mut b = Batch::default();
        for p in batches {
            b.obs.extend(p.obs);
            b.act.extend(p.act);
            b.logp.extend(p.logp);
            b.adv.extend(p.adv);
            b.ret.extend(p.ret);
            b.raw_obs.extend(p.raw_obs);
            b.rewards.extend(p.rewards);
            b.episodes.extend(p.episodes);
        }
        let mut stats =
            self.learner.finish(b, t0.elapsed().as_secs_f64()).expect("learning on the CPU cannot fail");
        stats.level = self.level();
        stats
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let levels =
            self.slots.iter().filter_map(|s| s.env.level()).map(|l| l as u32).collect();
        policy::save_checkpoint(path, &self.learner.policy, &self.learner.state(levels))
    }

    /// Continue from a file. Episodes in flight are not saved, so they start over.
    pub fn resume(&mut self, path: &Path) -> io::Result<()> {
        let levels = self.learner.resume(path)?;
        for (i, slot) in self.slots.iter_mut().enumerate() {
            slot.rng = Rng::new(self.learner.rng.u64());
            slot.env.reset(&mut slot.rng);
            if !levels.is_empty() {
                // Takes effect at the next reset, right away for a fresh episode.
                slot.env.set_level(levels[i % levels.len()] as usize);
                slot.env.reset(&mut slot.rng);
            }
        }
        Ok(())
    }

    fn level(&self) -> Option<f32> {
        let levels: Option<Vec<usize>> = self.slots.iter().map(|s| s.env.level()).collect();
        levels.map(|l| l.iter().sum::<usize>() as f32 / l.len() as f32)
    }
}

fn rollout(policy: &Policy, config: &Config, slots: &mut [Slot]) -> Batch {
    let (n, t_max) = (slots.len(), config.horizon);
    let (no, na, nm) = (policy.obs_dim(), policy.act_dim(), policy.out_dim());
    let mut b = Batch::default();
    let mut values = Vec::with_capacity(n * (t_max + 1));
    let mut rewards = vec![0.0; n * t_max];
    let mut ended = vec![false; n * t_max];
    let (mut actor, mut critic, mut single) = (Tape::default(), Tape::default(), Tape::default());
    let mut obs = vec![0.0; n * no];
    let mut action = vec![0.0; na];
    let mut team = Team::new(&slots[0].env.sim().model);
    for t in 0..=t_max {
        for (slot, row) in slots.iter().zip(obs.chunks_exact_mut(no)) {
            slot.env.observe(row);
        }
        if t < t_max {
            b.raw_obs.extend_from_slice(&obs);
        }
        policy.norm.apply(&mut obs);
        policy.critic.forward(&obs, n, &mut critic);
        values.extend_from_slice(critic.output());
        if t == t_max {
            break;
        }
        policy.actor.forward(&obs, n, &mut actor);
        b.obs.extend_from_slice(&obs);
        for (i, slot) in slots.iter_mut().enumerate() {
            let out = &actor.output()[i * nm..(i + 1) * nm];
            b.logp.push(policy.sample(out, &mut slot.rng, &mut action));
            b.act.extend_from_slice(&action);
            slot.env.act(&action);
        }
        let mut envs: Vec<&mut dyn Env> = slots.iter_mut().map(|s| &mut *s.env as &mut dyn Env).collect();
        advance_all(&mut team, &mut envs);
        for (i, slot) in slots.iter_mut().enumerate() {
            let out = slot.env.finish(&mut slot.rng);
            slot.ret += out.reward;
            slot.len += 1;
            b.rewards.push(out.reward);
            let at = t * n + i;
            rewards[at] = out.reward;
            if out.end != End::No {
                if out.end == End::TimeLimit {
                    let mut last = vec![0.0; no];
                    slot.env.observe(&mut last);
                    policy.norm.apply(&mut last);
                    policy.critic.forward(&last, 1, &mut single);
                    rewards[at] += config.gamma * single.output()[0];
                }
                ended[at] = true;
                b.episodes.push((slot.ret, slot.len));
                slot.ret = 0.0;
                slot.len = 0;
                slot.env.reset(&mut slot.rng);
            }
        }
    }
    (b.adv, b.ret) = advantages(&rewards, &ended, &values, n, config.gamma, config.lambda);
    b
}

/// Generalized advantage estimation over time-major arrays; `values` has one extra row.
fn advantages(
    rewards: &[f32],
    ended: &[bool],
    values: &[f32],
    n: usize,
    gamma: f32,
    lambda: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut adv = vec![0.0; rewards.len()];
    let mut gae = vec![0.0; n];
    for at in (0..rewards.len()).rev() {
        let i = at % n;
        let alive = if ended[at] { 0.0 } else { 1.0 };
        let delta = rewards[at] + gamma * alive * values[at + n] - values[at];
        gae[i] = delta + gamma * lambda * alive * gae[i];
        adv[at] = gae[i];
    }
    let ret = adv.iter().zip(values).map(|(a, v)| a + v).collect();
    (adv, ret)
}

fn check_len(what: &str, got: usize, want: usize) -> Result<(), String> {
    if got == want {
        Ok(())
    } else {
        Err(format!("{what}: expected {want} values, got {got}"))
    }
}

fn check_finite(what: &str, x: &[f32]) -> Result<(), String> {
    match x.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(i) => Err(format!("{what} contain {} at index {i}", x[i])),
    }
}

/// Gradient of the PPO loss over `idx`, scaled by the full minibatch size, plus its KL share.
fn gradients(
    policy: &Policy,
    config: &Config,
    b: &Batch,
    adv: &[f32],
    idx: &[usize],
    total: usize,
) -> (Vec<f32>, f32) {
    let (no, na, nm) = (policy.obs_dim(), policy.act_dim(), policy.out_dim());
    let scale = 1.0 / total as f32;
    let mut obs = Vec::with_capacity(idx.len() * no);
    for &i in idx {
        obs.extend_from_slice(&b.obs[i * no..(i + 1) * no]);
    }
    let (mut actor, mut critic) = (Tape::default(), Tape::default());
    policy.actor.forward(&obs, idx.len(), &mut actor);
    policy.critic.forward(&obs, idx.len(), &mut critic);
    let (pa, pc) = (policy.actor.params.len(), policy.critic.params.len());
    let mut grads = vec![0.0; pa + pc + policy.log_std.len()];
    let mut g_mean = vec![0.0; idx.len() * nm];
    let mut g_value = Vec::with_capacity(idx.len());
    let mut kl = 0.0;
    for (row, &i) in idx.iter().enumerate() {
        let act = &b.act[i * na..(i + 1) * na];
        let mean = &actor.output()[row * nm..(row + 1) * nm];
        let log_ratio = policy.log_prob(act, mean) - b.logp[i];
        let ratio = log_ratio.exp();
        kl += (ratio - 1.0 - log_ratio) * scale;
        let clipped = (ratio > 1.0 + config.clip && adv[i] > 0.0)
            || (ratio < 1.0 - config.clip && adv[i] < 0.0);
        // dLoss/dlogp = -advantage * ratio
        let g = if clipped { 0.0 } else { -adv[i] * ratio * scale };
        let d_mean = &mut g_mean[row * nm..(row + 1) * nm];
        policy.grad(act, mean, g, config.entropy * scale, d_mean, &mut grads[pa + pc..]);
        g_value.push((critic.output()[row] - b.ret[i]) * scale);
    }
    policy.actor.backward(&actor, &mut g_mean, &mut grads[..pa]);
    policy.critic.backward(&critic, &mut g_value, &mut grads[pa..pa + pc]);
    (grads, kl)
}

#[derive(Clone, Copy, Debug)]
pub struct Score {
    pub mean_return: f32,
    pub failure_rate: f32,
    /// Task metric at the last step, averaged over episodes.
    pub final_metric: f64,
    /// Task metric averaged over every step.
    pub mean_metric: f64,
}

/// Run the deterministic policy.
pub fn evaluate(policy: &Policy, env: &mut dyn Env, episodes: usize, seed: u64) -> Score {
    let mut rng = Rng::new(seed);
    let (mut obs, mut act) = (vec![0.0; env.obs_dim()], vec![0.0; env.act_dim()]);
    let mut tape = Tape::default();
    let (mut total, mut failures, mut last, mut sum, mut steps) = (0.0, 0, 0.0, 0.0, 0);
    for _ in 0..episodes {
        env.reset(&mut rng);
        loop {
            env.observe(&mut obs);
            policy.act(&obs, &mut tape, &mut act);
            let out = env.step(&act, &mut rng);
            total += out.reward;
            sum += env.metric().1;
            steps += 1;
            if out.end != End::No {
                failures += (out.end == End::Failed) as usize;
                last += env.metric().1;
                break;
            }
        }
    }
    let n = episodes as f32;
    Score {
        mean_return: total / n,
        failure_rate: failures as f32 / n,
        final_metric: last / n as f64,
        mean_metric: sum / steps as f64,
    }
}
