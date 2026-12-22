//! Actor-critic with observation normalization, plus its file format. Actions are either
//! continuous (Gaussian) or a set of choices (one categorical distribution per choice).

use crate::nn::{Adam, Mlp, Tape};
use crate::rng::Rng;
use std::io::{self, Read, Write};
use std::path::Path;

/// Running mean and variance (Welford, batch-mergeable).
#[derive(Clone, Debug, PartialEq)]
pub struct Normalizer {
    pub mean: Vec<f64>,
    pub var: Vec<f64>,
    pub count: f64,
}

impl Normalizer {
    pub fn new(n: usize) -> Self {
        Normalizer { mean: vec![0.0; n], var: vec![1.0; n], count: 1e-4 }
    }
    pub fn update(&mut self, rows: &[f32]) {
        let n = self.mean.len();
        let count = (rows.len() / n) as f64;
        let (mut mean, mut sq) = (vec![0.0; n], vec![0.0; n]);
        for row in rows.chunks_exact(n) {
            for i in 0..n {
                mean[i] += row[i] as f64;
                sq[i] += (row[i] as f64).powi(2);
            }
        }
        let total = self.count + count;
        for i in 0..n {
            let m = mean[i] / count;
            let var = (sq[i] / count - m * m).max(0.0);
            let d = m - self.mean[i];
            let spread = d * d * self.count * count / total;
            self.var[i] = (self.var[i] * self.count + var * count + spread) / total;
            self.mean[i] += d * count / total;
        }
        self.count = total;
    }
    pub fn apply(&self, rows: &mut [f32]) {
        let scale: Vec<f32> = self.var.iter().map(|v| 1.0 / (v.sqrt() as f32 + 1e-3)).collect();
        for row in rows.chunks_exact_mut(self.mean.len()) {
            for i in 0..row.len() {
                row[i] = ((row[i] - self.mean[i] as f32) * scale[i]).clamp(-10.0, 10.0);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    pub actor: Mlp,
    pub critic: Mlp,
    /// Exploration noise per continuous action; empty for choices.
    pub log_std: Vec<f32>,
    /// Number of options of each choice; empty for continuous actions.
    pub choices: Vec<usize>,
    pub norm: Normalizer,
}

const MAGIC: &[u8; 8] = b"RLSIMP01";
/// Same layout, with the list of choices after the layer sizes.
const CHOICE_MAGIC: &[u8; 8] = b"RLSIMC01";
const STATE_MAGIC: &[u8; 8] = b"RLSTATE1";

impl Policy {
    pub fn new(obs: usize, act: usize, hidden: &[usize], rng: &mut Rng) -> Policy {
        let layers = |out| [&[obs][..], hidden, &[out]].concat();
        Policy {
            actor: Mlp::new(&layers(act), 0.01, rng),
            critic: Mlp::new(&layers(1), 1.0, rng),
            log_std: vec![-0.5; act],
            choices: vec![],
            norm: Normalizer::new(obs),
        }
    }

    /// One action per entry of `choices`: the index of the chosen option, stored as f32.
    pub fn with_choices(obs: usize, choices: &[usize], hidden: &[usize], rng: &mut Rng) -> Policy {
        assert!(!choices.is_empty() && choices.iter().all(|&c| c >= 2), "a choice needs options");
        let mut p = Policy::new(obs, choices.iter().sum(), hidden, rng);
        p.log_std.clear();
        p.choices = choices.to_vec();
        p
    }

    pub fn obs_dim(&self) -> usize {
        self.norm.mean.len()
    }
    pub fn act_dim(&self) -> usize {
        if self.choices.is_empty() { self.log_std.len() } else { self.choices.len() }
    }
    /// Network outputs per observation.
    pub fn out_dim(&self) -> usize {
        self.actor.sizes[self.actor.sizes.len() - 1]
    }

    /// The most likely action for one row of network outputs.
    pub fn best(&self, out: &[f32], act: &mut [f32]) {
        if self.choices.is_empty() {
            act.copy_from_slice(out);
            return;
        }
        for (logits, a) in split(out, &self.choices).zip(act) {
            let mut top = 0;
            for (k, x) in logits.iter().enumerate() {
                if *x > logits[top] {
                    top = k;
                }
            }
            *a = top as f32;
        }
    }

    /// Draw an exploration action and return its log-probability.
    pub fn sample(&self, out: &[f32], rng: &mut Rng, act: &mut [f32]) -> f32 {
        if self.choices.is_empty() {
            for (k, a) in act.iter_mut().enumerate() {
                *a = out[k] + self.log_std[k].exp() * rng.normal() as f32;
            }
        } else {
            for (logits, a) in split(out, &self.choices).zip(act.iter_mut()) {
                // Gumbel trick: the largest perturbed logit is a softmax sample.
                let mut top = (f64::NEG_INFINITY, 0);
                for (k, x) in logits.iter().enumerate() {
                    let u = (rng.u64() >> 11) as f64 / (1u64 << 53) as f64;
                    let g = *x as f64 - (-(u + 1e-300).ln()).ln();
                    if g > top.0 {
                        top = (g, k);
                    }
                }
                *a = top.1 as f32;
            }
        }
        self.log_prob(act, out)
    }

    pub fn log_prob(&self, act: &[f32], out: &[f32]) -> f32 {
        if self.choices.is_empty() {
            let rows = act.iter().zip(out).zip(&self.log_std);
            return rows
                .map(|((a, m), ls)| {
                    let z = (a - m) * (-ls).exp();
                    -0.5 * z * z - ls - LN_SQRT_TAU
                })
                .sum();
        }
        split(out, &self.choices)
            .zip(act)
            .map(|(logits, a)| logits[*a as usize] - log_sum_exp(logits))
            .sum()
    }

    /// Add `g` * dlogp/d(out) and `g` * dlogp/d(log_std), plus the entropy bonus gradient
    /// (loss = -bonus * entropy).
    pub fn grad(
        &self,
        act: &[f32],
        out: &[f32],
        g: f32,
        bonus: f32,
        d_out: &mut [f32],
        d_log_std: &mut [f32],
    ) {
        if self.choices.is_empty() {
            for k in 0..act.len() {
                let inv = (-self.log_std[k]).exp();
                let z = (act[k] - out[k]) * inv;
                d_out[k] += g * z * inv;
                d_log_std[k] += g * (z * z - 1.0) - bonus;
            }
            return;
        }
        let mut at = 0;
        for (logits, a) in split(out, &self.choices).zip(act) {
            let total = log_sum_exp(logits);
            let entropy: f32 = logits.iter().map(|x| (total - x) * (x - total).exp()).sum();
            for (k, x) in logits.iter().enumerate() {
                let p = (x - total).exp();
                let hit = if k == *a as usize { 1.0 } else { 0.0 };
                d_out[at + k] += g * (hit - p) + bonus * p * (x - total + entropy);
            }
            at += logits.len();
        }
    }

    /// Deterministic action for one raw observation.
    pub fn act(&self, obs: &[f32], tape: &mut Tape, out: &mut [f32]) {
        let mut x = obs.to_vec();
        self.norm.apply(&mut x);
        self.actor.forward(&x, 1, tape);
        self.best(tape.output(), out);
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        write_file(path, &self.to_bytes())
    }

    /// Write an ONNX model for other programs; see `onnx.rs`.
    pub fn export(&self, path: &Path) -> io::Result<()> {
        write_file(path, &crate::onnx::write(self))
    }

    pub fn load(path: &Path) -> io::Result<Policy> {
        Ok(load(path)?.0)
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut b = if self.choices.is_empty() { MAGIC } else { CHOICE_MAGIC }.to_vec();
        b.extend((self.actor.sizes.len() as u32).to_le_bytes());
        for &s in &self.actor.sizes {
            b.extend((s as u32).to_le_bytes());
        }
        if !self.choices.is_empty() {
            b.extend((self.choices.len() as u32).to_le_bytes());
            for &c in &self.choices {
                b.extend((c as u32).to_le_bytes());
            }
        }
        for x in self.actor.params.iter().chain(&self.critic.params).chain(&self.log_std) {
            b.extend(x.to_le_bytes());
        }
        for x in self.norm.mean.iter().chain(&self.norm.var).chain([&self.norm.count]) {
            b.extend(x.to_le_bytes());
        }
        b
    }
}

const LN_SQRT_TAU: f32 = 0.918_938_5;

/// Consecutive pieces of `out` with the given sizes.
fn split<'a>(mut out: &'a [f32], sizes: &'a [usize]) -> impl Iterator<Item = &'a [f32]> {
    sizes.iter().map(move |&n| {
        let (head, rest) = out.split_at(n);
        out = rest;
        head
    })
}

fn log_sum_exp(x: &[f32]) -> f32 {
    let top = x.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
    top + x.iter().map(|v| (v - top).exp()).sum::<f32>().ln()
}

/// Everything besides the policy that training needs to continue where it stopped.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingState {
    pub adam: Adam,
    pub lr: f32,
    pub iteration: u64,
    pub total_steps: u64,
    pub rng: [u64; 4],
    /// Curriculum level per environment; empty for tasks without one.
    pub levels: Vec<u32>,
}

pub fn save_checkpoint(path: &Path, policy: &Policy, state: &TrainingState) -> io::Result<()> {
    let mut b = policy.to_bytes();
    b.extend(STATE_MAGIC);
    b.extend(state.iteration.to_le_bytes());
    b.extend(state.total_steps.to_le_bytes());
    for x in state.rng {
        b.extend(x.to_le_bytes());
    }
    b.extend(state.lr.to_le_bytes());
    b.extend((state.adam.t as u32).to_le_bytes());
    for x in state.adam.m.iter().chain(&state.adam.v) {
        b.extend(x.to_le_bytes());
    }
    b.extend((state.levels.len() as u32).to_le_bytes());
    for x in &state.levels {
        b.extend(x.to_le_bytes());
    }
    write_file(path, &b)
}

/// Write then rename, so an interrupted save never leaves a broken file.
fn write_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::File::create(&tmp)?.write_all(bytes)?;
    std::fs::rename(tmp, path)
}

fn bad(m: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.to_string())
}

/// Little-endian reader over a byte slice, with errors instead of panics on short files.
struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut out = [0; N];
        self.0.read_exact(&mut out).map_err(|_| bad("file is truncated"))?;
        Ok(out)
    }
    fn u32(&mut self) -> io::Result<u32> {
        self.bytes().map(u32::from_le_bytes)
    }
    fn u64(&mut self) -> io::Result<u64> {
        self.bytes().map(u64::from_le_bytes)
    }
    fn f32s(&mut self, n: usize) -> io::Result<Vec<f32>> {
        (0..n).map(|_| self.bytes().map(f32::from_le_bytes)).collect()
    }
    fn f64s(&mut self, n: usize) -> io::Result<Vec<f64>> {
        (0..n).map(|_| self.bytes().map(f64::from_le_bytes)).collect()
    }
}

/// Read a policy, plus its training state when the file is a checkpoint.
pub fn load(path: &Path) -> io::Result<(Policy, Option<TrainingState>)> {
    let bytes = std::fs::read(path)?;
    let mut r = Reader(&bytes);
    let magic = r.bytes::<8>()?;
    if &magic != MAGIC && &magic != CHOICE_MAGIC {
        return Err(bad("not an bourbon policy file"));
    }
    let layers = r.u32()? as usize;
    if !(2..=16).contains(&layers) {
        return Err(bad("corrupt layer count"));
    }
    let mut sizes = vec![];
    for _ in 0..layers {
        let s = r.u32()? as usize;
        if !(1..=65536).contains(&s) {
            return Err(bad("corrupt layer size"));
        }
        sizes.push(s);
    }
    let mut choices = vec![];
    if &magic == CHOICE_MAGIC {
        let heads = r.u32()? as usize;
        if !(1..=65536).contains(&heads) {
            return Err(bad("corrupt choices"));
        }
        for _ in 0..heads {
            choices.push(r.u32()? as usize);
        }
        if choices.iter().any(|&c| c < 2) || choices.iter().sum::<usize>() != sizes[layers - 1] {
            return Err(bad("corrupt choices"));
        }
    }
    let obs = sizes[0];
    let act = if choices.is_empty() { sizes[layers - 1] } else { 0 };
    let mut critic_sizes = sizes.clone();
    critic_sizes[layers - 1] = 1;
    let (na, nc) = (Mlp::param_count(&sizes), Mlp::param_count(&critic_sizes));
    if r.0.len() < 4 * (na + nc + act) + 8 * (2 * obs + 1) {
        return Err(bad("file is truncated"));
    }
    let policy = Policy {
        actor: Mlp { sizes, params: r.f32s(na)? },
        critic: Mlp { sizes: critic_sizes, params: r.f32s(nc)? },
        log_std: r.f32s(act)?,
        choices,
        norm: Normalizer { mean: r.f64s(obs)?, var: r.f64s(obs)?, count: r.f64s(1)?[0] },
    };
    if r.0.is_empty() {
        return Ok((policy, None));
    }
    if &r.bytes::<8>()? != STATE_MAGIC {
        return Err(bad("unknown data after the policy"));
    }
    let (iteration, total_steps) = (r.u64()?, r.u64()?);
    let rng = [r.u64()?, r.u64()?, r.u64()?, r.u64()?];
    let (lr, t) = (r.f32s(1)?[0], r.u32()? as i32);
    let n = na + nc + act;
    let adam = Adam { m: r.f32s(n)?, v: r.f32s(n)?, t };
    let count = r.u32()? as usize;
    if r.0.len() != 4 * count {
        return Err(bad("file is truncated"));
    }
    let levels = (0..count).map(|_| r.u32()).collect::<io::Result<_>>()?;
    Ok((policy, Some(TrainingState { adam, lr, iteration, total_steps, rng, levels })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choice_gradients_match_finite_differences_and_samples_match_probabilities() {
        let mut rng = Rng::new(3);
        let p = Policy::with_choices(2, &[3, 2], &[4], &mut rng);
        let out = [0.3f32, -1.0, 0.8, 0.1, 0.6];
        let act = [2.0, 0.0];
        let entropy = |o: &[f32]| -> f32 {
            split(o, &p.choices)
                .map(|l| {
                    let t = log_sum_exp(l);
                    l.iter().map(|x| (t - x) * (x - t).exp()).sum::<f32>()
                })
                .sum()
        };
        let loss = |o: &[f32]| 0.7 * p.log_prob(&act, o) - 0.2 * entropy(o);
        let mut d = [0.0; 5];
        p.grad(&act, &out, 0.7, 0.2, &mut d, &mut []);
        for k in 0..5 {
            let (mut a, mut b) = (out, out);
            a[k] += 1e-2;
            b[k] -= 1e-2;
            let want = (loss(&a) - loss(&b)) / 2e-2;
            assert!((d[k] - want).abs() < 1e-3, "{k}: {} vs {want}", d[k]);
        }
        let (mut act, mut hits) = ([0.0; 2], 0);
        for _ in 0..20000 {
            p.sample(&out, &mut rng, &mut act);
            hits += (act[0] == 2.0) as usize;
        }
        let want = (out[2] - log_sum_exp(&out[..3])).exp();
        assert!((hits as f32 / 20000.0 - want).abs() < 0.015);
    }
}
