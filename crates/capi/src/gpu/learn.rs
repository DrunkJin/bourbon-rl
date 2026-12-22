//! The learning half of PPO on the graphics chip: the same minibatches in the same order as on the
//! CPU, so both give the same policy up to rounding.

use super::engine::{Dispatch, Engine};
use super::kernels::{Kernels, Start};
use ::learn::policy::Policy;
use ::learn::ppo::{Update, Updater};
use std::fmt::Write;

/// Samples per piece of a minibatch, and per partial gradient.
const PIECE: usize = 8192;
const CHUNK: usize = 128;
/// Dispatches per submission, so the screen stays responsive.
const SUBMISSION: usize = 256;

const DATA: usize = 0;
const ORDER: usize = 1;
const NET: usize = 2;
const SUMS: usize = 6;
const ONE: usize = 7;
const ENTRIES: [&str; 9] = [
    "main_gather", "main_forward", "main_backward", "main_weights", "main_loss", "main_reduce", "main_squares",
    "main_decide", "main_adam",
];
const GATHER: u32 = 0;
const FORWARD: u32 = 1;
const BACKWARD: u32 = 2;
const WEIGHTS: u32 = 3;
const LOSS: u32 = 4;
const REDUCE: u32 = 5;
const SQUARES: u32 = 6;
const DECIDE: u32 = 7;
const ADAM: u32 = 8;
/// Single numbers that last through an update.
const ONES: [&str; 8] = ["KL", "RATE", "GOOD", "STEPS", "DECAY1", "DECAY2", "SCALE", "ALPHA"];
const SLOT: usize = 16;

/// Sizes in groups of four, and positions in the buffers.
struct Layer {
    ni: usize,
    no: usize,
    /// Sizes without padding, and where the layer is in the network's list of parameters.
    inputs: usize,
    outputs: usize,
    flat: usize,
    w: usize,
    x: usize,
    y: usize,
    hidden: bool,
}

struct Plan {
    /// Actor, then critic.
    layers: [Vec<Layer>; 2],
    /// Groups of parameters, plus one for the KL divergence.
    parts: usize,
    std_at: usize,
    row: usize,
    obs: usize,
    acts: usize,
}

pub struct GpuLearner {
    engine: Engine,
    ready: Option<(Kernels, Plan, usize)>,
}

impl GpuLearner {
    pub fn new(engine: Engine) -> Result<GpuLearner, String> {
        super::describe(&engine)?; // Fail now, not after the first rollout.
        Ok(GpuLearner { engine, ready: None })
    }
}

fn plan(p: &Policy) -> (Plan, usize) {
    let (mut w, mut at) = (0, p.obs_dim().div_ceil(4) * PIECE);
    let layers = [&p.actor, &p.critic].map(|net| {
        let (mut x, mut flat) = (0, 0);
        let last = net.sizes.len() - 2;
        net.sizes.windows(2).enumerate().map(|(l, s)| {
            let (ni, no) = (s[0].div_ceil(4), s[1].div_ceil(4));
            let layer = Layer { ni, no, inputs: s[0], outputs: s[1], flat, w, x, y: at, hidden: l < last };
            flat += (s[0] + 1) * s[1];
            w += 4 * (ni + 1) * no;
            x = at;
            at += no * PIECE;
            layer
        }).collect()
    });
    let (obs, acts) = (p.obs_dim().div_ceil(4), p.act_dim().div_ceil(4));
    (Plan { layers, std_at: w, parts: w + p.log_std.len().div_ceil(4) + 1, row: obs + acts + 1, obs, acts }, at)
}

fn source(p: &Policy, u: &Update, plan: &Plan) -> String {
    let mut s = String::new();
    let end = |k: usize| plan.layers[k].last().unwrap();
    for (name, x) in [
        ("OBS", plan.obs), ("ACTS", plan.acts), ("ROW", plan.row), ("OUTS", end(0).no), ("OUT_AT", end(0).y),
        ("VALUE_AT", end(1).y), ("PARTS", plan.parts), ("STD_AT", plan.std_at),
        ("STDS", plan.parts - 1 - plan.std_at), ("CHUNK", CHUNK),
    ] {
        writeln!(s, "const {name} = {x}u;").unwrap();
    }
    for (i, name) in ONES.iter().enumerate() {
        writeln!(s, "const {name} = {i}u;").unwrap();
    }
    for (name, x) in [("CLIP", u.config.clip), ("ENTROPY", u.config.entropy), ("TARGET_KL", u.config.target_kl)] {
        writeln!(s, "const {name} = {x:?}f;").unwrap();
    }
    s.push_str(include_str!("learn.wgsl"));
    if p.choices.is_empty() {
        writeln!(s, "const NA = {}u;", p.act_dim()).unwrap();
        s.push_str(CONTINUOUS);
    } else {
        let sizes: Vec<String> = p.choices.iter().map(|c| format!("{c}u")).collect();
        writeln!(s, "const HEADS = {}u;\nvar<private> options: array<u32, HEADS> = array<u32, HEADS>({});", sizes.len(), sizes.join(", ")).unwrap();
        s.push_str(CHOICES);
    }
    s
}

const CONTINUOUS: &str = "
fn log_std(k: u32) -> f32 { return net[STD_AT + k / 4u][k % 4u]; }
fn log_prob() -> f32 {
    var t = 0.0;
    for (var k = 0u; k < NA; k++) {
        let ls = log_std(k);
        let z = (done[k] - out[k]) * exact_exp(-ls);
        t += -0.5 * z * z - ls - 0.9189385;
    }
    return t;
}
fn slope(g: f32, bonus: f32) {
    for (var k = 0u; k < NA; k++) {
        let inv = exact_exp(-log_std(k));
        let z = (done[k] - out[k]) * inv;
        d_out[k] = g * z * inv;
        d_std[k] += g * (z * z - 1.0) - bonus;
    }
}
";

const CHOICES: &str = "
fn log_sum(at: u32, n: u32) -> f32 {
    var top = out[at];
    for (var k = 1u; k < n; k++) { top = max(top, out[at + k]); }
    var t = 0.0;
    for (var k = 0u; k < n; k++) { t += exact_exp(out[at + k] - top); }
    return top + exact_log(t);
}
fn log_prob() -> f32 {
    var t = 0.0; var at = 0u;
    for (var h = 0u; h < HEADS; h++) {
        t += out[at + u32(done[h])] - log_sum(at, options[h]);
        at += options[h];
    }
    return t;
}
fn slope(g: f32, bonus: f32) {
    var at = 0u;
    for (var h = 0u; h < HEADS; h++) {
        let total = log_sum(at, options[h]);
        var entropy = 0.0;
        for (var k = 0u; k < options[h]; k++) { entropy += (total - out[at + k]) * exact_exp(out[at + k] - total); }
        for (var k = 0u; k < options[h]; k++) {
            let x = out[at + k] - total;
            d_out[at + k] = g * (f32(k == u32(done[h])) - exact_exp(x)) + bonus * exact_exp(x) * (x + entropy);
        }
        at += options[h];
    }
}
";

impl Plan {
    /// Between the CPU's list of parameters (weights by input, then biases) and padded groups.
    fn each(&self, p: &Policy, mut f: impl FnMut(usize, usize)) {
        let sizes = [0, p.actor.params.len()];
        for (layers, base) in self.layers.iter().zip(sizes) {
            for l in layers {
                for i in 0..=l.inputs {
                    let row = if i == l.inputs { 4 * l.ni } else { i };
                    for o in 0..l.outputs {
                        f(base + l.flat + i * l.outputs + o, 4 * (l.w + row * l.no) + o);
                    }
                }
            }
        }
        let n = p.actor.params.len() + p.critic.params.len();
        (0..p.log_std.len()).for_each(|k| f(n + k, 4 * self.std_at + k));
    }

    /// All dispatches of an update and their slots.
    fn schedule(&self, u: &Update) -> (Vec<u32>, Vec<Dispatch>) {
        let (mut slots, mut list) = (vec![], vec![]);
        let mut add = |entry: u32, slot: [usize; 11], x: usize, y: usize| {
            slots.extend(slot.map(|v| v as u32));
            slots.resize(slots.len().next_multiple_of(SLOT), 0);
            list.push(Dispatch { entry, slot: list.len() as u32, groups: [x as u32, y as u32, 1] });
        };
        let n = u.logp.len();
        let size = n.div_ceil(u.config.minibatches);
        for epoch in 0..u.config.epochs {
            for from in (0..n).step_by(size) {
                let total = size.min(n - from);
                let chunks = PIECE.min(total).div_ceil(CHUNK);
                for piece in (0..total).step_by(PIECE) {
                    let count = PIECE.min(total - piece);
                    let start = epoch * n + from + piece;
                    let first = (piece == 0) as usize;
                    let slot = |l: Option<&Layer>| {
                        let [ni, no, w, x, y, h] =
                            l.map_or([0; 6], |l| [l.ni, l.no, l.w, l.x, l.y, l.hidden as usize]);
                        [ni, no, w, x, y, h, start, count, total, first, chunks]
                    };
                    let blocks = count.div_ceil(4).div_ceil(8);
                    let here = count.div_ceil(CHUNK);
                    add(GATHER, slot(None), count.next_multiple_of(4).div_ceil(8), self.obs.div_ceil(8));
                    for l in self.layers.iter().flatten() {
                        add(FORWARD, slot(Some(l)), blocks, l.no.div_ceil(8));
                    }
                    add(LOSS, slot(None), here, 1);
                    for layers in &self.layers {
                        for (i, l) in layers.iter().enumerate().rev() {
                            add(WEIGHTS, slot(Some(l)), ((l.ni + 1) * l.no).div_ceil(64), here);
                            if i > 0 {
                                add(BACKWARD, slot(Some(l)), blocks, l.ni.div_ceil(8));
                            }
                        }
                    }
                }
                let slot = [0, 0, 0, 0, 0, 0, 0, 0, total, 0, chunks];
                add(REDUCE, slot, self.parts.div_ceil(64), 1);
                add(SQUARES, slot, self.parts.div_ceil(64).div_ceil(8), 1);
                add(DECIDE, slot, 1, 1);
                add(ADAM, slot, self.parts.div_ceil(64), 1);
            }
        }
        (slots, list)
    }
}

impl Updater for GpuLearner {
    fn update(&mut self, u: Update) -> Result<f32, String> {
        let n = u.logp.len();
        if self.ready.as_ref().is_none_or(|(_, _, size)| *size != n) {
            let (plan, wide) = plan(u.policy);
            let squares = plan.parts.div_ceil(64);
            let buffers = [
                (Start::Zeros(4 * n * plan.row), false),
                (Start::Zeros(n * u.config.epochs), false),
                (Start::Zeros(4 * plan.parts), true),
                (Start::Zeros(4 * wide), true),
                (Start::Zeros(4 * wide), true),
                (Start::Zeros(4 * plan.parts * PIECE / CHUNK), true),
                (Start::Zeros(4 * (3 * plan.parts + squares)), true),
                (Start::Zeros(ONES.len()), true),
            ];
            let all: Vec<u32> = (0..buffers.len() as u32).collect();
            let entries = ENTRIES.map(|e| (e, &all[..]));
            let kernels = Kernels::new(self.engine, &source(u.policy, &u, &plan), &buffers, &entries, SLOT)
                .map_err(|e| format!("learning from {n} steps: {e}"))?;
            self.ready = Some((kernels, plan, n));
        }
        let (kernels, plan, _) = self.ready.as_mut().unwrap();
        let (no, na) = (u.policy.obs_dim(), u.policy.act_dim());
        let mut rows = vec![0.0f32; 4 * n * plan.row];
        for (i, row) in rows.chunks_exact_mut(4 * plan.row).enumerate() {
            row[..no].copy_from_slice(&u.obs[i * no..(i + 1) * no]);
            row[4 * plan.obs..4 * plan.obs + na].copy_from_slice(&u.act[i * na..(i + 1) * na]);
            row[4 * (plan.obs + plan.acts)..][..3].copy_from_slice(&[u.logp[i], u.adv[i], u.ret[i]]);
        }
        kernels.write(DATA, 0, &rows)?;
        kernels.write(ORDER, 0, u.orders)?;
        let size = 4 * plan.parts;
        let flat = [&u.policy.actor.params[..], &u.policy.critic.params, &u.policy.log_std].concat();
        let mut net = vec![0.0f32; size];
        let mut sums = vec![0.0f32; 3 * size];
        plan.each(u.policy, |a, b| {
            net[b] = flat[a];
            sums[size + b] = u.adam.m[a];
            sums[2 * size + b] = u.adam.v[a];
        });
        let decay = |b: f64| b.powi(u.adam.t) as f32;
        let mut one = [0.0, *u.lr, 0.0, 0.0, decay(0.9), decay(0.999), 0.0, 0.0];
        kernels.write(NET, 0, &net)?;
        kernels.write(SUMS, 0, &sums)?;
        kernels.write(ONE, 0, &one)?;
        let (slots, list) = plan.schedule(&u);
        for (slots, list) in slots.chunks(SUBMISSION * SLOT).zip(list.chunks(SUBMISSION)) {
            let list: Vec<Dispatch> =
                list.iter().enumerate().map(|(i, d)| Dispatch { slot: i as u32, ..*d }).collect();
            kernels.run(slots, &list)?;
        }
        kernels.read(NET, 0, &mut net)?;
        kernels.read(SUMS, 0, &mut sums)?;
        kernels.read(ONE, 0, &mut one)?;
        let mut flat = flat;
        plan.each(u.policy, |a, b| {
            flat[a] = net[b];
            u.adam.m[a] = sums[size + b];
            u.adam.v[a] = sums[2 * size + b];
        });
        u.adam.t += one[3] as i32;
        *u.lr = one[1];
        let (na, nc) = (u.policy.actor.params.len(), u.policy.critic.params.len());
        u.policy.actor.params.copy_from_slice(&flat[..na]);
        u.policy.critic.params.copy_from_slice(&flat[na..na + nc]);
        u.policy.log_std.copy_from_slice(&flat[na + nc..]);
        Ok(one[0])
    }
}
