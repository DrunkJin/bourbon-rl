//! Many environments or simulations stepped together over flat arrays.

use learn::env::{advance_all, share_model, End, Env};
use learn::ppo::JOBS;
use learn::rng::Rng;
use crate::gpu::{Engine, GpuBatch};
use physics::*;
use std::borrow::Cow;
use std::cell::RefCell;
use std::sync::Arc;

/// Memory of this computer in bytes, if the system tells.
fn memory() -> Option<u64> {
    #[cfg(target_vendor = "apple")]
    {
        use std::ffi::{c_char, c_int, c_void};
        extern "C" {
            fn sysctlbyname(name: *const c_char, old: *mut c_void, len: *mut usize, new: *const c_void, n: usize) -> c_int;
        }
        let (mut bytes, mut len) = (0u64, 8usize);
        // SAFETY: the name ends with 0, and `len` is the size of `bytes`.
        let bad = unsafe {
            sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut bytes).cast(), &mut len, std::ptr::null(), 0)
        };
        (bad == 0).then_some(bytes)
    }
    #[cfg(windows)]
    {
        /// MEMORYSTATUSEX
        #[repr(C)]
        #[derive(Default)]
        struct Status { length: u32, load: u32, total: u64, rest: [u64; 6] }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
        }
        let mut s = Status { length: size_of::<Status>() as u32, ..Default::default() };
        // SAFETY: `length` says how large the structure is.
        (unsafe { GlobalMemoryStatusEx(&mut s) } != 0).then_some(s.total)
    }
    #[cfg(not(any(target_vendor = "apple", windows)))]
    {
        let all = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kib = all.lines().find_map(|l| l.strip_prefix("MemTotal:"))?.split_whitespace().next()?;
        Some(kib.parse::<u64>().ok()? * 1024)
    }
}

/// An error if `n` copies can not fit into the memory, rather than a computer that stands still. Each takes more than `each`
/// bytes, so what passes here may still be too much.
pub fn fits(n: usize, each: usize) -> Result<(), String> {
    let need = n as u128 * each as u128;
    match memory() {
        Some(has) if need > has as u128 => Err(format!(
            "{n} copies need more than {} GB of memory, and this computer has {} GB; use fewer",
            need / 1_000_000_000, has / 1_000_000_000)),
        _ => Ok(()),
    }
}

struct Slot {
    env: Box<dyn Env>,
    rng: Rng,
}

/// Built-in task environments that reset themselves when an episode ends.
pub struct EnvBatch {
    slots: Vec<Slot>,
    /// Work space of each job in `step`.
    teams: Vec<Team>,
    pub obs_dim: usize,
    pub act_dim: usize,
    /// Camera distance that suits the task (m).
    pub distance: f64,
    threads: usize,
}

/// Mutable views of one step's results, all with one row per environment.
pub struct StepOut<'a> {
    pub obs: &'a mut [f32],
    pub reward: &'a mut [f32],
    pub terminated: &'a mut [u8],
    pub truncated: &'a mut [u8],
    /// Observation before the automatic reset (equal to `obs` when no episode ended).
    pub final_obs: &'a mut [f32],
}

impl EnvBatch {
    pub fn new(task: &str, n: usize, seed: u64, threads: usize) -> Result<EnvBatch, String> {
        if n == 0 {
            return Err("at least one environment is needed".into());
        }
        let probe = crate::run::make(task)?;
        fits(n, size_of::<Sim>())?;
        let mut seeds = Rng::new(seed);
        let slots = (0..n)
            .map(|_| {
                let mut env = learn::envs::make(task).unwrap();
                share_model(&mut *env, &*probe);
                Slot { env, rng: Rng::new(seeds.u64()) }
            })
            .collect();
        let (obs_dim, act_dim) = (probe.obs_dim(), probe.act_dim());
        let distance = crate::run::view(task).distance;
        let teams = vec![Team::new(&probe.sim().model); n.min(JOBS)];
        Ok(EnvBatch { teams, slots, distance, obs_dim, act_dim, threads: threads_or_all(threads) })
    }
    pub fn len(&self) -> usize {
        self.slots.len()
    }
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
    pub fn env(&self, i: usize) -> Option<&dyn Env> {
        self.slots.get(i).map(|s| &*s.env)
    }
    pub fn reset(&mut self, seed: Option<u64>, obs: &mut [f32]) {
        if let Some(seed) = seed {
            let mut seeds = Rng::new(seed);
            self.slots.iter_mut().for_each(|s| s.rng = Rng::new(seeds.u64()));
        }
        let rows = self.slots.len().div_ceil(JOBS);
        let jobs = self.slots.chunks_mut(rows).zip(obs.chunks_mut(rows * self.obs_dim));
        let dim = self.obs_dim;
        parallel(jobs, self.threads, |(slots, obs)| {
            for (s, o) in slots.iter_mut().zip(obs.chunks_mut(dim)) {
                s.env.reset(&mut s.rng);
                s.env.observe(o);
            }
        });
    }
    pub fn step(&mut self, actions: &[f32], out: StepOut) {
        // Whole teams wherever possible.
        let rows = self.slots.len().div_ceil(JOBS).next_multiple_of(WIDTH);
        let (no, na) = (self.obs_dim, self.act_dim);
        let jobs = self
            .slots
            .chunks_mut(rows)
            .zip(&mut self.teams)
            .zip(actions.chunks(rows * na))
            .zip(out.obs.chunks_mut(rows * no).zip(out.final_obs.chunks_mut(rows * no)))
            .zip(out.reward.chunks_mut(rows))
            .zip(out.terminated.chunks_mut(rows).zip(out.truncated.chunks_mut(rows)));
        parallel(jobs, self.threads, |(((((slots, team), act), (obs, last)), reward), (term, trunc))| {
            for (s, act) in slots.iter_mut().zip(act.chunks(na)) {
                s.env.act(act);
            }
            let mut envs: Vec<&mut dyn Env> = slots.iter_mut().map(|s| &mut *s.env as &mut dyn Env).collect();
            advance_all(team, &mut envs);
            for (i, s) in slots.iter_mut().enumerate() {
                let r = s.env.finish(&mut s.rng);
                reward[i] = r.reward;
                term[i] = (r.end == End::Failed) as u8;
                trunc[i] = (r.end == End::TimeLimit) as u8;
                let row = i * no..(i + 1) * no;
                s.env.observe(&mut last[row.clone()]);
                if r.end == End::No {
                    obs[row.clone()].copy_from_slice(&last[row]);
                } else {
                    s.env.reset(&mut s.rng);
                    s.env.observe(&mut obs[row]);
                }
            }
        });
    }
}

pub fn threads_or_all(n: usize) -> usize {
    if n > 0 { n } else { std::thread::available_parallelism().map_or(1, |n| n.get()) }
}

/// Copies of one model, for tasks written outside Rust.
pub struct SimBatch {
    pub model: Arc<Model>,
    /// One per copy on the CPU; a single one, for drawing, when the copies are on the GPU.
    sims: Vec<Sim>,
    /// Work space of each job in `step`.
    teams: Vec<Team>,
    count: usize,
    /// Reading may have to fetch results first, hence the cell.
    gpu: Option<RefCell<GpuBatch>>,
    /// Per simulation: impulse on the second body from the first, summed over the last step,
    /// and the fastest approach of the two.
    touches: Vec<Vec<(usize, usize, V3, f64)>>,
    /// Duration of the last step.
    span: f64,
    threads: usize,
}

/// Arrays that can be read back; each has one row per simulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Field {
    Q,
    V,
    /// Body origin, world frame: bodies x 3.
    Position,
    /// Body orientation (w, x, y, z): bodies x 4.
    Quaternion,
    /// Velocity of the body origin, world frame: bodies x 3.
    Linear,
    /// Angular velocity, world frame: bodies x 3.
    Angular,
    /// Contact force on each body, averaged over the last step, world frame: bodies x 3.
    Contact,
}

impl Field {
    pub const ALL: [Field; 7] = [
        Field::Q,
        Field::V,
        Field::Position,
        Field::Quaternion,
        Field::Linear,
        Field::Angular,
        Field::Contact,
    ];
    pub fn width(self, m: &Model) -> usize {
        match self {
            Field::Q => m.nq,
            Field::V => m.nv,
            Field::Quaternion => 4 * m.bodies.len(),
            _ => 3 * m.bodies.len(),
        }
    }
}

impl SimBatch {
    pub fn new(model: Arc<Model>, n: usize, threads: usize) -> Result<SimBatch, String> {
        if n == 0 {
            return Err("at least one simulation is needed".into());
        }
        fits(n, size_of::<Sim>())?;
        let sims = vec![Sim::new(model.clone()); n];
        let threads = threads_or_all(threads);
        let teams = vec![Team::new(&model); n.min(JOBS)];
        Ok(SimBatch { teams, model, touches: vec![vec![]; n], span: 1.0, sims, threads, count: n, gpu: None })
    }
    /// All copies on the graphics chip.
    pub fn on_gpu(model: Arc<Model>, n: usize, engine: Engine) -> Result<SimBatch, String> {
        let mut batch = SimBatch::new(model.clone(), n.min(1), 1)?;
        batch.gpu = Some(RefCell::new(GpuBatch::new(engine, model, n)?));
        batch.count = n;
        Ok(batch)
    }
    pub fn len(&self) -> usize {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    /// One simulation, for drawing.
    pub fn view(&self, index: usize) -> Result<Cow<'_, Sim>, String> {
        if index >= self.count {
            return Err(format!("no simulation {index}"));
        }
        let Some(g) = &self.gpu else { return Ok(Cow::Borrowed(&self.sims[index])) };
        let mut sim = self.sims[0].clone();
        g.borrow_mut().pose(index, &mut sim)?;
        Ok(Cow::Owned(sim))
    }
    fn rows(&self) -> usize {
        self.sims.len().div_ceil(JOBS)
    }
    /// Advance every simulation. `ctrl` is sims x actuators and is held over the substeps.
    pub fn step(&mut self, ctrl: &[f64], substeps: usize) -> Result<(), String> {
        if let Some(g) = &mut self.gpu {
            return g.get_mut().step(ctrl, substeps);
        }
        // Whole teams wherever possible.
        let (rows, nu) = (self.rows().next_multiple_of(WIDTH), self.model.actuators.len());
        self.span = substeps.max(1) as f64 * self.model.dt;
        let jobs = self.sims.chunks_mut(rows).zip(self.touches.chunks_mut(rows)).zip(&mut self.teams).enumerate();
        parallel(jobs, self.threads, |(k, ((sims, touches), team))| {
            for (i, s) in sims.iter_mut().enumerate() {
                let at = (k * rows + i) * nu;
                s.ctrl.copy_from_slice(&ctrl[at..at + nu]);
                touches[i].clear();
            }
            team.step(sims, substeps, |i, s| add_touches(s, &mut touches[i]));
        });
        Ok(())
    }
    pub fn read(&self, field: Field, out: &mut [f64]) -> Result<(), String> {
        if let Some(g) = &self.gpu {
            return g.borrow_mut().read(field, out);
        }
        let (rows, w) = (self.rows(), field.width(&self.model));
        if w == 0 {
            return Ok(());
        }
        let jobs =
            self.sims.chunks(rows).zip(self.touches.chunks(rows)).zip(out.chunks_mut(rows * w));
        let span = self.span;
        parallel(jobs, self.threads.min(4), |((sims, touches), out)| {
            for ((s, touch), out) in sims.iter().zip(touches).zip(out.chunks_exact_mut(w)) {
                if field == Field::Contact {
                    out.fill(0.0);
                    for &(a, b, p, _) in touch {
                        for (body, sign) in [(a, -1.0), (b, 1.0)] {
                            for (o, x) in out[3 * body..3 * body + 3].iter_mut().zip(p.array()) {
                                *o += sign * x / span;
                            }
                        }
                    }
                } else {
                    read_one(s, field, out);
                }
            }
        });
        Ok(())
    }
    /// Overwrite the state of the selected simulations and refresh derived quantities.
    pub fn write(&mut self, mask: &[u8], q: &[f64], v: &[f64]) -> Result<(), String> {
        if let Some(g) = &mut self.gpu {
            return g.get_mut().write(mask, q, v);
        }
        let (nq, nv) = (self.model.nq, self.model.nv);
        for (i, s) in self.sims.iter_mut().enumerate().filter(|(i, _)| mask[*i] != 0) {
            s.reset();
            s.q.copy_from_slice(&q[i * nq..(i + 1) * nq]);
            s.v.copy_from_slice(&v[i * nv..(i + 1) * nv]);
            s.forward();
            self.touches[i].clear();
        }
        Ok(())
    }
    /// Move a still body of the selected simulations until their next `write`.
    /// `poses` has position and unit quaternion (w, x, y, z): sims x 7.
    pub fn place(&mut self, mask: &[u8], body: usize, poses: &[f64]) -> Result<(), String> {
        if let Some(g) = &mut self.gpu {
            return g.get_mut().place(mask, body, poses);
        }
        for (i, s) in self.sims.iter_mut().enumerate().filter(|(i, _)| mask[*i] != 0) {
            let x = &poses[7 * i..7 * i + 7];
            let q = Quat { w: x[3], v: v3(x[4], x[5], x[6]) }.normalized();
            s.place(body, Pose { p: v3(x[0], x[1], x[2]), q });
            s.forward();
        }
        Ok(())
    }
    /// Fastest approach of two bodies that touched in the last step (m/s), or 0: one per sim.
    pub fn impact(&self, body: usize, other: usize, out: &mut [f64]) -> Result<(), String> {
        if let Some(g) = &self.gpu {
            return g.borrow_mut().impact(body, other, out);
        }
        for (touch, out) in self.touches.iter().zip(out) {
            *out = touch
                .iter()
                .filter(|t| (t.0, t.1) == (other, body) || (t.0, t.1) == (body, other))
                .fold(0.0, |m, t| t.3.max(m));
        }
        Ok(())
    }
    /// Force on `body` from `other`, averaged over the last step: sims x 3.
    pub fn contact(&self, body: usize, other: usize, out: &mut [f64]) -> Result<(), String> {
        if let Some(g) = &self.gpu {
            return g.borrow_mut().contact(body, other, out);
        }
        for (touch, out) in self.touches.iter().zip(out.chunks_exact_mut(3)) {
            let mut f = V3::ZERO;
            for &(a, b, p, _) in touch {
                if (a, b) == (other, body) {
                    f += p;
                } else if (a, b) == (body, other) {
                    f += -p;
                }
            }
            out.copy_from_slice(&(f * (1.0 / self.span)).array());
        }
        Ok(())
    }
    /// Velocities (linear, angular) of still bodies until changed: sims x bodies x 6.
    pub fn glide(&mut self, velocities: &[f64]) -> Result<(), String> {
        if let Some(g) = &mut self.gpu {
            return g.get_mut().glide(velocities);
        }
        let nb = self.model.bodies.len();
        for (s, w) in self.sims.iter_mut().zip(velocities.chunks_exact(6 * nb)) {
            for (b, w) in w.chunks_exact(6).enumerate().filter(|(b, _)| self.model.stands_still(*b)) {
                s.glide(b, v3(w[0], w[1], w[2]), v3(w[3], w[4], w[5]));
            }
        }
        Ok(())
    }
    /// Set persistent external force and torque (world frame): sims x bodies x 6.
    pub fn wrench(&mut self, w: &[f64]) -> Result<(), String> {
        if let Some(g) = &mut self.gpu {
            return g.get_mut().wrench(w);
        }
        let nb = self.model.bodies.len();
        for (s, w) in self.sims.iter_mut().zip(w.chunks_exact(6 * nb)) {
            for (x, w) in s.xfrc.iter_mut().zip(w.chunks_exact(6)) {
                *x = (v3(w[0], w[1], w[2]), v3(w[3], w[4], w[5]));
            }
        }
        Ok(())
    }
}

/// Add the impulses of the step just taken, merged by pair of bodies.
fn add_touches(s: &Sim, touch: &mut Vec<(usize, usize, V3, f64)>) {
    for c in s.contacts.iter().filter(|c| c.impulse[0] > 0.0) {
        let (t1, t2) = c.n.tangents();
        let p = c.n * c.impulse[0] + t1 * c.impulse[1] + t2 * c.impulse[2];
        let (a, b) = (s.model.geoms[c.geom_a].body, s.model.geoms[c.geom_b].body);
        match touch.iter_mut().find(|t| (t.0, t.1) == (a, b)) {
            Some(t) => {
                t.2 += p;
                t.3 = t.3.max(c.approach);
            }
            None => touch.push((a, b, p, c.approach.max(0.0))),
        }
    }
    // What sleeps still presses on what it lies on.
    for &(a, b, p) in s.sleeping_weights() {
        match touch.iter_mut().find(|t| (t.0, t.1) == (a, b)) {
            Some(t) => t.2 += p,
            None => touch.push((a, b, p, 0.0)),
        }
    }
}

fn read_one(s: &Sim, field: Field, out: &mut [f64]) {
    let per_body = |out: &mut [f64], f: &dyn Fn(usize) -> V3| {
        for (b, o) in out.chunks_exact_mut(3).enumerate() {
            o.copy_from_slice(&f(b).array());
        }
    };
    match field {
        Field::Q => out.copy_from_slice(&s.q),
        Field::V => out.copy_from_slice(&s.v),
        Field::Position => per_body(out, &|b| s.pose[b].p),
        Field::Quaternion => {
            for (p, o) in s.pose.iter().zip(out.chunks_exact_mut(4)) {
                o.copy_from_slice(&[p.q.w, p.q.v.x, p.q.v.y, p.q.v.z]);
            }
        }
        Field::Linear => per_body(out, &|b| s.velocity_at(b, s.pose[b].p)),
        Field::Angular => per_body(out, &|b| s.angular_velocity(b)),
        Field::Contact => unreachable!("contacts are kept by the batch"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn too_many_copies_are_refused_before_they_take_memory() {
        let has = memory().expect("this system tells its memory");
        assert!((1 << 28..1 << 50).contains(&has), "{has}");
        assert!(fits(1_000_000, 1).is_ok() && fits(usize::MAX, 1).is_err());
        // Counts that would fail at once in any case, should the check ever be lost.
        let e = SimBatch::new(Arc::new(Model::default()), usize::MAX / 2, 1).err().unwrap();
        assert!(e.contains("use fewer"), "{e}");
    }
}
