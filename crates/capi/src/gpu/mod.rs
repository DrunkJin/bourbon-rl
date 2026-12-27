//! Simulations on the graphics chip, in single precision. This library writes the program and its
//! tables; an engine from another library (crates/gpu) runs them. So the graphics driver code is
//! only loaded by those who use it.

mod engine;
mod kernels;
mod learn;
mod shader;

use crate::batch::Field;
pub use engine::Engine;
use engine::Dispatch;
use kernels::{Kernels, Start};
pub use kernels::describe;
pub use self::learn::GpuLearner;
use physics::*;
use shader::{Extras, Shader};
use std::sync::Arc;

/// Simulated steps per submission. Longer ones could trip the watchdog of the system.
const SUBMISSION: usize = 1 << 19;

pub struct GpuBatch {
    model: Arc<Model>,
    n: usize,
    engine: Engine,
    kernels: Kernels,
    shader: Shader,
    extras: Extras,
    /// One row per number, one column per simulation.
    wrench: Vec<f32>,
    velocity: Vec<f32>,
    out: Vec<f32>,
    fresh: bool,
    /// Input of the last step.
    rows: Vec<f32>,
    /// May copies have stopped in the last step, for the other program?
    waiting: bool,
    /// Duration of the last step.
    span: f64,
}

/// Positions of the buffers of a simulation, and of its programs.
const STATE: usize = 0;
const INPUTS: [usize; 2] = [1, 2];
const OUT: usize = 3;
const STEP: usize = 0;
const WRITE: usize = 1;
const COAST: usize = 2;

fn start(engine: Engine, m: &Model, n: usize, extras: Extras, contacts: Option<usize>) -> Result<(Shader, Kernels), String> {
    let s = shader::write(m, extras, contacts)?;
    let flat = vec![0.0];
    let ground = m.terrain.as_ref().map_or(&flat, |t| &t.heights);
    let writes = 1 + m.nq + m.nv + 13 * s.still.len();
    let buffers = [
        (Start::Zeros(n * s.state), true),
        (Start::Zeros((n * s.inputs).max(1)), false),
        (Start::Zeros(n * writes), false),
        (Start::Zeros(n * s.outputs), true),
        (Start::Ints(&s.ints), false),
        (Start::Floats(&s.floats), false),
        (Start::Floats(ground), false),
    ];
    let entries: [(&str, &[u32]); 3] = [("main_step", &[0, 1, 3, 4, 5, 6]), ("main_write", &[0, 2, 3, 4, 5, 6]), ("main_coast", &[0, 1, 3, 4, 5, 6])];
    let k = Kernels::new(engine, &s.source, &buffers, &entries[..2 + (s.coasts && extras.coast) as usize], 4)
        .map_err(|e| format!("{n} copies of this world: {e}"))?;
    Ok((s, k))
}

impl GpuBatch {
    pub fn new(engine: Engine, model: Arc<Model>, n: usize) -> Result<GpuBatch, String> {
        let mut extras = Extras::default();
        let first = start(engine, &model, n, extras, None);
        // Many bodies may need more memory than a thread has.
        let (shader, kernels) = first.or_else(|e| {
            extras.roomy = true;
            start(engine, &model, n, extras, None).map_err(|_| e)
        })?;
        let mut batch = GpuBatch {
            wrench: vec![0.0; n * 6 * model.bodies.len()],
            velocity: vec![0.0; n * 6 * shader.still.len()],
            out: vec![0.0; n * shader.outputs],
            engine, kernels, shader, extras, model, n,
            fresh: false,
            rows: vec![],
            waiting: false,
            span: 1.0,
        };
        let rest = Sim::new(batch.model.clone());
        batch.write(&vec![1; n], &rest.q.repeat(n), &rest.v.repeat(n))?;
        Ok(batch)
    }

    /// Continue with a program for more contacts: twice as many, or fewer if the chip has no room for the memory of one.
    fn make_room(&mut self) -> Result<(), String> {
        let (now, possible) = (self.shader.contacts, self.shader.possible);
        let mut why = String::new();
        // The memory of a thread is small, and that of a buffer is not. But not every chip allows large buffers.
        let roomy = Extras { roomy: true, ..self.extras };
        for (extras, more) in [(self.extras, now), (roomy, now), (roomy, now / 2), (roomy, now / 4), (self.extras, now / 4), (roomy, now / 8), (self.extras, now / 8)] {
            match self.rebuild(extras, (now + more.max(1)).min(possible)) {
                Ok(()) => return Ok(()),
                Err(e) => why = e,
            }
        }
        Err(format!(
            "more than {now} contacts at a time in one copy, which is all this graphics chip has room for. \
             Use fewer bodies in a world, or device=\"cpu\" ({why})"
        ))
    }

    /// Continue with a program that can do more.
    fn rebuild(&mut self, mut extras: Extras, contacts: usize) -> Result<(), String> {
        let rows = self.current()?;
        extras.coast |= self.extras.coast;
        (self.shader, self.kernels) = start(self.engine, &self.model, self.n, extras, Some(contacts))?;
        self.extras = extras;
        self.run(WRITE, 1, false, &rows)
    }

    fn run(&mut self, program: usize, steps: usize, more: bool, input: &[f32]) -> Result<(), String> {
        self.settle()?;
        self.fresh = false;
        self.kernels.write(INPUTS[program], 0, input)?;
        let groups = [self.n.div_ceil(64) as u32, 1, 1];
        if program == STEP && self.shader.coasts {
            self.waiting = true;
            self.rows.clear();
            self.rows.extend_from_slice(input);
        }
        self.kernels.run(
            &[self.n as u32, steps as u32, more as u32, 0],
            &[Dispatch { entry: program as u32, slot: 0, groups }],
        )
    }

    /// Finish the last step in copies whose chains of joints turn too fast for the usual program. The first time, that builds
    /// the program for them. It is only sent where there are such copies: even with nothing to do it takes as long as a step.
    fn settle(&mut self) -> Result<(), String> {
        if !std::mem::take(&mut self.waiting) {
            return Ok(());
        }
        let (n, at) = (self.n, self.shader.outputs - 1);
        let mut left = vec![0.0f32; n];
        if self.fresh {
            left.copy_from_slice(self.row(at));
        } else {
            self.kernels.read(OUT, at * n, &mut left)?;
        }
        if left.iter().all(|x| *x == 0.0) {
            return Ok(());
        }
        if !self.extras.coast {
            let (mut state, mut out) = (vec![0.0f32; n * self.shader.state], vec![0.0f32; n * self.shader.outputs]);
            self.kernels.read(STATE, 0, &mut state)?;
            self.kernels.read(OUT, 0, &mut out)?;
            let mut extras = Extras { coast: true, ..self.extras };
            let contacts = Some(self.shader.contacts);
            (self.shader, self.kernels) = start(self.engine, &self.model, n, extras, contacts).or_else(|e| {
                extras.roomy = true;
                start(self.engine, &self.model, n, extras, contacts).map_err(|_| e)
            })?;
            self.extras = extras;
            // More room only adds rows at the end.
            self.kernels.write(STATE, 0, &state)?;
            self.kernels.write(OUT, 0, &out)?;
            self.kernels.write(INPUTS[STEP], 0, &self.rows)?;
        }
        self.fresh = false;
        self.kernels.run(&[n as u32, 0, 1, 0], &[Dispatch { entry: COAST as u32, slot: 0, groups: [n.div_ceil(64) as u32, 1, 1] }])
    }

    /// Advance every simulation. `ctrl` is sims x actuators and is held over the substeps.
    pub fn step(&mut self, ctrl: &[f64], substeps: usize) -> Result<(), String> {
        if self.fresh && self.shader.contacts < self.shader.possible {
            let at = self.touch_at() + 4 * self.shader.touches.len();
            // Contacts were left out for want of room: make room for the most crowded copy.
            let lost = self.row(at).iter().fold(0.0f32, |a, x| a.max(*x));
            if lost > 0.0 {
                self.make_room()?;
            }
        }
        let (n, nu) = (self.n, self.model.actuators.len());
        let mut rows = vec![0.0f32; n * nu];
        transpose_in(ctrl, nu, n, &mut rows);
        for (on, x) in [(self.extras.wrench, &self.wrench), (self.extras.bases, &self.velocity)] {
            if on {
                rows.extend_from_slice(x);
            }
        }
        self.span = substeps.max(1) as f64 * self.model.dt;
        let (most, mut left, mut more) = ((SUBMISSION / n).max(1), substeps, false);
        while left > 0 {
            let now = left.min(most);
            self.run(STEP, now, more, &rows)?;
            left -= now;
            more = true;
        }
        Ok(())
    }

    fn sync(&mut self) -> Result<(), String> {
        if !self.fresh {
            self.kernels.read(OUT, 0, &mut self.out)?;
            self.fresh = true;
            self.settle()?;
            if !self.fresh {
                self.kernels.read(OUT, 0, &mut self.out)?;
                self.fresh = true;
            }
        }
        Ok(())
    }
    fn row(&self, k: usize) -> &[f32] {
        &self.out[k * self.n..(k + 1) * self.n]
    }
    fn touch_at(&self) -> usize {
        13 * self.model.bodies.len()
    }

    pub fn read(&mut self, field: Field, out: &mut [f64]) -> Result<(), String> {
        self.sync()?;
        let (nb, w) = (self.model.bodies.len(), field.width(&self.model));
        let q_at = self.touch_at() + 4 * self.shader.touches.len() + 2;
        let at = match field {
            Field::Position => 0,
            Field::Quaternion => 3 * nb,
            Field::Linear => 7 * nb,
            Field::Angular => 10 * nb,
            Field::Q => q_at,
            Field::V => q_at + self.model.nq,
            Field::Contact => {
                out.fill(0.0);
                for (t, &(a, b)) in self.shader.touches.iter().enumerate() {
                    for k in 0..3 {
                        for (i, x) in self.row(self.touch_at() + 4 * t + k).iter().enumerate() {
                            let x = *x as f64 / self.span;
                            out[i * w + 3 * a + k] -= x;
                            out[i * w + 3 * b + k] += x;
                        }
                    }
                }
                return Ok(());
            }
        };
        for k in 0..w {
            for (i, x) in self.row(at + k).iter().enumerate() {
                out[i * w + k] = *x as f64;
            }
        }
        Ok(())
    }

    /// Force on `body` from `other`, averaged over the last step: sims x 3.
    pub fn contact(&mut self, body: usize, other: usize, out: &mut [f64]) -> Result<(), String> {
        self.sync()?;
        out.fill(0.0);
        for (t, &pair) in self.shader.touches.iter().enumerate() {
            let sign = if pair == (other, body) { 1.0 } else if pair == (body, other) { -1.0 } else { continue };
            for k in 0..3 {
                for (i, x) in self.row(self.touch_at() + 4 * t + k).iter().enumerate() {
                    out[3 * i + k] += sign * *x as f64 / self.span;
                }
            }
        }
        Ok(())
    }
    /// Fastest approach of two bodies that touched in the last step (m/s), or 0: one per sim.
    pub fn impact(&mut self, body: usize, other: usize, out: &mut [f64]) -> Result<(), String> {
        self.sync()?;
        out.fill(0.0);
        for (t, &pair) in self.shader.touches.iter().enumerate() {
            if pair == (other, body) || pair == (body, other) {
                for (o, x) in out.iter_mut().zip(self.row(self.touch_at() + 4 * t + 3)) {
                    *o = o.max(*x as f64);
                }
            }
        }
        Ok(())
    }

    /// The current state as input of the write program, for all copies.
    fn current(&mut self) -> Result<Vec<f32>, String> {
        self.sync()?;
        let nb = self.model.bodies.len();
        let mut rows = vec![1.0; self.n];
        let q_at = self.touch_at() + 4 * self.shader.touches.len() + 2;
        rows.extend_from_slice(&self.out[q_at * self.n..(q_at + self.model.nq + self.model.nv) * self.n]);
        for &b in &self.shader.still {
            for (at, width) in [(3 * b, 3), (3 * nb + 4 * b, 4), (7 * nb + 3 * b, 3), (10 * nb + 3 * b, 3)] {
                rows.extend_from_slice(&self.out[at * self.n..(at + width) * self.n]);
            }
        }
        Ok(rows)
    }

    /// Overwrite the state of the selected simulations.
    pub fn write(&mut self, mask: &[u8], q: &[f64], v: &[f64]) -> Result<(), String> {
        let (n, nq, nv) = (self.n, self.model.nq, self.model.nv);
        let mut rows: Vec<f32> = mask.iter().map(|m| (*m != 0) as u8 as f32).collect();
        rows.resize(n * (1 + nq + nv), 0.0);
        transpose_in(q, nq, n, &mut rows[n..n * (1 + nq)]);
        transpose_in(v, nv, n, &mut rows[n * (1 + nq)..]);
        for b in &self.shader.still {
            let l = &self.model.bodies[*b].local;
            for x in [l.p.x, l.p.y, l.p.z, l.q.w, l.q.v.x, l.q.v.y, l.q.v.z, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] {
                rows.resize(rows.len() + n, x as f32);
            }
        }
        for x in [&mut self.wrench, &mut self.velocity] {
            for row in x.chunks_exact_mut(n) {
                for (x, _) in row.iter_mut().zip(mask).filter(|(_, m)| **m != 0) {
                    *x = 0.0;
                }
            }
        }
        self.run(WRITE, 1, false, &rows)
    }

    /// Move a still body of the selected simulations until their next `write`.
    pub fn place(&mut self, mask: &[u8], body: usize, poses: &[f64]) -> Result<(), String> {
        if !self.extras.bases {
            self.rebuild(Extras { bases: true, ..self.extras }, self.shader.contacts)?;
        }
        let mut rows = self.current()?;
        let n = self.n;
        let s = self.shader.still.iter().position(|b| *b == body).expect("a still body");
        let at = 1 + self.model.nq + self.model.nv + 13 * s;
        for i in 0..n {
            if mask[i] == 0 {
                rows[i] = 0.0;
                continue;
            }
            let x = &poses[7 * i..7 * i + 7];
            let size = x[3..].iter().map(|x| x * x).sum::<f64>().sqrt();
            for k in 0..7 {
                rows[(at + k) * n + i] = (x[k] / if k < 3 { 1.0 } else { size }) as f32;
            }
        }
        self.run(WRITE, 1, false, &rows)
    }

    /// Velocities (linear, angular) of still bodies until changed: sims x bodies x 6.
    pub fn glide(&mut self, velocities: &[f64]) -> Result<(), String> {
        if !self.extras.bases {
            self.rebuild(Extras { bases: true, ..self.extras }, self.shader.contacts)?;
        }
        let (n, w) = (self.n, 6 * self.model.bodies.len());
        for (s, b) in self.shader.still.iter().enumerate() {
            for k in 0..6 {
                for i in 0..n {
                    self.velocity[(6 * s + k) * n + i] = velocities[i * w + 6 * b + k] as f32;
                }
            }
        }
        Ok(())
    }

    /// Set persistent external force and torque (world frame): sims x bodies x 6.
    pub fn wrench(&mut self, w: &[f64]) -> Result<(), String> {
        if !self.extras.wrench {
            self.rebuild(Extras { wrench: true, ..self.extras }, self.shader.contacts)?;
        }
        transpose_in(w, 6 * self.model.bodies.len(), self.n, &mut self.wrench);
        Ok(())
    }

    /// Show one simulation in `sim`, for drawing.
    pub fn pose(&mut self, index: usize, sim: &mut Sim) -> Result<(), String> {
        self.sync()?;
        let (nq, nv) = (self.model.nq, self.model.nv);
        let at = |k: usize| self.out[k * self.n + index] as f64;
        let q_at = self.touch_at() + 4 * self.shader.touches.len() + 2;
        sim.q.iter_mut().enumerate().for_each(|(k, x)| *x = at(q_at + k));
        sim.v.iter_mut().enumerate().for_each(|(k, x)| *x = at(q_at + nq + k));
        debug_assert_eq!(sim.v.len(), nv);
        let nb = self.model.bodies.len();
        for &b in &self.shader.still {
            let (p, q) = (3 * b, 3 * nb + 4 * b);
            let q = Quat { w: at(q), v: v3(at(q + 1), at(q + 2), at(q + 3)) }.normalized();
            sim.place(b, Pose { p: v3(at(p), at(p + 1), at(p + 2)), q });
        }
        sim.forward();
        Ok(())
    }
}

/// From sims x width to width x sims.
fn transpose_in(from: &[f64], width: usize, n: usize, to: &mut [f32]) {
    for (i, row) in from.chunks_exact(width.max(1)).enumerate() {
        for (k, x) in row.iter().enumerate() {
            to[k * n + i] = *x as f32;
        }
    }
}
