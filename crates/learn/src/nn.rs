//! Multilayer perceptron with tanh hidden layers, manual backprop, and Adam.

use crate::rng::Rng;

#[derive(Clone, Debug, PartialEq)]
pub struct Mlp {
    pub sizes: Vec<usize>,
    /// Per layer: weights (input-major, in x out), then biases (out).
    pub params: Vec<f32>,
}

/// Reusable activations of a batched forward pass.
#[derive(Default)]
pub struct Tape {
    acts: Vec<Vec<f32>>,
}

impl Tape {
    pub fn output(&self) -> &[f32] {
        self.acts.last().expect("forward has not run")
    }
}

impl Mlp {
    pub fn new(sizes: &[usize], out_gain: f64, rng: &mut Rng) -> Mlp {
        let mut params = vec![];
        for (l, w) in sizes.windows(2).enumerate() {
            let gain = if l + 2 == sizes.len() { out_gain } else { 5.0 / 3.0 };
            let std = gain / (w[0] as f64).sqrt();
            params.extend((0..w[0] * w[1]).map(|_| (rng.normal() * std) as f32));
            params.extend(std::iter::repeat_n(0.0, w[1]));
        }
        Mlp { sizes: sizes.to_vec(), params }
    }

    pub fn param_count(sizes: &[usize]) -> usize {
        sizes.windows(2).map(|w| (w[0] + 1) * w[1]).sum()
    }

    /// `x` holds `batch` rows of inputs.
    pub fn forward(&self, x: &[f32], batch: usize, tape: &mut Tape) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the CPU supports the features this copy was compiled for.
            return unsafe { self.forward_fma(x, batch, tape) };
        }
        self.forward_any::<{ cfg!(not(target_arch = "x86_64")) }>(x, batch, tape)
    }
    /// Portable x86-64 builds lack fused multiply-add, which is a slow library call there.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward_fma(&self, x: &[f32], batch: usize, tape: &mut Tape) {
        self.forward_any::<true>(x, batch, tape)
    }
    #[inline(always)]
    fn forward_any<const FUSED: bool>(&self, x: &[f32], batch: usize, tape: &mut Tape) {
        let layers = self.sizes.len() - 1;
        assert_eq!(x.len(), batch * self.sizes[0]);
        tape.acts.resize(layers + 1, vec![]);
        tape.acts[0].clear();
        tape.acts[0].extend_from_slice(x);
        let mut at = 0;
        for l in 0..layers {
            let (ni, no) = (self.sizes[l], self.sizes[l + 1]);
            let w = &self.params[at..at + ni * no];
            let b = &self.params[at + ni * no..at + (ni + 1) * no];
            at += (ni + 1) * no;
            let (head, tail) = tape.acts.split_at_mut(l + 1);
            let (input, out) = (&head[l], &mut tail[0]);
            out.resize(batch * no, 0.0);
            for (xi, yi) in input.chunks_exact(ni).zip(out.chunks_exact_mut(no)) {
                yi.copy_from_slice(b);
                accumulate::<FUSED>(xi, w, yi);
                if l + 1 < layers {
                    yi.iter_mut().for_each(|y| *y = tanh(*y));
                }
            }
        }
    }

    /// Accumulate parameter gradients given dLoss/dOutput. `grad_out` is consumed as scratch.
    pub fn backward(&self, tape: &Tape, grad_out: &mut Vec<f32>, grads: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the CPU supports the features this copy was compiled for.
            return unsafe { self.backward_fma(tape, grad_out, grads) };
        }
        self.backward_any::<{ cfg!(not(target_arch = "x86_64")) }>(tape, grad_out, grads)
    }
    /// Portable x86-64 builds lack fused multiply-add, which is a slow library call there.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn backward_fma(&self, tape: &Tape, grad_out: &mut Vec<f32>, grads: &mut [f32]) {
        self.backward_any::<true>(tape, grad_out, grads)
    }
    #[inline(always)]
    fn backward_any<const FUSED: bool>(&self, tape: &Tape, grad_out: &mut Vec<f32>, grads: &mut [f32]) {
        let layers = self.sizes.len() - 1;
        let mut end = self.params.len();
        let mut below = vec![];
        for l in (0..layers).rev() {
            let (ni, no) = (self.sizes[l], self.sizes[l + 1]);
            let start = end - (ni + 1) * no;
            let w = &self.params[start..start + ni * no];
            let (gw, gb) = grads[start..end].split_at_mut(ni * no);
            end = start;
            let input = &tape.acts[l];
            below.clear();
            below.resize(input.len(), 0.0);
            for g in grad_out.chunks_exact(no) {
                gb.iter_mut().zip(g).for_each(|(b, g)| *b += g);
            }
            accumulate_outer::<FUSED>(input, grad_out, ni, no, gw);
            if l > 0 {
                for ((x, g), gx) in input
                    .chunks_exact(ni)
                    .zip(grad_out.chunks_exact(no))
                    .zip(below.chunks_exact_mut(ni))
                {
                    for ((gxi, row), &xi) in gx.iter_mut().zip(w.chunks_exact(no)).zip(x) {
                        *gxi = dot::<FUSED>(row, g) * (1.0 - xi * xi);
                    }
                }
            }
            std::mem::swap(grad_out, &mut below);
        }
    }
}

/// a * b + c, fused only where the CPU has an instruction for it.
#[inline(always)]
fn madd<const FUSED: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FUSED { a.mul_add(b, c) } else { a * b + c }
}

/// y += x W, four input rows at a time so the inner loop vectorizes well.
#[inline(always)]
fn accumulate<const FUSED: bool>(x: &[f32], w: &[f32], y: &mut [f32]) {
    let no = y.len();
    let mut rows = w.chunks_exact(4 * no);
    let mut xs = x.chunks_exact(4);
    for (x, r) in (&mut xs).zip(&mut rows) {
        let (r0, r) = r.split_at(no);
        let (r1, r) = r.split_at(no);
        let (r2, r3) = r.split_at(no);
        for j in 0..no {
            let a = madd::<FUSED>(x[0], r0[j], y[j]);
            let b = madd::<FUSED>(x[1], r1[j], a);
            let c = madd::<FUSED>(x[2], r2[j], b);
            y[j] = madd::<FUSED>(x[3], r3[j], c);
        }
    }
    for (x, r) in xs.remainder().iter().zip(rows.remainder().chunks_exact(no)) {
        for (y, w) in y.iter_mut().zip(r) {
            *y += x * w;
        }
    }
}

/// gw += sum over samples of x^T g, four samples per pass.
#[inline(always)]
fn accumulate_outer<const FUSED: bool>(x: &[f32], g: &[f32], ni: usize, no: usize, gw: &mut [f32]) {
    for (x, g) in x.chunks(4 * ni).zip(g.chunks(4 * no)) {
        if x.len() == 4 * ni {
            let (g0, rest) = g.split_at(no);
            let (g1, rest) = rest.split_at(no);
            let (g2, g3) = rest.split_at(no);
            for (i, row) in gw.chunks_exact_mut(no).enumerate() {
                let (a, b, c, d) = (x[i], x[ni + i], x[2 * ni + i], x[3 * ni + i]);
                for j in 0..no {
                    let s = madd::<FUSED>(a, g0[j], row[j]);
                    let s = madd::<FUSED>(b, g1[j], s);
                    let s = madd::<FUSED>(c, g2[j], s);
                    row[j] = madd::<FUSED>(d, g3[j], s);
                }
            }
        } else {
            for (x, g) in x.chunks_exact(ni).zip(g.chunks_exact(no)) {
                for (&xi, row) in x.iter().zip(gw.chunks_exact_mut(no)) {
                    row.iter_mut().zip(g).for_each(|(r, g)| *r += xi * g);
                }
            }
        }
    }
}

#[inline(always)]
fn dot<const FUSED: bool>(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            lanes[k] = madd::<FUSED>(x[k], y[k], lanes[k]);
        }
    }
    lanes.iter().sum::<f32>() + tail
}

/// Rational tanh approximation (error below 1e-4), branch-free so it vectorizes.
#[inline(always)]
fn tanh(x: f32) -> f32 {
    let x = x.clamp(-4.97, 4.97);
    let s = x * x;
    x * (135135.0 + s * (17325.0 + s * (378.0 + s)))
        / (135135.0 + s * (62370.0 + s * (3150.0 + s * 28.0)))
}

#[derive(Clone, Debug, PartialEq)]
pub struct Adam {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub t: i32,
}

impl Adam {
    pub fn new(n: usize) -> Adam {
        Adam { m: vec![0.0; n], v: vec![0.0; n], t: 0 }
    }
    pub fn step(&mut self, params: &mut [f32], grads: &[f32], lr: f32) {
        self.t += 1;
        let (b1, b2) = (0.9f32, 0.999f32);
        let lr = lr * (1.0 - b2.powi(self.t)).sqrt() / (1.0 - b1.powi(self.t));
        for (((p, g), m), v) in params.iter_mut().zip(grads).zip(&mut self.m).zip(&mut self.v) {
            *m = b1 * *m + (1.0 - b1) * g;
            *v = b2 * *v + (1.0 - b2) * g * g;
            *p -= lr * *m / (v.sqrt() + 1e-8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradients_match_finite_differences() {
        let mut rng = Rng::new(3);
        let mut net = Mlp::new(&[5, 9, 7, 2], 1.0, &mut rng);
        let x: Vec<f32> = (0..15).map(|_| rng.normal() as f32).collect();
        // Loss = 0.5 * sum(out^2), so dLoss/dOut = out.
        let loss = |net: &Mlp| {
            let mut t = Tape::default();
            net.forward(&x, 3, &mut t);
            t.output().iter().map(|&y| 0.5 * (y as f64).powi(2)).sum::<f64>()
        };
        let mut tape = Tape::default();
        net.forward(&x, 3, &mut tape);
        let mut g_out = tape.output().to_vec();
        let mut grads = vec![0.0; net.params.len()];
        net.backward(&tape, &mut g_out, &mut grads);
        for i in (0..net.params.len()).step_by(5) {
            let p = net.params[i];
            net.params[i] = p + 1e-2;
            let hi = loss(&net);
            net.params[i] = p - 1e-2;
            let lo = loss(&net);
            net.params[i] = p;
            let numeric = (hi - lo) / 2e-2;
            let g = grads[i] as f64;
            assert!((numeric - g).abs() < 0.02 * (1.0 + g.abs()), "param {i}: {numeric} vs {g}");
        }
    }
}
