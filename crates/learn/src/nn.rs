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
            out.chunks_exact_mut(no).for_each(|y| y.copy_from_slice(b));
            add_product::<FUSED>(out, Rows(input, ni, 1), w, no);
            if l + 1 < layers {
                out.iter_mut().for_each(|y| *y = tanh::<FUSED>(*y));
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
        let (mut below, mut turned) = (vec![], vec![]);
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
            // Inputs x samples times samples x outputs.
            add_product::<FUSED>(gw, Rows(input, 1, ni), grad_out, no);
            if l > 0 {
                turned.clear();
                turned.resize(ni * no, 0.0);
                for (i, row) in w.chunks_exact(no).enumerate() {
                    row.iter().enumerate().for_each(|(j, w)| turned[j * ni + i] = *w);
                }
                add_product::<FUSED>(&mut below, Rows(grad_out, no, 1), &turned, ni);
                below.iter_mut().zip(input).for_each(|(g, x)| *g *= 1.0 - x * x);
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

/// A matrix: numbers, distance between rows, distance between columns.
#[derive(Clone, Copy)]
struct Rows<'a>(&'a [f32], usize, usize);

/// Rows of `b` that stay in the fastest cache during a pass.
const DEPTH: usize = 256;

/// c += a b, where `b` and `c` have `n` columns.
///
/// Works on tiles of `c` that fit into the registers, so that each number is loaded and stored
/// once per pass and not once per row of `b`. All tiles add in the same order: the result of a row
/// does not depend on the rows that are computed with it.
#[inline(always)]
fn add_product<const FUSED: bool>(c: &mut [f32], a: Rows, b: &[f32], n: usize) {
    if n == 0 || c.is_empty() {
        return;
    }
    let (m, depth) = (c.len() / n, b.len() / n);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if apple::pays(m, n, depth) && (a.1 == 1 && a.2 >= m || a.2 == 1 && a.1 >= depth) {
        if let Some(product) = apple::product() {
            assert!(c.len() == m * n && b.len() == depth * n && (m - 1) * a.1 + (depth - 1) * a.2 < a.0.len());
            let (turned, apart) = if a.2 == 1 { (111, a.1) } else { (112, a.2) };
            let [m, n, k, apart] = [m, n, depth, apart].map(|x| x as i32);
            // SAFETY: the assert covers all places that these sizes and distances reach, and `pays` keeps them small.
            unsafe { product(101, turned, 111, m, n, k, 1.0, a.0.as_ptr(), apart, b.as_ptr(), n, 1.0, c.as_mut_ptr(), n) };
            return;
        }
    }
    add_tiles::<FUSED>(c, a, b, n)
}

/// `add_product` on the vector units, which every CPU has.
#[inline(always)]
fn add_tiles<const FUSED: bool>(c: &mut [f32], a: Rows, b: &[f32], n: usize) {
    let (m, depth) = (c.len() / n, b.len() / n);
    // Every place that the tiles below touch lies inside.
    assert!(c.len() == m * n && b.len() == depth * n);
    assert!(depth == 0 || (m - 1) * a.1 + (depth - 1) * a.2 < a.0.len());
    if n <= 8 && m >= 16 && a.1 == 1 && a.2 == m {
        // Few columns do not fill the registers, but those of the turned product do.
        let mut turned = vec![0.0; m * n];
        add_tiles::<FUSED>(&mut turned, Rows(b, 1, n), &a.0[..m * depth], m);
        for (i, c) in c.chunks_exact_mut(n).enumerate() {
            c.iter_mut().zip(turned[i..].iter().step_by(m)).for_each(|(c, x)| *c += x);
        }
        return;
    }
    let mut column = [0.0; DEPTH];
    for from in (0..depth).step_by(DEPTH) {
        let k = DEPTH.min(depth - from);
        let mut j = 0;
        while j < n {
            if n - j < 4 && a.2 == 1 {
                // Too narrow for the registers: sum along the rows of `a` instead.
                column.iter_mut().zip(b[from * n + j..].iter().step_by(n)).take(k).for_each(|(x, b)| *x = *b);
                for i in 0..m {
                    c[i * n + j] += dot::<FUSED>(&a.0[i * a.1 + from..][..k], &column[..k]);
                }
                j += 1;
                continue;
            }
            let width = match n - j {
                16.. => 16,
                8.. => 8,
                4.. => 4,
                _ => 1,
            };
            let mut i = 0;
            while i < m {
                let height = if m - i >= 4 { 4 } else { 1 };
                // SAFETY: i + height <= m, j + width <= n, from + k <= depth, and the asserts.
                unsafe {
                    let a = (a.0.as_ptr().add(i * a.1 + from * a.2), a.1, a.2);
                    let b = b.as_ptr().add(from * n + j);
                    let c = c.as_mut_ptr().add(i * n + j);
                    match (height, width) {
                        (4, 16) => tile::<FUSED, 4, 16>(c, a, b, n, k),
                        (4, 8) => tile::<FUSED, 4, 8>(c, a, b, n, k),
                        (4, 4) => tile::<FUSED, 4, 4>(c, a, b, n, k),
                        (4, _) => tile::<FUSED, 4, 1>(c, a, b, n, k),
                        (_, 16) => tile::<FUSED, 1, 16>(c, a, b, n, k),
                        (_, 8) => tile::<FUSED, 1, 8>(c, a, b, n, k),
                        (_, 4) => tile::<FUSED, 1, 4>(c, a, b, n, k),
                        _ => tile::<FUSED, 1, 1>(c, a, b, n, k),
                    }
                }
                i += height;
            }
            j += width;
        }
    }
}

#[inline(always)]
fn dot<const FUSED: bool>(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0f32; 16];
    let (a, b) = (a.chunks_exact(16), b.chunks_exact(16));
    let rest = a.remainder().iter().zip(b.remainder()).fold(0.0, |s, (a, b)| madd::<FUSED>(*a, *b, s));
    for (a, b) in a.zip(b) {
        for i in 0..16 {
            sums[i] = madd::<FUSED>(a[i], b[i], sums[i]);
        }
    }
    sums.iter().sum::<f32>() + rest
}

/// The matrix units of Apple chips, which only the Accelerate framework of macOS may use. It is part of the system, and is
/// loaded with the first large product, so that programs that do not learn start as fast as before.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod apple {
    use std::ffi::{c_char, c_int, c_void};
    use std::sync::OnceLock;

    /// `cblas_sgemm`: order, turned a, turned b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc.
    type Product = unsafe extern "C" fn(
        c_int, c_int, c_int, c_int, c_int, c_int, f32, *const f32, c_int, *const f32, c_int, f32, *mut f32, c_int,
    );
    unsafe extern "C" {
        fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    /// Is the product large enough for a call to pay, also while other threads use the same units? Measured on an M1. Larger
    /// sides than these do not occur, and might not fit the numbers of the library.
    pub fn pays(m: usize, n: usize, depth: usize) -> bool {
        let sides = [m, n, depth];
        sides.iter().all(|x| (5..1 << 20).contains(x)) && m * n >= 192 && m * n * depth >= 49152
    }

    pub fn product() -> Option<Product> {
        static PRODUCT: OnceLock<Option<Product>> = OnceLock::new();
        *PRODUCT.get_or_init(|| {
            if std::env::var_os("BOURBON_OWN_PRODUCTS").is_some() {
                return None;
            }
            let path = c"/System/Library/Frameworks/Accelerate.framework/Accelerate";
            // SAFETY: a library of the system, and the type of this function in its header.
            unsafe {
                let library = dlopen(path.as_ptr(), 1);
                let f = if library.is_null() { library } else { dlsym(library, c"cblas_sgemm".as_ptr()) };
                (!f.is_null()).then(|| std::mem::transmute::<*mut c_void, Product>(f))
            }
        })
    }
}

/// `add_product` for M rows and N columns. `a` has its own distances, `b` and `c` have `n`.
#[inline(always)]
unsafe fn tile<const FUSED: bool, const M: usize, const N: usize>(
    c: *mut f32,
    a: (*const f32, usize, usize),
    b: *const f32,
    n: usize,
    depth: usize,
) {
    // SAFETY: the caller has checked all places.
    unsafe {
        let mut sum: [[f32; N]; M] = std::array::from_fn(|i| *(c.add(i * n) as *const [f32; N]));
        for k in 0..depth {
            let row = &*(b.add(k * n) as *const [f32; N]);
            for (i, sum) in sum.iter_mut().enumerate() {
                let x = *a.0.add(i * a.1 + k * a.2);
                for (s, r) in sum.iter_mut().zip(row) {
                    *s = madd::<FUSED>(x, *r, *s);
                }
            }
        }
        for (i, sum) in sum.iter().enumerate() {
            *(c.add(i * n) as *mut [f32; N]) = *sum;
        }
    }
}

/// Rational tanh approximation (error below 1e-4), branch-free so it vectorizes.
#[inline(always)]
fn tanh<const FUSED: bool>(x: f32) -> f32 {
    let x = x.max(-4.97).min(4.97);
    let s = x * x;
    let above = madd::<FUSED>(madd::<FUSED>(s + 378.0, s, 17325.0), s, 135135.0);
    let below = madd::<FUSED>(madd::<FUSED>(madd::<FUSED>(28.0, s, 3150.0), s, 62370.0), s, 135135.0);
    x * above / below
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
    fn all_products_agree() {
        let mut rng = Rng::new(5);
        // Rows, depth, columns: small ones, odd ones, and those of a usual network.
        for (m, k, n) in [(3, 5, 2), (33, 65, 17), (40, 41, 43), (192, 48, 128), (128, 192, 128), (300, 700, 9), (192, 300, 1), (31, 37, 3)] {
            let mut random = |n: usize| (0..n).map(|_| rng.normal() as f32).collect::<Vec<_>>();
            let (a, b, start) = (random(m * k), random(k * n), random(m * n));
            for (row, column) in [(k, 1), (1, m)] {
                let (mut one, mut other) = (start.clone(), start.clone());
                add_product::<true>(&mut one, Rows(&a, row, column), &b, n);
                add_tiles::<true>(&mut other, Rows(&a, row, column), &b, n);
                for i in 0..m {
                    for j in 0..n {
                        let exact = (0..k).fold(start[i * n + j] as f64, |x, l| x + a[i * row + l * column] as f64 * b[l * n + j] as f64);
                        for x in [one[i * n + j], other[i * n + j]] {
                            assert!((x as f64 - exact).abs() < 2e-6 * k as f64, "{m} {k} {n}: {x} and not {exact}");
                        }
                    }
                }
            }
        }
    }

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
