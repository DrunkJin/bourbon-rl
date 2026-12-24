//! Numbers that hold one value for each of several worlds, for vector units.
//!
//! The code that all worlds run through in the same order is written once, for any `Real`. With
//! `f64` it steps one world, with `Lanes` four at a time. Every operation here rounds as the
//! same operation on `f64` does, so a world gets the same bits either way.

use std::fmt::Debug;
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

pub trait Real:
    Copy
    + Default
    + PartialEq
    + Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
{
    /// Number of worlds.
    const N: usize;
    /// The same value in every world.
    fn of(x: f64) -> Self;
    fn from_lanes(f: impl FnMut(usize) -> f64) -> Self;
    fn lane(self, i: usize) -> f64;
    fn recip(self) -> Self;
    /// self * b + c, fused where that is a single instruction.
    fn madd(self, b: Self, c: Self) -> Self;
    fn clamp(self, low: Self, high: Self) -> Self;
    /// Bit `i` says whether self > other in world `i`.
    fn above(self, other: Self) -> u32;

    fn set_lane(&mut self, i: usize, x: f64) {
        let old = *self;
        *self = Self::from_lanes(|k| if k == i { x } else { old.lane(k) });
    }
    #[inline(always)]
    fn map(self, f: impl Fn(f64) -> f64) -> Self {
        Self::from_lanes(|i| f(self.lane(i)))
    }
    #[inline(always)]
    fn sin_cos(self) -> (Self, Self) {
        let mut cos = [0.0; 8];
        let sin = Self::from_lanes(|i| {
            let (s, c) = self.lane(i).sin_cos();
            cos[i] = c;
            s
        });
        (sin, Self::from_lanes(|i| cos[i]))
    }
    /// 1 / sqrt(self), for numbers that are mostly 1 up to rounding.
    #[inline(always)]
    fn inverse_root(self) -> Self {
        // There 1 - d/2 is the inverse root of 1 + d to the last bit, without root and division.
        let near = |x: f64| 1.0 - 0.5 * (x - 1.0);
        let d = self - Self::of(1.0);
        if d.above(Self::of(1e-8)) | (-d).above(Self::of(1e-8)) == 0 {
            Self::of(1.0) - Self::of(0.5) * d
        } else {
            self.map(|x| if (x - 1.0).abs() <= 1e-8 { near(x) } else { 1.0 / x.sqrt() })
        }
    }
}

impl Real for f64 {
    const N: usize = 1;
    #[inline(always)]
    fn of(x: f64) -> f64 {
        x
    }
    #[inline(always)]
    fn from_lanes(mut f: impl FnMut(usize) -> f64) -> f64 {
        f(0)
    }
    #[inline(always)]
    fn lane(self, _: usize) -> f64 {
        self
    }
    #[inline(always)]
    fn recip(self) -> f64 {
        1.0 / self
    }
    #[inline(always)]
    fn madd(self, b: f64, c: f64) -> f64 {
        if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
            self.mul_add(b, c)
        } else {
            self * b + c
        }
    }
    #[inline(always)]
    fn clamp(self, low: f64, high: f64) -> f64 {
        f64::clamp(self, low, high)
    }
    #[inline(always)]
    fn above(self, other: f64) -> u32 {
        (self > other) as u32
    }
}

/// Two numbers in a vector register.
#[cfg(target_arch = "aarch64")]
#[allow(unused_unsafe)]
mod pair {
    // SAFETY of all calls: every 64-bit ARM processor has these instructions.
    use std::arch::aarch64::*;
    pub type Pair = float64x2_t;
    macro_rules! two {
        ($($name:ident $op:ident)*) => { $(#[inline(always)] pub fn $name(a: Pair, b: Pair) -> Pair { unsafe { $op(a, b) } })* };
    }
    two! { add vaddq_f64 sub vsubq_f64 mul vmulq_f64 div vdivq_f64 min vminq_f64 max vmaxq_f64 }
    #[inline(always)]
    pub fn neg(a: Pair) -> Pair {
        unsafe { vnegq_f64(a) }
    }
    #[inline(always)]
    pub fn madd(a: Pair, b: Pair, c: Pair) -> Pair {
        unsafe { vfmaq_f64(c, a, b) }
    }
    #[inline(always)]
    pub fn new(x: [f64; 2]) -> Pair {
        unsafe { vld1q_f64(x.as_ptr()) }
    }
    #[inline(always)]
    pub fn splat(x: f64) -> Pair {
        unsafe { vdupq_n_f64(x) }
    }
    #[inline(always)]
    pub fn above(a: Pair, b: Pair) -> u32 {
        unsafe {
            let m = vcgtq_f64(a, b);
            (vgetq_lane_u64::<0>(m) & 1 | vgetq_lane_u64::<1>(m) & 2) as u32
        }
    }
}
/// Two numbers in a vector register.
#[cfg(target_arch = "x86_64")]
#[allow(unused_unsafe)]
mod pair {
    // SAFETY of all calls: every 64-bit x86 processor has SSE2.
    use std::arch::x86_64::*;
    pub type Pair = __m128d;
    macro_rules! two {
        ($($name:ident $op:ident)*) => { $(#[inline(always)] pub fn $name(a: Pair, b: Pair) -> Pair { unsafe { $op(a, b) } })* };
    }
    two! { add _mm_add_pd sub _mm_sub_pd mul _mm_mul_pd div _mm_div_pd min _mm_min_pd max _mm_max_pd }
    #[inline(always)]
    pub fn neg(a: Pair) -> Pair {
        unsafe { _mm_xor_pd(a, _mm_set1_pd(-0.0)) }
    }
    #[inline(always)]
    pub fn madd(a: Pair, b: Pair, c: Pair) -> Pair {
        #[cfg(target_feature = "fma")]
        return unsafe { _mm_fmadd_pd(a, b, c) };
        #[cfg(not(target_feature = "fma"))]
        add(mul(a, b), c)
    }
    #[inline(always)]
    pub fn new(x: [f64; 2]) -> Pair {
        unsafe { _mm_loadu_pd(x.as_ptr()) }
    }
    #[inline(always)]
    pub fn splat(x: f64) -> Pair {
        unsafe { _mm_set1_pd(x) }
    }
    #[inline(always)]
    pub fn above(a: Pair, b: Pair) -> u32 {
        unsafe { _mm_movemask_pd(_mm_cmpgt_pd(a, b)) as u32 }
    }
}
/// Two numbers, for processors without vector code here.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod pair {
    use super::Real;
    pub type Pair = [f64; 2];
    macro_rules! two {
        ($($name:ident $op:expr;)*) => { $(#[inline(always)] pub fn $name(a: Pair, b: Pair) -> Pair {
            let f: fn(f64, f64) -> f64 = $op;
            [f(a[0], b[0]), f(a[1], b[1])]
        })* };
    }
    two! { add |a, b| a + b; sub |a, b| a - b; mul |a, b| a * b; div |a, b| a / b; min f64::min; max f64::max; }
    #[inline(always)]
    pub fn neg(a: Pair) -> Pair {
        [-a[0], -a[1]]
    }
    #[inline(always)]
    pub fn madd(a: Pair, b: Pair, c: Pair) -> Pair {
        [Real::madd(a[0], b[0], c[0]), Real::madd(a[1], b[1], c[1])]
    }
    #[inline(always)]
    pub fn new(x: [f64; 2]) -> Pair {
        x
    }
    #[inline(always)]
    pub fn splat(x: f64) -> Pair {
        [x; 2]
    }
    #[inline(always)]
    pub fn above(a: Pair, b: Pair) -> u32 {
        (a[0] > b[0]) as u32 | ((a[1] > b[1]) as u32) << 1
    }
}

const PAIRS: usize = 2;
/// Worlds that are stepped together.
pub const WIDTH: usize = 2 * PAIRS;

/// One number for each of `WIDTH` worlds. Two registers instead of one, since processors work on
/// several at once and would otherwise wait for the result of the operation before.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Lanes([pair::Pair; PAIRS]);

impl Lanes {
    #[inline(always)]
    fn array(self) -> [f64; WIDTH] {
        // SAFETY: both are `WIDTH` numbers without gaps, and any bits are valid.
        unsafe { std::mem::transmute(self) }
    }
    #[inline(always)]
    fn zip(self, o: Lanes, f: impl Fn(pair::Pair, pair::Pair) -> pair::Pair) -> Lanes {
        Lanes(std::array::from_fn(|i| f(self.0[i], o.0[i])))
    }
}
impl Debug for Lanes {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.array().fmt(f)
    }
}
impl Default for Lanes {
    fn default() -> Lanes {
        Lanes::of(0.0)
    }
}
impl PartialEq for Lanes {
    fn eq(&self, o: &Lanes) -> bool {
        self.array() == o.array()
    }
}
impl Add for Lanes {
    type Output = Lanes;
    #[inline(always)]
    fn add(self, o: Lanes) -> Lanes {
        self.zip(o, pair::add)
    }
}
impl Sub for Lanes {
    type Output = Lanes;
    #[inline(always)]
    fn sub(self, o: Lanes) -> Lanes {
        self.zip(o, pair::sub)
    }
}
impl Mul for Lanes {
    type Output = Lanes;
    #[inline(always)]
    fn mul(self, o: Lanes) -> Lanes {
        self.zip(o, pair::mul)
    }
}
impl Neg for Lanes {
    type Output = Lanes;
    #[inline(always)]
    fn neg(self) -> Lanes {
        Lanes(self.0.map(pair::neg))
    }
}
impl AddAssign for Lanes {
    #[inline(always)]
    fn add_assign(&mut self, o: Lanes) {
        *self = *self + o;
    }
}
impl SubAssign for Lanes {
    #[inline(always)]
    fn sub_assign(&mut self, o: Lanes) {
        *self = *self - o;
    }
}
impl Real for Lanes {
    const N: usize = WIDTH;
    #[inline(always)]
    fn of(x: f64) -> Lanes {
        Lanes([pair::splat(x); PAIRS])
    }
    #[inline(always)]
    fn from_lanes(mut f: impl FnMut(usize) -> f64) -> Lanes {
        Lanes(std::array::from_fn(|i| pair::new([f(2 * i), f(2 * i + 1)])))
    }
    #[inline(always)]
    fn lane(self, i: usize) -> f64 {
        self.array()[i]
    }
    #[inline(always)]
    fn recip(self) -> Lanes {
        Lanes::of(1.0).zip(self, pair::div)
    }
    #[inline(always)]
    fn madd(self, b: Lanes, c: Lanes) -> Lanes {
        Lanes(std::array::from_fn(|i| pair::madd(self.0[i], b.0[i], c.0[i])))
    }
    #[inline(always)]
    fn clamp(self, low: Lanes, high: Lanes) -> Lanes {
        self.zip(low, pair::max).zip(high, pair::min)
    }
    #[inline(always)]
    fn above(self, other: Lanes) -> u32 {
        (0..PAIRS).fold(0, |m, i| m | pair::above(self.0[i], other.0[i]) << (2 * i))
    }
}
