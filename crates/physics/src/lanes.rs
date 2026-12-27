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
    fn root(self) -> Self;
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
    /// `turns` holds k + 1.5 * 2^52. Sine and cosine of an angle from those of the angle minus k
    /// quarter turns.
    fn turn_back(turns: Self, sin: Self, cos: Self) -> (Self, Self);

    /// Sine and cosine, wrong by one unit in the last place at most, or little more. Up to 1e5
    /// it does not depend on system libraries.
    #[inline(always)]
    fn sin_cos(self) -> (Self, Self) {
        const LARGE: f64 = 1e5;
        if (self.above(Self::of(LARGE)) | Self::of(-LARGE).above(self)) != 0 {
            // Too many turns for the short way below.
            let mut cos = [0.0; 8];
            let sin = Self::from_lanes(|i| {
                let x = self.lane(i);
                let (s, c) = if x.abs() > LARGE { x.sin_cos() } else { x.short_sin_cos() };
                cos[i] = c;
                s
            });
            return (sin, Self::from_lanes(|i| cos[i]));
        }
        self.short_sin_cos()
    }
    #[inline(always)]
    fn short_sin_cos(self) -> (Self, Self) {
        // Take off the nearest number of quarter turns. Pi/2 comes in parts, the first of which
        // has so few digits that its multiples are exact.
        const PARTS: [f64; 3] = [1.570_796_326_734_125_6, 6.077_100_506_303_966e-11, 2.022_266_248_795_950_6e-21];
        let shift = Self::of(6_755_399_441_055_744.0);
        let turns = self * Self::of(std::f64::consts::FRAC_2_PI) + shift;
        let k = shift - turns;
        let r = PARTS.iter().fold(self, |r, p| r + k * Self::of(*p));
        // Polynomials of fdlibm for angles up to pi/4.
        let z = r * r;
        let poly = |c: [f64; 6]| c[1..].iter().fold(Self::of(c[0]), |s, c| s.madd(z, Self::of(*c)));
        let s = poly([
            1.589_690_995_211_550_1e-10,
            -2.505_076_025_340_686_3e-8,
            2.755_731_370_707_006_8e-6,
            -1.984_126_982_985_795e-4,
            8.333_333_333_322_49e-3,
            -1.666_666_666_666_663_2e-1,
        ]);
        let c = poly([
            -1.135_964_755_778_819_5e-11,
            2.087_572_321_298_174_8e-9,
            -2.755_731_435_139_066_3e-7,
            2.480_158_728_947_673e-5,
            -1.388_888_888_887_411e-3,
            4.166_666_666_666_66e-2,
        ]);
        let (one, half) = (Self::of(1.0), Self::of(0.5) * z);
        let w = one - half;
        Self::turn_back(turns, r + r * z * s, w + ((one - w) - half + z * z * c))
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
    fn root(self) -> f64 {
        self.sqrt()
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
        // Unlike the one of the standard library, this goes on with worlds that hold no numbers any more.
        if self < low {
            low
        } else if self > high {
            high
        } else {
            self
        }
    }
    #[inline(always)]
    fn above(self, other: f64) -> u32 {
        (self > other) as u32
    }
    #[inline(always)]
    fn turn_back(turns: f64, sin: f64, cos: f64) -> (f64, f64) {
        let k = turns.to_bits();
        let (s, c) = if k & 1 == 0 { (sin, cos) } else { (cos, sin) };
        let flip = |x: f64, k: u64| f64::from_bits(x.to_bits() ^ (k & 2) << 62);
        (flip(s, k), flip(c, k.wrapping_add(1)))
    }
}

/// Two numbers in a vector register.
#[cfg(target_arch = "aarch64")]
#[allow(unused_unsafe)]
mod register {
    // SAFETY of all calls: every 64-bit ARM processor has these instructions.
    use std::arch::aarch64::*;
    pub type Register = float64x2_t;
    pub const SIZE: usize = 2;
    macro_rules! two {
        ($($name:ident $op:ident)*) => { $(#[inline(always)] pub fn $name(a: Register, b: Register) -> Register { unsafe { $op(a, b) } })* };
    }
    two! { add vaddq_f64 sub vsubq_f64 mul vmulq_f64 div vdivq_f64 }
    /// `b` unless `a` is smaller, as on x86. Other minimum functions differ for zeros with a sign.
    #[inline(always)]
    pub fn min(a: Register, b: Register) -> Register {
        unsafe { vbslq_f64(vcltq_f64(a, b), a, b) }
    }
    #[inline(always)]
    pub fn max(a: Register, b: Register) -> Register {
        unsafe { vbslq_f64(vcgtq_f64(a, b), a, b) }
    }
    #[inline(always)]
    pub fn neg(a: Register) -> Register {
        unsafe { vnegq_f64(a) }
    }
    #[inline(always)]
    pub fn root(a: Register) -> Register {
        unsafe { vsqrtq_f64(a) }
    }
    #[inline(always)]
    pub fn madd(a: Register, b: Register, c: Register) -> Register {
        unsafe { vfmaq_f64(c, a, b) }
    }
    #[inline(always)]
    pub fn new(x: [f64; 2]) -> Register {
        unsafe { vld1q_f64(x.as_ptr()) }
    }
    #[inline(always)]
    pub fn splat(x: f64) -> Register {
        unsafe { vdupq_n_f64(x) }
    }
    #[inline(always)]
    pub fn above(a: Register, b: Register) -> u32 {
        unsafe {
            let m = vcgtq_f64(a, b);
            (vgetq_lane_u64::<0>(m) & 1 | vgetq_lane_u64::<1>(m) & 2) as u32
        }
    }
    #[inline(always)]
    pub fn turn_back(turns: Register, sin: Register, cos: Register) -> (Register, Register) {
        unsafe {
            let (k, one, two) = (vreinterpretq_u64_f64(turns), vdupq_n_u64(1), vdupq_n_u64(2));
            let odd = vtstq_u64(k, one);
            let (s, c) = (vbslq_f64(odd, cos, sin), vbslq_f64(odd, sin, cos));
            let flip = |x, k| {
                let sign = vshlq_n_u64::<62>(vandq_u64(k, two));
                vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(x), sign))
            };
            (flip(s, k), flip(c, vaddq_u64(k, one)))
        }
    }
}
/// Four numbers in a vector register.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[allow(unused_unsafe)]
mod register {
    // SAFETY of all calls: this is only compiled for processors with AVX2 and FMA.
    use std::arch::x86_64::*;
    pub type Register = __m256d;
    pub const SIZE: usize = 4;
    macro_rules! two {
        ($($name:ident $op:ident)*) => { $(#[inline(always)] pub fn $name(a: Register, b: Register) -> Register { unsafe { $op(a, b) } })* };
    }
    two! { add _mm256_add_pd sub _mm256_sub_pd mul _mm256_mul_pd div _mm256_div_pd min _mm256_min_pd max _mm256_max_pd }
    #[inline(always)]
    pub fn neg(a: Register) -> Register {
        unsafe { _mm256_xor_pd(a, _mm256_set1_pd(-0.0)) }
    }
    #[inline(always)]
    pub fn root(a: Register) -> Register {
        unsafe { _mm256_sqrt_pd(a) }
    }
    #[inline(always)]
    pub fn madd(a: Register, b: Register, c: Register) -> Register {
        unsafe { _mm256_fmadd_pd(a, b, c) }
    }
    #[inline(always)]
    pub fn new(x: [f64; SIZE]) -> Register {
        unsafe { _mm256_loadu_pd(x.as_ptr()) }
    }
    #[inline(always)]
    pub fn splat(x: f64) -> Register {
        unsafe { _mm256_set1_pd(x) }
    }
    #[inline(always)]
    pub fn above(a: Register, b: Register) -> u32 {
        unsafe { _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(a, b)) as u32 }
    }
    #[inline(always)]
    pub fn turn_back(turns: Register, sin: Register, cos: Register) -> (Register, Register) {
        unsafe {
            let (k, one, two) = (_mm256_castpd_si256(turns), _mm256_set1_epi64x(1), _mm256_set1_epi64x(2));
            // The top bit chooses, and the lowest one of `k` goes there.
            let odd = _mm256_castsi256_pd(_mm256_slli_epi64::<63>(k));
            let flip = |x, k| {
                let sign = _mm256_slli_epi64::<62>(_mm256_and_si256(k, two));
                _mm256_xor_pd(x, _mm256_castsi256_pd(sign))
            };
            let (s, c) = (_mm256_blendv_pd(sin, cos, odd), _mm256_blendv_pd(cos, sin, odd));
            (flip(s, k), flip(c, _mm256_add_epi64(k, one)))
        }
    }
}
/// Two numbers in a vector register.
#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
#[allow(unused_unsafe)]
mod register {
    // SAFETY of all calls: every 64-bit x86 processor has SSE2.
    use std::arch::x86_64::*;
    pub type Register = __m128d;
    pub const SIZE: usize = 2;
    macro_rules! two {
        ($($name:ident $op:ident)*) => { $(#[inline(always)] pub fn $name(a: Register, b: Register) -> Register { unsafe { $op(a, b) } })* };
    }
    two! { add _mm_add_pd sub _mm_sub_pd mul _mm_mul_pd div _mm_div_pd min _mm_min_pd max _mm_max_pd }
    #[inline(always)]
    pub fn neg(a: Register) -> Register {
        unsafe { _mm_xor_pd(a, _mm_set1_pd(-0.0)) }
    }
    #[inline(always)]
    pub fn root(a: Register) -> Register {
        unsafe { _mm_sqrt_pd(a) }
    }
    #[inline(always)]
    pub fn madd(a: Register, b: Register, c: Register) -> Register {
        #[cfg(target_feature = "fma")]
        return unsafe { _mm_fmadd_pd(a, b, c) };
        #[cfg(not(target_feature = "fma"))]
        add(mul(a, b), c)
    }
    #[inline(always)]
    pub fn new(x: [f64; 2]) -> Register {
        unsafe { _mm_loadu_pd(x.as_ptr()) }
    }
    #[inline(always)]
    pub fn splat(x: f64) -> Register {
        unsafe { _mm_set1_pd(x) }
    }
    #[inline(always)]
    pub fn above(a: Register, b: Register) -> u32 {
        unsafe { _mm_movemask_pd(_mm_cmpgt_pd(a, b)) as u32 }
    }
    #[inline(always)]
    pub fn turn_back(turns: Register, sin: Register, cos: Register) -> (Register, Register) {
        unsafe {
            let (k, one, two) = (_mm_castpd_si128(turns), _mm_set1_epi64x(1), _mm_set1_epi64x(2));
            let odd = _mm_castsi128_pd(_mm_sub_epi64(_mm_setzero_si128(), _mm_and_si128(k, one)));
            let pick = |a, b| _mm_or_pd(_mm_and_pd(odd, a), _mm_andnot_pd(odd, b));
            let flip = |x, k| {
                let sign = _mm_slli_epi64::<62>(_mm_and_si128(k, two));
                _mm_xor_pd(x, _mm_castsi128_pd(sign))
            };
            (flip(pick(cos, sin), k), flip(pick(sin, cos), _mm_add_epi64(k, one)))
        }
    }
}
/// Two numbers, for processors without vector code here.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod register {
    use super::Real;
    pub type Register = [f64; 2];
    pub const SIZE: usize = 2;
    macro_rules! two {
        ($($name:ident $op:expr;)*) => { $(#[inline(always)] pub fn $name(a: Register, b: Register) -> Register {
            let f: fn(f64, f64) -> f64 = $op;
            [f(a[0], b[0]), f(a[1], b[1])]
        })* };
    }
    two! { add |a, b| a + b; sub |a, b| a - b; mul |a, b| a * b; div |a, b| a / b; min |a, b| if a < b { a } else { b }; max |a, b| if a > b { a } else { b }; }
    #[inline(always)]
    pub fn neg(a: Register) -> Register {
        [-a[0], -a[1]]
    }
    #[inline(always)]
    pub fn root(a: Register) -> Register {
        a.map(f64::sqrt)
    }
    #[inline(always)]
    pub fn madd(a: Register, b: Register, c: Register) -> Register {
        [Real::madd(a[0], b[0], c[0]), Real::madd(a[1], b[1], c[1])]
    }
    #[inline(always)]
    pub fn new(x: [f64; 2]) -> Register {
        x
    }
    #[inline(always)]
    pub fn splat(x: f64) -> Register {
        [x; 2]
    }
    #[inline(always)]
    pub fn above(a: Register, b: Register) -> u32 {
        (a[0] > b[0]) as u32 | ((a[1] > b[1]) as u32) << 1
    }
    #[inline(always)]
    pub fn turn_back(turns: Register, sin: Register, cos: Register) -> (Register, Register) {
        let (a, b) = (f64::turn_back(turns[0], sin[0], cos[0]), f64::turn_back(turns[1], sin[1], cos[1]));
        ([a.0, b.0], [a.1, b.1])
    }
}

/// Processors work on several registers at once, and with one of two numbers would mostly wait for the
/// result of the operation before. Two of four numbers were slower than one, by up to a fifth.
const REGISTERS: usize = 4 / register::SIZE;
/// Worlds that are stepped together.
pub const WIDTH: usize = REGISTERS * register::SIZE;

/// One number for each of `WIDTH` worlds.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Lanes([register::Register; REGISTERS]);

impl Lanes {
    #[inline(always)]
    fn array(self) -> [f64; WIDTH] {
        // SAFETY: both are `WIDTH` numbers without gaps, and any bits are valid.
        unsafe { std::mem::transmute(self) }
    }
    #[inline(always)]
    fn zip(self, o: Lanes, f: impl Fn(register::Register, register::Register) -> register::Register) -> Lanes {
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
    #[inline(always)]
    fn eq(&self, o: &Lanes) -> bool {
        self.array() == o.array()
    }
}
impl Add for Lanes {
    type Output = Lanes;
    #[inline(always)]
    fn add(self, o: Lanes) -> Lanes {
        self.zip(o, register::add)
    }
}
impl Sub for Lanes {
    type Output = Lanes;
    #[inline(always)]
    fn sub(self, o: Lanes) -> Lanes {
        self.zip(o, register::sub)
    }
}
impl Mul for Lanes {
    type Output = Lanes;
    #[inline(always)]
    fn mul(self, o: Lanes) -> Lanes {
        self.zip(o, register::mul)
    }
}
impl Neg for Lanes {
    type Output = Lanes;
    #[inline(always)]
    fn neg(self) -> Lanes {
        Lanes(self.0.map(register::neg))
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
        Lanes([register::splat(x); REGISTERS])
    }
    #[inline(always)]
    fn from_lanes(mut f: impl FnMut(usize) -> f64) -> Lanes {
        Lanes(std::array::from_fn(|i| register::new(std::array::from_fn(|k| f(register::SIZE * i + k)))))
    }
    #[inline(always)]
    fn lane(self, i: usize) -> f64 {
        self.array()[i]
    }
    #[inline(always)]
    fn recip(self) -> Lanes {
        Lanes::of(1.0).zip(self, register::div)
    }
    #[inline(always)]
    fn root(self) -> Lanes {
        Lanes(self.0.map(register::root))
    }
    #[inline(always)]
    fn madd(self, b: Lanes, c: Lanes) -> Lanes {
        Lanes(std::array::from_fn(|i| register::madd(self.0[i], b.0[i], c.0[i])))
    }
    #[inline(always)]
    fn clamp(self, low: Lanes, high: Lanes) -> Lanes {
        high.zip(low.zip(self, register::max), register::min)
    }
    #[inline(always)]
    fn above(self, other: Lanes) -> u32 {
        (0..REGISTERS).fold(0, |m, i| m | register::above(self.0[i], other.0[i]) << (register::SIZE * i))
    }
    #[inline(always)]
    fn turn_back(turns: Lanes, sin: Lanes, cos: Lanes) -> (Lanes, Lanes) {
        let x: [_; REGISTERS] = std::array::from_fn(|i| register::turn_back(turns.0[i], sin.0[i], cos.0[i]));
        (Lanes(x.map(|x| x.0)), Lanes(x.map(|x| x.1)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_lanes_clamp_like_one_number() {
        let x = [0.0, -0.0, 1.0, -1.0, 5.0, -5.0, f64::NAN, f64::INFINITY];
        for (low, high) in [(-1.0, 1.0), (-0.0, 0.0), (0.0, 0.0), (-2.0, -1.0)] {
            for four in x.chunks(4) {
                let lanes = Lanes::from_lanes(|i| four[i]).clamp(Lanes::of(low), Lanes::of(high));
                for (i, x) in four.iter().enumerate() {
                    assert_eq!(lanes.lane(i).to_bits(), x.clamp(low, high).to_bits(), "{x} in {low}..{high}");
                }
            }
        }
    }

    #[test]
    fn sine_and_cosine_are_exact_and_the_same_in_all_lanes() {
        let mut worst = 0.0f64;
        for i in 0..400_000 {
            let x = (i as f64 - 200_000.0) * if i % 2 == 0 { 1.234_567e-4 } else { 0.7 };
            let ((s, c), (es, ec)) = (Real::sin_cos(x), x.sin_cos());
            worst = worst.max((s - es).abs()).max((c - ec).abs());
            let y = [x, -x, x + 1.0, 0.5 * x];
            let (ls, lc) = Lanes::from_lanes(|i| y[i]).sin_cos();
            for (k, y) in y.into_iter().enumerate() {
                assert_eq!((ls.lane(k), lc.lane(k)), Real::sin_cos(y), "{y}");
            }
        }
        assert!(worst < 2.5e-16, "{worst}");
        assert!(Real::sin_cos(f64::NAN).0.is_nan());
    }
}
