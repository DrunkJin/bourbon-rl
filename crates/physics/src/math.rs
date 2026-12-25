//! Minimal f64 linear algebra: vectors, matrices, quaternions, poses, spatial vectors.
//! Each is generic over `Real`, one number or several side by side.

use crate::lanes::Real;
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V3<T = f64> {
    pub x: T,
    pub y: T,
    pub z: T,
}

#[inline]
pub const fn v3<T: Copy>(x: T, y: T, z: T) -> V3<T> {
    V3 { x, y, z }
}

impl V3 {
    pub const ZERO: V3 = v3(0.0, 0.0, 0.0);
    pub const X: V3 = v3(1.0, 0.0, 0.0);
    pub const Y: V3 = v3(0.0, 1.0, 0.0);
    pub const Z: V3 = v3(0.0, 0.0, 1.0);

    /// The same vector in every world.
    #[inline]
    pub fn all<T: Real>(self) -> V3<T> {
        v3(T::of(self.x), T::of(self.y), T::of(self.z))
    }
    #[inline]
    pub fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }
    /// Unit vector, or `fallback` when the length is near zero.
    #[inline]
    pub fn unit_or(self, fallback: V3) -> V3 {
        let n = self.norm();
        if n > 1e-12 {
            self * (1.0 / n)
        } else {
            fallback
        }
    }
    #[inline]
    pub fn get(self, i: usize) -> f64 {
        [self.x, self.y, self.z][i]
    }
    #[inline]
    pub fn set(&mut self, i: usize, value: f64) {
        match i {
            0 => self.x = value,
            1 => self.y = value,
            _ => self.z = value,
        }
    }
    #[inline]
    pub fn array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }
    /// Two unit vectors orthogonal to `self` (which must be unit length).
    #[inline]
    pub fn tangents(self) -> (V3, V3) {
        let helper = if self.leans_to_x() { V3::Y } else { V3::X };
        let a = self.cross(helper).unit_or(V3::X);
        (a, self.cross(a))
    }
    fn leans_to_x(self) -> bool {
        self.x.abs() >= 0.57
    }
    /// Do the tangents turn smoothly between here and `o`, or do they jump?
    pub fn has_tangents_like(self, o: V3) -> bool {
        self.leans_to_x() == o.leans_to_x()
    }
}
impl<T: Real> V3<T> {
    #[inline]
    pub fn dot(self, o: V3<T>) -> T {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    pub fn cross(self, o: V3<T>) -> V3<T> {
        v3(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    /// The vector in world `i`.
    #[inline]
    pub fn lane(self, i: usize) -> V3 {
        v3(self.x.lane(i), self.y.lane(i), self.z.lane(i))
    }
}

impl<T: Real> Add for V3<T> {
    type Output = V3<T>;
    #[inline]
    fn add(self, o: V3<T>) -> V3<T> {
        v3(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl<T: Real> Sub for V3<T> {
    type Output = V3<T>;
    #[inline]
    fn sub(self, o: V3<T>) -> V3<T> {
        v3(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl<T: Real> Neg for V3<T> {
    type Output = V3<T>;
    #[inline]
    fn neg(self) -> V3<T> {
        v3(-self.x, -self.y, -self.z)
    }
}
impl<T: Real> Mul<T> for V3<T> {
    type Output = V3<T>;
    #[inline]
    fn mul(self, s: T) -> V3<T> {
        v3(self.x * s, self.y * s, self.z * s)
    }
}
impl<T: Real> AddAssign for V3<T> {
    #[inline]
    fn add_assign(&mut self, o: V3<T>) {
        *self = *self + o;
    }
}
impl<T: Real> SubAssign for V3<T> {
    #[inline]
    fn sub_assign(&mut self, o: V3<T>) {
        *self = *self - o;
    }
}

/// 3x3 matrix stored by columns.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct M3<T = f64> {
    pub c: [V3<T>; 3],
}

impl M3 {
    #[inline]
    pub fn diag(d: V3) -> M3 {
        M3 { c: [V3::X * d.x, V3::Y * d.y, V3::Z * d.z] }
    }
    #[inline]
    pub fn transpose(self) -> M3 {
        let [a, b, c] = self.c;
        M3 { c: [v3(a.x, b.x, c.x), v3(a.y, b.y, c.y), v3(a.z, b.z, c.z)] }
    }
    /// Inertia of a point mass `m` at offset `r`: m (|r|^2 I - r r^T).
    #[inline]
    pub fn point_inertia(m: f64, r: V3) -> M3 {
        let rr = r.dot(r);
        M3 {
            c: [
                (V3::X * rr - r * r.x) * m,
                (V3::Y * rr - r * r.y) * m,
                (V3::Z * rr - r * r.z) * m,
            ],
        }
    }
    /// R * self * R^T
    #[inline]
    pub fn rotated(self, r: M3) -> M3 {
        r * self * r.transpose()
    }
    /// Principal axes and moments of an inertia: a rotation `q` and `d` such that `diag(d)` rotated by `q`
    /// is this symmetric matrix (Jacobi's method).
    pub fn principal(self) -> (Quat, V3) {
        let (mut q, mut m) = (Quat::IDENTITY, self);
        let size = m.c.iter().map(|c| c.dot(*c)).sum::<f64>();
        for sweep in 0..16 {
            if (0..3).all(|k| m.c[k].get((k + 1) % 3).powi(2) <= 1e-32 * size) {
                break;
            }
            // Turn about axis `k` so that the entry of the other two vanishes.
            for k in (0..3).map(|k| (k + sweep) % 3) {
                let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                let angle = 0.5 * (2.0 * m.c[j].get(i)).atan2(m.c[i].get(i) - m.c[j].get(j));
                // The smaller of the turns that do so keeps the order of the axes.
                let angle = angle - std::f64::consts::FRAC_PI_2 * (angle / std::f64::consts::FRAC_PI_2).round();
                let turn = Quat::axis_angle([V3::X, V3::Y, V3::Z][k], angle);
                q = (q * turn).normalized();
                m = self.rotated(q.conj().matrix());
            }
        }
        (q, v3(m.c[0].x, m.c[1].y, m.c[2].z))
    }
}
impl<T: Real> Mul<V3<T>> for M3<T> {
    type Output = V3<T>;
    #[inline]
    fn mul(self, v: V3<T>) -> V3<T> {
        self.c[0] * v.x + self.c[1] * v.y + self.c[2] * v.z
    }
}
impl<T: Real> Mul for M3<T> {
    type Output = M3<T>;
    #[inline]
    fn mul(self, o: M3<T>) -> M3<T> {
        M3 { c: [self * o.c[0], self * o.c[1], self * o.c[2]] }
    }
}
impl<T: Real> Add for M3<T> {
    type Output = M3<T>;
    #[inline]
    fn add(self, o: M3<T>) -> M3<T> {
        M3 { c: [self.c[0] + o.c[0], self.c[1] + o.c[1], self.c[2] + o.c[2]] }
    }
}

/// Symmetric 3x3 matrix.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct S3<T = f64> {
    /// Diagonal, then the entries (y, z), (x, z), (x, y).
    pub d: V3<T>,
    pub o: V3<T>,
}
impl<T: Real> S3<T> {
    /// R * m * R^T for a symmetric `m`.
    #[inline]
    pub fn rotated(m: &M3, r: &M3<T>) -> S3<T> {
        let ([a, b, c], [p, q, s]) = (r.c, (*r * M3 { c: m.c.map(V3::all) }).c);
        S3 {
            d: v3(
                p.x * a.x + q.x * b.x + s.x * c.x,
                p.y * a.y + q.y * b.y + s.y * c.y,
                p.z * a.z + q.z * b.z + s.z * c.z,
            ),
            o: v3(
                p.y * a.z + q.y * b.z + s.y * c.z,
                p.x * a.z + q.x * b.z + s.x * c.z,
                p.x * a.y + q.x * b.y + s.x * c.y,
            ),
        }
    }
}
impl<T: Real> Mul<V3<T>> for S3<T> {
    type Output = V3<T>;
    #[inline]
    fn mul(self, v: V3<T>) -> V3<T> {
        v3(
            self.d.x * v.x + self.o.z * v.y + self.o.y * v.z,
            self.o.z * v.x + self.d.y * v.y + self.o.x * v.z,
            self.o.y * v.x + self.o.x * v.y + self.d.z * v.z,
        )
    }
}

/// Unit quaternion (w, x, y, z).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat<T = f64> {
    pub w: T,
    pub v: V3<T>,
}

impl<T: Real> Default for Quat<T> {
    #[inline]
    fn default() -> Self {
        Quat::IDENTITY.all()
    }
}

impl Quat {
    pub const IDENTITY: Quat = Quat { w: 1.0, v: V3::ZERO };

    #[inline]
    pub fn all<T: Real>(self) -> Quat<T> {
        Quat { w: T::of(self.w), v: self.v.all() }
    }
    /// Rotation vector (axis * angle) to quaternion.
    #[inline]
    /// The shorter turn that does the same, as an axis times its angle.
    pub fn to_rotvec(self) -> V3 {
        let (v, w) = if self.w < 0.0 { (-self.v, -self.w) } else { (self.v, self.w) };
        let sine = v.norm();
        v * if sine < 1e-9 { 2.0 } else { 2.0 * sine.atan2(w) / sine }
    }
    pub fn from_rotvec(r: V3) -> Quat {
        let angle = r.norm();
        if angle < 1e-12 {
            Quat { w: 1.0, v: r * 0.5 }.normalized()
        } else {
            Quat::axis_angle(r * (1.0 / angle), angle)
        }
    }
    /// Shortest rotation taking +Z to unit vector `d`.
    #[inline]
    pub fn z_to(d: V3) -> Quat {
        if d.z < -0.999_999 {
            return Quat { w: 0.0, v: V3::X };
        }
        Quat { w: 1.0 + d.z, v: V3::Z.cross(d) }.normalized()
    }
}
impl<T: Real> Quat<T> {
    #[inline]
    pub fn axis_angle(unit_axis: V3<T>, angle: T) -> Quat<T> {
        let (s, c) = (T::of(0.5) * angle).sin_cos();
        Quat { w: c, v: unit_axis * s }
    }
    /// The rotation in world `i`.
    #[inline]
    pub fn lane(self, i: usize) -> Quat {
        Quat { w: self.w.lane(i), v: self.v.lane(i) }
    }
    #[inline]
    pub fn conj(self) -> Quat<T> {
        Quat { w: self.w, v: -self.v }
    }
    #[inline]
    pub fn normalized(self) -> Quat<T> {
        let s = (self.w * self.w + self.v.dot(self.v)).inverse_root();
        Quat { w: self.w * s, v: self.v * s }
    }
    /// The same, faster where the length is not 1 already up to rounding.
    #[inline(always)]
    pub fn unit(self) -> Quat<T> {
        let s = (self.w * self.w + self.v.dot(self.v)).root().recip();
        Quat { w: self.w * s, v: self.v * s }
    }
    #[inline]
    pub fn rotate(self, p: V3<T>) -> V3<T> {
        let t = self.v.cross(p) * T::of(2.0);
        p + t * self.w + self.v.cross(t)
    }
    #[inline]
    pub fn matrix(self) -> M3<T> {
        let (w, V3 { x, y, z }) = (self.w, self.v);
        let (one, x2, y2, z2) = (T::of(1.0), x + x, y + y, z + z);
        let (xx, yy, zz) = (x * x2, y * y2, z * z2);
        let (xy, xz, yz) = (x * y2, x * z2, y * z2);
        let (wx, wy, wz) = (w * x2, w * y2, w * z2);
        M3 {
            c: [
                v3(one - (yy + zz), xy + wz, xz - wy),
                v3(xy - wz, one - (xx + zz), yz + wx),
                v3(xz + wy, yz - wx, one - (xx + yy)),
            ],
        }
    }
}
impl<T: Real> Mul for Quat<T> {
    type Output = Quat<T>;
    #[inline]
    fn mul(self, o: Quat<T>) -> Quat<T> {
        Quat {
            w: self.w * o.w - self.v.dot(o.v),
            v: o.v * self.w + self.v * o.w + self.v.cross(o.v),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose<T = f64> {
    pub p: V3<T>,
    pub q: Quat<T>,
}

impl<T: Real> Default for Pose<T> {
    fn default() -> Self {
        Pose { p: V3::ZERO.all(), q: Quat::IDENTITY.all() }
    }
}

impl<T: Real> Pose<T> {
    #[inline]
    pub fn from_lanes(f: impl Fn(usize) -> Pose) -> Pose<T> {
        let get = |g: fn(&Pose) -> f64| T::from_lanes(|i| g(&f(i)));
        Pose {
            p: v3(get(|x| x.p.x), get(|x| x.p.y), get(|x| x.p.z)),
            q: Quat { w: get(|x| x.q.w), v: v3(get(|x| x.q.v.x), get(|x| x.q.v.y), get(|x| x.q.v.z)) },
        }
    }
    /// The pose in world `i`.
    #[inline]
    pub fn lane(self, i: usize) -> Pose {
        Pose { p: self.p.lane(i), q: self.q.lane(i) }
    }
    #[inline]
    pub fn apply(&self, local: V3<T>) -> V3<T> {
        self.p + self.q.rotate(local)
    }
    #[inline]
    pub fn inverse_apply(&self, world: V3<T>) -> V3<T> {
        self.q.conj().rotate(world - self.p)
    }
}
impl<T: Real> Mul for Pose<T> {
    type Output = Pose<T>;
    #[inline]
    fn mul(self, o: Pose<T>) -> Pose<T> {
        Pose { p: self.apply(o.p), q: self.q * o.q }
    }
}

/// Spatial vector in world axes, referenced at the world origin.
/// Motion: (angular velocity, velocity at origin). Force: (moment about origin, force).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sv<T = f64> {
    pub a: V3<T>,
    pub l: V3<T>,
}

impl<T: Real> Sv<T> {
    #[inline]
    pub fn dot(self, o: Sv<T>) -> T {
        self.a.dot(o.a) + self.l.dot(o.l)
    }
    /// Motion x motion.
    #[inline]
    pub fn cross_motion(self, m: Sv<T>) -> Sv<T> {
        Sv { a: self.a.cross(m.a), l: self.a.cross(m.l) + self.l.cross(m.a) }
    }
    /// Motion x* force.
    #[inline]
    pub fn cross_force(self, f: Sv<T>) -> Sv<T> {
        Sv { a: self.a.cross(f.a) + self.l.cross(f.l), l: self.a.cross(f.l) }
    }
    /// Linear velocity at world point `p` for a motion vector.
    #[inline]
    pub fn velocity_at(self, p: V3<T>) -> V3<T> {
        self.l + self.a.cross(p)
    }
}
impl<T: Real> Add for Sv<T> {
    type Output = Sv<T>;
    #[inline]
    fn add(self, o: Sv<T>) -> Sv<T> {
        Sv { a: self.a + o.a, l: self.l + o.l }
    }
}
impl<T: Real> Sub for Sv<T> {
    type Output = Sv<T>;
    #[inline]
    fn sub(self, o: Sv<T>) -> Sv<T> {
        Sv { a: self.a - o.a, l: self.l - o.l }
    }
}
impl<T: Real> Mul<T> for Sv<T> {
    type Output = Sv<T>;
    #[inline]
    fn mul(self, s: T) -> Sv<T> {
        Sv { a: self.a * s, l: self.l * s }
    }
}

/// Spatial inertia about the world origin.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpatialInertia<T = f64> {
    pub m: T,
    /// mass * center of mass
    pub mc: V3<T>,
    /// Rotational inertia about the world origin.
    pub i: S3<T>,
}

impl<T: Real> SpatialInertia<T> {
    #[inline]
    pub fn new(m: T, com: V3<T>, inertia_com: S3<T>) -> Self {
        let mc = com * m;
        let (x, y, z) = (com.x * mc.x, com.y * mc.y, com.z * mc.z);
        let S3 { d, o } = inertia_com;
        let i = S3 {
            d: d + v3(y + z, x + z, x + y),
            o: o - v3(com.y * mc.z, com.x * mc.z, com.x * mc.y),
        };
        SpatialInertia { m, mc, i }
    }
    #[inline]
    pub fn apply(&self, v: Sv<T>) -> Sv<T> {
        Sv { a: self.i * v.a + self.mc.cross(v.l), l: v.l * self.m + v.a.cross(self.mc) }
    }
}
impl<T: Real> AddAssign for SpatialInertia<T> {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        self.m += o.m;
        self.mc += o.mc;
        self.i.d += o.i.d;
        self.i.o += o.i.o;
    }
}
