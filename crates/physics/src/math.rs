//! Minimal f64 linear algebra: vectors, matrices, quaternions, poses, spatial vectors.

use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

#[inline]
pub const fn v3(x: f64, y: f64, z: f64) -> V3 {
    V3 { x, y, z }
}

impl V3 {
    pub const ZERO: V3 = v3(0.0, 0.0, 0.0);
    pub const X: V3 = v3(1.0, 0.0, 0.0);
    pub const Y: V3 = v3(0.0, 1.0, 0.0);
    pub const Z: V3 = v3(0.0, 0.0, 1.0);

    #[inline]
    pub fn dot(self, o: V3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    pub fn cross(self, o: V3) -> V3 {
        v3(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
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
        let helper = if self.x.abs() < 0.57 { V3::X } else { V3::Y };
        let a = self.cross(helper).unit_or(V3::X);
        (a, self.cross(a))
    }
}

impl Add for V3 {
    type Output = V3;
    #[inline]
    fn add(self, o: V3) -> V3 {
        v3(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for V3 {
    type Output = V3;
    #[inline]
    fn sub(self, o: V3) -> V3 {
        v3(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Neg for V3 {
    type Output = V3;
    #[inline]
    fn neg(self) -> V3 {
        v3(-self.x, -self.y, -self.z)
    }
}
impl Mul<f64> for V3 {
    type Output = V3;
    #[inline]
    fn mul(self, s: f64) -> V3 {
        v3(self.x * s, self.y * s, self.z * s)
    }
}
impl AddAssign for V3 {
    #[inline]
    fn add_assign(&mut self, o: V3) {
        *self = *self + o;
    }
}
impl SubAssign for V3 {
    #[inline]
    fn sub_assign(&mut self, o: V3) {
        *self = *self - o;
    }
}

/// 3x3 matrix stored by columns.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct M3 {
    pub c: [V3; 3],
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
}
impl Mul<V3> for M3 {
    type Output = V3;
    #[inline]
    fn mul(self, v: V3) -> V3 {
        self.c[0] * v.x + self.c[1] * v.y + self.c[2] * v.z
    }
}
impl Mul for M3 {
    type Output = M3;
    #[inline]
    fn mul(self, o: M3) -> M3 {
        M3 { c: [self * o.c[0], self * o.c[1], self * o.c[2]] }
    }
}
impl Add for M3 {
    type Output = M3;
    #[inline]
    fn add(self, o: M3) -> M3 {
        M3 { c: [self.c[0] + o.c[0], self.c[1] + o.c[1], self.c[2] + o.c[2]] }
    }
}

/// Symmetric 3x3 matrix.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct S3 {
    /// Diagonal, then the entries (y, z), (x, z), (x, y).
    pub d: V3,
    pub o: V3,
}
impl S3 {
    /// R * m * R^T for a symmetric `m`.
    #[inline]
    pub fn rotated(m: &M3, r: &M3) -> S3 {
        let ([a, b, c], [p, q, s]) = (r.c, (*r * *m).c);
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
impl Mul<V3> for S3 {
    type Output = V3;
    #[inline]
    fn mul(self, v: V3) -> V3 {
        v3(
            self.d.x * v.x + self.o.z * v.y + self.o.y * v.z,
            self.o.z * v.x + self.d.y * v.y + self.o.x * v.z,
            self.o.y * v.x + self.o.x * v.y + self.d.z * v.z,
        )
    }
}

/// Unit quaternion (w, x, y, z).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub w: f64,
    pub v: V3,
}

impl Default for Quat {
    #[inline]
    fn default() -> Self {
        Quat::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Quat = Quat { w: 1.0, v: V3::ZERO };

    #[inline]
    pub fn axis_angle(unit_axis: V3, angle: f64) -> Quat {
        let (s, c) = (0.5 * angle).sin_cos();
        Quat { w: c, v: unit_axis * s }
    }
    /// Rotation vector (axis * angle) to quaternion.
    #[inline]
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
    #[inline]
    pub fn conj(self) -> Quat {
        Quat { w: self.w, v: -self.v }
    }
    #[inline]
    pub fn normalized(self) -> Quat {
        let square = self.w * self.w + self.v.dot(self.v);
        // Products of unit quaternions are off by rounding only. There 1 - d/2 is the inverse
        // root of 1 + d to the last bit, without a root and a division.
        let d = square - 1.0;
        let s = if d.abs() < 1e-8 { 1.0 - 0.5 * d } else { 1.0 / square.sqrt() };
        Quat { w: self.w * s, v: self.v * s }
    }
    #[inline]
    pub fn rotate(self, p: V3) -> V3 {
        let t = self.v.cross(p) * 2.0;
        p + t * self.w + self.v.cross(t)
    }
    #[inline]
    pub fn matrix(self) -> M3 {
        let (w, V3 { x, y, z }) = (self.w, self.v);
        let (x2, y2, z2) = (2.0 * x, 2.0 * y, 2.0 * z);
        let (xx, yy, zz) = (x * x2, y * y2, z * z2);
        let (xy, xz, yz) = (x * y2, x * z2, y * z2);
        let (wx, wy, wz) = (w * x2, w * y2, w * z2);
        M3 {
            c: [
                v3(1.0 - (yy + zz), xy + wz, xz - wy),
                v3(xy - wz, 1.0 - (xx + zz), yz + wx),
                v3(xz + wy, yz - wx, 1.0 - (xx + yy)),
            ],
        }
    }
}
impl Mul for Quat {
    type Output = Quat;
    #[inline]
    fn mul(self, o: Quat) -> Quat {
        Quat {
            w: self.w * o.w - self.v.dot(o.v),
            v: o.v * self.w + self.v * o.w + self.v.cross(o.v),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pose {
    pub p: V3,
    pub q: Quat,
}

impl Pose {
    #[inline]
    pub fn apply(&self, local: V3) -> V3 {
        self.p + self.q.rotate(local)
    }
    #[inline]
    pub fn inverse_apply(&self, world: V3) -> V3 {
        self.q.conj().rotate(world - self.p)
    }
}
impl Mul for Pose {
    type Output = Pose;
    #[inline]
    fn mul(self, o: Pose) -> Pose {
        Pose { p: self.apply(o.p), q: self.q * o.q }
    }
}

/// Spatial vector in world axes, referenced at the world origin.
/// Motion: (angular velocity, velocity at origin). Force: (moment about origin, force).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sv {
    pub a: V3,
    pub l: V3,
}

impl Sv {
    #[inline]
    pub fn dot(self, o: Sv) -> f64 {
        self.a.dot(o.a) + self.l.dot(o.l)
    }
    /// Motion x motion.
    #[inline]
    pub fn cross_motion(self, m: Sv) -> Sv {
        Sv { a: self.a.cross(m.a), l: self.a.cross(m.l) + self.l.cross(m.a) }
    }
    /// Motion x* force.
    #[inline]
    pub fn cross_force(self, f: Sv) -> Sv {
        Sv { a: self.a.cross(f.a) + self.l.cross(f.l), l: self.a.cross(f.l) }
    }
    /// Linear velocity at world point `p` for a motion vector.
    #[inline]
    pub fn velocity_at(self, p: V3) -> V3 {
        self.l + self.a.cross(p)
    }
}
impl Add for Sv {
    type Output = Sv;
    #[inline]
    fn add(self, o: Sv) -> Sv {
        Sv { a: self.a + o.a, l: self.l + o.l }
    }
}
impl Sub for Sv {
    type Output = Sv;
    #[inline]
    fn sub(self, o: Sv) -> Sv {
        Sv { a: self.a - o.a, l: self.l - o.l }
    }
}
impl Mul<f64> for Sv {
    type Output = Sv;
    #[inline]
    fn mul(self, s: f64) -> Sv {
        Sv { a: self.a * s, l: self.l * s }
    }
}

/// Spatial inertia about the world origin.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpatialInertia {
    pub m: f64,
    /// mass * center of mass
    pub mc: V3,
    /// Rotational inertia about the world origin.
    pub i: S3,
}

impl SpatialInertia {
    #[inline]
    pub fn new(m: f64, com: V3, inertia_com: S3) -> Self {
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
    pub fn apply(&self, v: Sv) -> Sv {
        Sv { a: self.i * v.a + self.mc.cross(v.l), l: v.l * self.m + v.a.cross(self.mc) }
    }
}
impl AddAssign for SpatialInertia {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        self.m += o.m;
        self.mc += o.mc;
        self.i.d += o.i.d;
        self.i.o += o.i.o;
    }
}
