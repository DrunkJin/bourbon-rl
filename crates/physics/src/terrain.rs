//! Static height field on a regular grid, with each cell split into two triangles.

use crate::collide::Hit;
use crate::convex::keep;
use crate::hull::{Hull, MAX_CORNERS};
use crate::math::*;
use crate::model::Shape;

#[derive(Clone, Debug, PartialEq)]
pub struct Terrain {
    pub nx: usize,
    pub ny: usize,
    pub cell: f64,
    /// World xy of node (0, 0).
    pub origin: (f64, f64),
    /// Node heights, x varying fastest.
    pub heights: Vec<f32>,
}

impl Terrain {
    pub fn new(nx: usize, ny: usize, cell: f64, origin: (f64, f64), heights: Vec<f32>) -> Terrain {
        assert!(nx >= 2 && ny >= 2 && cell > 0.0, "terrain needs at least one cell");
        assert_eq!(heights.len(), nx * ny, "one height per node");
        Terrain { nx, ny, cell, origin, heights }
    }

    pub fn node(&self, i: usize, j: usize) -> V3 {
        v3(
            self.origin.0 + i as f64 * self.cell,
            self.origin.1 + j as f64 * self.cell,
            self.heights[j * self.nx + i] as f64,
        )
    }

    /// Like `node`, for any index: beyond the border the edge height continues.
    fn node_beyond(&self, i: i64, j: i64) -> V3 {
        let inside = |i: i64, n: usize| i.clamp(0, n as i64 - 1) as usize;
        v3(
            self.origin.0 + i as f64 * self.cell,
            self.origin.1 + j as f64 * self.cell,
            self.heights[inside(j, self.ny) * self.nx + inside(i, self.nx)] as f64,
        )
    }

    /// Cell index and fraction, clamped to the grid.
    #[inline]
    fn locate(x: f64, origin: f64, cell: f64, n: usize) -> (usize, f64) {
        let t = ((x - origin) / cell).clamp(0.0, (n - 1) as f64);
        let i = (t as usize).min(n - 2);
        (i, t - i as f64)
    }

    /// Height and unit upward normal. Beyond the border the edge height continues.
    #[inline]
    pub fn sample(&self, x: f64, y: f64) -> (f64, V3) {
        let (h, dx, dy) = self.surface(x, y);
        (h, v3(-dx, -dy, self.cell).unit_or(V3::Z))
    }

    /// Height, and height change per cell along x and y.
    #[inline]
    fn surface(&self, x: f64, y: f64) -> (f64, f64, f64) {
        let (i, u) = Self::locate(x, self.origin.0, self.cell, self.nx);
        let (j, v) = Self::locate(y, self.origin.1, self.cell, self.ny);
        let at = |i: usize, j: usize| self.heights[j * self.nx + i] as f64;
        let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
        // The diagonal runs from (0,0) to (1,1).
        let (dx, dy) = if u >= v { (b - a, d - b) } else { (d - c, c - a) };
        // Beyond a border the height no longer changes across it.
        let flat = |x: f64, origin: f64, n: usize| {
            x < origin || x > origin + (n - 1) as f64 * self.cell
        };
        (
            a + dx * u + dy * v,
            if flat(x, self.origin.0, self.nx) { 0.0 } else { dx },
            if flat(y, self.origin.1, self.ny) { 0.0 } else { dy },
        )
    }

    #[inline]
    pub fn height(&self, x: f64, y: f64) -> f64 {
        self.surface(x, y).0
    }

    /// Contacts against a primitive. Normals point from the terrain to the shape.
    pub fn collide(&self, shape: &Shape, pose: &Pose, margin: f64, out: &mut Vec<Hit>) {
        match *shape {
            Shape::Sphere { r } => self.ball(pose.p, r, margin, 0, out),
            Shape::Capsule { r, half } => {
                let d = pose.q.rotate(V3::Z) * half;
                for (k, s) in [-1.0, 1.0, 0.0].into_iter().enumerate() {
                    self.ball(pose.p + d * s, r, margin, 2 * k as u32, out);
                }
            }
            Shape::Box { half } => self.cuboid(half, pose, margin, out),
            Shape::Hull(ref h) => self.hull(h, pose, margin, out),
            Shape::Plane | Shape::Terrain => {}
        }
    }

    fn ball(&self, c: V3, r: f64, margin: f64, feature: u32, out: &mut Vec<Hit>) {
        let mut push = |n: V3, gap: f64, slot: u32| {
            out.push(Hit { p: c - n * (r + 0.5 * gap), n, gap, feature: feature + slot });
        };
        let (h, n) = self.sample(c.x, c.y);
        if c.z <= h {
            push(n, (c.z - h) * n.z - r, 0);
            return;
        }
        let reach = r + margin;
        let range = |x: f64, origin: f64| {
            let cell = |x: f64| ((x - origin) / self.cell).floor() as i64;
            cell(x - reach)..=cell(x + reach)
        };
        // Keep the two closest triangles whose normals differ, so creases hold a ball.
        let mut best: [Option<(f64, V3)>; 2] = [None, None];
        for j in range(c.y, self.origin.1) {
            for i in range(c.x, self.origin.0) {
                let (a, b) = (self.node_beyond(i, j), self.node_beyond(i + 1, j));
                let (e, d) = (self.node_beyond(i, j + 1), self.node_beyond(i + 1, j + 1));
                if a.z.max(b.z).max(e.z).max(d.z) + reach < c.z {
                    continue;
                }
                for tri in [[a, b, d], [a, d, e]] {
                    let diff = c - closest_on_triangle(tri, c);
                    let dist = diff.norm();
                    if dist >= reach || dist < 1e-9 {
                        continue;
                    }
                    let n = diff * (1.0 / dist);
                    let same = |o: &Option<(f64, V3)>| o.is_some_and(|o| o.1.dot(n) > 0.9);
                    if best[0].is_none_or(|o| dist < o.0) {
                        if !same(&best[0]) {
                            best[1] = best[0];
                        }
                        best[0] = Some((dist, n));
                        if same(&best[1]) {
                            best[1] = None;
                        }
                    } else if !same(&best[0]) && best[1].is_none_or(|o| dist < o.0) {
                        best[1] = Some((dist, n));
                    }
                }
            }
        }
        for (slot, b) in best.into_iter().enumerate() {
            if let Some((dist, n)) = b {
                push(n, dist - r, slot as u32);
            }
        }
    }

    fn hull(&self, hull: &Hull, pose: &Pose, margin: f64, out: &mut Vec<Hit>) {
        let mut spots = [Hit { p: V3::ZERO, n: V3::Z, gap: 0.0, feature: 0 }; MAX_CORNERS];
        let mut count = 0;
        let (mut lo, mut hi) = (pose.p, pose.p);
        for (k, p) in hull.points.iter().enumerate() {
            let p = pose.apply(*p);
            lo = v3(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
            hi = v3(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
            let (h, n) = self.sample(p.x, p.y);
            let gap = (p.z - h) * n.z;
            if gap < margin {
                spots[count] = Hit { p: p - n * (0.5 * gap), n, gap, feature: k as u32 };
                count += 1;
            }
        }
        keep(&spots[..count], out);
        // Terrain peaks poking into a downward face between the corners.
        let up = pose.q.conj().rotate(V3::Z);
        let mut peaks = Peaks::new();
        for j in self.nodes(lo.y, hi.y, self.origin.1, self.ny) {
            for i in self.nodes(lo.x, hi.x, self.origin.0, self.nx) {
                let p = self.node(i, j);
                if p.z < lo.z - margin {
                    continue;
                }
                let x = pose.inverse_apply(p);
                let (mut below, mut inside) = ((f64::MIN, V3::Z), true);
                for (n, d) in &hull.planes {
                    let gap = n.dot(x) - d;
                    if n.dot(up) < -0.5 {
                        if gap > below.0 {
                            below = (gap, *n);
                        }
                    } else if gap > 0.0 {
                        inside = false;
                        break;
                    }
                }
                let (gap, n) = below;
                // Nodes level with the corners add nothing to them.
                if inside && gap > f64::MIN && gap < margin && self.ridge(i, j) {
                    let n = -pose.q.rotate(n);
                    let feature = (MAX_CORNERS + j * self.nx + i) as u32;
                    peaks.add(Hit { p: p + n * (0.5 * gap), n, gap, feature });
                }
            }
        }
        peaks.keep(out);
    }

    /// Does the ground bend down from a node, along any of the edges that pass through it? Only
    /// such nodes can touch a face away from its corners.
    fn ridge(&self, i: usize, j: usize) -> bool {
        let at = |i: usize, j: usize| self.heights[j.min(self.ny - 1) * self.nx + i.min(self.nx - 1)] as f64;
        let (h, a, b) = (at(i, j), i.saturating_sub(1), j.saturating_sub(1));
        [(at(a, j), at(i + 1, j)), (at(i, b), at(i, j + 1)), (at(a, b), at(i + 1, j + 1))]
            .iter()
            .any(|(x, y)| 2.0 * h - x - y > 1e-6)
    }

    /// Numbers of the grid lines between two coordinates.
    fn nodes(&self, lo: f64, hi: f64, origin: f64, n: usize) -> std::ops::Range<usize> {
        let first = ((lo - origin) / self.cell).ceil().max(0.0) as usize;
        let last = ((hi - origin) / self.cell).floor().min((n - 1) as f64);
        first..(last + 1.0).max(0.0) as usize
    }

    fn cuboid(&self, half: V3, pose: &Pose, margin: f64, out: &mut Vec<Hit>) {
        let (mut lo, mut hi) = (pose.p, pose.p);
        for k in 0..8u32 {
            let s = |bit: u32| if k & bit != 0 { 1.0 } else { -1.0 };
            let p = pose.apply(v3(half.x * s(1), half.y * s(2), half.z * s(4)));
            lo = v3(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
            hi = v3(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
            let (h, n) = self.sample(p.x, p.y);
            let gap = (p.z - h) * n.z;
            if gap < margin {
                out.push(Hit { p: p - n * (0.5 * gap), n, gap, feature: k });
            }
        }
        // Terrain peaks poking into the downward face between the corners.
        let r = pose.q.matrix();
        let mut axis = 0;
        for k in 1..3 {
            if r.c[k].z.abs() > r.c[axis].z.abs() {
                axis = k;
            }
        }
        let up = r.c[axis] * r.c[axis].z.signum();
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut peaks = Peaks::new();
        for j in self.nodes(lo.y, hi.y, self.origin.1, self.ny) {
            for i in self.nodes(lo.x, hi.x, self.origin.0, self.nx) {
                let p = self.node(i, j);
                if p.z < lo.z - margin {
                    continue;
                }
                let d = p - pose.p;
                if d.dot(r.c[u]).abs() > half.get(u) || d.dot(r.c[v]).abs() > half.get(v) {
                    continue;
                }
                let gap = -half.get(axis) - d.dot(up);
                // Coplanar nodes add nothing to the corner contacts.
                if gap < margin && gap > -2.0 * half.get(axis) && self.ridge(i, j) {
                    let feature = 8 + (j * self.nx + i) as u32;
                    peaks.add(Hit { p: p + up * (0.5 * gap), n: up, gap, feature });
                }
            }
        }
        peaks.keep(out);
    }
}

/// Nodes that may touch one face and are looked at, before `keep` chooses.
pub const PEAKS: usize = 32;

/// Nodes of the ground that may touch a face, the lowest ones if there are too many.
struct Peaks {
    spots: [Hit; PEAKS],
    count: usize,
}

impl Peaks {
    fn new() -> Self {
        Peaks { spots: [Hit { p: V3::ZERO, n: V3::Z, gap: 0.0, feature: 0 }; PEAKS], count: 0 }
    }

    fn add(&mut self, hit: Hit) {
        if self.count < self.spots.len() {
            self.spots[self.count] = hit;
            self.count += 1;
            return;
        }
        let mut worst = 0;
        for i in 1..self.count {
            if self.spots[i].gap > self.spots[worst].gap {
                worst = i;
            }
        }
        if hit.gap < self.spots[worst].gap {
            self.spots[worst] = hit;
        }
    }

    fn keep(&self, out: &mut Vec<Hit>) {
        keep(&self.spots[..self.count], out);
    }
}

fn closest_on_triangle([a, b, c]: [V3; 3], p: V3) -> V3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let s = 1.0 / (va + vb + vc);
    a + ab * (vb * s) + ac * (vc * s)
}
