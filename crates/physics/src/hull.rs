//! Convex hull of a cloud of points: what a mesh collides as.

use crate::math::*;

/// Most corners of a hull. Contacts of smooth shapes gain little from more of them.
pub const MAX_CORNERS: usize = 64;
/// Points this close to the hull, as a part of its size, get no corner of their own.
const SKIN: f64 = 2e-3;
/// Triangles are one face if their corners are this close to its plane, as a part of the size.
const FLAT: f64 = 1e-4;

/// An edge between corners `a` and `b`, where the faces `left` and `right` meet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    pub a: usize,
    pub b: usize,
    pub left: usize,
    pub right: usize,
}

/// Convex solid. Its center of mass is at the origin and its principal axes are x, y, and z.
#[derive(Clone, Debug, PartialEq)]
pub struct Hull {
    pub points: Vec<V3>,
    /// Outward normal of each face, and the distance of its plane from the origin.
    pub planes: Vec<(V3, f64)>,
    /// Where the corners of each face start in `corners`, plus the end of the last one.
    pub starts: Vec<usize>,
    /// Corners of the faces, counterclockwise from outside.
    pub corners: Vec<usize>,
    pub edges: Vec<Edge>,
    pub radius: f64,
    /// Distance from the origin to the nearest face.
    pub inner: f64,
    pub volume: f64,
    /// Principal moments of inertia per mass.
    pub inertia: V3,
}

/// Triangle of the growing hull, with the points outside of it.
struct Face {
    v: [usize; 3],
    n: V3,
    d: f64,
    outside: Vec<usize>,
    alive: bool,
}

impl Hull {
    /// The hull of `points` with at most `most` corners, and its pose in the frame of the points.
    pub fn new(points: &[V3], most: usize) -> Result<(Hull, Pose), String> {
        if points.iter().any(|p| !p.array().iter().all(|x| x.is_finite())) {
            return Err("the points of a mesh must be finite".into());
        }
        if !(4..=MAX_CORNERS).contains(&most) {
            return Err(format!("a hull has between 4 and {MAX_CORNERS} corners, not {most}"));
        }
        let (mut lo, mut hi) = (v3(f64::MAX, f64::MAX, f64::MAX), v3(f64::MIN, f64::MIN, f64::MIN));
        for p in points {
            lo = v3(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
            hi = v3(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
        }
        let size = if points.is_empty() { 0.0 } else { (hi - lo).norm() };
        if !(size > 0.0) {
            return Err("a mesh needs at least four points that are not in one plane".into());
        }
        let middle = (lo + hi) * 0.5;
        let cloud: Vec<V3> = points.iter().map(|p| *p - middle).collect();
        let triangles = grow(&cloud, size, most)?;
        let mut hull = Hull::from_triangles(&cloud, &triangles, size)?;
        let (volume, com, inertia) = hull.solid();
        if !(volume > 1e-9 * size.powi(3)) {
            return Err("a mesh needs at least four points that are not in one plane".into());
        }
        let (moments, axes) = principal(inertia);
        for p in &mut hull.points {
            *p = axes.conj().rotate(*p - com);
        }
        hull.measure();
        (hull.volume, hull.inertia) = (volume, moments * (1.0 / volume));
        Ok((hull, Pose { p: middle + com, q: axes }))
    }

    /// A box as a hull, with exactly its corners.
    pub fn cuboid(half: V3) -> Hull {
        let corners: Vec<V3> = (0..8)
            .map(|i| {
                let s = |bit: u32| if i & bit != 0 { 1.0 } else { -1.0 };
                v3(s(1), s(2), s(4))
            })
            .collect();
        let (mut h, _) = Hull::new(&corners, 8).unwrap();
        for p in &mut h.points {
            *p = v3(p.x.round() * half.x, p.y.round() * half.y, p.z.round() * half.z);
        }
        h.measure();
        h.volume = 8.0 * half.x * half.y * half.z;
        let (x, y, z) = (half.x * half.x, half.y * half.y, half.z * half.z);
        h.inertia = v3(y + z, x + z, x + y) * (1.0 / 3.0);
        h
    }

    pub fn face(&self, i: usize) -> &[usize] {
        &self.corners[self.starts[i]..self.starts[i + 1]]
    }

    fn from_triangles(cloud: &[V3], triangles: &[[usize; 3]], size: f64) -> Result<Hull, String> {
        let mut loops = merge(cloud, triangles, FLAT * size);
        // Corners in the middle of an edge or a face say nothing.
        let mut uses = vec![0; cloud.len()];
        loops.iter().flatten().for_each(|&v| uses[v] += 1);
        for l in &mut loops {
            l.retain(|&v| uses[v] > 2);
        }
        if loops.iter().any(|l| l.len() < 3) {
            loops = triangles.iter().map(|t| t.to_vec()).collect();
            uses.fill(3);
        }
        let mut number = vec![usize::MAX; cloud.len()];
        let mut hull = Hull {
            points: vec![],
            planes: vec![(V3::ZERO, 0.0); loops.len()],
            starts: vec![0],
            corners: vec![],
            edges: vec![],
            radius: 0.0,
            inner: 0.0,
            volume: 0.0,
            inertia: V3::ZERO,
        };
        for l in &loops {
            for &v in l {
                if number[v] == usize::MAX {
                    number[v] = hull.points.len();
                    hull.points.push(cloud[v]);
                }
                hull.corners.push(number[v]);
            }
            hull.starts.push(hull.corners.len());
        }
        let mut sides = std::collections::BTreeMap::new();
        for f in 0..loops.len() {
            let l = hull.face(f);
            for k in 0..l.len() {
                sides.insert((l[k], l[(k + 1) % l.len()]), f);
            }
        }
        for (&(a, b), &left) in &sides {
            let Some(&right) = sides.get(&(b, a)) else {
                return Err("the points of this mesh are too close to one plane".into());
            };
            if a < b {
                hull.edges.push(Edge { a, b, left, right });
            }
        }
        hull.measure();
        Ok(hull)
    }

    /// Planes and distances from where the corners are.
    fn measure(&mut self) {
        for f in 0..self.planes.len() {
            let l = &self.corners[self.starts[f]..self.starts[f + 1]];
            let o = self.points[l[0]];
            let mut n = V3::ZERO;
            for k in 1..l.len() - 1 {
                n += (self.points[l[k]] - o).cross(self.points[l[k + 1]] - o);
            }
            let n = n.unit_or(V3::Z);
            let d = l.iter().map(|&v| self.points[v].dot(n)).fold(f64::MIN, f64::max);
            self.planes[f] = (n, d);
        }
        self.radius = self.points.iter().map(|p| p.norm()).fold(0.0, f64::max);
        self.inner = self.planes.iter().map(|p| p.1).fold(f64::MAX, f64::min).max(0.0);
    }

    /// Volume, center of mass, and inertia about it at a density of one.
    fn solid(&self) -> (f64, V3, M3) {
        let (mut volume, mut first, mut second) = (0.0, V3::ZERO, [[0.0; 3]; 3]);
        for f in 0..self.planes.len() {
            let l = self.face(f);
            for k in 1..l.len() - 1 {
                let t = [self.points[l[0]], self.points[l[k]], self.points[l[k + 1]]];
                let v = t[0].dot(t[1].cross(t[2])) / 6.0;
                let sum = t[0] + t[1] + t[2];
                volume += v;
                first += sum * (v / 4.0);
                for (i, row) in second.iter_mut().enumerate() {
                    for (j, x) in row.iter_mut().enumerate() {
                        let own: f64 = t.iter().map(|p| p.get(i) * p.get(j)).sum();
                        *x += v / 20.0 * (own + sum.get(i) * sum.get(j));
                    }
                }
            }
        }
        let com = first * (1.0 / volume);
        for (i, row) in second.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x -= volume * com.get(i) * com.get(j);
            }
        }
        let trace = second[0][0] + second[1][1] + second[2][2];
        let at = |i: usize, j: usize| if i == j { trace - second[i][j] } else { -second[i][j] };
        let col = |j: usize| v3(at(0, j), at(1, j), at(2, j));
        (volume, com, M3 { c: [col(0), col(1), col(2)] })
    }
}

/// Eigenvalues of a symmetric matrix, and the rotation from its principal axes. Jacobi's method.
/// A matrix that is diagonal already keeps its axes, so a box stays as it is.
fn principal(m: M3) -> (V3, Quat) {
    let (mut m, mut q) = (m, Quat::IDENTITY);
    let scale = m.c.iter().map(|c| c.norm()).fold(0.0, f64::max);
    for _ in 0..60 {
        let (i, j) = [(0, 1), (0, 2), (1, 2)]
            .into_iter()
            .max_by(|a, b| m.c[a.0].get(a.1).abs().total_cmp(&m.c[b.0].get(b.1).abs()))
            .unwrap();
        let off = m.c[i].get(j);
        if off.abs() <= 1e-12 * scale {
            break;
        }
        let k = 3 - i - j;
        let mut axis = V3::ZERO;
        // Axes i, j, k turn right-handed except for (0, 2, 1).
        axis.set(k, if (i, j) == (0, 2) { -1.0 } else { 1.0 });
        let angle = 0.5 * (2.0 * off).atan2(m.c[i].get(i) - m.c[j].get(j));
        // The smallest turn that does it.
        let quarter = std::f64::consts::FRAC_PI_2;
        let angle = angle - quarter * (angle / quarter).round();
        let turn = Quat::axis_angle(axis, angle);
        m = m.rotated(turn.conj().matrix());
        q = (q * turn).normalized();
    }
    (v3(m.c[0].x, m.c[1].y, m.c[2].z), q)
}

/// Quickhull that always takes the point farthest outside, so few corners already come close.
fn grow(p: &[V3], size: f64, most: usize) -> Result<Vec<[usize; 3]>, String> {
    let flat = || String::from("a mesh needs at least four points that are not in one plane");
    let farthest = |f: &dyn Fn(V3) -> f64| (0..p.len()).max_by(|a, b| f(p[*a]).total_cmp(&f(p[*b]))).unwrap();
    let a = farthest(&|x| x.dot(x));
    let b = farthest(&|x| (x - p[a]).norm());
    let line = (p[b] - p[a]).unit_or(V3::X);
    let c = farthest(&|x| (x - p[a]).cross(line).norm());
    let n = (p[b] - p[a]).cross(p[c] - p[a]).unit_or(V3::ZERO);
    let d = farthest(&|x| (x - p[a]).dot(n).abs());
    let tiny = 1e-6 * size;
    if (p[c] - p[a]).cross(line).norm() < tiny || (p[d] - p[a]).dot(n).abs() < tiny {
        return Err(flat());
    }
    let (b, c) = if (p[d] - p[a]).dot(n) > 0.0 { (c, b) } else { (b, c) };
    let face = |v: [usize; 3]| {
        let n = (p[v[1]] - p[v[0]]).cross(p[v[2]] - p[v[0]]).unit_or(V3::ZERO);
        Face { v, n, d: n.dot(p[v[0]]), outside: vec![], alive: true }
    };
    let mut faces: Vec<Face> = [[a, b, c], [a, c, d], [a, d, b], [b, d, c]].into_iter().map(face).collect();
    let skin = SKIN * size;
    // Each point waits at the first face that sees it; it stays outside until the hull covers it.
    let assign = |points: &[usize], faces: &mut [Face]| {
        for &i in points {
            let best = faces
                .iter_mut()
                .filter(|f| f.alive)
                .map(|f| (f.n.dot(p[i]) - f.d, f))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((height, f)) = best {
                if height > skin {
                    f.outside.push(i);
                }
            }
        }
    };
    assign(&(0..p.len()).collect::<Vec<_>>(), &mut faces);
    for _ in 4..most {
        let next = faces
            .iter()
            .filter(|f| f.alive)
            .flat_map(|f| f.outside.iter().map(|&i| (f.n.dot(p[i]) - f.d, i)))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let Some((_, top)) = next else { break };
        let (mut rim, mut free) = (std::collections::BTreeSet::new(), vec![]);
        for f in faces.iter_mut().filter(|f| f.alive && f.n.dot(p[top]) - f.d > 1e-10 * size) {
            f.alive = false;
            free.append(&mut f.outside);
            for k in 0..3 {
                let (a, b) = (f.v[k], f.v[(k + 1) % 3]);
                // Sides shared by two of these faces vanish.
                if !rim.remove(&(b, a)) {
                    rim.insert((a, b));
                }
            }
        }
        let first = faces.len();
        faces.extend(rim.into_iter().map(|(a, b)| face([a, b, top])));
        free.retain(|&i| i != top);
        assign(&free, &mut faces[first..]);
    }
    Ok(faces.into_iter().filter(|f| f.alive).map(|f| f.v).collect())
}

/// Join triangles that lie in one plane. Returns the corners around each face.
fn merge(p: &[V3], triangles: &[[usize; 3]], tolerance: f64) -> Vec<Vec<usize>> {
    let twice = |t: &[usize; 3]| (p[t[1]] - p[t[0]]).cross(p[t[2]] - p[t[0]]);
    let mut side = std::collections::HashMap::new();
    for (i, t) in triangles.iter().enumerate() {
        for k in 0..3 {
            side.insert((t[k], t[(k + 1) % 3]), i);
        }
    }
    // Large triangles know their plane best.
    let mut order: Vec<usize> = (0..triangles.len()).collect();
    order.sort_by(|a, b| twice(&triangles[*b]).norm().total_cmp(&twice(&triangles[*a]).norm()));
    let mut owner = vec![usize::MAX; triangles.len()];
    let mut out = vec![];
    for seed in order {
        if owner[seed] != usize::MAX {
            continue;
        }
        let (n, o) = (twice(&triangles[seed]).unit_or(V3::Z), p[triangles[seed][0]]);
        owner[seed] = seed;
        let (mut region, mut at) = (vec![seed], 0);
        while at < region.len() {
            let t = triangles[region[at]];
            at += 1;
            for k in 0..3 {
                let Some(&other) = side.get(&(t[(k + 1) % 3], t[k])) else { continue };
                let u = &triangles[other];
                let level = u.iter().all(|&v| (p[v] - o).dot(n).abs() < tolerance);
                // A sliver has no direction of its own to compare.
                let facing = twice(u).dot(n) > 0.9 * twice(u).norm() || twice(u).norm() < tolerance * tolerance;
                if owner[other] == usize::MAX && level && facing {
                    owner[other] = seed;
                    region.push(other);
                }
            }
        }
        // Walk around the border.
        let mut next = std::collections::BTreeMap::new();
        for &i in &region {
            let t = triangles[i];
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if side.get(&(b, a)).is_none_or(|&o| owner[o] != seed) {
                    next.insert(a, b);
                }
            }
        }
        let start = *next.keys().next().unwrap();
        let mut l = vec![start];
        while let Some(&v) = next.get(l.last().unwrap()) {
            if v == start || l.len() > next.len() {
                break;
            }
            l.push(v);
        }
        out.push(l);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as f64 / (1u64 << 31) as f64 * 2.0 - 1.0
    }

    /// Every edge has two faces, all corners are inside of all planes, and Euler's formula holds.
    fn check(h: &Hull) {
        assert_eq!(h.points.len() + h.planes.len(), h.edges.len() + 2);
        for (n, d) in &h.planes {
            assert!((n.norm() - 1.0).abs() < 1e-12 && *d > 0.0);
            for p in &h.points {
                assert!(n.dot(*p) <= d + 2.0 * FLAT * h.radius);
            }
        }
    }

    #[test]
    fn a_box_with_points_everywhere_is_a_box() {
        let half = v3(0.3, 0.2, 0.1);
        let mut points = vec![];
        for i in 0..5 {
            for j in 0..5 {
                for k in 0..5 {
                    let at = |i: i32| 0.5 * i as f64 - 1.0;
                    // Rounded to single precision, as in most mesh files.
                    let p = v3(half.x * at(i) + 1.0, half.y * at(j) - 2.0, half.z * at(k));
                    points.push(v3(p.x as f32 as f64, p.y as f32 as f64, p.z as f32 as f64));
                }
            }
        }
        let (h, pose) = Hull::new(&points, 64).unwrap();
        check(&h);
        assert_eq!((h.points.len(), h.planes.len(), h.edges.len()), (8, 6, 12));
        assert!((pose.p - v3(1.0, -2.0, 0.0)).norm() < 1e-6);
        assert!((h.volume - 0.048).abs() < 1e-6);
        let want = v3(0.04 + 0.01, 0.09 + 0.01, 0.09 + 0.04) * (1.0 / 3.0);
        assert!((h.inertia - want).norm() < 1e-6, "{:?}", h.inertia);
        assert!(pose.q.v.norm() < 1e-5);
    }

    #[test]
    fn hulls_of_random_points_are_closed_and_keep_within_the_limit() {
        let mut seed = 7;
        for n in [4, 5, 8, 30, 500, 5000] {
            for most in [4, 16, 64] {
                let points: Vec<V3> = (0..n)
                    .map(|_| v3(random(&mut seed), 0.5 * random(&mut seed), 0.2 * random(&mut seed)))
                    .collect();
                let (h, pose) = Hull::new(&points, most).unwrap();
                check(&h);
                assert!(h.points.len() <= most);
                // Nothing is far outside once there are corners enough.
                let out = points.iter().map(|p| {
                    let l = pose.inverse_apply(*p);
                    h.planes.iter().map(|(n, d)| n.dot(l) - d).fold(f64::MIN, f64::max)
                });
                let worst = out.fold(f64::MIN, f64::max);
                assert!(most < 64 || worst < 0.06 * h.radius, "{n} points: {worst}");
            }
        }
    }

    #[test]
    fn a_ball_of_points_weighs_almost_as_much_as_a_ball() {
        let mut seed = 3;
        let points: Vec<V3> = (0..4000)
            .map(|_| v3(random(&mut seed), random(&mut seed), random(&mut seed)).unit_or(V3::Z))
            .collect();
        let (h, _) = Hull::new(&points, 64).unwrap();
        check(&h);
        let ball = 4.0 / 3.0 * std::f64::consts::PI;
        assert!(h.volume > 0.85 * ball && h.volume < ball, "{}", h.volume / ball);
    }

    #[test]
    fn flat_and_broken_meshes_say_so() {
        let flat: Vec<V3> = (0..9).map(|i| v3((i % 3) as f64, (i / 3) as f64, 0.0)).collect();
        assert!(Hull::new(&flat, 64).unwrap_err().contains("one plane"));
        assert!(Hull::new(&[], 64).is_err());
        assert!(Hull::new(&[V3::ZERO; 5], 64).is_err());
        assert!(Hull::new(&[v3(f64::NAN, 0.0, 0.0); 5], 64).unwrap_err().contains("finite"));
    }
}
