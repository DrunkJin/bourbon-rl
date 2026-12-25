//! Collision of convex hulls with each other and with the other shapes.
//! `crates/capi/src/gpu/hull.wgsl` does the same on the GPU.

use crate::collide::Hit;
use crate::hull::{Hull, MAX_CORNERS};
use crate::math::*;
use std::sync::LazyLock;

/// Contacts kept of all that two flat sides share. They span nearly as much as all would.
pub const KEPT: usize = 8;
/// Corners of a side of one hull cut to the shape of a side of another.
const CLIPPED: usize = 2 * MAX_CORNERS;

/// A hull, or a box looked at as one.
pub struct Solid<'a> {
    hull: &'a Hull,
    /// Corners of a box; a hull has its own.
    box_points: [V3; 8],
    half: Option<V3>,
}

static CUBE: LazyLock<Hull> = LazyLock::new(|| Hull::cuboid(v3(1.0, 1.0, 1.0)));

impl<'a> Solid<'a> {
    pub fn hull(hull: &'a Hull) -> Self {
        Solid { hull, box_points: [V3::ZERO; 8], half: None }
    }
    pub fn cuboid(half: V3) -> Self {
        let p = &CUBE.points;
        let box_points = std::array::from_fn(|i| v3(p[i].x * half.x, p[i].y * half.y, p[i].z * half.z));
        Solid { hull: &CUBE, box_points, half: Some(half) }
    }
    pub fn points(&self) -> &[V3] {
        if self.half.is_some() { &self.box_points } else { &self.hull.points }
    }
    pub fn plane(&self, f: usize) -> (V3, f64) {
        let (n, d) = self.hull.planes[f];
        (n, self.half.map_or(d, |h| n.x.abs() * h.x + n.y.abs() * h.y + n.z.abs() * h.z))
    }
    /// Outward direction that parts an edge of this solid from one of another solid, in the world.
    pub fn across(&self, a: &Pose, i: usize, other: &Solid, b: &Pose, k: usize) -> V3 {
        let (e, o) = (&self.hull.edges[i], &other.hull.edges[k]);
        let along = |s: &Solid, p: &Pose, e: &crate::hull::Edge| p.q.rotate(s.points()[e.b] - s.points()[e.a]);
        let n = along(self, a, e).cross(along(other, b, o)).unit_or(V3::ZERO);
        let out = a.q.rotate(self.hull.planes[e.left].0 + self.hull.planes[e.right].0);
        if n.dot(out) < 0.0 { -n } else { n }
    }
    fn inner(&self) -> f64 {
        self.half.map_or(self.hull.inner, |h| h.x.min(h.y).min(h.z))
    }
}

/// This far above the deepest contact (m), another one counts half as far from the rest.
const HIGH: f64 = 3e-4;
const NOWHERE: Hit = Hit { p: V3::ZERO, n: V3::ZERO, gap: 0.0, feature: 0 };

/// Keep the deepest contact and those far from each other, if there are too many. Fewer are all
/// kept: one left out sinks in unseen, and being pushed out again keeps a body rocking for ever.
pub fn keep(spots: &[Hit], out: &mut Vec<Hit>) {
    if spots.len() <= KEPT {
        out.extend_from_slice(spots);
        return;
    }
    // Of the deepest ones the farthest in a fixed direction, so the choice stays the same.
    let deepest = spots.iter().map(|s| s.gap).fold(f64::MAX, f64::min);
    let ((t, _), o) = (spots[0].n.tangents(), spots[0].p);
    let (mut chosen, mut best) = (0, f64::MIN);
    for (i, s) in spots.iter().enumerate() {
        let x = (s.p - o).dot(t);
        if s.gap < deepest + 1e-6 && x > best + 1e-6 {
            (chosen, best) = (i, x);
        }
    }
    debug_assert!(spots.len() <= CLIPPED);
    let mut away = [f64::MAX; CLIPPED];
    for _ in 0..KEPT {
        out.push(spots[chosen]);
        let o = spots[chosen].p;
        let mut far = 0.0;
        for (i, s) in spots.iter().enumerate() {
            away[i] = away[i].min((s.p - o).dot(s.p - o));
            // What is higher touches later.
            let worth = away[i] / (1.0 + (s.gap - deepest) / HIGH).powi(2);
            if worth > far * (1.0 + 1e-6) {
                (far, chosen) = (worth, i);
            }
        }
    }
}

/// A plane with normal +Z in its frame against a hull.
pub fn plane_hull(plane: &Pose, hull: &Hull, pose: &Pose, margin: f64, out: &mut Vec<Hit>) {
    let n = plane.q.rotate(V3::Z);
    // In the frame of the hull, where only the corners that touch have to be moved.
    let (local, d) = (pose.q.conj().rotate(n), (pose.p - plane.p).dot(n));
    let mut spots = [NOWHERE; MAX_CORNERS];
    let mut count = 0;
    for (i, p) in hull.points.iter().enumerate() {
        let gap = d + local.dot(*p);
        if gap < margin {
            spots[count] = Hit { p: pose.apply(*p) - n * (0.5 * gap), n, gap, feature: i as u32 };
            count += 1;
        }
    }
    keep(&spots[..count], out);
}

fn on_segment(p: V3, q: V3, x: V3) -> V3 {
    let d = q - p;
    let len2 = d.dot(d);
    if len2 < 1e-18 { p } else { p + d * ((x - p).dot(d) / len2).clamp(0.0, 1.0) }
}

/// Signed distance from a point to a hull in its frame, and the normal toward the point.
fn distance(hull: &Hull, x: V3) -> (f64, V3) {
    let mut best = (f64::MIN, V3::Z);
    for (f, (n, d)) in hull.planes.iter().enumerate() {
        let gap = n.dot(x) - d;
        if gap > best.0 {
            best = (gap, *n);
        }
        if gap <= 0.0 {
            continue;
        }
        // Straight above the face?
        let l = hull.face(f);
        let above = (0..l.len()).all(|k| {
            let (a, b) = (hull.points[l[k]], hull.points[l[(k + 1) % l.len()]]);
            (b - a).cross(x - a).dot(*n) >= 0.0
        });
        if above {
            return (gap, *n);
        }
    }
    if best.0 <= 0.0 {
        return best;
    }
    let mut near = (f64::MAX, V3::ZERO);
    for e in &hull.edges {
        let d = x - on_segment(hull.points[e.a], hull.points[e.b], x);
        if d.dot(d) < near.0 {
            near = (d.dot(d), d);
        }
    }
    let dist = near.0.sqrt();
    if dist < 1e-9 { best } else { (dist, near.1 * (1.0 / dist)) }
}

/// A ball against a hull; the normal points to the hull.
pub fn ball_hull(c: V3, r: f64, hull: &Hull, pose: &Pose, feature: u32, out: &mut Vec<Hit>) {
    let (d, n) = distance(hull, pose.inverse_apply(c));
    let (n, gap) = (-pose.q.rotate(n), d - r);
    out.push(Hit { p: c + n * (r + 0.5 * gap), n, gap, feature });
}

/// Closest points of two segments: how far along the first one (0 to 1), and from it to the other.
fn between(p1: V3, q1: V3, p2: V3, q2: V3) -> (f64, V3) {
    let (d1, d2, r) = (q1 - p1, q2 - p2, p1 - p2);
    let (aa, ee, f) = (d1.dot(d1), d2.dot(d2), d2.dot(r));
    let (c, bb) = (d1.dot(r), d1.dot(d2));
    let denom = aa * ee - bb * bb;
    let s = if denom > 1e-6 * aa * ee { ((bb * f - c * ee) / denom).clamp(0.0, 1.0) } else { 0.5 };
    let other = on_segment(p2, q2, p1 + d1 * s);
    let s = ((other - p1).dot(d1) / aa).clamp(0.0, 1.0);
    let one = p1 + d1 * s;
    (s, on_segment(p2, q2, one) - one)
}

/// The capsule from `p` to `q` against a hull; the normal points to the hull.
pub fn capsule_hull(p: V3, q: V3, r: f64, hull: &Hull, pose: &Pose, margin: f64, out: &mut Vec<Hit>) {
    let (lp, lq) = (pose.inverse_apply(p), pose.inverse_apply(q));
    let along = lq - lp;
    // The part of the core that is inside of all planes, and the face it is least deep behind.
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    let mut best = (f64::MIN, V3::Z);
    for &(n, d) in &hull.planes {
        let (a, b) = (n.dot(lp) - d, n.dot(lq) - d);
        let gap = a.min(b) - r;
        if gap >= margin {
            return;
        }
        if gap > best.0 {
            best = (gap, n);
        }
        if a > 0.0 && b > 0.0 {
            t0 = 2.0;
        } else if a > 0.0 {
            t0 = t0.max(a / (a - b));
        } else if b > 0.0 {
            t1 = t1.min(a / (a - b));
        }
    }
    if t0 < t1 {
        // One direction for the whole capsule, since those of single points could oppose each other.
        let mut cut = None;
        for e in &hull.edges {
            let (na, nb) = (hull.planes[e.left].0, hull.planes[e.right].0);
            let (sa, sb) = (na.dot(along), nb.dot(along));
            if sa * sb >= 0.0 {
                continue;
            }
            // Between the normals of its two faces, the edge is what sticks out most.
            let n = (na * sb.abs() + nb * sa.abs()).unit_or(V3::Z);
            let gap = n.dot(lp - hull.points[e.a]) - r;
            if gap > best.0 + 1e-3 {
                best = (gap, n);
                cut = Some(e);
            }
        }
        let (gap, n) = best;
        let normal = -pose.q.rotate(n);
        let mut push = |x: V3, gap: f64, feature: u32| {
            out.push(Hit { p: x + normal * (r + 0.5 * gap), n: normal, gap, feature });
        };
        if let Some(e) = cut {
            let (s, _) = between(lp, lq, hull.points[e.a], hull.points[e.b]);
            push(p + (q - p) * s, gap, 3);
        } else {
            // `gap` is that of the deeper end.
            let (a, b) = (n.dot(lp), n.dot(lq));
            push(p, gap + a - a.min(b), 0);
            push(q, gap + b - a.min(b), 1);
        }
        return;
    }
    let ends = [(p, distance(hull, lp)), (q, distance(hull, lq))];
    let mut near = (f64::MAX, 0.0, V3::ZERO);
    for e in &hull.edges {
        let (s, d) = between(lp, lq, hull.points[e.a], hull.points[e.b]);
        if d.dot(d) < near.0 {
            near = (d.dot(d), s, d);
        }
    }
    for (i, (x, (d, n))) in ends.into_iter().enumerate() {
        let (n, gap) = (-pose.q.rotate(n), d - r);
        out.push(Hit { p: x + n * (r + 0.5 * gap), n, gap, feature: i as u32 });
    }
    let (dist, s) = (near.0.sqrt(), near.1);
    if dist > 1e-9 && dist < ends[0].1 .0.min(ends[1].1 .0) - 1e-4 {
        let (n, gap) = (pose.q.rotate(near.2 * (1.0 / dist)), dist - r);
        out.push(Hit { p: p + (q - p) * s + n * (r + 0.5 * gap), n, gap, feature: 2 });
    }
}

/// Best separation over the faces of `a`: (gap, face). `to` is the center of the other solid, of
/// which a ball of radius `inner` is certainly filled.
fn face_axis(a: &Solid, b: &[V3], to: V3, inner: f64, margin: f64) -> Option<(f64, usize)> {
    // No face can do better than this. Most are out of the question once the likeliest is known.
    let limit = |f: usize| {
        let (n, d) = a.plane(f);
        n.dot(to) - inner - d
    };
    let mut likely = (f64::MIN, 0);
    for f in 0..a.hull.planes.len() {
        let most = limit(f);
        if most > likely.0 + 1e-6 {
            likely = (most, f);
        }
    }
    let gap = |f: usize| {
        let (n, d) = a.plane(f);
        b.iter().map(|p| n.dot(*p)).fold(f64::MAX, f64::min) - d
    };
    let mut best = (gap(likely.1), likely.1);
    for f in 0..a.hull.planes.len() {
        if best.0 >= margin {
            return None;
        }
        // The small lead of the first one keeps the face the same from step to step.
        if limit(f) > best.0 + 1e-6 && f != likely.1 {
            let gap = gap(f);
            if gap > best.0 + 1e-6 {
                best = (gap, f);
            }
        }
    }
    (best.0 < margin).then_some(best)
}

/// The point that is farthest along `n`.
fn last_along(points: &[V3], n: V3) -> V3 {
    points.iter().copied().max_by(|a, b| n.dot(*a).total_cmp(&n.dot(*b))).unwrap_or(V3::ZERO)
}

/// Can this edge give a gap above `least`? `to` and `inner` are as in `face_axis`.
fn worth(at: V3, na: V3, nb: V3, to: V3, inner: f64, least: f64) -> bool {
    let x = to - at;
    let (a, b) = (na.dot(x), nb.dot(x));
    // Largest reach of a direction between the two normals toward the center.
    let c = na.dot(nb);
    let most = if a > c * b && b > c * a {
        ((a * a + b * b - 2.0 * a * b * c) / (1.0 - c * c).max(1e-12)).sqrt()
    } else {
        a.max(b)
    };
    most - inner > least
}

/// Two hulls, or a hull and a box; the normal points from `a` to `b`.
pub fn hull_hull(a: &Solid, pa: &Pose, b: &Solid, pb: &Pose, margin: f64, out: &mut Vec<Hit>) {
    along_axis(a, pa, b, pb, margin, None, Some(out));
}

/// What parts two solids: a face of the first or of the second one, or an edge of each.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Axis {
    FaceOfA(usize),
    FaceOfB(usize),
    Edges(usize, usize),
}

/// `hull_hull` along the axis with the largest gap, or along the `given` one. Returns the axis and its gap, if that is
/// less than `margin`. Without `out` it finds nothing else.
pub fn along_axis(a: &Solid, pa: &Pose, b: &Solid, pb: &Pose, margin: f64, given: Option<Axis>, out: Option<&mut Vec<Hit>>) -> Option<(f64, Axis)> {
    // A face holds better, so edges have to be clearly farther apart.
    along_best_axis(a, pa, b, pb, margin, given, out, 1e-3)
}

/// The axis with the largest gap of all, and that gap.
pub fn widest_gap(a: &Solid, pa: &Pose, b: &Solid, pb: &Pose) -> Option<(f64, Axis)> {
    along_best_axis(a, pa, b, pb, f64::INFINITY, None, None, 0.0)
}

/// `along_axis`, where faces count for more than edges by `rather`.
#[allow(clippy::too_many_arguments)]
fn along_best_axis(
    a: &Solid, pa: &Pose, b: &Solid, pb: &Pose, margin: f64, given: Option<Axis>, out: Option<&mut Vec<Hit>>, rather: f64,
) -> Option<(f64, Axis)> {
    // Everything in the frame of `a`.
    let r = pa.q.conj() * pb.q;
    let (m, back) = (r.matrix(), r.conj().matrix());
    let to = pa.inverse_apply(pb.p);
    let mut moved = [V3::ZERO; MAX_CORNERS];
    let bp = &mut moved[..b.points().len()];
    for (x, p) in bp.iter_mut().zip(b.points()) {
        *x = m * *p + to;
    }
    let bp = &*bp;
    let ap = a.points();
    let mut moved = [V3::ZERO; MAX_CORNERS];
    let from = &mut moved[..ap.len()];
    for (x, p) in from.iter_mut().zip(ap) {
        *x = back * (*p - to);
    }
    let (fa, fb) = match given {
        None => (face_axis(a, bp, to, b.inner(), margin)?, face_axis(b, &*from, back * -to, a.inner(), margin)?),
        Some(Axis::FaceOfA(f)) => ((0.0, f), (f64::MIN, 0)),
        Some(Axis::FaceOfB(f)) => ((f64::MIN, 0), (0.0, f)),
        Some(Axis::Edges(..)) => ((f64::MIN, 0), (f64::MIN, 0)),
    };
    let of_a = fb.0 <= fa.0 + 1e-6;
    let (gap, face) = if of_a { fa } else { fb };

    // Pairs of edges. Only two whose normals cross on the sphere of directions can touch.
    let mut best = (f64::MIN, V3::ZERO, None);
    let cross = |i: usize, k: usize| {
        let (e, o) = (&a.hull.edges[i], &b.hull.edges[k]);
        let (u, v) = (ap[e.b] - ap[e.a], bp[o.b] - bp[o.a]);
        let x = u.cross(v);
        let len = x.norm();
        if len < 1e-3 * u.norm() * v.norm() {
            return None;
        }
        let n = x * (if x.dot(a.hull.planes[e.left].0 + a.hull.planes[e.right].0) < 0.0 { -1.0 } else { 1.0 } / len);
        Some((n.dot(bp[o.a] - ap[e.a]), n, Some((i, k))))
    };
    if let Some(Axis::Edges(i, k)) = given {
        best = cross(i, k)?;
        // These edges may not be the outermost ones any more: then a face beside them is.
        let n = best.1;
        if n.dot(last_along(bp, -n) - last_along(ap, n)) < best.0 - 1e-6 {
            let (e, o) = (&a.hull.edges[i], &b.hull.edges[k]);
            let gap_a = |f: usize| (bp.iter().map(|p| a.plane(f).0.dot(*p)).fold(f64::MAX, f64::min) - a.plane(f).1, Axis::FaceOfA(f));
            let gap_b = |f: usize| (from.iter().map(|p| b.plane(f).0.dot(*p)).fold(f64::MAX, f64::min) - b.plane(f).1, Axis::FaceOfB(f));
            let near = [gap_a(e.left), gap_a(e.right), gap_b(o.left), gap_b(o.right)];
            let (_, face) = near.into_iter().max_by(|x, y| x.0.total_cmp(&y.0))?;
            return along_axis(a, pa, b, pb, margin, Some(face), out);
        }
    }
    let mut others = [(V3::ZERO, V3::ZERO, V3::ZERO, 0usize); 3 * MAX_CORNERS];
    let mut count = 0;
    for (k, e) in b.hull.edges.iter().enumerate().filter(|_| given.is_none()) {
        let (c, d) = (m * -b.hull.planes[e.left].0, m * -b.hull.planes[e.right].0);
        if worth(bp[e.a], -c, -d, V3::ZERO, a.inner(), gap) {
            others[count] = (c, d, d.cross(c), k);
            count += 1;
        }
    }
    for (i, e) in a.hull.edges.iter().enumerate().filter(|_| given.is_none()) {
        let (na, nb) = (a.hull.planes[e.left].0, a.hull.planes[e.right].0);
        if !worth(ap[e.a], na, nb, to, b.inner(), gap) {
            continue;
        }
        let ba = nb.cross(na);
        for &(c, d, dc, k) in &others[..count] {
            let (cba, dba, adc, bdc) = (c.dot(ba), d.dot(ba), na.dot(dc), nb.dot(dc));
            if !(cba * dba < 0.0 && adc * bdc < 0.0 && cba * bdc > 0.0) {
                continue;
            }
            let Some(found) = cross(i, k) else { continue };
            // Where faces beside an edge are almost level, rounding may take one for an outermost edge that is not.
            let n = found.1;
            if found.0 > best.0 && (found.0 <= gap || n.dot(last_along(bp, -n) - last_along(ap, n)) >= found.0 - 1e-6) {
                best = found;
            }
        }
    }
    let edges_touch = |out: &mut Vec<Hit>| {
        let (gap, n, Some((i, k))) = best else { return };
        if gap < margin {
            let (e, o) = (&a.hull.edges[i], &b.hull.edges[k]);
            let (s, d) = between(ap[e.a], ap[e.b], bp[o.a], bp[o.b]);
            let p = ap[e.a] + (ap[e.b] - ap[e.a]) * s + d * 0.5;
            let feature = 1 << 19 | (i * 192 + k) as u32;
            out.push(Hit { p: pa.apply(p), n: pa.q.rotate(n), gap, feature });
        }
    };
    let by_edges = best.0 > gap + rather;
    let axis = match best.2 {
        Some((i, k)) if by_edges => (best.0, Axis::Edges(i, k)),
        _ if of_a => (gap, Axis::FaceOfA(face)),
        _ => (gap, Axis::FaceOfB(face)),
    };
    let axis = (axis.0 < margin).then_some(axis);
    let Some(out) = out else { return axis };
    if by_edges {
        edges_touch(out);
        return axis;
    }

    // Cut the facing side of the other solid to the shape of this face, in the frame of its owner.
    let (one, other, corners, turn) = if of_a { (a, b, bp, &m) } else { (b, a, &*from, &back) };
    let (n, top) = one.plane(face);
    let lowest = corners.iter().map(|p| n.dot(*p)).fold(f64::MAX, f64::min);
    // Of the sides that reach the deepest corner, the one that faces this one most.
    let mut facing = (f64::MAX, 0);
    for (f, (o, _)) in other.hull.planes.iter().enumerate() {
        let d = (*turn * *o).dot(n);
        let deep = || other.hull.face(f).iter().any(|&v| n.dot(corners[v]) < lowest + 1e-4);
        if d < facing.0 - 1e-6 && deep() {
            facing = (d, f);
        }
    }
    let side = other.hull.face(facing.1);
    // Each corner with the edges before and after it, which name the contact.
    let mut poly = [(V3::ZERO, 0u32, 0u32); CLIPPED];
    let mut count = side.len();
    for (k, &v) in side.iter().enumerate() {
        poly[k] = (corners[v], ((k + count - 1) % count) as u32, k as u32);
    }
    let rim = one.hull.face(face);
    let points = one.points();
    for k in 0..rim.len() {
        let (s, e) = (points[rim[k]], points[rim[(k + 1) % rim.len()]]);
        let edge = e - s;
        let away = edge.cross(n).unit_or(V3::Z);
        // Equal sides would split every corner in two if they turned ever so slightly.
        let limit = away.dot(s);
        let slack = 1e-4 * edge.norm();
        let (old, cut) = (poly, 64 + k as u32);
        let mut n = 0;
        for i in 0..count {
            let (p, q) = (old[i], old[if i + 1 == count { 0 } else { i + 1 }]);
            let (dp, dq) = (away.dot(p.0) - limit, away.dot(q.0) - limit);
            let (p_in, q_in) = (dp <= slack, dq <= slack);
            if p_in && n < CLIPPED {
                poly[n] = p;
                n += 1;
            }
            if p_in != q_in && n < CLIPPED {
                let x = p.0 + (q.0 - p.0) * (dp / (dp - dq)).clamp(0.0, 1.0);
                poly[n] = if p_in { (x, p.2, cut) } else { (x, cut, p.2) };
                n += 1;
            }
        }
        count = n;
    }
    let pose = if of_a { pa } else { pb };
    let normal = pose.q.rotate(if of_a { n } else { -n });
    let mut spots = [NOWHERE; CLIPPED];
    let mut found = 0;
    for &(p, into, onto) in &poly[..count] {
        let gap = n.dot(p) - top;
        if gap < margin {
            let feature = (into * 128 + onto + face as u32 * 16411 + of_a as u32 * 7919) & 0x7ffff;
            spots[found] = Hit { p: pose.apply(p - n * (0.5 * gap)), n: normal, gap, feature };
            found += 1;
        }
    }
    if found == 0 {
        // The solids pass each other beside the face, so only edges can touch.
        edges_touch(out);
        return axis;
    }
    keep(&spots[..found], out);
    axis
}
