//! Narrow-phase collision between primitives.
//! Every contact normal points from geom A to geom B; `gap` < 0 means penetration.

use crate::convex::{self, Axis, Solid};
use crate::hull::MAX_CORNERS;
use crate::math::*;
use crate::model::Shape;

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub p: V3,
    pub n: V3,
    pub gap: f64,
    /// Stable id within the pair, used for warm starting.
    pub feature: u32,
}

/// Closer than this, balls and capsules touch (m).
const TOUCH: f64 = 2e-5;

/// Where two shapes were at the start of the time step, and how far any of their points can have come since.
#[derive(Clone, Copy)]
pub struct Before {
    pub a: Pose,
    pub b: Pose,
    pub way: f64,
}

/// Append contacts whose gap is below `margin`. Returns a distance that the shapes are apart at least, as far as that
/// is known.
pub fn collide(sa: &Shape, a: &Pose, sb: &Shape, b: &Pose, margin: f64, out: &mut Vec<Hit>) -> f64 {
    use Shape::*;
    let start = out.len();
    match (sa, sb) {
        (Plane, Sphere { r }) => plane_point(a, b.p, *r, 0, out),
        (Plane, Capsule { r, half }) => {
            let (p, q) = segment(b, *half);
            plane_point(a, p, *r, 0, out);
            plane_point(a, q, *r, 1, out);
        }
        (Plane, Box { half }) => {
            for i in 0..8 {
                plane_point(a, b.apply(corner(*half, i)), 0.0, i, out);
            }
        }
        (Sphere { r: ra }, Sphere { r: rb }) => points(a.p, *ra, b.p, *rb, 0, out),
        (Sphere { r: ra }, Capsule { r: rb, half }) => {
            let (p, q) = segment(b, *half);
            points(a.p, *ra, closest_on_segment(p, q, a.p), *rb, 0, out);
        }
        (Capsule { r: ra, half: ha }, Capsule { r: rb, half: hb }) => {
            capsule_capsule(a, *ra, *ha, b, *rb, *hb, out)
        }
        (Sphere { r }, Box { half }) => point_box(a.p, *r, b, *half, 0, out),
        (Capsule { r, half: h }, Box { half }) => return capsule_box(a, *r, *h, b, *half, margin, out),
        (Box { half: ha }, Box { half: hb }) => return box_box(a, *ha, b, *hb, None, margin, out),
        (Plane, Hull(h)) => convex::plane_hull(a, h, b, margin, out),
        (Sphere { r }, Hull(h)) => convex::ball_hull(a.p, *r, h, b, 0, out),
        (Capsule { r, half }, Hull(h)) => {
            let (p, q) = segment(a, *half);
            convex::capsule_hull(p, q, *r, h, b, margin, out);
        }
        (Box { half }, Hull(h)) => {
            convex::hull_hull(&Solid::cuboid(*half), a, &Solid::hull(h), b, margin, out)
        }
        (Hull(x), Hull(y)) => convex::hull_hull(&Solid::hull(x), a, &Solid::hull(y), b, margin, out),
        // Terrain is handled by `Terrain::collide`.
        (Plane | Terrain, Plane | Terrain) | (Terrain, _) | (_, Terrain) => {}
        // Remaining cases are the mirrored pairs.
        _ => {
            let apart = collide(sb, b, sa, a, margin, out);
            for h in &mut out[start..] {
                h.n = -h.n;
            }
            return apart;
        }
    }
    // Balls and capsules without edges between them: their contacts come in any case, and tell how far they are apart.
    let round = matches!((sa, sb), (Sphere { .. }, _) | (Capsule { .. }, Capsule { .. }));
    let apart = if round { out[start..].iter().fold(f64::INFINITY, |least, h| least.min(h.gap)) } else { 0.0 };
    let mut i = start;
    while i < out.len() {
        if out[i].gap < margin {
            i += 1;
        } else {
            out.swap_remove(i);
        }
    }
    apart
}

fn segment(pose: &Pose, half: f64) -> (V3, V3) {
    let d = pose.q.rotate(V3::Z) * half;
    (pose.p - d, pose.p + d)
}

fn corner(h: V3, i: u32) -> V3 {
    let s = |bit: u32| if i & bit != 0 { 1.0 } else { -1.0 };
    v3(h.x * s(1), h.y * s(2), h.z * s(4))
}

fn plane_point(plane: &Pose, c: V3, r: f64, feature: u32, out: &mut Vec<Hit>) {
    let n = plane.q.rotate(V3::Z);
    let gap = (c - plane.p).dot(n) - r;
    out.push(Hit { p: c - n * (r + 0.5 * gap), n, gap, feature });
}

fn points(a: V3, ra: f64, b: V3, rb: f64, feature: u32, out: &mut Vec<Hit>) {
    let d = b - a;
    let n = d.unit_or(V3::Z);
    let gap = d.norm() - ra - rb;
    out.push(Hit { p: a + n * (ra + 0.5 * gap), n, gap, feature });
}

fn closest_on_segment(p: V3, q: V3, x: V3) -> V3 {
    let d = q - p;
    let len2 = d.dot(d);
    if len2 < 1e-18 {
        return p;
    }
    p + d * ((x - p).dot(d) / len2).clamp(0.0, 1.0)
}

fn capsule_capsule(a: &Pose, ra: f64, ha: f64, b: &Pose, rb: f64, hb: f64, out: &mut Vec<Hit>) {
    let (p1, q1) = segment(a, ha);
    let (p2, q2) = segment(b, hb);
    let (d1, d2) = (q1 - p1, q2 - p2);
    let parallel = d1.cross(d2).norm() < 1e-3 * d1.norm() * d2.norm();
    if parallel {
        // Two contacts keep parallel capsules from rocking.
        points(closest_on_segment(p1, q1, p2), ra, p2, rb, 0, out);
        points(closest_on_segment(p1, q1, q2), ra, q2, rb, 1, out);
        return;
    }
    let r = p1 - p2;
    let (aa, ee, f) = (d1.dot(d1), d2.dot(d2), d2.dot(r));
    let (c, bb) = (d1.dot(r), d1.dot(d2));
    let denom = aa * ee - bb * bb;
    let s = ((bb * f - c * ee) / denom).clamp(0.0, 1.0);
    let c2 = closest_on_segment(p2, q2, p1 + d1 * s);
    let c1 = closest_on_segment(p1, q1, c2);
    let c2 = closest_on_segment(p2, q2, c1);
    points(c1, ra, c2, rb, 0, out);
}

/// Signed distance from a local point to a box, plus the outward normal.
fn box_sdf(l: V3, h: V3) -> (f64, V3) {
    let clamped = v3(l.x.clamp(-h.x, h.x), l.y.clamp(-h.y, h.y), l.z.clamp(-h.z, h.z));
    let d = l - clamped;
    let dist = d.norm();
    if dist > 1e-10 {
        return (dist, d * (1.0 / dist));
    }
    let mut best = (f64::NEG_INFINITY, V3::Z);
    for i in 0..3 {
        let depth = l.get(i).abs() - h.get(i);
        if depth > best.0 {
            let mut n = V3::ZERO;
            n.set(i, if l.get(i) >= 0.0 { 1.0 } else { -1.0 });
            best = (depth, n);
        }
    }
    best
}

fn point_box(c: V3, r: f64, b: &Pose, h: V3, feature: u32, out: &mut Vec<Hit>) {
    let (d, n_local) = box_sdf(b.inverse_apply(c), h);
    let n = -b.q.rotate(n_local);
    let gap = d - r;
    out.push(Hit { p: c + n * (r + 0.5 * gap), n, gap, feature });
}

/// Where the segment from `p` to `q` comes closest to the box, as a fraction of its length.
/// None if it passes through the box.
///
/// Half the squared distance has the slope g(t) = sum of d_i e_i(t), where e_i says how far
/// coordinate i is outside the box. It never falls, and it is straight between the at most six
/// places where a coordinate enters or leaves the box. So look at it there, and then draw one
/// line. All points between the ends of a stretch without slope are equally close: take the middle.
fn nearest_to_box(p: V3, q: V3, h: V3) -> Option<f64> {
    let d = q - p;
    let outside = |t: f64| {
        let x = p + d * t;
        v3(x.x - x.x.clamp(-h.x, h.x), x.y - x.y.clamp(-h.y, h.y), x.z - x.z.clamp(-h.z, h.z))
    };
    let slope = |t: f64| outside(t).dot(d);
    // Between entering and leaving all three pairs of sides it is inside.
    let (mut into, mut out) = (0.0f64, 1.0f64);
    for (p, d, h) in [(p.x, d.x, h.x), (p.y, d.y, h.y), (p.z, d.z, h.z)] {
        if d != 0.0 {
            let (a, b) = ((-h - p) / d, (h - p) / d);
            (into, out) = (into.max(a.min(b)), out.min(a.max(b)));
        } else if p.abs() > h {
            out = -1.0;
        }
    }
    if into <= out {
        return None;
    }
    let tiny = 1e-12 * d.dot(d);
    let (first, last) = (slope(0.0), slope(1.0));
    let t = if first > tiny {
        0.0
    } else if last < -tiny {
        1.0
    } else {
        // The slope is negative up to `lo.0` and positive from `hi.0` on, or zero at an end.
        let (mut lo, mut hi) = ((0.0, first), (1.0, last));
        // Stretch where it is zero.
        let mut flat = (f64::INFINITY, f64::NEG_INFINITY);
        for (p, d, h) in [(p.x, d.x, h.x), (p.y, d.y, h.y), (p.z, d.z, h.z)] {
            if d == 0.0 {
                continue;
            }
            for t in [(-h - p) / d, (h - p) / d] {
                if t <= lo.0 || t >= hi.0 {
                    continue;
                }
                let g = slope(t);
                if g < -tiny {
                    lo = (t, g);
                } else if g > tiny {
                    hi = (t, g);
                } else {
                    flat = (flat.0.min(t), flat.1.max(t));
                }
            }
        }
        for (t, g) in [lo, hi] {
            if g.abs() <= tiny {
                flat = (flat.0.min(t), flat.1.max(t));
            }
        }
        if flat.0 <= flat.1 {
            0.5 * (flat.0 + flat.1)
        } else {
            lo.0 - lo.1 * (hi.0 - lo.0) / (hi.1 - lo.1)
        }
    };
    let e = outside(t);
    (e.dot(e) > 1e-20).then_some(t)
}

fn capsule_box(a: &Pose, r: f64, half: f64, b: &Pose, h: V3, margin: f64, out: &mut Vec<Hit>) -> f64 {
    // In the axes of the box, does even a box around the capsule stay away?
    let (center, d) = (b.inverse_apply(a.p), b.q.conj().rotate(a.q.rotate(V3::Z)) * half);
    let away = |c: f64, d: f64, h: f64| (c.abs() - d.abs() - h).max(0.0);
    let away = v3(away(center.x, d.x, h.x), away(center.y, d.y, h.y), away(center.z, d.z, h.z));
    if away.dot(away) > (r + margin) * (r + margin) {
        return away.norm() - r;
    }
    let (lp, lq) = (center - d, center + d);
    let Some(t) = nearest_to_box(lp, lq, h) else {
        // Signed distance to a convex set is convex along the segment: ternary search is exact.
        let (mut lo, mut hi) = (0.0f64, 1.0f64);
        let f = |t: f64| box_sdf(lp + (lq - lp) * t, h).0;
        for _ in 0..32 {
            let (m1, m2) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
            if f(m1) <= f(m2) {
                hi = m2;
            } else {
                lo = m1;
            }
        }
        deep_capsule_box(lp, lq, r, 0.5 * (lo + hi), b, h, out);
        return 0.0;
    };
    let mut point = |t: f64, feature: u32| {
        let local = lp + (lq - lp) * t;
        let (d, n) = box_sdf(local, h);
        let (n, gap) = (-b.q.rotate(n), d - r);
        if gap < margin {
            out.push(Hit { p: b.apply(local) + n * (r + 0.5 * gap), n, gap, feature });
        }
        gap
    };
    let ends = point(0.0, 0).min(point(1.0, 1));
    // No use where an end is as close, or almost there and touches as well.
    let gap = box_sdf(lp + (lq - lp) * t, h).0 - r;
    if gap < ends - 1e-9 && (t > 0.02 && t < 0.98 || gap < ends - 1e-4) {
        point(t, 2);
    }
    gap
}

/// The capsule core pierces the box. Per-point normals could oppose each other here,
/// so pick one axis of least penetration for the whole capsule.
fn deep_capsule_box(lp: V3, lq: V3, r: f64, t: f64, b: &Pose, h: V3, out: &mut Vec<Hit>) {
    let axes = [V3::X, V3::Y, V3::Z];
    let mut best = (f64::NEG_INFINITY, V3::Z, false);
    for (i, axis) in axes.into_iter().enumerate() {
        for n in [axis, -axis] {
            let gap = lp.dot(n).min(lq.dot(n)) - h.get(i) - r;
            if gap > best.0 {
                best = (gap, n, false);
            }
        }
    }
    for axis in axes {
        let c = (lq - lp).cross(axis);
        if c.norm() < 1e-3 * (lq - lp).norm() {
            continue;
        }
        let mut n = c.unit_or(V3::Z);
        if n.dot(lp) < 0.0 {
            n = -n;
        }
        let gap = n.dot(lp) - n.x.abs() * h.x - n.y.abs() * h.y - n.z.abs() * h.z - r;
        if gap > best.0 + 1e-3 {
            best = (gap, n, true);
        }
    }
    let (gap, n, is_edge) = best;
    let normal = -b.q.rotate(n);
    let mut push = |local: V3, gap: f64, feature: u32| {
        let p = b.apply(local) + normal * (r + 0.5 * gap);
        out.push(Hit { p, n: normal, gap, feature });
    };
    if is_edge {
        push(lp + (lq - lp) * t, gap, 3);
    } else {
        let extent = n.x.abs() * h.x + n.y.abs() * h.y + n.z.abs() * h.z;
        // The face holds only the part above it, not what sticks out over its edges.
        let (d, mut from, mut to) = (lq - lp, 0.0f64, 1.0f64);
        for (p, d, h, n) in [(lp.x, d.x, h.x, n.x), (lp.y, d.y, h.y, n.y), (lp.z, d.z, h.z, n.z)] {
            if n == 0.0 && d != 0.0 {
                let (a, b) = ((-h - p) / d, (h - p) / d);
                (from, to) = (from.max(a.min(b)), to.min(a.max(b)));
            }
        }
        // Rounding may leave nothing where the capsule only just passes a corner.
        let (from, to) = if from <= to { (from, to) } else { (t, t) };
        let (p, q) = (lp + d * from, lp + d * to);
        push(p, p.dot(n) - extent - r, 0);
        push(q, q.dot(n) - extent - r, 1);
    }
}

/// A corner of the clipped face, and the edges before and after it.
#[derive(Clone, Copy)]
struct Corner {
    p: V3,
    into: u32,
    out: u32,
}

/// Axis `k` of the separating axis test: 6 normals of faces, then 9 products of edges. None if those are parallel.
fn axis_of(ra: &M3, rb: &M3, k: usize) -> Option<V3> {
    match k {
        0..3 => Some(ra.c[k]),
        3..6 => Some(rb.c[k - 3]),
        _ => {
            let n = ra.c[(k - 6) / 3].cross(rb.c[(k - 6) % 3]);
            let len = n.norm();
            (len > 1e-3).then(|| n * (1.0 / len))
        }
    }
}

/// For each axis: how far the second box is along it, and what the two reach together.
fn separations(a: &Pose, ha: V3, b: &Pose, hb: V3) -> [(f64, f64); 15] {
    let (ra, rb, d) = (a.q.matrix(), b.q.matrix(), b.p - a.p);
    std::array::from_fn(|k| match axis_of(&ra, &rb, k) {
        Some(n) => (n.dot(d), reach(&ra, ha, n) + reach(&rb, hb, n)),
        None => (0.0, f64::INFINITY),
    })
}

/// How far a box reaches from its center along `n`.
fn reach(r: &M3, h: V3, n: V3) -> f64 {
    r.c[0].dot(n).abs() * h.x + r.c[1].dot(n).abs() * h.y + r.c[2].dot(n).abs() * h.z
}

/// What `look` says about two bodies on their way when they were apart for the last time before they met, or `first` if
/// that was at the start. It says nothing where they overlap. `thin` is the least that they reach together.
fn last_apart<T>(before: &Before, a: &Pose, b: &Pose, thin: f64, first: T, look: impl Fn(&Pose, &Pose) -> Option<T>) -> T {
    let between = |from: &Pose, to: &Pose, t: f64| {
        let near = if from.q.w * to.q.w + from.q.v.dot(to.q.v) < 0.0 { -t } else { t };
        let q = Quat { w: from.q.w * (1.0 - t) + to.q.w * near, v: from.q.v * (1.0 - t) + to.q.v * near }.normalized();
        Pose { p: from.p * (1.0 - t) + to.p * t, q }
    };
    let look = |t: f64| look(&between(&before.a, a, t), &between(&before.b, b, t));
    // No step goes past the thinner halves of both.
    let steps = (before.way / thin).ceil().clamp(1.0, 16.0);
    let (mut lo, mut hi, mut last) = (0.0, 1.0, first);
    for i in 1..steps as usize {
        let t = i as f64 / steps;
        let Some(now) = look(t) else {
            hi = t;
            break;
        };
        (last, lo) = (now, t);
    }
    for _ in 0..4 {
        let t = 0.5 * (lo + hi);
        match look(t) {
            Some(now) => (last, lo) = (now, t),
            None => hi = t,
        }
    }
    last
}

/// Boxes that end a time step deep in each other may be least deep along an axis that has nothing to do with their
/// hit: across a thin plate, for example, through which one of them goes. They meet along the last axis that parted them
/// on the way. Returns this axis of the boxes, their distance along it at the end, seen from the side where the second box
/// was, this side, and how far they were apart before.
fn meeting_axis(before: &Before, a: &Pose, ha: V3, b: &Pose, hb: V3, most: f64) -> (usize, f64, bool, f64) {
    let best = |all: &[(f64, f64); 15]| {
        let of = |axes: std::ops::Range<usize>| {
            axes.fold((f64::NEG_INFINITY, 0), |best, k| {
                let gap = all[k].0.abs() - all[k].1;
                if gap > best.0 + 1e-6 { (gap, k) } else { best }
            })
        };
        let (face, edge) = (of(0..6), of(6..15));
        let (gap, k) = if edge.0 > face.0 + 1e-3 { edge } else { face };
        (gap, k, all[k].0 >= 0.0)
    };
    let first = best(&separations(&before.a, ha, &before.b, hb));
    let all = separations(a, ha, b, hb);
    let thin = |h: V3| h.x.min(h.y).min(h.z);
    let end = best(&all);
    // Mostly it is the same axis from the start to the end.
    let (_, k, side) = if (first.1, first.2) == (end.1, end.2) { first } else { last_apart(before, a, b, thin(ha) + thin(hb), first, |a, b| Some(best(&separations(a, ha, b, hb))).filter(|x| x.0 > -most)) };
    // Edges that ended up parallel have no axis any more.
    let (k, side) = if all[k].1.is_finite() { (k, side) } else { (end.1, end.2) };
    let (along, reach) = all[k];
    (k, if side { along } else { -along } - reach, side, first.0)
}

/// Is there an axis along which two boxes overlap by no more than `most`, and are on the same side as before?
/// Mostly one of the first will do.
fn still_apart(before: &Before, a: &Pose, ha: V3, b: &Pose, hb: V3, most: f64) -> bool {
    let (ra, rb, d) = (a.q.matrix(), b.q.matrix(), b.p - a.p);
    let old = before.b.p - before.a.p;
    let mut sides = None;
    (0..15).any(|k| {
        let Some(n) = axis_of(&ra, &rb, k) else { return false };
        let along = n.dot(d);
        if along.abs() - reach(&ra, ha, n) - reach(&rb, hb, n) < -most {
            return false;
        }
        // The same axis, not the one that turned with the boxes: that may point the other way by now.
        let (qa, qb) = sides.get_or_insert_with(|| (before.a.q.matrix(), before.b.q.matrix()));
        let was = if along >= 0.0 { n.dot(old) } else { -n.dot(old) };
        was - reach(qa, ha, n) - reach(qb, hb, n) >= -most
    })
}

/// How far two boxes or hulls are apart at least, negative if they overlap, and along which direction from the first to
/// the second one, where that is known.
pub(crate) fn gap_between(sa: &Shape, a: &Pose, sb: &Shape, b: &Pose) -> (f64, Option<V3>) {
    if let (Shape::Box { half: ha }, Shape::Box { half: hb }) = (sa, sb) {
        let gaps = separations(a, *ha, b, *hb).map(|(along, both)| (along.abs() - both, along));
        let (k, &(gap, along)) = gaps.iter().enumerate().max_by(|x, y| x.1.0.total_cmp(&y.1.0)).unwrap();
        return (gap, axis_of(&a.q.matrix(), &b.q.matrix(), k).map(|n| n * along.signum()));
    }
    let (x, y) = (solid(sa), solid(sb));
    match convex::widest_gap(&x, a, &y, b) {
        Some((gap, Axis::FaceOfA(f))) => (gap, Some(a.q.rotate(x.plane(f).0))),
        Some((gap, Axis::FaceOfB(f))) => (gap, Some(-b.q.rotate(y.plane(f).0))),
        Some((gap, Axis::Edges(i, k))) => (gap, Some(x.across(a, i, &y, b, k))),
        None => (f64::INFINITY, None),
    }
}

/// How a geom goes on after the part `from` of a step: straight, and around `center` at an even rate. In parts of the step.
#[derive(Clone, Copy)]
pub(crate) struct Path {
    pub from: f64,
    pub start: Pose,
    pub center: V3,
    pub way: V3,
    pub turn: V3,
}

impl Path {
    pub fn at(&self, t: f64) -> Pose {
        let t = t - self.from;
        let q = Quat::from_rotvec(self.turn * t);
        Pose { p: self.center + self.way * t + q.rotate(self.start.p - self.center), q: q * self.start.q }
    }
}

/// Two boxes or hulls are apart along `n` after the part `t` of a step. Returns for how long they surely stay apart
/// from then on, but no more than `rest`.
///
/// It is the time until a corner of one of them reaches a plane between them that keeps its direction and moves evenly.
/// Where a corner is after another part s of the step is known from its velocity and its acceleration now, and its
/// jerk is at most |turn|^3 times its distance from the center.
pub(crate) fn apart_for(sa: &Shape, a: &Path, sb: &Shape, b: &Path, t: f64, n: V3, rest: f64) -> f64 {
    let mut corners = [[(0.0, 0.0, 0.0); MAX_CORNERS]; 2];
    let mut sides = [(0, 0.0, 0.0, 0.0); 2];
    let near = a.center;
    for (k, (shape, path, n)) in [(sa, a, n), (sb, b, -n)].into_iter().enumerate() {
        let (x, pose, w) = (solid(shape), path.at(t), path.turn);
        // Seen from near by: far from the origin of the world, rounding would take away what is between them.
        let center = path.center - near + path.way * (t - path.from);
        let arm = pose.p - near - center;
        // n . (w x r) = (n x w) . r, and the same for the acceleration.
        let (speed, bend) = (n.cross(w), w * n.dot(w) - n * w.dot(w));
        let local = |v: V3| (pose.q.conj().rotate(v), v.dot(arm));
        let ((n1, n0), (v1, v0), (a1, a0)) = (local(n), local(speed), local(bend));
        let (n0, v0) = (n0 + n.dot(center), v0 + n.dot(path.way));
        let mut first = (f64::MIN, 0.0);
        let points = x.points();
        for (c, p) in corners[k].iter_mut().zip(points) {
            *c = (n0 + n1.dot(*p), v0 + v1.dot(*p), a0 + a1.dot(*p));
            if c.0 > first.0 {
                first = (c.0, c.1);
            }
        }
        sides[k] = (points.len(), first.0, first.1, w.norm().powi(3) * (arm.norm() + shape.bounding_radius()));
    }
    // The plane starts in the middle and goes as fast as both of them on average.
    let even = 0.5 * (sides[0].2 - sides[1].2);
    let gap = -(sides[0].1 + sides[1].1);
    if gap <= 0.0 {
        return 0.0;
    }
    let mut most = rest;
    // What is found holds as long as the jerk was counted for. Counting it for less finds more, and that is counted then:
    // the last one is on the safe side again.
    for _ in 0..3 {
        let mut soon = rest;
        for (k, plane) in [even, -even].into_iter().enumerate() {
            let (count, top, _, jerk) = sides[k];
            for &(x, v, bend) in &corners[k][..count] {
                let (left, v, bend) = (top - x + 0.5 * gap, v - plane, bend + jerk * most / 3.0);
                let square = v * v + 2.0 * bend * left;
                if square >= 0.0 {
                    let under = v + square.sqrt();
                    if under > 0.0 {
                        soon = soon.min(2.0 * left / under);
                    }
                }
            }
        }
        if soon >= rest && most >= rest {
            break;
        }
        most = soon;
    }
    most
}

/// How far a shape reaches from its origin along `n`. A plane ends there.
fn ahead(s: &Shape, pose: &Pose, n: V3) -> f64 {
    let n = pose.q.conj().rotate(n);
    match s {
        Shape::Hull(h) => h.points.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p.dot(n))),
        Shape::Box { half } => half.x * n.x.abs() + half.y * n.y.abs() + half.z * n.z.abs(),
        Shape::Sphere { r } => *r,
        Shape::Capsule { r, half } => r + half * n.z.abs(),
        Shape::Plane | Shape::Terrain => 0.0,
    }
}

/// The part of the way after which a ball or a capsule touches another shape, and the contacts there, if they are apart
/// at its start. Their centers come closer by `way`, and turning brings any of their points closer by `turn` at most.
pub fn first_touch(sa: &Shape, sb: &Shape, at: impl Fn(f64) -> (Pose, Pose), way: V3, turn: f64, margin: f64, out: &mut Vec<Hit>) -> Option<f64> {
    let from = out.len();
    let mut t = 0.0;
    // They stay on their sides of a plane between them until it is used up. That is exact for a flat side.
    for _ in 0..64 {
        out.truncate(from);
        let (a, b) = at(t);
        collide(sa, &a, sb, &b, f64::INFINITY, out);
        let near = *out[from..].iter().min_by(|x, y| x.gap.total_cmp(&y.gap))?;
        if near.gap <= TOUCH {
            break;
        }
        let closing = turn - near.n.dot(way);
        // Aim a little deeper, or the last bit takes many looks.
        if closing <= 0.0 || near.gap + 0.5 * TOUCH > closing * (1.0 - t) {
            out.truncate(from);
            return None;
        }
        t = (t + (near.gap + 0.5 * TOUCH) / closing).min(1.0);
    }
    let mut i = from;
    while i < out.len() {
        if out[i].gap < margin { i += 1 } else { out.swap_remove(i); }
    }
    Some(t)
}

/// Contacts of two shapes that met on the way and left each other again before its end. `at` tells where they are
/// after a part of the way. Returns the part after which they met, and how deep they got into each other. There may be no
/// contact that would keep them apart.
pub fn collide_between(sa: &Shape, sb: &Shape, before: &Before, at: impl Fn(f64) -> (Pose, Pose), most: f64, out: &mut Vec<Hit>) -> Option<(f64, f64)> {
    let from = out.len();
    let look = |t: f64, out: &mut Vec<Hit>| {
        out.truncate(from);
        let (a, b) = at(t);
        if (b.p - a.p).norm() < sa.bounding_radius() + sb.bounding_radius() {
            collide(sa, &a, sb, &b, 0.0, out);
        }
        out[from..].iter().fold(0.0f64, |deep, h| deep.max(-h.gap))
    };
    // No step goes past the thinner halves of both.
    let steps = (before.way / (sa.inner_radius() + sb.inner_radius())).ceil().min(1000.0);
    let mut met = None;
    let mut deepest = 0.0f64;
    for i in 1..steps as usize {
        let deep = look(i as f64 / steps, out);
        if deep > most && met.is_none() {
            met = Some(i as f64 / steps);
        }
        deepest = deepest.max(deep);
    }
    let Some(met) = met else {
        out.truncate(from);
        return None;
    };
    let (mut lo, mut hi) = (met - 1.0 / steps, met);
    // Where they only just touch, the normal is that of the sides that met.
    for _ in 0..6 {
        let t = 0.5 * (lo + hi);
        if look(t, out) > most { hi = t } else { lo = t }
    }
    look(hi, out);
    let first = out[from..].iter().min_by(|x, y| x.gap.total_cmp(&y.gap)).copied()?;
    let was = first.n.dot(before.b.p - before.a.p) - ahead(sa, &before.a, first.n) - ahead(sb, &before.b, -first.n);
    if was < -most {
        // No contact on that side can keep them apart. But if they get far into each other, that must be known.
        out.truncate(from);
        return (deepest > 0.25 * sa.inner_radius().min(sb.inner_radius())).then_some((hi, deepest));
    }
    Some((hi, deepest))
}

/// Corners of two boxes or hulls that got through a face of the other one, where `n` points from the first to the
/// second one as they were before. Returns the least gap.
fn pierced(sa: &Shape, a: &Pose, sb: &Shape, b: &Pose, n: V3, out: &mut Vec<Hit>) -> f64 {
    let corners = |s: &Shape| match s {
        Shape::Hull(h) => h.points.clone(),
        Shape::Box { half } => (0..8).map(|i| corner(*half, i)).collect(),
        _ => vec![],
    };
    // They did get through, so a corner a little beside the face came past its edge.
    let slack = 0.05 * sa.bounding_radius().min(sb.bounding_radius());
    let inside = |s: &Shape, p: V3| match s {
        Shape::Hull(h) => h.planes.iter().all(|(n, d)| n.dot(p) <= d + slack),
        Shape::Box { half } => (0..3).all(|k| p.get(k).abs() <= half.get(k) + slack),
        _ => false,
    };
    let mut least = f64::INFINITY;
    for (face, at, other, to, up, name) in [(sa, a, sb, b, n, 0), (sb, b, sa, a, -n, 1)] {
        let top = corners(face).iter().fold(f64::NEG_INFINITY, |m, p| m.max(up.dot(at.apply(*p))));
        for (i, p) in corners(other).iter().enumerate() {
            let p = to.apply(*p);
            let gap = up.dot(p) - top;
            // Where the corner went in.
            if gap < 0.0 && inside(face, at.q.conj().rotate(p - up * gap - at.p)) {
                least = least.min(gap);
                out.push(Hit { p: p - up * (0.5 * gap), n, gap, feature: 0x80000 + 2 * i as u32 + name });
            }
        }
    }
    least
}

fn solid(s: &Shape) -> Solid<'_> {
    match s {
        Shape::Box { half } => Solid::cuboid(*half),
        Shape::Hull(h) => Solid::hull(h),
        _ => unreachable!("only boxes and hulls have edges"),
    }
}

/// What `collide_sunk` found.
pub enum Sunk {
    /// They cannot have met.
    Never,
    /// They do not overlap at the end.
    No,
    /// By so much, with the contacts at the end of the way.
    By(f64),
    /// One went through the other. The contacts are those before.
    Through,
}

/// Contacts of two boxes, hulls, or one of them and a plane that sank by more than `most` into each other while they
/// moved.
pub fn collide_sunk(sa: &Shape, a: &Pose, sb: &Shape, b: &Pose, before: Before, most: f64, margin: f64, out: &mut Vec<Hit>) -> Sunk {
    if let (Shape::Box { half: ha }, Shape::Box { half: hb }) = (sa, sb) {
        if still_apart(&before, a, *ha, b, *hb, most) {
            return Sunk::Never;
        }
        let (axis, gap, side, old) = meeting_axis(&before, a, *ha, b, *hb, most);
        let sunk = old.min(0.0) - gap;
        if sunk <= most {
            return Sunk::No;
        }
        box_box(a, *ha, b, *hb, Some((axis, side)), margin, out);
        return Sunk::By(sunk);
    }
    let from = out.len();
    let nearest = |hits: &[Hit]| hits.iter().copied().min_by(|x, y| x.gap.total_cmp(&y.gap));
    let along = |n: V3| n.dot(before.b.p - before.a.p) - ahead(sa, &before.a, n) - ahead(sb, &before.b, -n);
    // The gap before.
    let old;
    if let Shape::Plane = sa {
        let up = a.q.rotate(V3::Z);
        if up.dot(b.p - a.p) - ahead(sb, b, -up) >= -most {
            return Sunk::Never;
        }
        old = along(up);
        collide(sa, a, sb, b, margin, out);
    } else {
        collide(sa, a, sb, b, margin.max(before.way), out);
        let Some(now) = nearest(&out[from..]) else { return Sunk::No };
        if now.gap >= -most && now.n.dot(before.b.p - before.a.p) >= 0.0 {
            out.truncate(from);
            return Sunk::No;
        }
        let mut hits = vec![];
        collide(sa, &before.a, sb, &before.b, margin.max(before.way), &mut hits);
        let first = nearest(&hits);
        // Least deep along a normal along which they overlapped before: they met along another one, on the way.
        if first.is_some_and(|old| old.gap > -most) {
            let (x, y) = (solid(sa), solid(sb));
            let look = |a: &Pose, b: &Pose| convex::along_axis(&x, a, &y, b, f64::INFINITY, None, None).filter(|x| x.0 > -most);
            if let Some(axis) = look(&before.a, &before.b) {
                let end = convex::along_axis(&x, a, &y, b, f64::INFINITY, None, None);
                let same = end.is_some_and(|end| end.1 == axis.1);
                let (_, axis) = if same { axis } else { last_apart(&before, a, b, sa.inner_radius() + sb.inner_radius(), axis, look) };
                let mut hits = vec![];
                convex::along_axis(&x, a, &y, b, margin, Some(axis), Some(&mut hits));
                if let Some(now) = nearest(&hits).filter(|x| x.gap < -most) {
                    out.truncate(from);
                    out.append(&mut hits);
                    return Sunk::By(-now.gap);
                }
            }
        }
        // Apart, or least deep, on the other side.
        if let Some(first) = first.filter(|old| old.gap > -most && old.n.dot(now.n) < -0.5) {
            out.truncate(from);
            let least = pierced(sa, a, sb, b, first.n, out);
            if least < -most {
                return Sunk::By(-least);
            }
            out.truncate(from);
            out.append(&mut hits);
            return Sunk::Through;
        }
        old = first.map_or(0.0, |x| x.gap);
    }
    let Some(now) = nearest(&out[from..]) else { return Sunk::No };
    let sunk = old.min(0.0) - now.gap;
    // Along a normal along which they overlapped by more than their way before, they cannot have met.
    if along(now.n) < -before.way || sunk <= most {
        out.truncate(from);
        return Sunk::No;
    }
    Sunk::By(sunk)
}

fn box_box(a: &Pose, ha: V3, b: &Pose, hb: V3, given: Option<(usize, bool)>, margin: f64, out: &mut Vec<Hit>) -> f64 {
    let (ra, rb) = (a.q.matrix(), b.q.matrix());
    let mut d = b.p - a.p;
    // Separating axis test: 6 face axes, then 9 edge pairs. In the axes of A and B, everything
    // follows from the center distance `t` and the cosines `c` between the axes.
    let t = ra.c.map(|x| x.dot(d));
    let c = ra.c.map(|x| rb.c.map(|y| x.dot(y)));
    let size = c.map(|r| r.map(f64::abs));
    let (ha3, hb3) = (ha.array(), hb.array());
    let mut face = (f64::NEG_INFINITY, 0usize);
    for i in 0..6 {
        let s = if i < 3 {
            let r = size[i];
            t[i].abs() - ha3[i] - (r[0] * hb3[0] + r[1] * hb3[1] + r[2] * hb3[2])
        } else {
            let j = i - 3;
            let along = t[0] * c[0][j] + t[1] * c[1][j] + t[2] * c[2][j];
            along.abs() - hb3[j] - (size[0][j] * ha3[0] + size[1][j] * ha3[1] + size[2][j] * ha3[2])
        };
        // Small bias keeps the reference face stable between steps.
        if s > face.0 + 1e-6 {
            face = (s, i);
        }
        if s >= margin && given.is_none() {
            return s;
        }
    }
    let mut edge = (f64::NEG_INFINITY, 0usize, 0usize, V3::Z);
    for i in 0..3 {
        let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
        for j in 0..3 {
            // Length of the cross product of the two axes, squared.
            let square = 1.0 - c[i][j] * c[i][j];
            if square < 1e-6 {
                continue;
            }
            let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
            let s = (t[i2] * c[i1][j] - t[i1] * c[i2][j]).abs()
                - (ha3[i1] * size[i2][j] + ha3[i2] * size[i1][j])
                - (hb3[j1] * size[i][j2] + hb3[j2] * size[i][j1]);
            let len = square.sqrt();
            // Only edges that beat the faces count, see below.
            if s > edge.0.max(face.0 + 1e-3) * len {
                edge = (s / len, i, j, V3::Z);
            }
        }
    }
    if edge.0 >= margin && given.is_none() {
        return edge.0;
    }
    if edge.0 > f64::NEG_INFINITY {
        edge.3 = ra.c[edge.1].cross(rb.c[edge.2]).unit_or(V3::Z);
    }
    if let Some((k, side)) = given {
        let n = axis_of(&ra, &rb, k).unwrap_or(V3::Z);
        // From here on, `d` only tells on which side they are.
        let along = n.dot(d) * if side { 1.0 } else { -1.0 };
        d = n * if side { 1.0 } else { -1.0 };
        if k < 6 {
            (face, edge.0) = ((0.0, k), f64::NEG_INFINITY);
        } else {
            edge = (along - reach(&ra, ha, n) - reach(&rb, hb, n), (k - 6) / 3, (k - 6) % 3, n);
            face.0 = f64::NEG_INFINITY;
        }
    }
    // Edge contact must be clearly better, since a face gives a full manifold.
    if edge.0 > face.0 + 1e-3 {
        let (gap, i, j, mut n) = edge;
        if n.dot(d) < 0.0 {
            n = -n;
        }
        let support = |pose: &Pose, r: &M3, h: V3, dir: V3, skip: usize| {
            let mut p = pose.p;
            for k in 0..3 {
                if k != skip {
                    p += r.c[k] * (h.get(k) * r.c[k].dot(dir).signum());
                }
            }
            p
        };
        let pa = support(a, &ra, ha, n, i);
        let pb = support(b, &rb, hb, -n, j);
        // Closest points of two infinite lines.
        let (u, v, w) = (ra.c[i], rb.c[j], pa - pb);
        let uv = u.dot(v);
        let denom = 1.0 - uv * uv;
        let s = (uv * v.dot(w) - u.dot(w)) / denom;
        let t = (v.dot(w) - uv * u.dot(w)) / denom;
        // The nearest points of edges that turned on after they met may be far beyond their ends.
        let on = |x: f64, half: f64| if given.is_some() { x.clamp(-half, half) } else { x };
        let (s, t) = (on(s, ha.get(i)), on(t, hb.get(j)));
        let p = (pa + u * s + pb + v * t) * 0.5;
        out.push(Hit { p, n, gap, feature: 100 + (i * 3 + j) as u32 });
        return 0.0;
    }

    // Face contact: clip the incident face against the reference face.
    let ref_is_a = face.1 < 3;
    let axis = face.1 % 3;
    let (rp, rr, rh, ip, ir, ih) =
        if ref_is_a { (a, ra, ha, b, rb, hb) } else { (b, rb, hb, a, ra, ha) };
    let mut n = rr.c[axis];
    if n.dot(if ref_is_a { d } else { -d }) < 0.0 {
        n = -n;
    }
    let mut inc = 0;
    for k in 1..3 {
        if ir.c[k].dot(n).abs() > ir.c[inc].dot(n).abs() {
            inc = k;
        }
    }
    let sign = -ir.c[inc].dot(n).signum();
    let center = ip.p + ir.c[inc] * (ih.get(inc) * sign);
    let (iu, iv) = ((inc + 1) % 3, (inc + 2) % 3);
    let (eu, ev) = (ir.c[iu] * ih.get(iu), ir.c[iv] * ih.get(iv));
    // Corners of the incident face, each with the edges that meet in it: 0-3 are edges of this
    // face, 4-7 sides of the reference face. The pair names the contact from step to step.
    let at = |p: V3, into: u32, out: u32| Corner { p, into, out };
    let mut poly = [at(V3::ZERO, 0, 0); 12];
    poly[..4].copy_from_slice(&[
        at(center + eu + ev, 3, 0),
        at(center - eu + ev, 0, 1),
        at(center - eu - ev, 1, 2),
        at(center + eu - ev, 2, 3),
    ]);
    let mut count = 4;
    for (e, k) in [(axis + 1) % 3, (axis + 2) % 3].into_iter().enumerate() {
        // Corners this close to a side count as inside. Otherwise the slightest turn of equal
        // boxes would split every corner in two.
        let slack = 1e-4 * rh.get(k);
        for (f, side) in [1.0, -1.0].into_iter().enumerate() {
            let plane_n = rr.c[k] * side;
            let limit = plane_n.dot(rp.p) + rh.get(k);
            let cut = 4 + (2 * e + f) as u32;
            let (old, mut n) = (poly, 0);
            for m in 0..count {
                let (p, q) = (old[m], old[(m + 1) % count]);
                let (dp, dq) = (plane_n.dot(p.p) - limit, plane_n.dot(q.p) - limit);
                let (p_in, q_in) = (dp <= slack, dq <= slack);
                if p_in {
                    poly[n] = p;
                    n += 1;
                }
                if p_in != q_in {
                    let t = (dp / (dp - dq)).clamp(0.0, 1.0);
                    let (into, out) = if p_in { (p.out, cut) } else { (cut, p.out) };
                    poly[n] = at(p.p + (q.p - p.p) * t, into, out);
                    n += 1;
                }
            }
            count = n;
            if count == 0 {
                return 0.0;
            }
        }
    }
    let top = n.dot(rp.p) + rh.get(axis);
    let normal = if ref_is_a { n } else { -n };
    let base = face.1 as u32 * 64;
    for c in &poly[..count] {
        let gap = n.dot(c.p) - top;
        let feature = 200 + base + c.into * 8 + c.out;
        if gap < margin {
            out.push(Hit { p: c.p - n * (0.5 * gap), n: normal, gap, feature });
        }
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Contacts of a capsule from `p` to `q` with a box at the origin.
    fn capsule_from(p: V3, q: V3, r: f64, half: V3) -> Vec<Hit> {
        let d = q - p;
        let (axis, w) = (V3::Z.cross(d), d.norm() + d.z);
        let size = (w * w + axis.dot(axis)).sqrt();
        let a = Pose { p: (p + q) * 0.5, q: Quat { w: w / size, v: axis * (1.0 / size) } };
        let mut hits = vec![];
        capsule_box(&a, r, 0.5 * d.norm(), &Pose { p: V3::ZERO, q: Quat::IDENTITY }, half, 0.005, &mut hits);
        hits
    }

    #[test]
    fn a_long_capsule_touches_near_its_end() {
        // The nearest point lies in the first hundredth of the capsule, yet its end is far away.
        let hits = capsule_from(v3(-0.04, 1.009, 0.0), v3(3.96, 1.009, 0.0), 0.01, v3(0.01, 1.0, 1.0));
        assert!(hits.iter().any(|h| (h.gap + 0.001).abs() < 1e-9), "{} contacts", hits.len());
    }

    #[test]
    fn a_capsule_end_that_only_comes_near_does_not_hide_the_contact() {
        let hits = capsule_from(v3(-0.02, 1.009, 0.0), v3(1.98, 1.009, 0.0), 0.01, v3(0.01, 1.0, 1.0));
        assert!(hits.iter().any(|h| (h.gap + 0.001).abs() < 1e-9), "{} contacts", hits.len());
    }

    #[test]
    fn a_box_holds_a_long_bar_only_where_it_is() {
        let hits = capsule_from(v3(-2.0, 0.0, 0.09), v3(2.0, 0.0, 0.09), 0.02, v3(0.1, 0.1, 0.1));
        assert_eq!(hits.len(), 2);
        for h in hits {
            assert!((h.gap + 0.03).abs() < 1e-9 && (h.p.x.abs() - 0.1).abs() < 1e-9, "{:?}", h.p);
        }
    }

    #[test]
    fn a_capsule_with_hardly_any_slope_touches() {
        let hits = capsule_from(v3(-0.5, 1.0 + 8e-7, 0.0), v3(0.5, 1.0 - 2e-7, 0.0), 0.01, v3(1.0, 1.0, 1.0));
        assert!(!hits.is_empty());
        for h in hits {
            assert!((h.gap + 0.01).abs() < 1e-5 && h.n.y.abs() > 0.999, "gap {}, {:?}", h.gap, h.n);
        }
    }

    #[test]
    fn equal_boxes_keep_four_named_contacts_while_they_turn() {
        let half = v3(0.1, 0.1, 0.1);
        let below = Pose { p: V3::ZERO, q: Quat::IDENTITY };
        let mut names: Option<Vec<u32>> = None;
        for turn in [0.0, 1e-9, -1e-9, 1e-6, -1e-6] {
            let q = Quat { w: 1.0, v: v3(0.0, 0.0, 0.5 * turn) };
            let above = Pose { p: v3(0.0, 0.0, 0.2), q };
            let mut hits = vec![];
            let shape = Shape::Box { half };
            collide(&shape, &below, &shape, &above, 0.01, &mut hits);
            let found: Vec<u32> = hits.iter().map(|h| h.feature).collect();
            assert_eq!(found.len(), 4, "turned by {turn}");
            assert_eq!(*names.get_or_insert(found.clone()), found, "turned by {turn}");
        }
    }

    /// Boxes that hit each other fast while they spin: other edges touch at the end of a step than at its start, and
    /// the hit itself turns them.
    #[test]
    fn fast_boxes_hardly_sink_into_each_other() {
        use crate::{Joint, Model, Sim, Geom, WORLD};
        let mut x = 88172645463325252u64;
        let mut random = |a: f64, b: f64| {
            (x ^= x << 13, x ^= x >> 7, x ^= x << 17);
            a + (b - a) * (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut deep, count) = (0, 1000);
        for _ in 0..count {
            let mut m = Model::new();
            (m.dt, m.gravity) = (0.004, V3::ZERO);
            let halves = [0, 1].map(|_| v3(random(0.03, 0.2), random(0.03, 0.2), random(0.03, 0.2)));
            for half in halves {
                let b = m.body(WORLD, V3::ZERO);
                m.joint(b, Joint::free());
                m.geom(b, Geom::new(Shape::Box { half }, 1.0));
            }
            let mut s = Sim::new(std::sync::Arc::new(m.finalize()));
            for i in 0..2 {
                let q = Quat { w: random(-1.0, 1.0), v: v3(random(-1.0, 1.0), random(-1.0, 1.0), random(-1.0, 1.0)) };
                let p = v3(0.6 * i as f64, random(-0.05, 0.05), random(-0.05, 0.05));
                s.set_free_pose(i, Pose { p, q: q.normalized() });
                (3..6).for_each(|k| s.v[6 * i + k] = random(-8.0, 8.0));
            }
            s.v[6] = -2.0;
            let mut worst = 0.0f64;
            for _ in 0..60 {
                s.step();
                let gaps = separations(&s.pose[1], halves[0], &s.pose[2], halves[1]);
                worst = worst.min(gaps.iter().fold(f64::NEG_INFINITY, |m, x| m.max(x.0.abs() - x.1)));
            }
            deep += (worst < -1e-3) as usize;
        }
        assert!(deep <= 12, "{deep} of {count} by more than 1 mm");
    }

    /// Plates thinner than their way in a step do not get through each other, whatever they are made of.
    #[test]
    fn thin_plates_stop_each_other() {
        use crate::{Geom, Hull, Joint, Model, Sim, WORLD};
        let half = v3(0.1, 0.1, 0.001);
        let hull = Shape::Hull(std::sync::Arc::new(Hull::cuboid(half)));
        for shape in [Shape::Box { half }, hull] {
            for speed in [1.0, 1.26, 4.0, 8.0] {
                let mut m = Model::new();
                (m.dt, m.gravity) = (0.004, V3::ZERO);
                m.geom(WORLD, Geom::new(shape.clone(), 1.0));
                let b = m.body(WORLD, V3::ZERO);
                m.joint(b, Joint::free());
                m.geom(b, Geom::new(shape.clone(), 1.0));
                let mut s = Sim::new(std::sync::Arc::new(m.finalize()));
                s.set_free_pose(0, Pose { p: v3(0.0, 0.0, 0.0022), q: Quat::IDENTITY });
                s.v[2] = -speed;
                (0..50).for_each(|_| s.step());
                assert!((s.pose[1].p.z - 0.002).abs() < 1e-5, "{shape:?} at {speed} m/s: {}", s.pose[1].p.z);
            }
        }
    }
}

#[cfg(test)]
mod path_tests {
    use super::*;
    use std::sync::Arc;

    /// Far from the origin of the world, too.
    #[test]
    fn what_is_apart_far_away_meets_in_time() {
        let x = 2f64.powi(40);
        let path = |x: f64, way: f64| {
            let p = V3::X * x;
            Path { from: 0.0, start: Pose { p, q: Quat::IDENTITY }, center: p, way: V3::X * way, turn: V3::ZERO }
        };
        let (a, b) = (path(x, 0.0), path(x + 1639.0 / 4096.0, -1.0 / 4096.0));
        let s = Shape::Box { half: v3(0.2, 0.2, 0.2) };
        assert!((apart_for(&s, &a, &s, &b, 0.0, V3::X, 1.0) - 0.6).abs() < 1e-9);
    }

    /// Boxes and meshes that turn and fly at random stay apart for as long as `apart_for` says.
    #[test]
    fn what_is_apart_stays_apart_for_that_long() {
        let mut seed = 5u64;
        let mut u = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 11) as f64 / 4503599627370496.0 - 1.0
        };
        let mut v = |size: f64| v3(u(), u(), u()) * size;
        let points: Vec<V3> = (0..40).map(|_| v(1.0).unit_or(V3::X) * 0.1).collect();
        let shapes = [
            Shape::Box { half: v3(0.1, 0.05, 0.02) },
            Shape::Box { half: v3(0.01, 0.2, 0.01) },
            Shape::Hull(Arc::new(crate::hull::Hull::new(&points, 40).unwrap().0)),
        ];
        let (mut checked, mut longest) = (0, 0.0f64);
        for i in 0..6000 {
            let (sa, sb) = (&shapes[i % 3], &shapes[i / 3 % 3]);
            let mut path = |far: f64| {
                let p = v(far);
                Path { from: 0.0, start: Pose { p, q: Quat::from_rotvec(v(3.0)) }, center: p + v(0.1), way: v(0.1), turn: v(1.5) }
            };
            let (a, b) = (path(0.0), path(0.2));
            let t = 0.1 * (i % 7) as f64;
            let (gap, Some(n)) = gap_between(sa, &a.at(t), sb, &b.at(t)) else { continue };
            if gap <= 0.0 {
                continue;
            }
            let free = apart_for(sa, &a, sb, &b, t, n, 1.0 - t);
            assert!(free > 0.0 && free <= 1.0 - t);
            for k in 0..=20 {
                let t = t + free * k as f64 / 20.0;
                let (pa, pb) = (a.at(t), b.at(t));
                let left = n.dot(pb.p - pa.p) - ahead(sa, &pa, n) - ahead(sb, &pb, -n);
                assert!(left > -1e-12, "{left} after {k}/20 of {free}");
            }
            (checked, longest) = (checked + 1, longest.max(free));
        }
        assert!(checked > 1000 && longest > 0.5, "{checked} {longest}");
    }
}
