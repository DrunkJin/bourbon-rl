//! Hulls must touch like the shapes they are made of, and like nothing else.

use physics::collide::{collide, Hit};
use physics::*;
use std::sync::Arc;

struct Random(u64);

impl Random {
    /// From -1 to 1.
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as f64 / (1u64 << 31) as f64 * 2.0 - 1.0
    }
    fn vector(&mut self) -> V3 {
        v3(self.next(), self.next(), self.next())
    }
    fn turn(&mut self) -> Quat {
        let (a, b) = (self.vector(), self.next());
        Quat { w: b, v: a }.normalized()
    }
}

fn corners(h: V3) -> Vec<V3> {
    (0..8)
        .map(|i| {
            let s = |bit: i32| if i & bit != 0 { 1.0 } else { -1.0 };
            v3(h.x * s(1), h.y * s(2), h.z * s(4))
        })
        .collect()
}

fn hits(a: &Shape, pa: &Pose, b: &Shape, pb: &Pose) -> Vec<Hit> {
    let mut out = vec![];
    collide(a, pa, b, pb, 0.01, &mut out);
    out
}

fn deepest(h: &[Hit]) -> Option<Hit> {
    h.iter().copied().min_by(|a, b| a.gap.total_cmp(&b.gap))
}

#[test]
fn the_hull_of_a_box_touches_like_the_box() {
    let mut r = Random(5);
    let half = v3(0.1, 0.15, 0.2);
    let (hull, local) = Hull::new(&corners(half), 64).unwrap();
    assert!(local.p.norm() < 1e-12 && local.q.v.norm() < 1e-12);
    let (hull, solid) = (Shape::Hull(Arc::new(hull)), Shape::Box { half });
    let others = [
        Shape::Plane,
        Shape::Sphere { r: 0.08 },
        Shape::Capsule { r: 0.05, half: 0.12 },
        Shape::Box { half: v3(0.12, 0.1, 0.06) },
    ];
    for other in &others {
        let (mut touching, mut same) = (0, 0);
        for _ in 0..4000 {
            let pose = Pose { p: r.vector() * 0.25, q: r.turn() };
            let place = Pose { p: V3::ZERO, q: r.turn() };
            let (x, y) = (hits(other, &place, &hull, &pose), hits(other, &place, &solid, &pose));
            let (Some(a), Some(b)) = (deepest(&x), deepest(&y)) else {
                // Edges that pass each other are found only by the hull until they overlap.
                assert!(x.iter().chain(&y).all(|h| h.gap > -1.1e-3), "{other:?} {pose:?} {x:?} {y:?}");
                continue;
            };
            touching += 1;
            assert!((a.gap - b.gap).abs() < 1.1e-3, "{other:?} at {pose:?}: {a:?} {b:?}");
            same += ((a.gap - b.gap).abs() < 1e-6 && a.n.dot(b.n) > 1.0 - 1e-6) as usize;
        }
        // Two directions can be equally good.
        assert!(touching > 300 && same as f64 > 0.98 * touching as f64, "{other:?}: {same} of {touching}");
        // And with the shapes swapped, normals turn around.
        let (p, o) = (Pose { p: v3(0.0, 0.0, 0.15), q: r.turn() }, Pose::default());
        if *other != Shape::Plane {
            let (x, y) = (hits(other, &o, &hull, &p), hits(&hull, &p, other, &o));
            assert_eq!(x.len(), y.len());
            assert!(x.iter().zip(&y).all(|(a, b)| (a.n + b.n).norm() < 1e-9 && (a.gap - b.gap).abs() < 1e-9));
        }
    }
}

fn stone(r: &mut Random, n: usize) -> Hull {
    let points: Vec<V3> = (0..n).map(|_| r.vector().unit_or(V3::Z) * 0.1 + r.vector() * 0.03).collect();
    Hull::new(&points, 64).unwrap().0
}

/// The gap between two hulls along a direction.
fn gap_along(n: V3, a: &Hull, pa: &Pose, b: &Hull, pb: &Pose) -> f64 {
    let top = a.points.iter().map(|p| pa.apply(*p).dot(n)).fold(f64::MIN, f64::max);
    b.points.iter().map(|p| pb.apply(*p).dot(n)).fold(f64::MAX, f64::min) - top
}

#[test]
fn no_direction_separates_two_hulls_better() {
    let mut r = Random(11);
    let mut touching = 0;
    for case in 0..1500 {
        let (a, b) = (stone(&mut r, 5 + case % 60), stone(&mut r, 5 + case % 47));
        let pa = Pose { p: V3::ZERO, q: r.turn() };
        let pb = Pose { p: r.vector() * 0.18, q: r.turn() };
        let (sa, sb) = (Shape::Hull(Arc::new(a.clone())), Shape::Hull(Arc::new(b.clone())));
        let found = hits(&sa, &pa, &sb, &pb);
        // Climb from the best of many directions.
        let mut best = (f64::MIN, V3::Z);
        for _ in 0..300 {
            let n = r.vector().unit_or(V3::Z);
            let g = gap_along(n, &a, &pa, &b, &pb);
            if g > best.0 {
                best = (g, n);
            }
        }
        for k in 0..600 {
            let n = (best.1 + r.vector() * 0.3 * 0.985f64.powi(k)).unit_or(V3::Z);
            let g = gap_along(n, &a, &pa, &b, &pb);
            if g > best.0 {
                best = (g, n);
            }
        }
        let Some(h) = deepest(&found) else {
            assert!(best.0 > 0.0, "case {case}: missed a contact, depth {}", best.0);
            continue;
        };
        touching += 1;
        let along = gap_along(h.n, &a, &pa, &b, &pb);
        assert!(along > best.0 - 1.1e-3, "case {case}: {along} along the normal, but {} is possible", best.0);
        // The contacts say the same as the direction they have in common.
        assert!((h.gap - along).abs() < 1e-3, "case {case}: contact {} but {along}", h.gap);
    }
    assert!(touching > 400, "{touching}");
}

#[test]
fn balls_and_capsules_find_the_nearest_point_of_a_hull() {
    let mut r = Random(23);
    for case in 0..800 {
        let h = stone(&mut r, 6 + case % 50);
        let pose = Pose { p: r.vector() * 0.05, q: r.turn() };
        // The distance to a convex solid cannot be less than along any direction.
        let shape = Shape::Hull(Arc::new(h.clone()));
        let c = pose.p + r.vector().unit_or(V3::Z) * (0.14 + 0.04 * r.next());
        let l = pose.inverse_apply(c);
        let outside = |x: V3| h.planes.iter().map(|(n, d)| n.dot(x) - d).fold(f64::MIN, f64::max);
        let radius = 0.1;
        let ball = hits(&Shape::Sphere { r: radius }, &Pose { p: c, q: Quat::IDENTITY }, &shape, &pose);
        if outside(l) > 0.0 && !ball.is_empty() {
            let hit = ball[0];
            let near = pose.inverse_apply(c + hit.n * (hit.gap + radius));
            assert!(outside(near).abs() < 1e-6, "case {case}: {} from the surface", outside(near));
            // The plane through the nearest point has the whole hull behind it.
            let n = pose.q.conj().rotate(-hit.n);
            assert!(h.points.iter().all(|p| n.dot(*p - near) < 1e-6), "case {case}");
        }
        // A capsule is as near as the nearest of many balls on its axis.
        let (half, q) = (0.1, r.turn());
        let d = q.rotate(V3::Z) * half;
        let along = |t: f64| {
            let p = Pose { p: c + d * t, q };
            deepest(&hits(&Shape::Sphere { r: 0.03 }, &p, &shape, &pose)).map_or(1.0, |h| h.gap)
        };
        let want = (-200..=200).map(|i| along(i as f64 / 200.0)).fold(1.0, f64::min);
        let rod = hits(&Shape::Capsule { r: 0.03, half }, &Pose { p: c, q }, &shape, &pose);
        if want > -0.03 && want < 0.009 {
            let got = deepest(&rod).map_or(1.0, |h| h.gap);
            assert!((got - want).abs() < 2e-4, "case {case}: {got} but {want}");
        }
    }
}

fn settle(m: Model, seconds: f64) -> Sim {
    let mut s = Sim::new(Arc::new(m.finalize()));
    for _ in 0..(seconds / s.model.dt) as usize {
        s.step();
    }
    s
}

#[test]
fn a_tower_of_hulls_stands_like_a_tower_of_boxes() {
    let mut m = Model::new();
    m.ground();
    for i in 0..6 {
        let b = m.body(WORLD, v3(0.0, 0.0, 0.1 + 0.2 * i as f64));
        m.joint(b, Joint::free());
        if i % 2 == 0 {
            m.geom(b, Geom::hull(&corners(v3(0.1, 0.1, 0.1)), 64, 1.0).unwrap());
        } else {
            m.geom(b, Geom::new(Shape::Box { half: v3(0.1, 0.1, 0.1) }, 1.0));
        }
    }
    let s = settle(m, 5.0);
    for i in 0..6 {
        let p = s.pose[i + 1].p;
        assert!((p - v3(0.0, 0.0, 0.1 + 0.2 * i as f64)).norm() < 2e-3, "box {i} at {p:?}");
    }
}

#[test]
fn nearly_round_stones_come_to_rest() {
    // Some rocked for ever while a corner next to a higher one was left out of the contacts.
    for seed in 1000..1030 {
        let mut r = Random(seed);
        for case in 0..12 {
            let mut m = Model::new();
            m.ground();
            let b = m.body(WORLD, v3(0.0, 0.0, 0.4));
            m.joint(b, Joint::free());
            m.geom(b, Geom::new(Shape::Hull(Arc::new(stone(&mut r, 8 + 4 * case))), 1.0));
            let speed = settle(m, 10.0).v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(speed < 0.02, "seed {seed}, case {case}: still moving, {speed}");
        }
    }
}

#[test]
fn a_long_plank_lies_still() {
    for half in [v3(0.5, 0.025, 0.01), v3(0.1, 0.025, 0.015), v3(0.3, 0.05, 0.05)] {
        let mut m = Model::new();
        m.dt = 0.004;
        m.ground();
        let b = m.body(WORLD, v3(0.0, 0.0, half.z + 0.02));
        m.joint(b, Joint::free());
        m.geom(b, Geom::hull(&corners(half), 64, 1.0).unwrap());
        let mut s = settle(m, 2.0);
        for _ in 0..250 {
            s.step();
            assert!(s.v.iter().all(|v| v.abs() < 1e-6), "{half:?}: {:?}", s.v);
        }
    }
}

#[test]
fn boxes_come_to_rest_on_uneven_ground() {
    // A wide box touches more nodes of the finer ground than are kept.
    let mut r = Random(5);
    for (cell, high) in [(0.2, 0.03), (0.05, 0.01)] {
        let heights: Vec<f32> = (0..80 * 80).map(|_| (0.5 * high * r.next()) as f32).collect();
        for case in 0..40 {
            let mut m = Model::new();
            let side = -40.0 * cell;
            m.add_terrain(Arc::new(Terrain::new(80, 80, cell, (side, side), heights.clone())));
            let b = m.body(WORLD, v3(r.next(), r.next(), 0.2));
            m.joint(b, Joint::free());
            m.geom(b, Geom::new(Shape::Box { half: v3(0.3, 0.2, 0.1) }, 5.0));
            let speed = settle(m, 8.0).v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(speed < 0.02, "cell {cell}, case {case}: still moving, {speed}");
        }
    }
}

#[test]
fn hulls_come_to_rest_on_the_ground_and_on_terrain() {
    let mut r = Random(31);
    let heights: Vec<f32> = (0..40 * 40).map(|i| 0.03 * ((i % 40) as f32 * 0.9).sin()).collect();
    for flat in [true, false] {
        for case in 0..12 {
            let mut m = Model::new();
            if flat {
                m.ground();
            } else {
                m.add_terrain(Arc::new(Terrain::new(40, 40, 0.1, (-2.0, -2.0), heights.clone())));
            }
            let b = m.body(WORLD, v3(0.0, 0.0, 0.4));
            m.joint(b, Joint::free());
            m.geom(b, Geom::new(Shape::Hull(Arc::new(stone(&mut r, 8 + 4 * case))), 1.0));
            let s = settle(m, 10.0);
            let speed = s.v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let gap = s.contacts.iter().map(|c| c.gap).fold(1.0, f64::min);
            assert!(gap < 0.002 && gap > -3e-3, "flat {flat}, case {case}: gap {gap}");
            assert!(speed < 0.05, "flat {flat}, case {case}: still moving, {speed}");
        }
    }
}
