//! Two loose bodies fly into each other without gravity. Whatever they hit, and however deep they
//! got into each other, their momentum stays and their energy may only fall. (Moving overlapping
//! bodies apart does change the angular momentum a little: their speeds act at other places then.)

use physics::math::*;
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
}

fn shapes() -> Vec<Shape> {
    let mut r = Random(5);
    let stone: Vec<V3> = (0..24).map(|_| r.vector().unit_or(V3::X) * 0.1).collect();
    let can: Vec<V3> = (0..32)
        .map(|i| {
            let a = (i / 2) as f64 * std::f64::consts::PI / 8.0;
            v3(0.09 * a.cos(), 0.09 * a.sin(), if i % 2 == 0 { 0.1 } else { -0.1 })
        })
        .collect();
    vec![
        Shape::Sphere { r: 0.1 },
        Shape::Capsule { r: 0.06, half: 0.1 },
        Shape::Box { half: v3(0.15, 0.1, 0.08) },
        Shape::Box { half: v3(0.15, 0.15, 0.01) },
        Geom::hull(&stone, 64, 1.0).unwrap().shape,
        Geom::hull(&can, 64, 1.0).unwrap().shape,
    ]
}

/// Largest rise of the energy in one step, as a part of the first energy, and the changes of the
/// momentum and the angular momentum.
fn collide(a: &Shape, b: &Shape, apart: f64, r: &mut Random) -> (f64, f64, f64) {
    let mut m = Model::new();
    m.dt = 0.001;
    m.gravity = V3::ZERO;
    for (k, shape) in [a, b].into_iter().enumerate() {
        let body = m.body(WORLD, v3(apart * k as f64, 0.0, 0.0));
        m.joint(body, Joint::free());
        m.geom(body, Geom::new(shape.clone(), 1.0));
    }
    let mut s = Sim::new(Arc::new(m.finalize()));
    let (mut q, mut v) = (s.q.clone(), s.v.clone());
    v[0] = 1.75 + 1.25 * r.next();
    for k in 0..2 {
        let turn = Quat { w: r.next(), v: r.vector() }.normalized();
        q[7 * k + 3..7 * k + 7].copy_from_slice(&[turn.w, turn.v.x, turn.v.y, turn.v.z]);
        (0..3).for_each(|i| v[6 * k + 3 + i] = 3.0 * r.next());
    }
    q[8] += 0.12 * r.next();
    q[9] += 0.12 * r.next();
    (s.q, s.v) = (q, v);
    s.forward();
    let (first, before) = (s.energy(), s.momentum());
    let (mut last, mut rise) = (first, 0.0f64);
    for _ in 0..600 {
        s.step();
        let now = s.energy();
        rise = rise.max((now - last) / first);
        last = now;
    }
    let after = s.momentum();
    (rise, (after.0 - before.0).norm(), (after.1 - before.1).norm())
}

#[test]
fn collisions_make_no_energy() {
    let all = shapes();
    // Flying into each other, then put into each other from the start.
    for (apart, copies) in [(0.6, 60), (0.12, 20)] {
        for (i, a) in all.iter().enumerate() {
            for (j, b) in all.iter().enumerate().skip(i) {
                let mut r = Random(77);
                for k in 0..copies {
                    let (rise, linear, angular) = collide(a, b, apart, &mut r);
                    assert!(rise < 5e-4, "shapes {i} and {j}, {apart} m apart, copy {k}: energy rose by {rise}");
                    assert!(linear < 1e-9, "shapes {i} and {j}, {apart} m apart, copy {k}: momentum changed by {linear}");
                    assert!(angular < 5e-3 || apart < 0.6, "shapes {i} and {j}, copy {k}: angular momentum changed by {angular}");
                }
            }
        }
    }
}
