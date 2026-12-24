//! The contact solver: same bits alone and in a team, no divergence, and friction without a
//! preferred direction.

use physics::*;
use std::sync::Arc;

/// Boxes and balls that fall onto each other between four walls.
fn heap(bodies: usize) -> Sim {
    let mut m = Model::new();
    m.dt = 0.004;
    m.ground();
    for (x, y, half) in [
        (0.4, 0.0, v3(0.025, 0.4, 0.4)),
        (-0.4, 0.0, v3(0.025, 0.4, 0.4)),
        (0.0, 0.4, v3(0.4, 0.025, 0.4)),
        (0.0, -0.4, v3(0.4, 0.025, 0.4)),
    ] {
        m.geom(WORLD, Geom::new(Shape::Box { half }, 1.0).at(v3(x, y, 0.4)));
    }
    for i in 0..bodies {
        let turn = 2.4 * i as f64;
        let b = m.body(WORLD, v3(0.15 * turn.cos(), 0.15 * turn.sin(), 0.12 + 0.13 * i as f64));
        m.joint(b, Joint::free());
        let shape = if i % 2 == 0 { Shape::Sphere { r: 0.08 } } else { Shape::Box { half: v3(0.1, 0.075, 0.05) } };
        m.geom(b, Geom::new(shape, 1.0));
    }
    Sim::new(Arc::new(m.finalize()))
}

/// The same scene several times, each with other velocities.
fn copies(scene: &Sim, count: usize) -> Vec<Sim> {
    (0..count)
        .map(|i| {
            let mut s = scene.clone();
            for (k, v) in s.v.iter_mut().enumerate() {
                *v = (((i * 31 + k * 17) % 13) as f64 - 6.0) / 12.0;
            }
            s.forward();
            s
        })
        .collect()
}

#[test]
fn a_team_gives_the_same_bits() {
    // Few contacts, solved on the influence matrix, and many, which are not. Their number changes
    // on the way, and differs between the members. Not all sizes are full groups.
    for (bodies, count) in [(2, 4), (4, 7), (12, 5)] {
        let mut alone = copies(&heap(bodies), count);
        let mut together = alone.clone();
        let mut team = Team::new(&alone[0].model);
        let mut most = 0;
        for _ in 0..30 {
            for s in &mut alone {
                for _ in 0..10 {
                    s.step();
                }
                most = most.max(s.contacts.len());
            }
            team.step(&mut together, 10, |_, _| {});
            for (a, b) in alone.iter().zip(&together) {
                let bits = |x: &[f64]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a.q), bits(&b.q));
                assert_eq!(bits(&a.v), bits(&b.v));
            }
        }
        assert!(if bodies == 12 { most > 16 } else { most > 0 }, "{most} contacts");
    }
}

#[test]
fn heaps_calm_down() {
    for mut s in copies(&heap(20), 6) {
        for _ in 0..1000 {
            s.step();
            let fastest = s.v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(fastest < 100.0, "{fastest}");
        }
        assert!(s.is_finite());
        let energy: f64 = s.energy();
        for _ in 0..250 {
            s.step();
        }
        assert!(s.energy() < energy + 0.05, "{} after {energy}", s.energy());
    }
}

#[test]
fn friction_has_no_preferred_direction() {
    for i in 0..12 {
        let turn = i as f64 * 0.5;
        let mut m = Model::new();
        m.dt = 0.002;
        m.ground();
        let b = m.body(WORLD, v3(0.0, 0.0, 0.05));
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Box { half: v3(0.2, 0.2, 0.05) }, 1.0).friction(0.5));
        let mut s = Sim::new(Arc::new(m.finalize()));
        (s.v[0], s.v[1]) = (turn.cos(), turn.sin());
        s.forward();
        let moving = s.velocity_at(b, v3(0.0, 0.0, 0.05));
        assert!((moving - v3(turn.cos(), turn.sin(), 0.0)).norm() < 1e-12);
        for _ in 0..100 {
            s.step();
        }
        let way = v3(s.q[0], s.q[1], 0.0);
        let across = way.x * turn.sin() - way.y * turn.cos();
        assert!(across.abs() < 1e-4 && way.norm() > 0.05, "{turn}: {across} aside of {}", way.norm());
    }
}

#[test]
fn friction_works_where_a_mechanism_moves_along_one_tangent_only() {
    // A ball on slides along x and z, pressed on the ground by its weight.
    let mut m = Model::new();
    m.dt = 0.01;
    m.gravity = v3(0.0, 0.0, -10.0);
    m.ground();
    let b = m.body(WORLD, v3(0.0, 0.0, 0.1));
    m.joint(b, Joint::slide(V3::X));
    m.joint(b, Joint::slide(V3::Z));
    m.geom(b, Geom::new(Shape::Sphere { r: 0.1 }, 1.0).friction(0.5));
    let mut s = Sim::new(Arc::new(m.finalize()));
    s.v[0] = 1.0;
    s.step();
    let friction = s.contacts[0].friction;
    assert!(friction > 0.1 && (s.v[0] - (1.0 - 0.1 * friction)).abs() < 1e-6, "{}", s.v[0]);
}

#[test]
#[should_panic(expected = "moves nothing on its own")]
fn joints_that_repeat_each_other_are_refused() {
    let mut m = Model::new();
    let b = m.body(WORLD, V3::ZERO);
    m.joint(b, Joint::slide(V3::X));
    m.joint(b, Joint::slide(V3::X));
    m.geom(b, Geom::new(Shape::Sphere { r: 0.1 }, 1.0));
    m.finalize();
}

#[test]
fn a_tower_comes_to_rest() {
    // Closing gaps as small as the solver's errors would keep the boxes moving at 5e-6 m/s.
    let mut m = Model::new();
    m.dt = 0.004;
    m.ground();
    for i in 0..10 {
        let b = m.body(WORLD, v3(0.0, 0.0, 0.1 + 0.2 * i as f64));
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Box { half: v3(0.1, 0.1, 0.1) }, 1.0));
    }
    let mut s = Sim::new(Arc::new(m.finalize()));
    for _ in 0..2000 {
        s.step();
    }
    let mut fastest = 0.0f64;
    for _ in 0..200 {
        s.step();
        fastest = s.v.iter().fold(fastest, |a, v| a.max(v.abs()));
    }
    assert!(fastest < 2e-6, "still moves at {fastest:.1e} m/s");
}
