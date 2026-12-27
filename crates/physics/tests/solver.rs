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

/// Heavy bodies that fall on light ones are hard to solve. Where the solver stops too early, it may not add energy: once
/// this shot light bodies away at 134 m/s.
#[test]
fn heavy_bodies_on_light_ones_gain_no_energy() {
    let mut worst = 0.0f64;
    for seed0 in 0..12u64 {
        let mut seed = seed0 * 77 + 5;
        let mut r = |low: f64, high: f64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            low + (high - low) * (seed >> 11) as f64 / 9007199254740992.0
        };
        let mut m = Model::new();
        m.dt = 0.004;
        m.geom(WORLD, Geom::new(Shape::Plane, 0.0));
        for (x, y) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let half = v3(if x != 0.0 { 0.05 } else { 0.5 }, if y != 0.0 { 0.05 } else { 0.5 }, 3.0);
            m.geom(WORLD, Geom::new(Shape::Box { half }, 0.0).at(v3(x * 0.4, y * 0.4, 3.0)));
        }
        let n = 16;
        for i in 0..n {
            let b = m.body(WORLD, V3::ZERO);
            m.joint(b, Joint::free());
            let shape = match i % 3 {
                0 => Shape::Box { half: v3(r(0.05, 0.1), r(0.05, 0.1), r(0.05, 0.1)) },
                1 => Shape::Sphere { r: r(0.05, 0.09) },
                _ => Shape::Capsule { r: r(0.05, 0.09), half: r(0.05, 0.1) },
            };
            m.geom(b, Geom::new(shape, if i < n / 2 { 0.1 } else { 100.0 }).friction(r(0.3, 1.2)));
        }
        let mut s = Sim::new(Arc::new(m.finalize()));
        for i in 0..n {
            let q = Quat::from_rotvec(v3(r(-2.0, 2.0), r(-2.0, 2.0), r(-2.0, 2.0)));
            s.set_free_pose(i, Pose { p: v3(r(-0.15, 0.15), r(-0.15, 0.15), 0.3 * (i + 1) as f64), q });
        }
        s.forward();
        let mut last = s.energy();
        for _ in 0..400 {
            s.step();
            worst = worst.max(s.energy() - last);
            last = s.energy();
        }
    }
    // All bodies weigh 7,900 N: this lifts them by 1 mm.
    assert!(worst < 8.0, "{worst} J more after one step");
}

/// A heavy sphere on a tower of light ones, which touch at one point each: sweeps alone left it falling almost freely.
#[test]
fn a_heavy_sphere_on_a_tower_of_light_ones_stays() {
    let r = 0.1;
    for n in [17, 25] {
        let mut m = Model::new();
        m.dt = 0.002;
        m.geom(WORLD, Geom::new(Shape::Plane, 0.0));
        for i in 0..n {
            let b = m.body(WORLD, V3::ZERO);
            m.joint(b, Joint::free());
            m.geom(b, Geom::new(Shape::Sphere { r }, if i + 1 == n { 1000.0 } else { 1.0 }));
        }
        let mut s = Sim::new(Arc::new(m.finalize()));
        for i in 0..n {
            s.set_free_pose(i, Pose { p: v3(0.0, 0.0, r * (2 * i + 1) as f64), q: Quat::IDENTITY });
        }
        s.forward();
        for step in 0..50 {
            s.step();
            let fastest = s.v.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            assert!(fastest < 1e-3, "{fastest} m/s in step {step} of {n}");
        }
    }
}

/// What a solve leaves unfinished in one place may not weaken impulses in another: here a joint that is pressed against its
/// stop, while a heavy body changes the direction of a light one. The others only have too many rows for an influence matrix.
#[test]
fn an_unfinished_solve_leaves_others_alone() {
    let mut m = Model::new();
    m.gravity = V3::ZERO;
    let mut parent = WORLD;
    // The joint at its stop comes between the two others.
    for i in [0, 2, 1].into_iter().chain(3..49) {
        let b = m.body(if i == 1 { parent } else { WORLD }, v3(i as f64, 0.0, 0.0));
        let j = Joint::slide(V3::Z);
        m.joint(b, if i < 3 { j.limit(0.0, 10.0) } else { j.friction(1.0) });
        m.geom(b, Geom::new(Shape::Sphere { r: 0.1 }, if i == 1 { 1000.0 } else { 1.0 }));
        if i == 0 {
            parent = b;
        }
    }
    let dt = m.dt;
    let mut s = Sim::new(Arc::new(m.finalize()));
    s.v[0] = -10.0;
    s.forward();
    s.step();
    s.qfrc[0] = -(1001.0 * s.v[0] + 1000.0 * s.v[2]) / dt;
    s.qfrc[2] = -1000.0 * (s.v[0] + s.v[2]) / dt;
    s.qfrc[1] = -200.0;
    s.forward();
    s.step();
    assert!(s.v[1].abs() < 1e-9, "{} m/s through the stop", s.v[1]);
}

/// Free chains with springs, from soft to stiff, that hit the ground while they tumble. One member of a team needs more
/// passes over its energy than others: that must not reach them, not even in the last bit.
#[test]
fn a_team_of_sprung_chains_gives_the_same_bits() {
    let mut most = 0;
    for (n, stiffness) in [3.0, 200.0, 2e4, 1e6].into_iter().enumerate() {
        let mut m = Model::new();
        m.dt = 0.004;
        m.ground();
        for k in 0..2 {
            let mut up = m.body(WORLD, v3(1.5 * k as f64, 0.0, 0.7));
            m.joint(up, Joint::free());
            m.geom(up, Geom::new(Shape::Box { half: v3(0.1, 0.07, 0.05) }, 1.5));
            for i in 0..2 + k {
                up = m.body(up, v3(0.12, 0.0, 0.03));
                let axis = [V3::Y, V3::Z, V3::X][i];
                m.joint(up, Joint::hinge(axis).stiffness(stiffness).damping(0.01 * k as f64));
                m.geom(up, Geom::new(Shape::Capsule { r: 0.03, half: 0.08 }, 0.4));
            }
        }
        let scene = Sim::new(Arc::new(m.finalize()));
        for speed in [2.0, 20.0, 80.0] {
            let mut alone = copies(&scene, 8);
            for (i, s) in alone.iter_mut().enumerate() {
                // One flies without any turn: about its center of mass it has no energy at all.
                s.v.iter_mut().enumerate().for_each(|(d, v)| *v *= if i == 3 && d != 2 { 0.0 } else { speed });
                s.forward();
            }
            let mut together = alone.clone();
            let mut team = Team::new(&scene.model);
            for step in 0..60 {
                for s in &mut alone {
                    (0..5).for_each(|_| s.step());
                    most = most.max(s.contacts.len());
                }
                team.step(&mut together, 5, |_, _| {});
                for (i, (a, b)) in alone.iter().zip(&together).enumerate() {
                    let bits = |x: &[f64]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert!(a.is_finite(), "springs {n} speed {speed} member {i} step {step}");
                    assert_eq!(bits(&a.q), bits(&b.q), "springs {n} speed {speed} member {i} step {step}");
                    assert_eq!(bits(&a.v), bits(&b.v));
                }
            }
        }
    }
    assert!(most > 3, "{most} contacts");
}
