//! Accuracy of the integrators, against fine-step references and MuJoCo trajectories.

use physics::collide::collide;
use physics::*;
use std::sync::Arc;

/// Free-floating or fixed three-link chain with skew axes: strongly nonlinear.
fn chain(free: bool, dt: f64, integrator: Integrator) -> Sim {
    let mut m = Model::new();
    m.dt = dt;
    m.integrator = integrator;
    let mut parent = WORLD;
    if free {
        parent = m.body(WORLD, v3(0.0, 0.0, 1.0));
        m.joint(parent, Joint::free());
        m.geom(parent, Geom::new(Shape::Box { half: v3(0.2, 0.1, 0.05) }, 2.0).visual_only());
    }
    for axis in [V3::Y, V3::X, V3::Y] {
        let b = m.body(parent, if parent == WORLD { V3::ZERO } else { v3(0.0, 0.0, -0.3) });
        m.joint(b, Joint::hinge(axis));
        let end = v3(0.0, 0.0, -0.3);
        m.geom(b, Geom::capsule_between(V3::ZERO, end, 0.04, 1.0).visual_only());
        parent = b;
    }
    let mut s = Sim::new(Arc::new(m.finalize()));
    let n = s.q.len();
    s.q[n - 3..].copy_from_slice(&[1.2, 0.6, -0.8]);
    let n = s.v.len();
    s.v[n - 3..].copy_from_slice(&[0.5, -1.0, 2.0]);
    s.forward();
    s
}

fn after(mut s: Sim, seconds: f64) -> Vec<f64> {
    for _ in 0..(seconds / s.model.dt).round() as usize {
        s.step();
    }
    s.q.clone()
}

fn worst(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

#[test]
fn integrators_converge_at_their_order() {
    for free in [false, true] {
        let truth = after(chain(free, 1e-4, Integrator::Rk4), 1.0);
        let error = |dt, i| worst(&after(chain(free, dt, i), 1.0), &truth);
        let (e1, e2) = (error(4e-3, Integrator::SemiImplicit), error(2e-3, Integrator::SemiImplicit));
        let (r1, r2) = (error(8e-3, Integrator::Rk4), error(4e-3, Integrator::Rk4));
        println!("free {free}: semi-implicit {e1:.2e} {e2:.2e}, rk4 {r1:.2e} {r2:.2e}");
        assert!((1.6..2.6).contains(&(e1 / e2)), "first order ratio {}", e1 / e2);
        assert!(r1 / r2 > 7.0, "high order ratio {}", r1 / r2);
        assert!(r2 < 1e-3 * e1, "rk4 {r2} vs semi-implicit {e1}");
    }
}

#[test]
fn rk4_keeps_energy_for_ten_seconds() {
    let mut s = chain(false, 2e-3, Integrator::Rk4);
    let e0 = s.energy();
    for _ in 0..5000 {
        s.step();
    }
    assert!((s.energy() - e0).abs() < 1e-4, "drift {}", s.energy() - e0);
}

/// Printed for comparison with other engines: `cargo test accuracy_dump -- --ignored --nocapture`.
#[test]
#[ignore]
fn accuracy_dump() {
    for t in [0.5, 1.0, 2.0] {
        println!("REF {t} {:?}", after(chain(false, 1e-3, Integrator::Rk4), t));
    }
}

/// Free bodies on a plane; gravity along x imitates a slope.
fn on_plane(dt: f64, integrator: Integrator, mu: f64, tilt: f64, bodies: &[(Shape, f64, f64)]) -> Sim {
    let mut m = Model::new();
    (m.dt, m.integrator) = (dt, integrator);
    m.gravity = v3(9.81 * tilt.sin(), 0.0, -9.81 * tilt.cos());
    let ground = m.ground();
    m.geoms[ground].friction = mu;
    for (shape, mass, z) in bodies {
        let b = m.body(WORLD, v3(0.0, 0.0, *z));
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(shape.clone(), *mass).friction(mu));
    }
    Sim::new(Arc::new(m.finalize()))
}

#[test]
fn rk4_slides_and_rolls_exactly_under_constant_force() {
    let tilt = 20f64.to_radians();
    let cube = Shape::Box { half: v3(0.1, 0.1, 0.1) };
    let ball = Shape::Sphere { r: 0.1 };
    let slide = 9.81 * (tilt.sin() - 0.2 * tilt.cos());
    let roll = 5.0 / 7.0 * 9.81 * tilt.sin();
    for (shape, mu, a) in [(cube, 0.2, slide), (ball, 0.8, roll)] {
        let mut s = on_plane(0.004, Integrator::Rk4, mu, tilt, &[(shape, 1.0, 0.1)]);
        for _ in 0..500 {
            s.step();
        }
        let want = 0.5 * a * 4.0;
        assert!((s.pose[1].p.x - want).abs() < 1e-8 * want, "{} vs {want}", s.pose[1].p.x);
    }
}

#[test]
fn stacks_and_heavy_loads_stand_at_large_steps() {
    let cube = Shape::Box { half: v3(0.1, 0.1, 0.1) };
    let tower: Vec<_> = (0..10).map(|i| (cube.clone(), 1.0, 0.1 + 0.2 * i as f64)).collect();
    let heavy = vec![(cube.clone(), 1.0, 0.1), (cube, 100.0, 0.3)];
    for bodies in [tower, heavy] {
        for integrator in [Integrator::SemiImplicit, Integrator::Rk4] {
            let mut s = on_plane(0.008, integrator, 0.8, 0.0, &bodies);
            for _ in 0..1250 {
                s.step();
            }
            for (pose, b) in s.pose[1..].iter().zip(&bodies) {
                let off = (pose.p - v3(0.0, 0.0, b.2)).norm();
                assert!(off < 1e-3, "{integrator:?}: a box moved {off} m");
            }
        }
    }
}

#[test]
fn separate_objects_do_not_depend_on_joint_order() {
    // Two sliders whose coordinates interleave with each other through a shared parent order.
    let build = |interleaved: bool| {
        let mut m = Model::new();
        m.ground();
        let ball = Geom::new(Shape::Sphere { r: 0.1 }, 1.0);
        let (a, b) = (m.body(WORLD, v3(0.0, 0.0, 0.5)), m.body(WORLD, v3(2.0, 0.0, 0.5)));
        let (c, d) = if interleaved {
            (m.body(a, v3(0.3, 0.0, 0.0)), m.body(b, v3(0.3, 0.0, 0.0)))
        } else {
            (m.body(b, v3(0.3, 0.0, 0.0)), m.body(a, v3(0.3, 0.0, 0.0)))
        };
        for body in [a, b] {
            m.joint(body, Joint::free());
            m.geom(body, ball.clone());
        }
        for body in [a.max(b) + 1, a.max(b) + 2] {
            m.joint(body, Joint::hinge(V3::Y).limit(-1.0, 1.0));
            m.geom(body, ball.clone());
        }
        let mut s = Sim::new(Arc::new(m.finalize()));
        s.v[3] = 1.0;
        for _ in 0..400 {
            s.step();
        }
        let (x, y) = if interleaved { (c, d) } else { (d, c) };
        [s.pose[a].p, s.pose[b].p, s.pose[x].p, s.pose[y].p]
    };
    for (p, q) in build(true).into_iter().zip(build(false)) {
        assert!((p - q).norm() < 1e-6, "{p:?} vs {q:?}");
    }
}

/// A spinning body without forces keeps its energy and its momentum, and its center of mass moves straight on.
#[test]
fn a_free_body_keeps_what_it_has() {
    for (offset, spin) in [(V3::ZERO, v3(3.0, 2.0, 5.0)), (v3(0.3, 0.0, 0.1), v3(30.0, -20.0, 50.0))] {
        let mut m = Model::new();
        (m.dt, m.gravity) = (0.004, V3::ZERO);
        let b = m.body(WORLD, V3::ZERO);
        m.joint(b, Joint::free());
        let mut plank = Geom::new(Shape::Box { half: v3(0.025, 0.05, 0.2) }, 1.0);
        plank.local = Pose { p: offset, q: Quat::axis_angle(V3::Y, 0.4) };
        m.geom(b, plank);
        // A welded part belongs to it.
        let part = m.body(b, v3(0.1, 0.1, 0.0));
        m.geom(part, Geom::new(Shape::Sphere { r: 0.05 }, 0.5));
        let mut s = Sim::new(Arc::new(m.finalize()));
        // Slowly on, since sums about the origin lose digits far away.
        let v = v3(0.01, 0.005, -0.0025) - spin.cross(s.model.spins[0].com);
        s.v[..3].copy_from_slice(&v.array());
        s.v[3..].copy_from_slice(&spin.array());
        s.forward();
        let (energy, (p, l)) = (s.energy(), s.momentum());
        for _ in 0..15_000 {
            s.step();
        }
        let (p1, l1) = s.momentum();
        assert!((s.energy() / energy - 1.0).abs() < 1e-10, "{} after {energy}", s.energy());
        assert!((p1 - p).norm() < 1e-10 && (l1 - l).norm() < 1e-10 * l.norm(), "{l1:?} after {l:?}");
    }
}

/// Thin bodies, and spins far beyond what a time step resolves.
#[test]
fn no_spin_gains_energy() {
    let mut worst = 0.0f64;
    for moments in [v3(1.0, 2.0, 2.9), v3(1.0, 100.0, 100.999), v3(1.0, 1e6, 1e6 + 0.999), v3(1.0, 1.0, 1.0), v3(2.0, 1.0, 1.0)] {
        for (i, speed) in [0.1, 10.0, 200.0, 299.0, 399.75, 500.0, 3000.0, 1e5, 1e8].into_iter().enumerate() {
            for k in 0..40 {
                let a = 0.001 * (1.7f64).powi(k % 20) / (1.7f64).powi(6);
                let axis = v3(a, 1.0, if k < 20 { 0.0 } else { a * 3.0 }).unit_or(V3::X);
                let mut m = Model::new();
                (m.dt, m.gravity) = (0.004, V3::ZERO);
                let b = m.body(WORLD, V3::ZERO);
                m.joint(b, Joint::free());
                m.set_mass(b, 1.0, V3::ZERO, M3::diag(moments));
                let mut s = Sim::new(Arc::new(m.finalize()));
                s.v[3..].copy_from_slice(&(axis * speed).array());
                s.forward();
                let (energy, l) = (s.energy(), s.momentum().1);
                for _ in 0..5 {
                    s.step();
                }
                let change = (s.energy() / energy - 1.0).abs();
                worst = worst.max(change);
                assert!(change < 1e-9, "{moments:?} {speed} {i} {k}: {change}");
                // Up to some 10,000 rad/s the momentum stays as well.
                assert!(speed > 1e4 || (s.momentum().1 - l).norm() < 1e-9 * l.norm(), "{moments:?} {speed} {k}");
            }
        }
    }
    println!("largest change of energy {worst:.1e}");
}

/// Two states with the same rotation, one of them with a quaternion of another length.
#[test]
fn the_length_of_a_quaternion_does_not_matter() {
    let end = |scale: f64| {
        let mut m = Model::new();
        (m.dt, m.gravity) = (0.004, V3::ZERO);
        let b = m.body(WORLD, V3::ZERO);
        m.joint(b, Joint::free());
        m.set_mass(b, 1.0, V3::ZERO, M3::diag(v3(1.0, 2.0, 2.5)));
        let mut s = Sim::new(Arc::new(m.finalize()));
        s.q[3..].copy_from_slice(&[0.8 * scale, 0.6 * scale, 0.0, 0.0]);
        s.v[3..].copy_from_slice(&[1.0, 2.0, 3.0]);
        s.step();
        s.v.clone()
    };
    assert!(worst(&end(1.0), &end(2.0)) < 1e-14);
}

/// A springy plate in a narrow slot has no room to bounce as fast as it should. It must not gain energy from that.
#[test]
fn a_plate_in_a_slot_gains_no_energy() {
    let half = v3(0.15, 0.06, 0.01);
    let mut m = Model::new();
    (m.dt, m.gravity) = (0.004, V3::ZERO);
    for z in [-0.05, 0.079] {
        m.geom(WORLD, Geom::new(Shape::Box { half: v3(1.0, 1.0, 0.05) }, 0.0).at(V3::Z * z).friction(0.0));
    }
    let b = m.body(WORLD, V3::ZERO);
    m.joint(b, Joint::free());
    m.geom(b, Geom::new(Shape::Box { half }, 1.0).friction(0.0).bounce(1.0));
    let mut s = Sim::new(Arc::new(m.finalize()));
    let mut x = 88172645463325252u64;
    let mut random = |to: f64| {
        (x ^= x << 13, x ^= x >> 7, x ^= x << 17);
        to * ((x >> 10) as f64 / (1u64 << 53) as f64 - 1.0)
    };
    for _ in 0..2000 {
        s.reset();
        let q = Quat::from_rotvec(v3(random(0.02), random(0.02), 0.0));
        let up = q.matrix().c.map(|x| x.z.abs());
        let z = up[0] * half.x + up[1] * half.y + up[2] * half.z + 0.0002;
        s.set_free_pose(0, Pose { p: V3::Z * z, q });
        let spin = v3(random(1.0), random(1.0), random(1.0)).unit_or(V3::X) * 10.0;
        s.v.copy_from_slice(&[0.0, 0.0, -1.5, spin.x, spin.y, spin.z]);
        s.forward();
        let before = s.energy();
        s.step();
        assert!(s.energy() < 1.02 * before, "{} after {before}", s.energy());
    }
}

/// Thin plates made of meshes stop each other, also at an angle.
#[test]
fn thin_mesh_plates_stop_each_other() {
    let shape = Shape::Hull(Arc::new(Hull::cuboid(v3(0.1, 0.1, 0.001))));
    for speed in [2.0, 8.0, 16.0, 30.0] {
        for k in 0..40 {
            let mut m = Model::new();
            (m.dt, m.gravity) = (0.004, V3::ZERO);
            m.geom(WORLD, Geom::new(shape.clone(), 1.0));
            let b = m.body(WORLD, V3::ZERO);
            m.joint(b, Joint::free());
            m.geom(b, Geom::new(shape.clone(), 1.0));
            let mut s = Sim::new(Arc::new(m.finalize()));
            let p = v3(0.0, 0.0, 0.05 + 0.003 * k as f64);
            s.set_free_pose(0, Pose { p, q: Quat::axis_angle(V3::X, 0.2) });
            s.v[2] = -speed;
            for _ in 0..50 {
                s.step();
                assert!(s.pose[1].p.z > -0.002, "{speed} m/s, start {k}: {}", s.pose[1].p.z);
            }
        }
    }
}

/// Bodies in a line above each other, falling without gravity: half sizes or radii (m), heights, and speeds.
fn line(world: &[(Shape, f64)], bodies: &[(Shape, f64, f64)], bounce: f64) -> Sim {
    let mut m = Model::new();
    (m.dt, m.gravity) = (0.004, V3::ZERO);
    for (shape, z) in world {
        m.geom(WORLD, Geom::new(shape.clone(), 0.0).at(V3::Z * *z).friction(0.0));
    }
    for (shape, ..) in bodies {
        let b = m.body(WORLD, V3::ZERO);
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(shape.clone(), 1.0).friction(0.0).bounce(bounce));
    }
    let mut s = Sim::new(Arc::new(m.finalize()));
    for (i, (_, z, speed)) in bodies.iter().enumerate() {
        s.set_free_pose(i, Pose { p: V3::Z * *z, q: Quat::IDENTITY });
        s.v[6 * i + 2] = *speed;
    }
    s
}

/// A resting box that a fast one hits may reach the ground within the same step.
#[test]
fn a_body_that_is_hit_does_not_sink_into_the_next() {
    let cube = Shape::Box { half: v3(0.05, 0.05, 0.05) };
    let slab = Shape::Box { half: v3(1.0, 1.0, 0.05) };
    for ground in [(Shape::Plane, 0.0), (slab, -0.05)] {
        for speed in [0.0, -1.5] {
            let mut s = line(&[ground.clone()], &[(cube.clone(), 0.063, speed), (cube.clone(), 0.163, -10.0)], 0.0);
            for _ in 0..5 {
                s.step();
                assert!(s.pose[1].p.z > 0.0499 && s.pose[2].p.z - s.pose[1].p.z > 0.0999, "{:?}", s.pose);
            }
        }
    }
}

/// The order in which shapes are added does not matter for how far ahead the ground is seen.
#[test]
fn the_ground_may_come_last() {
    let run = |last: bool| {
        let mut m = Model::new();
        (m.dt, m.gravity) = (0.004, V3::ZERO);
        let ground = Geom::new(Shape::Plane, 0.0);
        if !last {
            m.geom(WORLD, ground.clone());
        }
        let b = m.body(WORLD, V3::ZERO);
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Sphere { r: 0.05 }, 1.0));
        if last {
            m.geom(WORLD, ground);
        }
        let mut s = Sim::new(Arc::new(m.finalize()));
        s.set_free_pose(0, Pose { p: V3::Z * 0.065, q: Quat::IDENTITY });
        s.v[2] = -10.0;
        s.step();
        (s.pose[1].p.z, s.v[2])
    };
    assert_eq!(run(true), run(false));
    assert!(run(true).0 > 0.0499);
}

/// Three balls that hit the ground and each other at once: each wants to leave the next as fast as it came, which would
/// add up to more energy than there was. Another ball far away bounces as it should.
#[test]
fn bounces_in_a_chain_gain_no_energy() {
    let ball = |i: usize, speed: f64| (Shape::Sphere { r: 0.05 }, 0.05 + 0.1 * i as f64, speed);
    let mut s = line(&[(Shape::Plane, 0.0)], &[ball(0, -0.4), ball(1, -2.0), ball(2, -0.4), ball(9, 0.0)], 1.0);
    s.set_free_pose(3, Pose { p: v3(1.0, 0.0, 0.05), q: Quat::IDENTITY });
    s.v[18 + 2] = -2.0;
    s.forward();
    let before = s.energy();
    s.step();
    assert!((s.energy() / before - 1.0).abs() < 1e-6, "{} after {before}", s.energy());
    assert!((s.v[20] - 2.0).abs() < 1e-6 && s.v[14] > 1.0, "{:?}", s.v);
}

/// Thin rods that tumble and hit each other. The momentum of a turned rod with the same angular velocity is another one:
/// that can make the energy many times as large in one step.
#[test]
fn hits_of_tumbling_rods_keep_momentum_and_gain_no_energy() {
    let half = v3(0.15, 0.004, 0.004);
    let mut m = Model::new();
    (m.dt, m.gravity) = (0.004, V3::ZERO);
    for _ in 0..2 {
        let b = m.body(WORLD, V3::ZERO);
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Box { half }, 1.0).friction(0.0));
    }
    let mut s = Sim::new(Arc::new(m.finalize()));
    let mut x = 88172645463325252u64;
    let mut random = |to: f64| {
        (x ^= x << 13, x ^= x >> 7, x ^= x << 17);
        to * ((x >> 10) as f64 / (1u64 << 53) as f64 - 1.0)
    };
    let mut hits = 0;
    for _ in 0..5000 {
        s.reset();
        for i in 0..2 {
            let q = Quat { w: random(1.0), v: v3(random(1.0), random(1.0), random(1.0)) }.normalized();
            s.set_free_pose(i, Pose { p: v3(random(0.03), random(0.03), 0.02 * i as f64), q });
            for k in 0..3 {
                (s.v[6 * i + k], s.v[6 * i + 3 + k]) = (random(5.0), random(60.0));
            }
        }
        s.forward();
        let (energy, (p, l)) = (s.energy(), s.momentum());
        s.step();
        hits += s.contacts.iter().any(|c| c.impulse[0] > 0.0) as usize;
        // Overlaps at the start are pushed apart, which moves the centers of mass and so the momentum about the origin.
        if s.contacts.iter().all(|c| c.gap > 0.0) {
            let (p1, l1) = s.momentum();
            assert!(s.energy() < 1.02 * energy, "{} after {energy}", s.energy());
            assert!((p1 - p).norm() < 1e-9 * p.norm() && (l1 - l).norm() < 1e-9, "{l1:?} after {l:?}");
        }
    }
    assert!(hits > 500, "{hits}");
}

/// Free bodies without weight at a time step of 4 ms: shape, bounce, position, velocity, and angular velocity.
fn flying(ground: bool, still: &[(Shape, V3)], bodies: &[(Shape, f64, V3, V3, V3)], integrator: Integrator) -> Sim {
    let mut m = Model::new();
    (m.dt, m.gravity, m.integrator) = (0.004, V3::ZERO, integrator);
    if ground {
        m.ground();
    }
    for (shape, at) in still {
        m.geom(WORLD, Geom::new(shape.clone(), 0.0).at(*at).friction(0.0));
    }
    for (shape, bounce, at, ..) in bodies {
        let b = m.body(WORLD, *at);
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(shape.clone(), 1.0).friction(0.0).bounce(*bounce));
    }
    // Nothing touches this one. It moves only if told to.
    m.body(WORLD, V3::X * 50.0);
    let mut s = Sim::new(Arc::new(m.finalize()));
    for (i, &(.., v, w)) in bodies.iter().enumerate() {
        s.v[6 * i..6 * i + 6].copy_from_slice(&[v.x, v.y, v.z, w.x, w.y, w.z]);
    }
    s
}

const BALL: Shape = Shape::Sphere { r: 0.05 };
const PLATE: Shape = Shape::Box { half: V3 { x: 0.1, y: 0.1, z: 0.002 } };

/// Bodies that start only now to be fast, with either integrator, or while something else moves by itself.
#[test]
fn fast_bodies_do_not_need_company_to_be_seen() {
    for integrator in [Integrator::SemiImplicit, Integrator::Rk4] {
        for glide in [false, true] {
            for (shape, half) in [(BALL, 0.05), (PLATE, 0.002)] {
                for speed in [10.0, 160.0] {
                    let body = (shape.clone(), 0.0, V3::Z * (half + 0.013), V3::Z * -speed, V3::ZERO);
                    let mut s = if let Shape::Sphere { .. } = shape {
                        flying(true, &[], &[body], integrator)
                    } else {
                        let mut body = body;
                        body.2.z += half;
                        flying(false, &[(PLATE, V3::ZERO)], &[body], integrator)
                    };
                    if glide {
                        s.glide(2, V3::X * 0.01, V3::ZERO);
                    }
                    s.step();
                    let least = if let Shape::Sphere { .. } = shape { half } else { 2.0 * half };
                    assert!(s.pose[1].p.z > least - 1e-4, "{integrator:?} {glide} {shape:?} {speed}: {}", s.pose[1].p.z);
                }
            }
        }
    }
}

/// A ball that rises from the ground at 8 m/s is hit from above, and falls as fast as it rose.
#[test]
fn a_body_that_turns_back_meets_the_ground() {
    let ball = |z: f64, v: f64| (BALL, 1.0, V3::Z * z, V3::Z * v, V3::ZERO);
    for up in [7.9, 8.0, 10.0] {
        let mut s = flying(true, &[], &[ball(0.065, up), ball(0.165, -8.0)], Integrator::SemiImplicit);
        s.step();
        assert!(s.pose[1].p.z > 0.05 - 1e-4, "{up}: {}", s.pose[1].p.z);
    }
}

/// What moves by itself gives energy only to those that it touches.
#[test]
fn a_base_that_moves_far_away_gives_no_energy() {
    let ball = |i: usize, v: f64| (BALL, 1.0, V3::Z * (0.05 + 0.1 * i as f64), V3::Z * v, V3::ZERO);
    let mut s = flying(true, &[], &[ball(0, -0.4), ball(1, -2.0), ball(2, -0.4)], Integrator::SemiImplicit);
    s.forward();
    let before = s.energy();
    s.glide(4, V3::X * 0.01, V3::ZERO);
    s.step();
    assert!((s.energy() / before - 1.0).abs() < 1e-6, "{} after {before}", s.energy());
}

/// Two bodies pass beside each other: one has left before the other comes down to it.
#[test]
fn bodies_that_pass_beside_each_other_do_not_touch() {
    let half = v3(0.05, 0.05, 0.005);
    let body = (Shape::Box { half }, 0.0, v3(0.099, 0.0, 0.019), v3(5.0, 0.0, -5.0), V3::ZERO);
    let mut s = flying(false, &[(Shape::Box { half }, V3::ZERO)], &[body], Integrator::SemiImplicit);
    s.step();
    assert_eq!(&s.v[..6], &[5.0, 0.0, -5.0, 0.0, 0.0, 0.0]);
}

/// Copies that step together see the same contacts as one that steps alone, also when they fly fast.
#[test]
fn fast_bodies_step_the_same_together() {
    let edge = Shape::Hull(Arc::new(Hull::cuboid(v3(0.05, 0.05, 0.002))));
    let ball = flying(true, &[], &[(BALL, 0.7, V3::Z * 0.085, v3(5.0, 0.0, -5.0), v3(0.0, -300.0, 0.0))], Integrator::SemiImplicit);
    let plate = flying(false, &[(edge.clone(), V3::ZERO)], &[(edge, 0.0, v3(0.04, 0.0, 0.05), v3(6.0, 0.0, -8.0), V3::ZERO)], Integrator::SemiImplicit);
    for mut alone in [ball, plate] {
        let mut together = vec![alone.clone(); WIDTH];
        (0..3).for_each(|_| alone.step());
        Team::new(&alone.model).step(&mut together, 3, |_, _| {});
        for s in &together {
            assert_eq!((&s.q[..], &s.v[..]), (&alone.q[..], &alone.v[..]));
        }
    }
}

/// How deep two equal boxes are in each other (m).
fn depth(a: Pose, b: Pose, half: V3) -> f64 {
    let (u, v, d) = (a.q.matrix().c, b.q.matrix().c, b.p - a.p);
    let reach = |axes: [V3; 3], n: V3| (0..3).map(|k| axes[k].dot(n).abs() * half.get(k)).sum::<f64>();
    let axes = u.into_iter().chain(v).chain(u.into_iter().flat_map(|x| v.map(|y| x.cross(y)))).filter(|n| n.norm() > 1e-6);
    axes.map(|n| (reach(u, n) + reach(v, n) - d.dot(n).abs()) / n.norm()).fold(f64::INFINITY, f64::min)
}

/// Bodies that rush at each other and turn meet along the last direction that parted them, not along the one in which they
/// overlap least when the step is over.
#[test]
fn bodies_that_rush_at_each_other_stop_where_they_met() {
    for half in [v3(0.07, 0.05, 0.025), v3(0.1, 0.06, 0.002)] {
        for shape in [Shape::Box { half }, Shape::Hull(Arc::new(Hull::cuboid(half)))] {
            let body = (shape.clone(), 0.0, V3::ZERO, V3::ZERO, V3::ZERO);
            let mut s = flying(false, &[], &[body.clone(), body], Integrator::SemiImplicit);
            let mut seed = 7u64;
            let mut random = |size: f64| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 11) as f64 / 2f64.powi(52) - 1.0) * size
            };
            let mut deep = 0;
            for _ in 0..1000 {
                s.reset();
                let mut z = 0.0;
                for (i, side) in [1.0, -1.0].into_iter().enumerate() {
                    let q = Quat::from_rotvec(v3(random(0.2), random(0.2), random(1.0)));
                    let c = q.matrix().c;
                    let up = c[0].z.abs() * half.x + c[1].z.abs() * half.y + c[2].z.abs() * half.z;
                    s.set_free_pose(i, Pose { p: v3(random(0.8 * half.x), random(0.8 * half.y), z + up), q });
                    z += 2.0 * up + 0.0002;
                    let v = [random(6.0), random(6.0), side * (7.0 + random(5.0)), random(60.0), random(60.0), random(60.0)];
                    s.v[6 * i..6 * i + 6].copy_from_slice(&v);
                }
                s.step();
                deep += (depth(s.pose[1], s.pose[2], half) > 0.01) as usize;
            }
            assert!(deep <= 10, "{shape:?}: {deep} of 1000 are more than 10 mm deep");
        }
    }
}

/// Boxes whose middles come together in the step, and long ones whose nearest edges end up parallel.
#[test]
fn boxes_meet_from_the_side_where_they_were() {
    let half = v3(0.01, 0.01, 0.01);
    for shape in [Shape::Box { half }, Shape::Hull(Arc::new(Hull::cuboid(half)))] {
        for (from, to) in [(-0.04, 0.0), (0.04, 0.0), (-0.04, 1e-9), (0.04, -1e-9), (-0.02, 0.0)] {
            let body = (shape.clone(), 0.0, V3::X * from, V3::X * ((to - from) / 0.004), V3::ZERO);
            let mut s = flying(false, &[(shape.clone(), V3::ZERO)], &[body], Integrator::SemiImplicit);
            s.step();
            assert!((s.q[0] - 0.02f64.copysign(from)).abs() < 1e-6, "{shape:?} from {from} to {to}: {}", s.q[0]);
        }
    }
    let long = Shape::Box { half: v3(0.15, 0.01, 0.01) };
    let turn = v3(0.0, 0.2, 0.2);
    for share in [0.98, 0.999, 1.0, 1.001] {
        let at = v3(0.0, 0.021, 0.021);
        let body = (long.clone(), 0.0, at, at * -250.0, turn * (-250.0 * share));
        let mut s = flying(false, &[(long.clone(), V3::ZERO)], &[body], Integrator::SemiImplicit);
        s.set_free_pose(0, Pose { p: at, q: Quat::from_rotvec(turn) });
        s.forward();
        let before = s.energy();
        s.step();
        let deep = 0.02 - s.q[1].abs().max(s.q[2].abs());
        assert!(s.is_finite() && s.energy() <= before && deep < 1e-3, "{share}: {} J of {before}, {deep} m deep", s.energy());
    }
}

/// A slider would leave its support behind, but a wall stops it: the support must hold it still.
#[test]
fn what_a_wall_stops_does_not_fall_through_its_support() {
    let cube = Shape::Box { half: v3(0.005, 0.005, 0.005) };
    let wall = Shape::Box { half: v3(0.005, 0.05, 0.05) };
    for gap in [0.000101, 0.0005, 0.002] {
        let body = (cube.clone(), 0.0, V3::Z * (0.01 + gap), v3(10.0, 0.0, -0.75), V3::ZERO);
        let mut s = flying(false, &[(cube.clone(), V3::ZERO), (wall.clone(), V3::X * 0.01)], &[body], Integrator::SemiImplicit);
        s.step();
        assert!(s.q[0].abs() < 1e-6 && s.q[2] > 0.01 - 1e-6, "{gap}: at {:?}", &s.q[..3]);
    }
}

/// A moving base gives no more energy than the work it does: none if it only stands near, all of a bounce if it hits.
#[test]
fn a_moving_base_gives_the_work_that_it_does() {
    let ball = |x: f64, v: f64| (BALL, 1.0, V3::X * x, V3::X * v, V3::ZERO);
    // Three balls in a row that hit each other, and a fourth ball on the base just beside the last one.
    let run = |glide: V3, balls: &[(Shape, f64, V3, V3, V3)], at: V3| {
        let mut m = (*flying(false, &[(BALL, V3::X * -0.1)], balls, Integrator::SemiImplicit).model).clone();
        let base = m.body(WORLD, at);
        m.geom(base, Geom::new(BALL, 0.0).friction(0.0).bounce(1.0));
        let mut s = Sim::new(Arc::new(m.finalize()));
        for (i, b) in balls.iter().enumerate() {
            s.v[6 * i] = b.3.x;
        }
        s.glide(base, glide, V3::ZERO);
        s.forward();
        let before = s.energy();
        s.step();
        (before, s)
    };
    for glide in [V3::ZERO, V3::X * 1.0] {
        let (before, s) = run(glide, &[ball(0.0, -0.4), ball(0.1, -2.0), ball(0.2, -0.4)], V3::X * 0.305);
        assert!(s.energy() < before * (1.0 + 1e-6), "{glide:?}: {} J of {before}", s.energy());
    }
    let (_, s) = run(V3::X * -1.0, &[ball(0.0 + 0.2, 0.0)], V3::X * 0.3);
    assert!((s.v[0] + 2.0).abs() < 1e-6, "a ball hit at 1 m/s leaves at {}", s.v[0]);
}

/// A strong drive may take a joint to its limit within one step from rest.
#[test]
fn rk4_stops_at_joint_limits() {
    let mut m = Model::new();
    (m.dt, m.gravity, m.integrator) = (0.004, V3::ZERO, Integrator::Rk4);
    let slider = m.body(WORLD, V3::ZERO);
    let j = m.joint(slider, Joint::slide(V3::X).limit(-1.0, 0.002));
    m.actuator(j, Drive::Force { gear: 1.0 }, 1000.0);
    m.geom(slider, Geom::new(BALL, 1.0));
    let mut s = Sim::new(Arc::new(m.finalize()));
    s.ctrl[0] = 1000.0;
    for _ in 0..5 {
        s.step();
        assert!(s.q[0] < 0.002 + 1e-6, "{}", s.q[0]);
    }
    assert!(s.time > 0.019 && s.q[0] > 0.0019);
}

/// Boxes that would end the step only just in each other bounce in this step, not in the next one.
#[test]
fn no_bounce_comes_a_step_late() {
    let cube = Shape::Box { half: v3(0.05, 0.05, 0.05) };
    for gap in [0.0078, 0.00791, 0.00795, 0.007999] {
        let body = (cube.clone(), 1.0, V3::Z * (0.1 + gap), V3::Z * -2.0, V3::ZERO);
        let mut s = flying(false, &[(cube.clone(), V3::ZERO)], &[body], Integrator::SemiImplicit);
        s.step();
        assert!((s.v[2] - 2.0).abs() < 1e-6, "{gap}: leaves at {}", s.v[2]);
    }
}

/// A cube that comes down on the edge of another one just before it would have left it, and one that just misses it.
#[test]
fn hits_at_an_edge_count_and_misses_do_not() {
    let half = v3(0.05, 0.05, 0.05);
    for shape in [Shape::Box { half }, Shape::Hull(Arc::new(Hull::cuboid(half)))] {
        // It comes down to the other one after this part of the step, and leaves it that much later.
        for (down, later) in [(0.99375, 0.0042), (0.5, 0.002), (0.9, 0.05), (0.99375, -0.0042), (0.5, -0.05)] {
            let v = v3(5.0, 0.0, -2.0);
            let at = v3(0.1 - v.x * 0.004 * (down + later), 0.0, 0.1 - v.z * 0.004 * down);
            let mut s = flying(false, &[(shape.clone(), V3::ZERO)], &[(shape.clone(), 1.0, at, v, V3::ZERO)], Integrator::SemiImplicit);
            s.step();
            assert_eq!(s.v[2] > -1.0, later > 0.0, "{shape:?}: down after {down}, out {later} later, {} m/s", s.v[2]);
        }
    }
}

/// The same for a cube that rolls, whose lowest edge comes down later than it does at first.
#[test]
fn rolling_cubes_hit_edges() {
    let half = v3(0.05, 0.05, 0.05);
    let turn: f64 = 0.04;
    for shape in [Shape::Box { half }, Shape::Hull(Arc::new(Hull::cuboid(half)))] {
        for (i, j) in (3..=20).flat_map(|i| (2..i).map(move |j| (i, j))) {
            let (down, out) = (1.0 - i as f64 * 0.001, 1.0 - (i - j) as f64 * 0.001);
            let reach = 0.05 * ((turn * down).cos() + (turn * down).sin());
            let at = v3(0.09, 0.0, 0.05 + reach + 0.004 * down);
            let mut s = flying(false, &[(shape.clone(), V3::ZERO)], &[(shape.clone(), 1.0, at, v3(2.5 / out, 0.0, -1.0), V3::X * (turn / 0.004))], Integrator::SemiImplicit);
            s.step();
            s.step();
            assert!(s.v[2] > -0.99, "{shape:?}: down after {down}, out after {out}, {} m/s", s.v[2]);
        }
    }
}

/// A cube that rolls fast past the edge of another one, and meets it only in the middle of the step.
#[test]
fn rolling_cubes_hit_in_the_middle_of_a_step() {
    let half = v3(0.05, 0.05, 0.05);
    for shape in [Shape::Box { half }, Shape::Hull(Arc::new(Hull::cuboid(half)))] {
        // Beside the middle by so much, and past the edge after this part of the step.
        for (side, out) in [(0.004, 0.37), (0.058, 0.58), (0.004, 0.61)] {
            let at = v3(0.1 - 0.02 * out, -side, 0.104);
            let mut s = flying(false, &[(shape.clone(), V3::ZERO)], &[(shape.clone(), 1.0, at, v3(5.0, 0.0, -3.0), V3::X * 60.0)], Integrator::SemiImplicit);
            s.step();
            s.step();
            assert!(s.v[2] > -2.0, "{shape:?}: {side} m beside, out after {out}, {} m/s", s.v[2]);
        }
        // It rolls over the face of a wide box, and only its lowest edge reaches into that.
        let table = Shape::Box { half: v3(0.2, 0.4, 0.05) };
        let (peak, deep) = (0.55, 5e-5);
        let mut s = flying(false, &[(table, V3::ZERO)], &[(shape.clone(), 1.0, V3::Z * (0.05 + 0.05 * 2f64.sqrt() - deep), V3::ZERO, V3::X * 60.0)], Integrator::SemiImplicit);
        let q = Quat::from_rotvec(V3::X * (std::f64::consts::FRAC_PI_4 - 0.24 * peak));
        s.set_free_pose(0, Pose { p: s.pose[1].p, q });
        s.v[3] = 60.0;
        s.forward();
        s.step();
        s.step();
        assert!(s.v[2] > 0.1, "{shape:?}: {} m/s", s.v[2]);
    }
}

/// A cube far from the middle of a base that turns, and glides back so that the cube ends where it started: it goes
/// along an arc, and hits on the way.
#[test]
fn arcs_of_moving_bases_hit() {
    let half = v3(0.02, 0.02, 0.02);
    for shape in [Shape::Box { half }, Shape::Hull(Arc::new(Hull::cuboid(half)))] {
        let mut m = Model::new();
        (m.dt, m.gravity) = (0.004, V3::ZERO);
        let base = m.body(WORLD, V3::ZERO);
        let arm = V3::Z * 0.6;
        m.geom(base, Geom::new(shape.clone(), 1.0).at(arm).bounce(1.0).friction(0.0));
        let b = m.body(WORLD, v3(0.0302, 0.0, 0.643));
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(shape.clone(), 1.0).bounce(1.0).friction(0.0));
        let mut s = Sim::new(Arc::new(m.finalize()));
        let back = arm - Quat::from_rotvec(V3::X * 0.24).rotate(arm);
        s.glide(base, back * 250.0, V3::X * 60.0);
        s.v[0] = 5.0;
        s.step();
        s.step();
        assert!(s.v[2] > 0.5, "{shape:?}: {} m/s", s.v[2]);
    }
}

/// Prisms of many corners that are not quite even, and almost parallel: the sides are almost level with each other.
#[test]
fn uneven_meshes_do_not_miss_each_other() {
    let mut seed = 98263u64;
    let mut u = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 11) as f64 / 4503599627370496.0 - 1.0
    };
    let mut random = || v3(u(), u(), u());
    let points: Vec<V3> = (0..64)
        .map(|i| {
            let (x, y) = (std::f64::consts::TAU * (i / 2) as f64 / 32.0).sin_cos();
            v3(x, y, (i % 2) as f64 * 2.0 - 1.0) * 0.1 + random() * 4e-6
        })
        .collect();
    let hull = Hull::new(&points, 64).unwrap().0;
    let shape = Shape::Hull(Arc::new(hull.clone()));
    let mut missed = 0;
    for _ in 0..20000 {
        let a = Quat::from_rotvec(random() * 2.0);
        let b = a * Quat::from_rotvec(random() * 0.0009);
        // Each of them has a corner at the same place, and the second one goes on a quarter of the way into the first one.
        let far = |q: Quat, n: V3| hull.points.iter().map(|p| q.rotate(*p)).max_by(|x, y| x.dot(n).total_cmp(&y.dot(n))).unwrap();
        let n = random().unit_or(V3::X);
        let at = (far(a, n) - far(b, -n)) * 0.75;
        let mut hits = vec![];
        collide(&shape, &Pose { p: V3::ZERO, q: a }, &shape, &Pose { p: at, q: b }, 0.0, &mut hits);
        missed += hits.iter().all(|h| h.gap >= 0.0) as usize;
    }
    assert_eq!(missed, 0);
}

/// The edge of a cube that rolls over a plate passes it by a hair.
#[test]
fn edges_that_pass_closely_do_not_bounce() {
    let (half, plate) = (0.05, v3(0.2, 0.4, 0.05));
    for hull in [false, true] {
        let shape = |half: V3| if hull { Shape::Hull(Arc::new(Hull::cuboid(half))) } else { Shape::Box { half } };
        let mut m = Model::new();
        (m.gravity, m.dt) = (V3::ZERO, 0.004);
        let cube = m.body(WORLD, V3::ZERO);
        m.joint(cube, Joint::free());
        m.geom(cube, Geom::new(shape(v3(half, half, half)), 1.0).bounce(1.0).friction(0.0));
        m.geom(WORLD, Geom::new(shape(plate), 1.0).bounce(1.0).friction(0.0));
        let mut s = Sim::new(Arc::new(m.finalize()));
        for w in [30.0, 60.0] {
            for k in 30..70 {
                for apart in [1e-6, 1e-5, 1e-4] {
                    // The edge is lowest after the part k / 100 of the step.
                    let before = w * 0.004 * k as f64 * 0.01;
                    let early = std::f64::consts::FRAC_PI_4 - before;
                    // What starts a step within 0.1 mm counts as touching.
                    if apart + half * 2f64.sqrt() * (1.0 - before.cos()) < 1.1e-4 {
                        continue;
                    }
                    s.reset();
                    s.set_free_pose(0, Pose { p: V3::Z * (plate.z + half * 2f64.sqrt() + apart), q: Quat::from_rotvec(V3::X * early) });
                    s.v[3] = w;
                    s.forward();
                    s.step();
                    s.step();
                    assert!(s.v[2].abs() < 1e-9, "hull {hull}, {w} rad/s, {k}, {apart} m apart: {} m/s", s.v[2]);
                }
            }
        }
    }
}

/// A plate that tumbles, and a cube that turns nearly a whole time in a step, dip 0.01 to 0.02 mm into the ground on the way.
/// Taking their turns as even from the start to the end of the step would miss it.
#[test]
fn tumbling_bodies_hit_on_the_way() {
    let q = Quat { w: 0.8292428839130198, v: v3(0.3864654701615367, -0.37769113756769235, 0.14265372219210717) };
    let tumbles = (v3(0.1, 0.025, 0.005), q, v3(52.89804494277145, -80.48209036871455, -91.39131963516222), 0.097653981446427);
    let turns = (v3(0.05, 0.05, 0.05), Quat::from_rotvec(V3::X * 0.6), V3::X * 1500.0, 0.070690521928826);
    for (half, q, w, z) in [tumbles, turns] {
        let mut m = Model::new();
        (m.gravity, m.dt) = (V3::ZERO, 0.004);
        let b = m.body(WORLD, V3::ZERO);
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Box { half }, 1.0).friction(0.0).bounce(1.0));
        m.geom(WORLD, Geom::new(Shape::Box { half: v3(1.0, 1.0, 0.05) }, 0.0).at(-V3::Z * 0.05).friction(0.0).bounce(1.0));
        let mut s = Sim::new(Arc::new(m.finalize()));
        s.set_free_pose(0, Pose { p: V3::Z * z, q });
        s.v[3..].copy_from_slice(&w.array());
        s.forward();
        s.step();
        assert!(s.v[2] > 1.0, "{half:?}: {} m/s", s.v[2]);
    }
}

/// Rods of 8 mm that rush at each other at 14 to 24 m/s stop each other, whichever way they turn, and never gain energy, even
/// where a hit makes them turn about themselves more than once in a step.
#[test]
fn rods_do_not_go_through_each_other() {
    let h = v3(0.15, 0.004, 0.004);
    let mut m = Model::new();
    (m.gravity, m.dt) = (V3::ZERO, 0.004);
    for _ in 0..2 {
        let b = m.body(WORLD, V3::ZERO);
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Box { half: h }, 1.0).friction(0.0));
    }
    let mut s = Sim::new(Arc::new(m.finalize()));
    let mut seed = 32u64;
    let mut u = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 11) as f64 / 4503599627370496.0 - 1.0
    };
    let energy = |s: &Sim| -> f64 {
        let part = |i: usize| {
            let (u, w) = (v3(s.v[6 * i], s.v[6 * i + 1], s.v[6 * i + 2]), v3(s.v[6 * i + 3], s.v[6 * i + 4], s.v[6 * i + 5]));
            let w = s.pose[i + 1].q.conj().rotate(w);
            let spin = w.x * w.x * (h.y * h.y + h.z * h.z) + w.y * w.y * (h.x * h.x + h.z * h.z) + w.z * w.z * (h.x * h.x + h.y * h.y);
            u.dot(u) + spin / 3.0
        };
        part(0) + part(1)
    };
    // On which side of the first rod is the second one, where they cross?
    let side = |s: &Sim, t: f64, from: &[Pose; 2]| {
        let at = [0, 1].map(|i| {
            let (a, b) = (from[i], s.pose[i + 1]);
            let q = if a.q.w * b.q.w + a.q.v.dot(b.q.v) < 0.0 { Quat { w: -b.q.w, v: -b.q.v } } else { b.q };
            let q = Quat { w: a.q.w + (q.w - a.q.w) * t, v: a.q.v + (q.v - a.q.v) * t }.normalized();
            (a.p + (b.p - a.p) * t, q.rotate(V3::X))
        });
        let (d, x) = (at[1].0 - at[0].0, at[0].1.cross(at[1].1));
        let (a, b) = (d.cross(at[1].1).dot(x) / x.dot(x), d.cross(at[0].1).dot(x) / x.dot(x));
        if x.dot(x) > 1e-3 && a.abs() < h.x && b.abs() < h.x { d.dot(x) } else { 0.0 }
    };
    let (mut through, count) = (0, 2000);
    for _ in 0..count {
        s.reset();
        let mut z = 0.0;
        for i in 0..2 {
            let q = Quat::from_rotvec(v3(u() * 0.2, u() * 0.2, u()));
            let c = q.matrix().c;
            let high = c[0].z.abs() * h.x + c[1].z.abs() * h.y + c[2].z.abs() * h.z;
            z += high;
            s.set_free_pose(i, Pose { p: v3(u() * h.x * 0.8, u() * h.y * 0.8, z), q });
            z += high + 0.0002;
            let up = if i == 0 { 1.0 } else { -1.0 };
            let v = [u() * 6.0, u() * 6.0, up * (7.0 + u() * 5.0), u() * 60.0, u() * 60.0, u() * 60.0];
            s.v[6 * i..6 * i + 6].copy_from_slice(&v);
        }
        s.forward();
        let (mut last, mut went, mut had) = (0.0, false, energy(&s));
        for _ in 0..10 {
            let from = [s.pose[1], s.pose[2]];
            s.step();
            let has = energy(&s);
            assert!(has < had * (1.0 + 1e-9), "energy {had} -> {has}");
            had = has;
            for k in 1..=40 {
                let now = side(&s, k as f64 / 40.0, &from);
                went |= now * last < 0.0;
                last = now;
            }
        }
        through += went as i32;
    }
    assert!(through <= count / 100, "{through} of {count} went through each other");
}

/// Bodies that stop where they meet must go on afterwards, and may not gather speed from gravity while they do not fall.
/// These two rods once stood still for good, without touching each other.
#[test]
fn what_stopped_goes_on() {
    let mut m = Model::new();
    (m.gravity, m.dt) = (V3::Z * -9.81, 0.004);
    for _ in 0..2 {
        let b = m.body(WORLD, V3::ZERO);
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Box { half: v3(0.15, 0.004, 0.004) }, 1.0).friction(0.0));
    }
    let mut s = Sim::new(Arc::new(m.finalize()));
    s.q.copy_from_slice(&[
        0.06895121205608233, -0.002154523372769156, 0.02483960957320181, 0.9285169698435112, -0.07604209723130902,
        0.010178600579588453, -0.3632770736662718, -0.06255345415199196, 0.007899332154999205, 0.04889195811542362,
        0.9931900953430512, 0.014277614218994051, 0.04858517155436273, -0.1049240932756029,
    ]);
    s.v.copy_from_slice(&[
        2.7681690439089004, -3.0581122397417304, 7.522536155711869, 8.431974251357962, 34.68928656288655, -40.21819521463179,
        -0.959968677323543, 5.405917865709012, -3.8187231302821782, 23.1532522101493, -22.520554634768466, 21.769525702781415,
    ]);
    s.forward();
    let energy = |s: &Sim| -> f64 { s.energy() };
    let (start, center) = (energy(&s), |s: &Sim| (s.pose[1].p + s.pose[2].p) * 0.5);
    let (from, v) = (center(&s), v3(s.v[0] + s.v[6], s.v[1] + s.v[7], 0.0) * 0.5);
    for _ in 0..100 {
        s.step();
        assert!(energy(&s) < start * 1.001);
    }
    // Without outer forces along the ground their center moves on evenly, but for the time they lost.
    let way = center(&s) - from;
    assert!(way.x > 0.9 * v.x * 0.4 && way.y > 0.9 * v.y * 0.4, "{way:?}");
}

/// A row of slabs that flies behind two rods which stop each other: each slab has to stop before the next one, however long
/// the row is.
#[test]
fn a_row_of_bodies_stops_one_after_the_other() {
    let (slabs, rod) = (5, v3(0.15, 0.004, 0.004));
    let mut m = Model::new();
    (m.gravity, m.dt) = (V3::ZERO, 0.004);
    for i in 0..slabs + 2 {
        let b = m.body(WORLD, V3::ZERO);
        m.joint(b, Joint::free());
        let half = if i < slabs { v3(0.22, 0.22, 0.01) } else { rod };
        m.geom(b, Geom::new(Shape::Box { half }, 1.0).friction(0.0));
    }
    let mut s = Sim::new(Arc::new(m.finalize()));
    let mut seed = 32u64;
    let mut r = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 11) as f64 / 4503599627370496.0 - 1.0
    };
    let mut worst = 0.0f64;
    for _ in 0..200 {
        s.reset();
        // The last one of the row comes first.
        for i in 0..slabs {
            s.set_free_pose(i, Pose { p: V3::Z * (-0.025 * (slabs - i) as f64), q: Quat::IDENTITY });
            s.v[6 * i + 2] = 15.0;
        }
        let mut z = 0.0;
        for (i, up) in [(slabs, 1.0), (slabs + 1, -1.0)] {
            let q = Quat::from_rotvec(v3(r() * 0.2, r() * 0.2, r()));
            let c = q.matrix().c;
            let high = c[0].z.abs() * rod.x + c[1].z.abs() * rod.y + c[2].z.abs() * rod.z;
            z += high;
            s.set_free_pose(i, Pose { p: v3(r() * rod.x * 0.8, r() * rod.y * 0.8, z), q });
            z += high + 0.0002;
            let v = [r() * 6.0, r() * 6.0, up * (7.0 + r() * 5.0) + 15.0, r() * 60.0, r() * 60.0, r() * 60.0];
            s.v[6 * i..6 * i + 6].copy_from_slice(&v);
        }
        s.forward();
        s.step();
        for i in 1..slabs {
            let (a, b) = (s.pose[i], s.pose[i + 1]);
            if a.q.rotate(V3::Z).z > 0.9999 && b.q.rotate(V3::Z).z > 0.9999 {
                worst = worst.max(0.02 - (b.p.z - a.p.z));
            }
        }
    }
    assert!(worst < 5e-3, "overlap {worst}");
}

/// Impulses use the spin after the flight as long as it hardly changes: an uneven body that rolls keeps rolling.
#[test]
fn uneven_bodies_keep_rolling() {
    let run = |steps: usize| {
        let mut m = Model::new();
        m.dt = 0.128 / steps as f64;
        m.geom(WORLD, Geom::new(Shape::Plane, 0.0));
        let b = m.body(WORLD, V3::ZERO);
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Sphere { r: 0.1 }, 1.0));
        m.set_mass(b, 1.0, V3::ZERO, M3::diag(v3(0.003, 0.005, 0.006)));
        let mut s = Sim::new(Arc::new(m.finalize()));
        s.set_free_pose(0, Pose { p: V3::Z * 0.1, q: Quat::from_rotvec(V3::X * 0.25) });
        let w = v3(2.0, 3.0, 5.0);
        let u = w.cross(V3::Z * 0.1);
        s.v.copy_from_slice(&[u.x, u.y, u.z, w.x, w.y, w.z]);
        (0..steps).for_each(|_| s.step());
        v3(s.v[3], s.v[4], s.v[5])
    };
    let off = (run(128) - run(16384)).norm();
    assert!(off < 1e-3, "{off}");
}

/// Nothing of a moving base is left after a reset, neither for one that steps alone nor for a team.
#[test]
fn a_reset_forgets_moving_bases() {
    let mut m = Model::new();
    let base = m.body(WORLD, V3::Z * 0.1);
    let slider = m.body(base, V3::Z * 0.01);
    m.joint(slider, Joint::slide(V3::Z));
    m.geom(slider, Geom::new(Shape::Box { half: v3(0.1, 0.1, 0.1) }, 1.0));
    m.ground();
    let fresh = Sim::new(Arc::new(m.finalize()));
    let mut used = fresh.clone();
    used.glide(base, V3::X * 10.0, V3::ZERO);
    used.step();
    used.reset();
    let mut together = vec![used.clone(); WIDTH];
    let mut alone = fresh;
    (0..3).for_each(|_| alone.step());
    (0..3).for_each(|_| used.step());
    Team::new(&alone.model).step(&mut together, 3, |_, _| {});
    for s in together.iter().chain([&used]) {
        assert_eq!((&s.q[..], &s.v[..]), (&alone.q[..], &alone.v[..]));
    }
}

/// A hit is the same for those who move along: against a still plate, and against one that moves by itself.
#[test]
fn hits_on_moving_bases_are_like_those_on_still_ones() {
    let half = v3(0.1, 0.06, 0.002);
    for shape in [Shape::Box { half }, Shape::Hull(Arc::new(Hull::cuboid(half)))] {
        let run = |at: V3, turn: V3, v: V3, w: V3, along: V3| {
            let mut m = Model::new();
            (m.dt, m.gravity) = (0.004, V3::ZERO);
            let base = m.body(WORLD, V3::ZERO);
            m.geom(base, Geom::new(shape.clone(), 0.0).friction(0.4).bounce(0.3));
            let b = m.body(WORLD, V3::Z);
            m.joint(b, Joint::free());
            m.geom(b, Geom::new(shape.clone(), 1.0).friction(0.4).bounce(0.3));
            let mut s = Sim::new(Arc::new(m.finalize()));
            s.set_free_pose(0, Pose { p: at, q: Quat::from_rotvec(turn) });
            let v = v + along;
            s.v.copy_from_slice(&[v.x, v.y, v.z, w.x, w.y, w.z]);
            s.glide(base, along, V3::ZERO);
            let mut hit = false;
            for _ in 0..4 {
                s.step();
                hit |= !s.contacts.is_empty();
            }
            (v3(s.q[0], s.q[1], s.q[2]) - s.pose[base].p, hit)
        };
        let mut seed = 5u64;
        let mut random = |size: f64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 11) as f64 / 2f64.powi(52) - 1.0) * size
        };
        let mut other = 0;
        for _ in 0..200 {
            let at = v3(random(half.x), random(half.y), 0.029 + random(0.015));
            let turn = v3(random(0.3), random(0.3), random(1.0));
            let (v, w) = (v3(random(4.0), random(4.0), random(5.0) - 7.0), v3(random(40.0), random(40.0), random(40.0)));
            let (still, moving) = (run(at, turn, v, w, V3::ZERO), run(at, turn, v, w, v3(random(5.0), random(5.0), random(5.0))));
            assert_eq!(still.1, moving.1);
            other += ((still.0 - moving.0).norm() > 1e-6) as usize;
        }
        // Hits at the edge between two solutions may take either.
        assert!(other <= 10, "{shape:?}: {other} of 200 differ");
    }
}

/// Balls and capsules that go further in a step than a wall is thick stop at it.
#[test]
fn balls_and_capsules_do_not_go_through_thin_walls() {
    let wall = Shape::Box { half: v3(0.01, 1.0, 1.0) };
    for shape in [BALL, Shape::Capsule { r: 0.03, half: 0.1 }] {
        for speed in [3.0, 10.0, 30.0] {
            for k in 0..60 {
                let (at, turn) = (v3(-0.3 - 0.002 * k as f64, 0.0, 0.0), 0.05 * k as f64);
                let mut s = flying(false, &[(wall.clone(), V3::ZERO)], &[(shape.clone(), 0.0, at, V3::X * speed, V3::ZERO)], Integrator::SemiImplicit);
                s.set_free_pose(0, Pose { p: at, q: Quat::axis_angle(V3::Y, turn) });
                for _ in 0..60 {
                    s.step();
                    // How far the shape reaches towards the wall.
                    let reach = match shape {
                        Shape::Capsule { r, half } => r + half * s.pose[1].q.rotate(V3::Z).x.abs(),
                        _ => 0.05,
                    };
                    let deep = s.pose[1].p.x + reach + 0.01;
                    assert!(deep < 0.003, "{shape:?} at {speed} m/s, start {k}: {deep}");
                }
            }
        }
    }
}

/// Two that fly at each other meet, and never change sides.
#[test]
fn fast_balls_and_capsules_meet() {
    let capsule = Shape::Capsule { r: 0.03, half: 0.1 };
    let cube = Shape::Box { half: v3(0.05, 0.05, 0.05) };
    for (a, b) in [(BALL, BALL), (BALL, capsule.clone()), (BALL, cube.clone()), (capsule.clone(), capsule.clone()), (capsule, cube)] {
        for speed in [5.0, 15.0] {
            for k in 0..60 {
                let at = 0.2 + 0.001 * k as f64;
                let bodies = [(a.clone(), 0.0, V3::X * -at, V3::X * speed, V3::ZERO), (b.clone(), 0.0, V3::X * at, V3::X * -speed, V3::ZERO)];
                let mut s = flying(false, &[], &bodies, Integrator::SemiImplicit);
                let (p, _) = s.momentum();
                for _ in 0..40 {
                    s.step();
                    let mut hits = vec![];
                    collide(&a, &s.pose[1], &b, &s.pose[2], 0.0, &mut hits);
                    let deep = hits.iter().fold(0.0f64, |deep, h| deep.max(-h.gap));
                    assert!(deep < 0.002, "{a:?} and {b:?} at {speed} m/s, start {k}: {deep}");
                    assert!(s.pose[1].p.x < s.pose[2].p.x, "{a:?} and {b:?} at {speed} m/s, start {k}");
                }
                assert!((s.momentum().0 - p).norm() < 1e-9);
            }
        }
    }
}

/// Balls that graze each other in the middle of a step hit as well, and those that miss by a hair do not.
#[test]
fn fast_balls_graze_each_other() {
    for speed in [10.0, 30.0] {
        let mut missed = 0;
        for k in 0..400 {
            for (off, touch) in [(0.0002 * (k % 100) as f64 + 0.079, true), (0.1005, false)] {
                let at = v3(0.1 + 0.0021 * k as f64, off, 0.0);
                let bodies = [(BALL, 0.0, V3::ZERO, V3::X * speed, V3::ZERO), (BALL, 0.0, at, V3::X * -speed, V3::ZERO)];
                let mut s = flying(false, &[], &bodies, Integrator::SemiImplicit);
                for _ in 0..40 {
                    s.step();
                }
                let pushed = s.v[1].abs() > 1e-9;
                assert!(touch || !pushed, "{speed} m/s, start {k}: pushed from afar");
                missed += (touch && !pushed) as usize;
            }
        }
        assert!(missed <= 2, "{speed} m/s: {missed} of 400 went through each other");
    }
}

/// Balls do not go through a thin plate or a rod on an arm that swings at them, also close to the ground. Where nothing
/// is lost, energy and the angular momentum about the joint stay.
#[test]
fn fast_balls_do_not_go_through_arms() {
    let rod = Shape::Capsule { r: 0.02, half: 0.25 };
    let plate = Shape::Box { half: v3(0.005, 0.08, 0.25) };
    for (shape, thick) in [(rod, 0.02), (plate, 0.005)] {
        for swing in [0.0, 10.0, 30.0] {
            for speed in [3.0, 10.0, 40.0] {
                for k in 0..50 {
                    let mut m = Model::new();
                    (m.dt, m.gravity) = (0.004, V3::ZERO);
                    m.ground();
                    let arm = m.body(WORLD, V3::Z * 0.6);
                    m.joint(arm, Joint::hinge(V3::Y));
                    m.geom(arm, Geom::new(shape.clone(), 0.9).at(V3::Z * -0.25).friction(0.0));
                    let ball = m.body(WORLD, V3::ZERO);
                    m.joint(ball, Joint::free());
                    m.geom(ball, Geom::new(BALL, 0.145).friction(0.0).bounce(1.0));
                    let mut s = Sim::new(Arc::new(m.finalize()));
                    // The plate hangs down: a positive turn takes it to -x.
                    let time = 0.004 * (6.0 + k as f64 / 50.0);
                    (s.q[0], s.v[0]) = (swing * time, -swing);
                    s.q[1..4].copy_from_slice(&[speed * time + 0.05 + thick, 0.0, 0.25]);
                    s.v[1] = -speed;
                    // The joint holds the arm: only the momentum about it stays.
                    let sums = |s: &mut Sim| {
                        s.forward();
                        let (p, l) = s.momentum();
                        (s.energy(), (l - (V3::Z * 0.6).cross(p)).y)
                    };
                    let before = sums(&mut s);
                    for _ in 0..12 {
                        s.step();
                    }
                    let after = sums(&mut s);
                    let name = format!("swing {swing}, ball {speed} m/s, start {k}");
                    assert!(s.v[1] > -0.999 * speed, "{name}: went through");
                    assert!((after.0 / before.0 - 1.0).abs() < 1e-3, "{name}: energy {before:?} to {after:?}");
                    assert!((after.1 - before.1).abs() < 1e-3 * (0.145 * speed + before.1.abs()), "{name}: {before:?} to {after:?}");
                }
            }
        }
    }
}

/// Chains of three rods that swing or tumble freely keep most of their energy, also where they turn far in a step, and
/// those that float their momentum.
#[test]
fn fast_chains_keep_their_energy() {
    for floating in [false, true] {
        for (dt, speed) in [(0.004, 10.0), (0.004, 30.0), (0.01, 10.0), (0.01, 30.0), (0.01, 100.0)] {
            for k in 0..8 {
                let mut m = Model::new();
                (m.dt, m.gravity) = (dt, V3::ZERO);
                let mut up = m.body(WORLD, V3::ZERO);
                m.joint(up, if floating { Joint::free() } else { Joint::hinge(V3::Y) });
                for i in 0..3 {
                    m.geom(up, Geom::new(Shape::Capsule { r: 0.03, half: 0.15 }, 1.0).at(V3::Z * -0.15));
                    if i < 2 {
                        up = m.body(up, V3::Z * -0.3);
                        m.joint(up, Joint::hinge(if i == 0 { V3::X } else { V3::Y }));
                    }
                }
                let mut s = Sim::new(Arc::new(m.finalize()));
                for (d, v) in s.v.iter_mut().enumerate() {
                    *v = speed * ((3 * d + 7 * k + 1) as f64).sin();
                }
                s.forward();
                let (energy, (p, _)) = (s.energy(), s.momentum());
                for _ in 0..(1.0 / dt) as usize {
                    s.step();
                }
                let name = format!("floating {floating}, {} ms, {speed} rad/s, start {k}", 1e3 * dt);
                let ratio = s.energy() / energy;
                assert!((0.7..1.3).contains(&ratio), "{name}: energy changes to {ratio:.3} of it");
                if floating {
                    let (p1, _) = s.momentum();
                    assert!((p1 - p).norm() < 0.05 * p.norm() + 1e-9, "{name}: momentum {p:?} to {p1:?}");
                }
            }
        }
    }
}

/// Eight rods, the last a hundred times as heavy as the first, turn too far in a step for any way to follow them. Their
/// velocities have another energy in another pose: once up to 10,000 times as much.
#[test]
fn chains_too_fast_to_follow_keep_their_energy() {
    for (dt, speed) in [(0.004, 30.0), (0.01, 10.0), (0.01, 30.0)] {
        for k in 0..8 {
            let mut m = Model::new();
            (m.dt, m.gravity) = (dt, V3::ZERO);
            let mut up = WORLD;
            for i in 0..8 {
                up = m.body(up, V3::Z * if i == 0 { 2.0 } else { -0.3 });
                m.joint(up, Joint::hinge([V3::Y, V3::Z, V3::X][i % 3]));
                m.geom(up, Geom::new(Shape::Capsule { r: 0.03, half: 0.15 }, 0.1 * 100f64.powf(i as f64 / 7.0)).at(v3(0.045, 0.0, -0.15)));
            }
            let mut s = Sim::new(Arc::new(m.finalize()));
            for d in 0..8 {
                (s.q[d], s.v[d]) = (((5 * d + 3 * k) as f64).sin(), speed * ((3 * d + 7 * k + 1) as f64).sin());
            }
            s.forward();
            let energy = s.energy();
            for _ in 0..(1.0 / dt) as usize {
                s.step();
            }
            let ratio = s.energy() / energy;
            assert!((0.7..1.3).contains(&ratio), "{} ms, {speed} rad/s, start {k}: energy changes to {ratio:.3} of it", 1e3 * dt);
        }
    }
}

/// A ball that falls from any height bounces to the square of its restitution times that height, whenever within a step it
/// touches. What bounces without loss keeps its energy for long, also most boxes that turn: once they had 1.2 times as much.
#[test]
fn bounces_rise_as_high_as_they_should() {
    for dt in [0.002, 0.005, 0.01] {
        let mut boxes = vec![];
        for k in 0..16 {
            let drop = |shape: Shape, bounce: f64, height: f64, spin: V3| {
                let mut m = Model::new();
                m.dt = dt;
                m.geom(WORLD, Geom::new(Shape::Plane, 1.0).bounce(bounce).friction(0.0));
                let b = m.body(WORLD, V3::ZERO);
                m.joint(b, Joint::free());
                m.geom(b, Geom::new(shape, 1.0).bounce(bounce).friction(0.0));
                let mut s = Sim::new(Arc::new(m.finalize()));
                s.q[2] = height;
                (s.v[3], s.v[4], s.v[5]) = (spin.x, spin.y, spin.z);
                s
            };
            let height = 1.0 + 0.003 * k as f64;
            let mut s = drop(Shape::Sphere { r: 0.05 }, 0.5, height + 0.05, V3::ZERO);
            let mut top = 0.0f64;
            while s.time < 0.9 {
                s.step();
                if s.time > 0.5 {
                    top = top.max(s.q[2] - 0.05);
                }
            }
            assert!((top / height - 0.25).abs() < 0.001, "{} ms, start {k}: rises to {:.4} of the height", 1e3 * dt, top / height);
            for (shape, spin) in [(Shape::Sphere { r: 0.05 }, V3::ZERO), (Shape::Box { half: v3(0.15, 0.1, 0.05) }, v3(2.0, 1.0 - 0.2 * k as f64, 3.0))] {
                let turns = spin != V3::ZERO;
                let mut s = drop(shape, 1.0, height, spin);
                s.forward();
                let energy = s.energy();
                while s.time < 5.0 {
                    s.step();
                }
                let ratio = s.energy() / energy;
                if turns {
                    boxes.push(ratio);
                } else {
                    assert!((ratio - 1.0).abs() < 0.05, "{} ms, start {k}: energy changes to {ratio:.3} of it", 1e3 * dt);
                }
            }
        }
        boxes.sort_by(f64::total_cmp);
        assert!((boxes[8] - 1.0).abs() < 0.05, "{} ms, boxes: {boxes:.3?}", 1e3 * dt);
    }
}
