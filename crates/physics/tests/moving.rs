//! Still bodies that are moved: lifts, sliding platforms, turntables.

use physics::*;
use std::sync::Arc;

const BOTH: [Integrator; 2] = [Integrator::SemiImplicit, Integrator::Rk4];

/// A 2 kg box of half size 0.1 at `at`, on a large platform whose top is at z = 0.
fn loaded(at: V3, mu: f64, integrator: Integrator) -> (Sim, usize, usize) {
    let mut m = Model::new();
    (m.dt, m.integrator) = (2e-3, integrator);
    let pad = m.body(WORLD, v3(0.0, 0.0, -0.1));
    m.geom(pad, Geom::new(Shape::Box { half: v3(5.0, 5.0, 0.1) }, 0.0).friction(mu));
    let load = m.body(WORLD, at + V3::Z * 0.1);
    m.joint(load, Joint::free());
    m.geom(load, Geom::new(Shape::Box { half: v3(0.1, 0.1, 0.1) }, 2.0).friction(mu));
    (Sim::new(Arc::new(m.finalize())), pad, load)
}

#[test]
fn a_load_rides_until_friction_gives_out() {
    for integrator in BOTH {
        for (accel, mu) in [(2.0, 0.5), (8.0, 0.3)] {
            let (mut s, pad, load) = loaded(V3::ZERO, mu, integrator);
            let (dt, seconds) = (s.model.dt, 1.0);
            for k in 1..=(seconds / dt) as usize {
                s.glide(pad, V3::X * (accel * k as f64 * dt), V3::ZERO);
                s.step();
            }
            let moved = 0.5 * accel * seconds * (seconds + dt);
            assert!((s.pose[pad].p.x - moved).abs() < 1e-9);
            let pull = accel.min(mu * 9.81);
            let theory = 0.5 * pull * seconds * seconds;
            let x = s.pose[load].p.x;
            assert!((x - theory).abs() < 0.01, "{integrator:?} accel {accel}: {x} vs {theory}");
        }
    }
}

#[test]
fn a_lift_carries_any_weight_and_presses_harder_while_speeding_up() {
    for integrator in BOTH {
        let (mut s, pad, load) = loaded(V3::ZERO, 0.8, integrator);
        let dt = s.model.dt;
        for k in 1..=500 {
            s.glide(pad, V3::Z * (3.0 * k as f64 * dt), V3::ZERO);
            s.step();
            if k > 100 {
                let force: f64 = s.contacts.iter().map(|c| c.impulse[0]).sum::<f64>() / dt;
                assert!((force - 2.0 * (9.81 + 3.0)).abs() < 0.05, "step {k}: {force} N");
            }
        }
        for _ in 0..200 {
            s.step(); // Keeps its speed until told otherwise.
        }
        assert!((s.pose[load].p.z - s.pose[pad].p.z - 0.2).abs() < 1e-3);
        assert!((s.velocity_at(load, s.pose[load].p).z - 3.0).abs() < 1e-6);
        let x = s.pose[load].p;
        assert!(x.x.abs() < 1e-6 && x.y.abs() < 1e-6, "drifted to {x:?}");
    }
}

#[test]
fn a_turntable_carries_a_box_around() {
    for integrator in BOTH {
        // Reaches 2 rad/s; needs 2^2 * 1 = 4 m/s^2, below 0.8 * 9.81.
        let (mut s, pad, load) = loaded(V3::X, 0.8, integrator);
        let (mut angle, dt) = (0.0, s.model.dt);
        for k in 1..=2000 {
            let w = 2.0 * (k as f64 / 500.0).min(1.0);
            angle += w * dt;
            s.glide(pad, V3::ZERO, V3::Z * w);
            s.step();
        }
        let want = v3(f64::cos(angle), f64::sin(angle), 0.1);
        let off = (s.pose[load].p - want).norm();
        assert!(off < 2e-3, "{integrator:?}: {off} m from its place on the table");
    }
}

#[test]
fn a_pendulum_on_an_accelerating_base_sees_tilted_gravity() {
    let swing = |accel: f64, dt: f64| {
        let mut m = Model::new();
        m.dt = dt;
        if accel == 0.0 {
            m.gravity = v3(-4.0, 0.0, -9.81);
        }
        let base = m.body(WORLD, V3::ZERO);
        let rod = m.body(base, V3::ZERO);
        m.joint(rod, Joint::hinge(V3::Y));
        let end = v3(0.0, 0.0, -0.5);
        m.geom(rod, Geom::capsule_between(V3::ZERO, end, 0.03, 1.0).visual_only());
        let mut s = Sim::new(Arc::new(m.finalize()));
        for k in 1..=(1.0 / dt).round() as usize {
            if accel != 0.0 {
                s.glide(base, V3::X * (accel * k as f64 * dt), V3::ZERO);
            }
            s.step();
        }
        s.q[0]
    };
    let (moved, tilted) = (swing(4.0, 1e-3), swing(0.0, 1e-3));
    assert!(tilted.abs() > 0.1 && (moved - tilted).abs() < 1e-9, "{moved} vs {tilted}");
}

#[test]
fn a_bat_returns_a_bouncing_ball_at_twice_its_speed() {
    let mut m = Model::new();
    (m.dt, m.gravity) = (1e-3, V3::ZERO);
    let bat = m.body(WORLD, V3::ZERO);
    m.geom(bat, Geom::new(Shape::Box { half: v3(0.1, 1.0, 1.0) }, 0.0));
    let ball = m.body(WORLD, V3::X);
    m.joint(ball, Joint::free());
    let mut g = Geom::new(Shape::Sphere { r: 0.1 }, 1.0);
    g.bounce = 1.0;
    m.geom(ball, g);
    let mut s = Sim::new(Arc::new(m.finalize()));
    s.glide(bat, V3::X * 2.0, V3::ZERO);
    for _ in 0..1000 {
        s.step();
    }
    assert!((s.v[0] - 4.0).abs() < 1e-6, "{}", s.v[0]);
    s.reset();
    assert_eq!(s.pose[bat].p, V3::ZERO);
    s.step();
    assert_eq!(s.pose[bat].p, V3::ZERO, "reset stops it");
}
