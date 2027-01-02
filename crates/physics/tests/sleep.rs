//! Loose bodies that sleep (`Model::sleep_speed`), through the Rust interface.

use physics::*;
use std::sync::Arc;

fn box_on_the_ground() -> Sim {
    let mut m = Model::new();
    (m.dt, m.sleep_speed) = (0.004, 0.001);
    m.geom(WORLD, Geom::new(Shape::Plane, 0.0));
    let b = m.body(WORLD, v3(0.0, 0.0, 0.1));
    m.joint(b, Joint::free());
    m.geom(b, Geom::new(Shape::Box { half: v3(0.1, 0.1, 0.1) }, 1.0));
    let mut s = Sim::new(Arc::new(m.finalize()));
    for _ in 0..200 {
        s.step();
    }
    assert!(s.asleep()[0]);
    s
}

#[test]
fn a_sleeper_keeps_its_place_to_the_bit() {
    let mut s = box_on_the_ground();
    let q = s.q.clone();
    for _ in 0..100 {
        s.step();
    }
    assert!(s.asleep()[0] && s.q == q && s.v.iter().all(|v| *v == 0.0));
    // It still presses on the ground with its weight.
    let weight: f64 = s.sleeping_weights().iter().map(|w| w.2.z).sum();
    assert!((weight.abs() - 9.81 * 0.004).abs() < 1e-9, "{weight}");
}

/// Positions and velocities that are set by hand count, with or without a call of `forward` after them.
#[test]
fn a_sleeper_that_is_put_elsewhere_wakes() {
    for forward in [false, true] {
        let mut s = box_on_the_ground();
        s.set_free_pose(0, Pose { p: v3(0.0, 0.0, 1.0), q: Quat::default() });
        if forward {
            s.forward();
        }
        s.step();
        assert!(!s.asleep()[0] && s.q[2] < 1.0 && s.q[2] > 0.99, "{forward} {}", s.q[2]);
        for _ in 0..50 {
            s.step();
        }
        assert!(s.q[2] < 0.9, "{forward} {}", s.q[2]);

        let mut s = box_on_the_ground();
        s.v[2] = 2.0;
        if forward {
            s.forward();
        }
        for _ in 0..10 {
            s.step();
        }
        assert!(!s.asleep()[0] && s.q[2] > 0.15, "{forward} {}", s.q[2]);
    }
}

/// Without any time to wait, what is slow sleeps at once, and only what is slow.
#[test]
fn no_waiting_time_puts_nothing_to_sleep_that_moves() {
    let mut m = Model::new();
    (m.dt, m.gravity, m.sleep_speed, m.sleep_time) = (0.004, V3::ZERO, 0.001, 0.0);
    for x in [0.0, 1.0] {
        let b = m.body(WORLD, v3(x, 0.0, 0.0));
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Sphere { r: 0.1 }, 1.0));
    }
    let mut s = Sim::new(Arc::new(m.finalize()));
    s.v[1] = 3.0;
    s.forward();
    for _ in 0..10 {
        s.step();
    }
    assert_eq!(s.asleep(), [false, true]);
    assert!((s.v[1] - 3.0).abs() < 1e-12 && (s.q[1] - 0.12).abs() < 1e-9);
}

/// A body that has been still for almost long enough and is then put in the air by hand, with a speed that
/// gravity takes away within the next step, does not fall asleep there. Nobody sleeps yet, so nobody is woken:
/// it is the time for which it has been still that must end.
#[test]
fn the_time_of_being_still_ends_when_a_body_is_put_elsewhere() {
    for rest in 95..=101 {
        for forward in [false, true] {
            let mut m = Model::new();
            (m.dt, m.sleep_speed) = (0.005, 0.001);
            m.geom(WORLD, Geom::new(Shape::Plane, 0.0));
            let b = m.body(WORLD, v3(0.0, 0.0, 0.1));
            m.joint(b, Joint::free());
            m.geom(b, Geom::new(Shape::Sphere { r: 0.1 }, 1.0));
            let mut s = Sim::new(Arc::new(m.finalize()));
            for _ in 0..rest {
                s.step();
            }
            let slept = s.asleep()[0];
            s.set_free_pose(0, Pose { p: v3(0.0, 0.0, 1.0), q: Quat::default() });
            s.v[2] = 9.81 * 0.005;
            if forward {
                s.forward();
            }
            s.step();
            assert!(!s.asleep()[0], "{rest} {forward} {slept}");
            for _ in 0..100 {
                s.step();
            }
            assert!(!s.asleep()[0] && s.q[2] < 0.9, "{rest} {forward} {slept} {}", s.q[2]);
        }
    }
}

/// Without any time to wait, a body that is thrown up does not fall asleep at the top, where it has no speed
/// for one step: nothing holds it up.
#[test]
fn nothing_sleeps_at_the_top_of_its_flight() {
    for up in [1.0, 2.0, 7.0] {
        let mut m = Model::new();
        (m.dt, m.sleep_speed, m.sleep_time) = (0.005, 0.001, 0.0);
        let b = m.body(WORLD, v3(0.0, 0.0, 1.0));
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Sphere { r: 0.1 }, 1.0));
        let mut s = Sim::new(Arc::new(m.finalize()));
        s.v[2] = up * 9.81 * 0.005; // No speed is left after this many steps.
        s.forward();
        for _ in 0..200 {
            s.step();
            assert!(!s.asleep()[0], "{up}");
        }
        assert!(s.q[2] < 0.0, "{up} {}", s.q[2]);
    }
}
