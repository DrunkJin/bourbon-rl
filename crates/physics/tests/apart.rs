//! Bodies that sank into each other are moved apart. That may change nothing but positions, and may not
//! push them into something else.

use physics::math::*;
use physics::*;
use std::sync::Arc;

const DT: f64 = 0.004;

/// Balls of radius 0.1 m, given by position, place on the body, and mass.
fn balls(ground: bool, friction: f64, bounce: f64, all: &[(V3, V3, f64)]) -> Model {
    let mut m = Model::new();
    m.dt = DT;
    m.gravity = V3::ZERO;
    if ground {
        let g = m.ground();
        m.geoms[g].bounce = bounce;
    }
    for &(at, place, mass) in all {
        let b = m.body(WORLD, at);
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Sphere { r: 0.1 }, mass).at(place).friction(friction).bounce(bounce));
    }
    m
}

fn start(m: Model, v: &[(usize, f64)]) -> Sim {
    let mut s = Sim::new(Arc::new(m.finalize()));
    v.iter().for_each(|&(i, x)| s.v[i] = x);
    s.forward();
    s
}

#[test]
fn turning_a_body_keeps_its_momentum_and_energy() {
    // Two sticks cross, 21 mm deep. Their center of mass is not where their coordinates are.
    let mut m = balls(false, 0.8, 0.0, &[]);
    for (at, axis) in [(v3(0.0, 0.0, 0.0), V3::X), (v3(0.03, 0.0, 0.119), V3::Y)] {
        let b = m.body(WORLD, at);
        m.joint(b, Joint::free());
        m.geom(b, Geom::capsule_between(axis * -0.1, axis * 0.5, 0.07, 1.0));
    }
    // Both spin around the vertical and drift, but do not come closer.
    let mut s = start(m, &[(0, 0.5), (5, 8.0), (7, -0.4), (11, -6.0)]);
    let (energy, momentum, height) = (s.energy(), s.momentum().0, s.q[9] - s.q[2]);
    s.step();
    assert!(s.q[9] - s.q[2] > height + 1e-3, "they were not moved apart");
    // One step of free flight is wrong by about this much.
    assert!((s.energy() / energy - 1.0).abs() < 1e-3, "energy {energy} became {}", s.energy());
    let change = (s.momentum().0 - momentum).norm();
    let mut free = balls(false, 0.8, 0.0, &[]);
    let b = free.body(WORLD, V3::ZERO);
    free.joint(b, Joint::free());
    free.geom(b, Geom::capsule_between(V3::X * -0.1, V3::X * 0.5, 0.07, 1.0));
    let mut f = start(free, &[(0, 0.5), (5, 8.0)]);
    let alone = f.momentum().0;
    f.step();
    let usual = (f.momentum().0 - alone).norm();
    assert!(change < 3.0 * usual + 1e-9, "momentum changed by {change}, in free flight by {usual}");
}

#[test]
fn nothing_is_pushed_through_the_floor() {
    // A heavy ball sank into a light one that lies on the floor.
    for (iterations, heavy, deepest) in [(12, 9.0, 1e-3), (50, 9.0, 5.5e-4), (50, 100.0, 5.5e-4)] {
        let mut m = balls(true, 0.0, 0.0, &[(v3(0.0, 0.0, 0.1), V3::ZERO, 1.0), (v3(0.0, 0.0, 0.279), V3::ZERO, heavy)]);
        m.solver_iterations = iterations;
        let mut s = start(m, &[]);
        for _ in 0..100 {
            s.step();
            assert!(s.q[2] > 0.1 - deepest, "{iterations} iterations, {heavy} kg: {} m deep", 0.1 - s.q[2]);
        }
        assert!(s.q[9] - s.q[2] > 0.2 - 6e-4, "still {} m deep", 0.2 - s.q[9] + s.q[2]);
        assert!(s.v.iter().all(|v| v.abs() < 1e-9));
    }
}

#[test]
fn a_bounce_is_enough_to_part() {
    let mut s = start(balls(true, 0.0, 1.0, &[(v3(0.0, 0.0, 0.079), V3::ZERO, 1.0)]), &[(2, -1.0)]);
    s.step();
    assert!((s.v[2] - 1.0).abs() < 1e-9 && (s.q[2] - 0.083).abs() < 1e-9, "z {} v {}", s.q[2], s.v[2]);
}

#[test]
fn sliding_goes_on_while_parting() {
    let mut s = start(balls(true, 0.8, 0.0, &[(v3(0.0, 0.0, 0.079), V3::ZERO, 1.0)]), &[(0, 1.0)]);
    s.step();
    assert!((s.q[0] - DT).abs() < 1e-9 && s.q[2] > 0.082, "x {} z {}", s.q[0], s.q[2]);
    assert!(s.v[0] == 1.0 && s.v[4] == 0.0, "nothing presses, so nothing rubs");
}

#[test]
fn what_just_arrived_does_not_sink_in_deeper() {
    for integrator in [Integrator::SemiImplicit, Integrator::Rk4] {
        let mut m = balls(true, 0.8, 0.0, &[(v3(0.0, 0.0, 0.0994), V3::ZERO, 1.0)]);
        m.integrator = integrator;
        let mut s = start(m, &[(2, -0.15)]);
        s.step();
        assert!(s.q[2] > 0.0994 - 1e-9, "{integrator:?}: from 0.6 mm to {} mm", 1e3 * (0.1 - s.q[2]));
    }
}
