use physics::*;
use std::sync::Arc;

fn sim(m: Model) -> Sim {
    Sim::new(Arc::new(m.finalize()))
}

fn run(s: &mut Sim, seconds: f64) {
    for _ in 0..(seconds / s.model.dt).round() as usize {
        s.step();
    }
    assert!(s.is_finite());
}

fn cube(m: &mut Model, p: V3, half: f64) -> usize {
    let b = m.body(WORLD, p);
    m.joint(b, Joint::free());
    m.geom(b, Geom::new(Shape::Box { half: v3(half, half, half) }, 1.0));
    b
}

#[test]
fn free_fall_matches_closed_form() {
    let mut m = Model::new();
    m.dt = 1e-4;
    let b = cube(&mut m, v3(0.0, 0.0, 10.0), 0.1);
    let mut s = sim(m);
    run(&mut s, 1.0);
    assert!((s.pose[b].p.z - (10.0 - 0.5 * 9.81)).abs() < 1e-3);
}

#[test]
fn pendulum_period_matches_theory() {
    // Point-like bob on a 1 m arm, small angle.
    let mut m = Model::new();
    m.dt = 1e-4;
    let b = m.body(WORLD, V3::ZERO);
    let j = m.joint(b, Joint::hinge(V3::Y));
    m.geom(b, Geom::new(Shape::Sphere { r: 0.001 }, 1.0).at(v3(0.0, 0.0, -1.0)));
    let mut s = sim(m);
    s.q[0] = 0.02;
    let mut crossings = vec![];
    let mut prev = s.joint_q(j);
    while crossings.len() < 3 {
        s.step();
        let q = s.joint_q(j);
        if prev.signum() != q.signum() {
            crossings.push(s.time);
        }
        prev = q;
        assert!(s.time < 10.0);
    }
    let period = crossings[2] - crossings[0];
    let theory = 2.0 * std::f64::consts::PI / 9.81f64.sqrt();
    assert!((period - theory).abs() < 1e-3, "{period} vs {theory}");
}

/// Chain with non-parallel axes, offset anchors and a slide joint.
fn chain(root_free: bool) -> Model {
    let mut m = Model::new();
    m.dt = 1e-4;
    let mut parent = WORLD;
    if root_free {
        parent = m.body(WORLD, v3(0.3, -0.2, 1.0));
        m.joint(parent, Joint::free());
        m.geom(parent, Geom::new(Shape::Box { half: v3(0.2, 0.1, 0.05) }, 2.0));
    }
    for (i, axis) in [V3::Y, V3::X, v3(1.0, 1.0, 0.3)].into_iter().enumerate() {
        let b = m.body(parent, v3(0.05, 0.0, -0.3));
        m.joint(b, Joint::hinge(axis).anchor(v3(0.01, 0.02, 0.03)));
        if i == 1 {
            m.joint(b, Joint::slide(v3(0.2, 0.0, 1.0)).stiffness(0.0));
        }
        let end = v3(0.02, 0.03, -0.3);
        m.geom(b, Geom::capsule_between(V3::ZERO, end, 0.03, 0.7).visual_only());
        parent = b;
    }
    m
}

#[test]
fn articulated_chain_conserves_energy() {
    let mut s = sim(chain(false));
    for (i, v) in s.v.iter_mut().enumerate() {
        *v = [1.0, -2.0, 0.1, 1.5][i];
    }
    s.forward();
    let e0 = s.energy();
    let mut worst: f64 = 0.0;
    for _ in 0..5000 {
        s.step();
        worst = worst.max((s.energy() - e0).abs());
    }
    assert!(worst < 0.02, "energy drift {worst} J");
}

#[test]
fn floating_chain_conserves_momentum() {
    let mut m = chain(true);
    m.gravity = V3::ZERO;
    let mut s = sim(m);
    for (i, v) in s.v.iter_mut().enumerate() {
        *v = 0.4 * ((i as f64) * 1.7).sin() + 0.3;
    }
    s.forward();
    let (p0, l0) = s.momentum();
    run(&mut s, 0.5);
    let (p1, l1) = s.momentum();
    assert!((p1 - p0).norm() < 2e-3, "linear {:?}", p1 - p0);
    assert!((l1 - l0).norm() < 2e-3, "angular {:?}", l1 - l0);
}

#[test]
fn box_rests_and_contact_carries_weight() {
    let mut m = Model::new();
    m.ground();
    let b = cube(&mut m, v3(0.0, 0.0, 0.3), 0.1);
    let mut s = sim(m);
    run(&mut s, 2.0);
    assert!((s.pose[b].p.z - 0.1).abs() < 2e-3, "z {}", s.pose[b].p.z);
    let force: f64 = s.contacts.iter().map(|c| c.impulse[0]).sum::<f64>() / s.model.dt;
    assert!((force - 9.81).abs() < 0.05, "force {force}");
    assert!(s.v.iter().all(|v| v.abs() < 1e-3));
}

#[test]
fn friction_cone_on_slope() {
    // tan(20 deg) = 0.364: mu 0.5 holds, mu 0.2 slides at g (sin - mu cos).
    let angle = 20f64.to_radians();
    for (mu, slides) in [(0.5, false), (0.2, true)] {
        let mut m = Model::new();
        m.gravity = v3(9.81 * angle.sin(), 0.0, -9.81 * angle.cos());
        m.geom(WORLD, Geom::new(Shape::Plane, 0.0).friction(mu));
        let b = m.body(WORLD, v3(0.0, 0.0, 0.05));
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Box { half: v3(0.2, 0.2, 0.05) }, 1.0).friction(mu));
        let mut s = sim(m);
        run(&mut s, 1.0);
        let x = s.pose[b].p.x;
        if slides {
            let theory = 0.5 * 9.81 * (angle.sin() - mu * angle.cos());
            assert!((x - theory).abs() < 0.02, "slide {x} vs {theory}");
        } else {
            assert!(x.abs() < 5e-3, "crept {x}");
        }
    }
}

#[test]
fn box_stack_is_stable() {
    let mut m = Model::new();
    m.ground();
    let ids: Vec<usize> =
        (0..4).map(|i| cube(&mut m, v3(0.0, 0.0, 0.1 + 0.201 * i as f64), 0.1)).collect();
    let mut s = sim(m);
    run(&mut s, 3.0);
    for (i, &b) in ids.iter().enumerate() {
        let p = s.pose[b].p;
        assert!((p.z - (0.1 + 0.2 * i as f64)).abs() < 0.01, "box {i} at {p:?}");
        assert!(p.x.abs() < 0.01 && p.y.abs() < 0.01, "box {i} at {p:?}");
    }
}

#[test]
fn joint_limit_holds() {
    let mut m = Model::new();
    let b = m.body(WORLD, V3::ZERO);
    let j = m.joint(b, Joint::hinge(V3::Y).limit(-0.5, 0.5));
    m.geom(b, Geom::capsule_between(V3::ZERO, v3(1.0, 0.0, 0.0), 0.05, 1.0));
    let mut s = sim(m);
    run(&mut s, 2.0);
    assert!((s.joint_q(j) - 0.5).abs() < 5e-3, "q {}", s.joint_q(j));
}

#[test]
fn stiff_position_drive_tracks() {
    let mut m = Model::new();
    m.gravity = V3::ZERO;
    let b = m.body(WORLD, V3::ZERO);
    let j = m.joint(b, Joint::hinge(V3::Y).damping(5.0));
    m.geom(b, Geom::capsule_between(V3::ZERO, v3(0.3, 0.0, 0.0), 0.03, 0.5));
    m.actuator(j, Drive::Position { kp: 100.0 }, 50.0);
    let mut s = sim(m);
    s.ctrl[0] = 0.7;
    run(&mut s, 1.0);
    assert!((s.joint_q(j) - 0.7).abs() < 1e-3);
}

/// A stone with 40 corners.
fn pebble() -> Hull {
    let points: Vec<V3> = (0..40)
        .map(|i| {
            let (z, a) = ((i as f64 + 0.5) / 20.0 - 1.0, 2.4 * i as f64);
            let r = (1.0 - z * z).sqrt();
            v3(0.12 * r * a.cos(), 0.1 * r * a.sin(), 0.08 * z)
        })
        .collect();
    Hull::new(&points, 64).unwrap().0
}

/// Every pair type: overlapping shapes must separate, with the normal from A to B.
#[test]
fn all_primitive_pairs_separate() {
    let shapes = [
        Shape::Sphere { r: 0.1 },
        Shape::Capsule { r: 0.07, half: 0.1 },
        Shape::Box { half: v3(0.1, 0.12, 0.08) },
        Shape::Hull(Arc::new(pebble())),
    ];
    for a in &shapes {
        for b in &shapes {
            for k in 0..20 {
                let t = k as f64;
                let dir = v3(t.sin(), (1.3 * t).cos(), (0.7 * t).sin()).unit_or(V3::X);
                let mut m = Model::new();
                m.gravity = V3::ZERO;
                for (i, shape) in [a, b].into_iter().enumerate() {
                    let body = m.body(WORLD, dir * (0.1 * i as f64));
                    m.joint(body, Joint::free());
                    m.geom(body, Geom::new(shape.clone(), 1.0));
                }
                let mut s = sim(m);
                let spin = Quat::from_rotvec(v3(t, 0.5 * t, -t));
                s.set_free_pose(1, Pose { p: dir * 0.1, q: spin });
                s.forward();
                s.step();
                assert!(!s.contacts.is_empty(), "{a:?} {b:?} no contact");
                run(&mut s, 1.0);
                let deepest = s.contacts.iter().map(|c| c.gap).fold(0.0, f64::min);
                assert!(deepest > -2e-3, "{a:?} {b:?} case {k}: still {deepest}");
                let speed = s.v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                assert!(speed < 30.0, "{a:?} {b:?} case {k}: exploded {speed}");
            }
        }
    }
}

#[test]
fn a_ball_bounces_to_the_right_height() {
    for (e, slack) in [(0.0, 0.005), (0.5, 0.03), (0.8, 0.03)] {
        let mut m = Model::new();
        m.dt = 0.001;
        m.ground();
        let b = m.body(WORLD, v3(0.0, 0.0, 1.1));
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Sphere { r: 0.1 }, 1.0).bounce(e));
        let mut s = Sim::new(Arc::new(m.finalize()));
        while s.time < 0.46 {
            s.step();
        }
        let mut top: f64 = 0.0;
        while s.time < 1.2 {
            s.step();
            top = top.max(s.pose[b].p.z - 0.1);
        }
        // Drop height 1 m, so the rebound reaches e squared.
        assert!((top - e * e).abs() < slack, "bounce {e}: height {top}");
        for _ in 0..12000 {
            s.step();
        }
        assert!(s.v.iter().all(|v| v.abs() < 1e-3), "bounce {e} never comes to rest");
    }
}

fn sprung_arm() -> Sim {
    let mut m = Model::new();
    m.dt = 0.01;
    m.gravity = V3::ZERO;
    let root = m.body(WORLD, V3::ZERO);
    m.joint(root, Joint::hinge(V3::X));
    m.geom(root, Geom::new(Shape::Sphere { r: 0.04 }, 0.04));
    let arm = m.body(root, v3(0.0, -0.15, -0.15));
    m.joint(arm, Joint::hinge(V3::Y).stiffness(1e6));
    m.geom(arm, Geom::capsule_between(V3::ZERO, v3(0.25, 0.0, 0.0), 0.03, 0.8));
    sim(m)
}

#[test]
fn fast_turns_do_not_load_springs_without_end() {
    // In one step the energy may change: what the method keeps is another quantity close to it. It must not add up.
    let mut s = sprung_arm();
    s.v.copy_from_slice(&[30.0, -20.0]);
    s.forward();
    let before = s.energy();
    for _ in 0..2000 {
        s.step();
        let now = s.energy() + 0.5e6 * s.q[1].powi(2);
        assert!(now > 0.0 && now < 4.0 * before, "{now} after {before}");
    }
}

/// Three links on springs without damping.
fn sprung_chain(ball: bool, dt: f64) -> Sim {
    let mut m = Model::new();
    m.dt = dt;
    m.gravity = V3::ZERO;
    let mut b = WORLD;
    for i in 0..3 {
        b = m.body(b, if i == 0 { V3::ZERO } else { v3(0.0, 0.0, -0.4) });
        m.joint(b, Joint::hinge(if i == 1 && !ball { V3::X } else { V3::Y }).stiffness(3e3));
        m.geom(b, Geom::capsule_between(V3::ZERO, v3(0.0, 0.0, -0.4), 0.05, 1.0));
    }
    if ball {
        let b = m.body(WORLD, v3(-0.4, 0.0, -1.1));
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Sphere { r: 0.1 }, 3.0));
    }
    sim(m)
}

#[test]
fn sprung_chains_swing_on_and_do_not_run_away() {
    for v in [[20.0, -10.0, 15.0], [-25.0, 5.0, 30.0], [10.0, 20.0, -20.0]] {
        let mut s = sprung_chain(false, 0.002);
        s.v.copy_from_slice(&v);
        s.forward();
        let energy = |s: &Sim| s.energy() + 1.5e3 * s.q.iter().map(|q| q * q).sum::<f64>();
        let (before, mut top) = (energy(&s), 0.0f64);
        for i in 0..2000 {
            s.step();
            top = top.max(if i < 1800 { 0.0 } else { energy(&s) });
        }
        assert!(top > 0.5 * before && top < 2.0 * before, "{} of the energy after 4 s", top / before);
    }
}

#[test]
fn sprung_chains_take_the_energy_of_what_hits_them() {
    let after = |dt: f64| {
        let mut s = sprung_chain(true, dt);
        s.v[3] = 30.0;
        s.forward();
        let mut top = 0.0f64;
        while s.time < 0.1 {
            s.step();
            top = top.max(1.5e3 * s.q[..3].iter().map(|q| q * q).sum::<f64>());
        }
        top / (0.5 * 3.0 * 900.0)
    };
    let (coarse, fine) = (after(0.004), after(0.0002));
    assert!(fine > 0.1 && (coarse / fine - 1.0).abs() < 0.3, "{coarse} of the energy in the springs, {fine} with fine steps");
}

#[test]
fn a_spring_does_not_keep_bodies_inside_each_other() {
    for k in [0.0, 1.0, 100.0] {
        let mut m = Model::new();
        m.dt = 0.04;
        m.gravity = V3::ZERO;
        let b = m.body(WORLD, v3(0.0, 0.0, 0.02));
        m.joint(b, Joint::slide(V3::Z).stiffness(k));
        m.joint(b, Joint::hinge(V3::Z));
        m.geom(b, Geom::new(Shape::Sphere { r: 0.2 }, 1.0));
        m.geom(WORLD, Geom::new(Shape::Plane, 0.0));
        for spin in [0.0, 2.0, 4.0] {
            let mut s = sim(m.clone());
            s.v[1] = spin;
            (0..100).for_each(|_| s.step());
            assert!(s.q[0] > 0.17, "stiffness {k}, spin {spin}: {}", s.q[0]);
        }
    }
}

#[test]
fn springs_in_balance_leave_a_spin_alone() {
    let mut m = Model::new();
    m.dt = 0.01;
    m.gravity = v3(0.0, 0.0, -10.0);
    let b = m.body(WORLD, V3::ZERO);
    m.joint(b, Joint::slide(V3::Z).stiffness(1e4));
    m.joint(b, Joint::hinge(V3::Z));
    m.geom(b, Geom::new(Shape::Sphere { r: 0.02 }, 1.0));
    let mut s = sim(m);
    s.q[0] = -0.002;
    s.v.copy_from_slice(&[-0.1, 4.0]);
    (0..100).for_each(|_| s.step());
    assert!((s.v[1] - 4.0).abs() < 1e-3, "{}", s.v[1]);
}


/// The same where the spring is so stiff that it looks ahead.
#[test]
fn stiff_springs_in_balance_leave_a_spin_alone() {
    for (gravity, outside) in [(-10.0, 0.0), (0.0, -10.0)] {
        let mut m = Model::new();
        m.dt = 0.01;
        m.gravity = v3(0.0, 0.0, gravity);
        let b = m.body(WORLD, V3::ZERO);
        m.joint(b, Joint::slide(V3::Z).stiffness(1e5));
        m.joint(b, Joint::hinge(V3::Z));
        m.geom(b, Geom::new(Shape::Sphere { r: 0.02 }, 1.0));
        let mut s = sim(m);
        s.q[0] = -1e-4;
        s.v.copy_from_slice(&[0.01, 4.0]);
        s.qfrc[0] = outside;
        (0..100).for_each(|_| s.step());
        assert!((s.v[1] - 4.0).abs() < 1e-9, "{}", s.v[1]);
    }
}

/// Weights that hang on a spring and fall freely by themselves, an overlap under gravity, and a servo at its limit.
#[test]
fn what_no_spring_moves_keeps_its_spin() {
    for case in 0..4 {
        let mut m = Model::new();
        m.dt = 0.01;
        m.gravity = v3(0.0, 0.0, if case < 2 { -10.0 } else { 0.0 });
        let ball = |m: &mut Model, b| m.geom(b, Geom::new(Shape::Sphere { r: 0.02 }, 1.0).friction(0.0));
        let a = m.body(WORLD, V3::ZERO);
        let z = m.joint(a, Joint::slide(V3::Z).stiffness(if case == 3 { 100.0 } else { 1e5 }));
        let mut b = a;
        if case == 0 || case == 2 {
            ball(&mut m, a);
            b = m.body(a, V3::ZERO);
            m.joint(b, Joint::slide(V3::Z));
        }
        m.joint(b, Joint::hinge(V3::Z));
        ball(&mut m, b);
        if case == 1 {
            m.geom(WORLD, Geom::new(Shape::Plane, 0.0));
        }
        if case == 3 {
            m.actuator(z, Drive::Position { kp: 20000.0 }, 10.0);
        }
        let mut s = sim(m);
        let last = s.v.len() - 1;
        s.q[0] = if case == 3 { 0.001 } else { 0.0 };
        s.v.fill(0.01);
        s.v[0] = if case == 3 { -1.0 } else { 0.01 };
        s.v[last] = 4.0;
        for _ in 0..10 {
            if case == 2 {
                s.xfrc[1].0 = v3(0.0, 0.0, -10.0);
                s.xfrc[2].0 = v3(0.0, 0.0, -10.0);
            }
            s.step();
        }
        assert!((s.v[last] - 4.0).abs() < 1e-9, "case {case}: {}", s.v[last]);
    }
}

/// Springs and servos are inner forces: a hit of a chain that flies keeps the momentum.
#[test]
fn hits_of_sprung_chains_in_flight_keep_the_momentum() {
    let mut m = Model::new();
    m.dt = 0.01;
    m.gravity = V3::ZERO;
    let ball = |r: f64, collide: bool| {
        let mut g = Geom::new(Shape::Sphere { r }, 1.0).friction(0.0).bounce(1.0);
        g.collide = collide;
        g
    };
    let a = m.body(WORLD, V3::ZERO);
    m.joint(a, Joint::free());
    m.geom(a, ball(0.02, false));
    let b = m.body(a, V3::ZERO);
    let x = m.joint(b, Joint::slide(V3::X).stiffness(100.0));
    m.geom(b, ball(0.05, true));
    let c = m.body(WORLD, v3(0.101, 0.0, 0.0));
    m.joint(c, Joint::slide(V3::X));
    m.geom(c, ball(0.05, true));
    m.actuator(x, Drive::Position { kp: 20000.0 }, 10.0);
    let mut s = sim(m);
    s.q[7] = 0.001;
    (s.v[0], s.v[6]) = (4.0, 3.0);
    for _ in 0..50 {
        s.step();
        let p = 2.0 * s.v[0] + s.v[6] + s.v[7];
        assert!((p - 11.0).abs() < 1e-9, "{p}");
    }
}

/// Three links with steps that are coarse for their springs, thrown at different speeds. An implicit pull that comes and goes
/// with the speed drove some up to 32 times their energy.
#[test]
fn coarse_steps_do_not_drive_sprung_chains() {
    let mut fade = vec![];
    for k in 0..48 {
        let mut m = Model::new();
        m.dt = 0.004;
        m.gravity = V3::ZERO;
        let mut up = WORLD;
        for i in 0..3 {
            up = m.body(up, v3(0.0, 0.0, if i == 0 { 0.0 } else { -0.4 }));
            m.joint(up, Joint::hinge([V3::Y, V3::X, V3::Y][i]).stiffness(3000.0));
            let mut g = Geom::new(Shape::Capsule { r: 0.01, half: 0.2 }, 1.0).at(v3(0.0, 0.0, -0.2));
            g.collide = false;
            m.geom(up, g);
        }
        let mut s = sim(m);
        let speed = [3.0, 5.0, 8.0, 20.0][k % 4];
        for d in 0..3 {
            s.v[d] = speed * (1.7 * (3 * k + d) as f64 + 0.3).sin();
        }
        s.forward();
        let energy = |s: &Sim| s.energy() + 0.5 * 3000.0 * s.q.iter().map(|q| q * q).sum::<f64>();
        let first = energy(&s);
        for _ in 0..1000 {
            s.step();
        }
        let mean = (0..100).map(|_| { s.step(); energy(&s) }).sum::<f64>() / 100.0 / first;
        assert!(mean < 1.1, "start {k}: {mean} times the energy");
        fade.push(mean);
    }
    fade.sort_by(f64::total_cmp);
    assert!(fade[24] > 0.5, "{fade:?}");
}

/// A body with four legs of two links, in flight.
fn flying_robot(dt: f64, stiffness: f64, damping: f64) -> Model {
    let mut m = Model::new();
    m.dt = dt;
    m.gravity = V3::ZERO;
    let trunk = m.body(WORLD, v3(0.0, 0.0, 0.0));
    m.joint(trunk, Joint::free());
    let mut add = |m: &mut Model, body: usize, shape: Shape, mass: f64, at: V3| {
        let mut g = Geom::new(shape, mass).at(at);
        g.collide = false;
        m.geom(body, g);
    };
    add(&mut m, trunk, Shape::Box { half: v3(0.2, 0.1, 0.05) }, 5.0, V3::ZERO);
    for (x, y) in [(-0.2, -0.12), (-0.2, 0.12), (0.2, -0.12), (0.2, 0.12)] {
        let mut up = trunk;
        for (at, mass) in [(v3(x, y, 0.0), 0.5), (v3(0.0, 0.0, -0.2), 0.2)] {
            up = m.body(up, at);
            m.joint(up, Joint::hinge(V3::Y).stiffness(stiffness).damping(damping));
            add(&mut m, up, Shape::Capsule { r: 0.02, half: 0.1 }, mass, v3(0.0, 0.0, -0.1));
        }
    }
    m
}

/// The same velocities of joints have another momentum in another pose. That is no reason to lose or gain any.
#[test]
fn robots_in_flight_keep_their_momentum() {
    for (stiffness, damping) in [(0.0, 0.0), (0.0, 0.02), (20.0, 0.02), (1000.0, 0.0)] {
        for speed in [8.0, 30.0, 80.0] {
            let mut end = vec![];
            for dt in [0.004, 0.0002] {
                let mut s = sim(flying_robot(dt, stiffness, damping));
                for d in 0..s.v.len() {
                    s.v[d] = speed * (1.7 * d as f64 + 0.3).sin() * if d < 6 { 0.2 } else { 1.0 };
                }
                s.forward();
                let (before, size) = (s.momentum().0, 7.8 * speed * 0.1);
                for _ in 0..(0.4 / dt).round() as usize {
                    s.step();
                }
                let off = (s.momentum().0 - before).norm() / size;
                assert!(off < if dt > 0.001 { 1e-10 } else { 0.01 }, "k {stiffness} c {damping} speed {speed} dt {dt}: {off}");
                end.push(s.tree.pose[1].p);
            }
            // With the momentum of the wrong pose this was 0.1 at 8 rad/s.
            assert!(speed > 10.0 || (end[0] - end[1]).norm() < 0.02, "k {stiffness} c {damping}: {end:?}");
        }
    }
}

/// A ball beside its hinge hardly moves sideways when that turns: to open an overlap there took 78 rad in a step.
#[test]
fn an_overlap_without_a_lever_turns_no_joint_far() {
    let mut m = Model::new();
    m.dt = 0.004;
    m.gravity = V3::ZERO;
    m.geom(WORLD, Geom::new(Shape::Box { half: v3(0.5, 0.5, 0.5) }, 0.0).at(v3(0.55, 0.0, 0.0)));
    let b = m.body(WORLD, V3::ZERO);
    m.joint(b, Joint::hinge(V3::Y));
    m.geom(b, Geom::new(Shape::Sphere { r: 0.1 }, 1.0).at(v3(0.0, 0.0, 1e-4)));
    let mut s = sim(m);
    for _ in 0..20 {
        let q = s.q[0];
        s.step();
        assert!((s.q[0] - q).abs() < 0.11, "{} rad in a step", s.q[0] - q);
    }
}

/// Chains with a stiff spring that tumble over the ground took energy from it, up to thousands of times theirs.
#[test]
fn sprung_chains_that_tumble_over_the_ground_gain_no_energy() {
    let mut most: f64 = 0.0;
    for k in 0..60 {
        let mut m = Model::new();
        m.dt = 0.004;
        m.gravity = V3::ZERO;
        m.geom(WORLD, Geom::new(Shape::Plane, 0.0));
        let a = m.body(WORLD, v3(0.0, 0.0, 0.6));
        m.joint(a, Joint::free());
        m.geom(a, Geom::new(Shape::Sphere { r: 0.06 }, 0.6));
        let b = m.body(a, v3(0.1, 0.05, 0.12));
        m.joint(b, Joint::hinge(V3::Y).stiffness(1000.0));
        m.geom(b, Geom::new(Shape::Capsule { r: 0.05, half: 0.1 }, 6.0));
        let mut s = sim(m);
        for d in 0..7 {
            s.v[d] = 60.0 * (2.3 * (7 * k + d) as f64 + 0.7).sin() * if d < 3 { 0.1 } else { 1.0 };
        }
        s.v[2] = -4.0;
        s.forward();
        let energy = |s: &Sim| s.energy() + 500.0 * s.q[7] * s.q[7];
        let first = energy(&s);
        for _ in 0..200 {
            s.step();
            most = most.max(energy(&s) / first);
        }
    }
    assert!(most < 1.5, "{most} times the energy");
}
