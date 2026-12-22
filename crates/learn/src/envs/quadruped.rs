//! Twelve-joint robot dog.

use super::walker::*;
use physics::*;

/// Abduction, hip, knee.
const STANCE: [f64; 3] = [0.0, 0.8, -1.5];
const THIGH: f64 = 0.2;
const SHIN: f64 = 0.2;

pub fn build(mut m: Model) -> Robot {
    m.dt = 0.004;
    m.solver_iterations = 12;
    let trunk = m.body(WORLD, V3::ZERO);
    m.joint(trunk, Joint::free());
    let yellow = [0.92, 0.75, 0.2];
    let dark = [0.2, 0.22, 0.26];
    let hull = Shape::Box { half: v3(0.19, 0.07, 0.05) };
    let head = Shape::Box { half: v3(0.05, 0.05, 0.04) };
    let fragile = vec![
        m.geom(trunk, Geom::new(hull, 6.0).color(yellow)),
        m.geom(trunk, Geom::new(head, 0.4).at(v3(0.23, 0.0, 0.03)).color([0.15, 0.15, 0.18])),
    ];
    let mut feet = vec![];
    for (sx, sy) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
        let joint = |axis| Joint::hinge(axis).damping(1.0).armature(0.01);
        let hip = m.body(trunk, v3(0.18 * sx, 0.06 * sy, 0.0));
        m.joint(hip, joint(V3::X).limit(-0.7, 0.7));
        let motor = Geom::new(Shape::Sphere { r: 0.04 }, 0.5).at(v3(0.0, 0.03 * sy, 0.0));
        m.geom(hip, motor.color(dark).visual_only());
        let thigh = m.body(hip, v3(0.0, 0.07 * sy, 0.0));
        m.joint(thigh, joint(V3::Y).limit(-0.8, 2.4));
        let knee = v3(0.0, 0.0, -THIGH);
        m.geom(thigh, Geom::capsule_between(V3::ZERO, knee, 0.024, 0.8).color(yellow));
        let shin = m.body(thigh, knee);
        m.joint(shin, joint(V3::Y).limit(-2.6, -0.5));
        let end = v3(0.0, 0.0, -SHIN);
        m.geom(shin, Geom::capsule_between(V3::ZERO, end, 0.014, 0.15).color(dark).visual_only());
        let ball = Geom::new(Shape::Sphere { r: 0.022 }, 0.05).at(end).friction(1.0);
        let geom = m.geom(shin, ball.color([0.9, 0.3, 0.2]));
        feet.push(Foot { body: shin, geom, sole: end - V3::Z * 0.022 });
    }
    for j in 1..13 {
        m.actuator(j, Drive::Position { kp: 35.0 }, 25.0);
    }
    Robot {
        model: m.finalize(),
        trunk,
        feet,
        fragile,
        stance: STANCE.repeat(4),
        pose_weight: [0.1, 0.03, 0.03].repeat(4),
        action_scale: 0.35,
        height: 0.29,
        min_height: 0.13,
        min_foot_gap: 0.0,
        speed: (-0.5, 1.2),
        lateral: 0.4,
        yaw_rate: 0.8,
        push: 0.0,
        gait: None,
        weights: Weights {
            track: 1.5,
            track_width: 0.15,
            turn: 0.75,
            alive: 0.0,
            air_time: 1.5,
            vertical: 1.5,
            wobble: 0.05,
            tilt: 2.0,
            height: 20.0,
            rate: 0.01,
            torque: 0.12,
            slip: 0.0,
        },
    }
}
