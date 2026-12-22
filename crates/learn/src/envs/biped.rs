//! Two-legged character: 38 kg, 1.3 m tall, six joints per leg and swinging arms.

use super::walker::*;
use physics::*;

const THIGH: f64 = 0.35;
const SHIN: f64 = 0.35;
/// Hip yaw, roll, pitch, knee, ankle pitch, ankle roll. Pitches sum to zero: flat feet.
const LEG: [f64; 6] = [0.0, 0.0, -0.3, 0.6, -0.3, 0.0];
const HIP_DROP: f64 = 0.05;
const SOLE: f64 = 0.06;

pub fn build(mut m: Model) -> Robot {
    m.dt = 0.004;
    m.solver_iterations = 12;
    let suit = [0.16, 0.42, 0.72];
    let light = [0.88, 0.88, 0.9];
    let dark = [0.14, 0.15, 0.19];
    let skin = [0.93, 0.7, 0.55];

    let trunk = m.body(WORLD, V3::ZERO);
    m.joint(trunk, Joint::free());
    let pelvis = Geom::capsule_between(v3(0.0, -0.07, 0.0), v3(0.0, 0.07, 0.0), 0.07, 5.0);
    let torso = Shape::Box { half: v3(0.075, 0.125, 0.14) };
    let head = Geom::new(Shape::Sphere { r: 0.095 }, 3.0).at(v3(0.0, 0.0, 0.46));
    let visor = Geom::new(Shape::Box { half: v3(0.03, 0.065, 0.022) }, 0.0);
    let fragile = vec![
        m.geom(trunk, pelvis.color(dark)),
        m.geom(trunk, Geom::new(torso, 11.0).at(v3(0.0, 0.0, 0.2)).color(suit)),
        m.geom(trunk, head.color(skin)),
    ];
    m.geom(trunk, visor.at(v3(0.075, 0.0, 0.475)).color(dark).visual_only());

    let mut feet = vec![];
    let mut stance = vec![];
    let mut pose_weight = vec![];
    let mut motors = vec![];
    for side in [1.0, -1.0] {
        let mut joint = |m: &mut Model, body, axis, (lo, hi), kp: f64, kd: f64, max| {
            let j = Joint::hinge(axis).damping(kd).armature(0.03).limit(lo, hi);
            motors.push((m.joint(body, j), kp, max));
        };
        let thigh = m.body(trunk, v3(0.0, 0.1 * side, -HIP_DROP));
        joint(&mut m, thigh, V3::Z, (-0.6, 0.6), 100.0, 4.0, 80.0);
        joint(&mut m, thigh, V3::X, (-0.5, 0.5), 160.0, 5.0, 120.0);
        joint(&mut m, thigh, V3::Y, (-1.8, 0.7), 160.0, 5.0, 150.0);
        let knee = v3(0.0, 0.0, -THIGH);
        m.geom(thigh, Geom::capsule_between(V3::ZERO, knee, 0.055, 4.0).color(dark).visual_only());
        let shin = m.body(thigh, knee);
        joint(&mut m, shin, V3::Y, (0.05, 2.2), 200.0, 5.0, 150.0);
        let ankle = v3(0.0, 0.0, -SHIN);
        m.geom(shin, Geom::capsule_between(V3::ZERO, ankle, 0.042, 2.3).color(suit).visual_only());
        let foot = m.body(shin, ankle);
        joint(&mut m, foot, V3::Y, (-0.9, 0.7), 80.0, 3.0, 70.0);
        joint(&mut m, foot, V3::X, (-0.4, 0.4), 50.0, 2.0, 40.0);
        let sole = Geom::new(Shape::Box { half: v3(0.1, 0.045, 0.02) }, 0.8);
        let center = v3(0.035, 0.0, 0.02 - SOLE);
        let geom = m.geom(foot, sole.at(center).friction(1.0).color(light));
        feet.push(Foot { body: foot, geom, sole: center - V3::Z * 0.02 });
        stance.extend(LEG);
        pose_weight.extend([0.6, 0.6, 0.03, 0.03, 0.03, 0.2]);
    }
    for side in [1.0, -1.0] {
        let arm = m.body(trunk, v3(0.0, 0.175 * side, 0.3));
        let j = Joint::hinge(V3::Y).damping(1.5).armature(0.02).limit(-1.5, 1.2);
        motors.push((m.joint(arm, j), 30.0, 25.0));
        let elbow = v3(0.0, 0.02 * side, -0.2);
        m.geom(arm, Geom::capsule_between(V3::ZERO, elbow, 0.038, 1.0).color(suit).visual_only());
        let hand = v3(0.12, 0.02 * side, -0.34);
        m.geom(arm, Geom::capsule_between(elbow, hand, 0.03, 0.7).color(skin).visual_only());
        stance.push(0.0);
        pose_weight.push(0.1);
    }
    for (joint, kp, max) in motors {
        m.actuator(joint, Drive::Position { kp }, max);
    }
    Robot {
        model: m.finalize(),
        trunk,
        feet,
        fragile,
        stance,
        pose_weight,
        action_scale: 0.25,
        height: (THIGH + SHIN) * 0.3f64.cos() + SOLE + HIP_DROP,
        min_height: 0.45,
        min_foot_gap: 0.15,
        speed: (-0.4, 1.0),
        lateral: 0.3,
        yaw_rate: 0.6,
        push: 0.4,
        gait: Some(Gait { period: 0.8, stance: 0.55, clearance: 0.08 }),
        weights: Weights {
            track: 1.5,
            track_width: 0.2,
            turn: 0.75,
            alive: 0.3,
            air_time: 0.0,
            vertical: 1.0,
            wobble: 0.05,
            tilt: 3.0,
            height: 15.0,
            rate: 0.01,
            torque: 0.1,
            slip: 0.2,
        },
    }
}
