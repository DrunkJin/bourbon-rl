//! Built-in tasks. Add a module, then register it in `NAMES` and `make`.

mod arm;
mod biped;
mod cartpole;
mod drone;
mod ground;
mod quadruped;
mod walker;

use crate::env::Env;

pub const NAMES: [&str; 7] =
    ["cartpole", "arm", "drone", "quadruped", "quadruped-rough", "biped", "biped-rough"];

pub fn make(name: &str) -> Option<Box<dyn Env>> {
    Some(match name {
        "cartpole" => Box::new(cartpole::CartPole::new()),
        "arm" => Box::new(arm::Arm::new()),
        "drone" => Box::new(drone::Drone::new()),
        "quadruped" => Box::new(walker::Walker::new(quadruped::build, false)),
        "quadruped-rough" => Box::new(walker::Walker::new(quadruped::build, true)),
        "biped" => Box::new(walker::Walker::new(biped::build, false)),
        "biped-rough" => Box::new(walker::Walker::new(biped::build, true)),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::End;
    use crate::rng::Rng;

    #[test]
    fn random_actions_stay_finite() {
        for name in NAMES {
            let mut env = make(name).unwrap();
            let mut rng = Rng::new(1);
            env.reset(&mut rng);
            let mut obs = vec![0.0; env.obs_dim()];
            for step in 0..3000 {
                let a: Vec<f32> = (0..env.act_dim()).map(|_| 2.0 * rng.normal() as f32).collect();
                let out = env.step(&a, &mut rng);
                env.observe(&mut obs);
                assert!(out.reward.is_finite(), "{name} reward at {step}");
                assert!(obs.iter().all(|x| x.is_finite() && x.abs() < 1e3), "{name} {obs:?}");
                if out.end != End::No {
                    env.reset(&mut rng);
                }
            }
        }
    }
}
