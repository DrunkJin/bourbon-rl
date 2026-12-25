use learn::envs;
use learn::policy::Policy;
use learn::ppo::*;

#[test]
fn ppo_learns_cartpole_and_policy_round_trips() {
    let mut trainer = Trainer::new(|| envs::make("cartpole").unwrap(), Config::for_env("cartpole"));
    let mut env = envs::make("cartpole").unwrap();
    let before = evaluate(trainer.policy(), &mut *env, 20, 9);
    for _ in 0..40 {
        trainer.iterate();
    }
    let after = evaluate(trainer.policy(), &mut *env, 20, 9);
    assert!(before.failure_rate > 0.8, "task is trivial: {before:?}");
    assert!(after.failure_rate == 0.0 && after.mean_return > 450.0, "not solved: {after:?}");

    let path = std::env::temp_dir().join(format!("bourbon-test-{}.policy", std::process::id()));
    trainer.save(&path).unwrap();
    let loaded = Policy::load(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(&loaded, trainer.policy());
}

/// About one training in 20 ends with a policy that still falls, and math functions differ in the last digit between
/// platforms, so each has its own unlucky seeds. After a failure the next two have to succeed.
#[test]
fn external_environments_learn_too() {
    let good = |seed| {
        let score = train_outside(seed);
        println!("seed {seed}: {score:?}");
        score.failure_rate <= 0.1 && score.mean_return > 430.0
    };
    // One success in the first place is what is expected; after a failure both others have to make up for it.
    assert!(good(4) || good(5) && good(6));
}

/// Drive the learner through its external interface, the way Python and C do.
fn train_outside(seed: u64) -> Score {
    use learn::env::End;
    use learn::rng::Rng;
    let config = Config { envs: 32, seed, ..Config::for_env("cartpole") };
    let (n, horizon) = (config.envs, config.horizon);
    let mut learner = Learner::new(5, 1, config);
    let mut rng = Rng::new(seed);
    let mut envs: Vec<_> = (0..n).map(|_| envs::make("cartpole").unwrap()).collect();
    let mut obs = vec![0.0; 5 * n];
    for (e, o) in envs.iter_mut().zip(obs.chunks_mut(5)) {
        e.reset(&mut rng);
        e.observe(o);
    }
    let mut act = vec![0.0; n];
    assert!(learner.learn(&obs).is_err(), "learning without data must fail");
    for _ in 0..60 {
        for _ in 0..horizon {
            learner.act(&obs, &mut act).unwrap();
            let (mut r, mut term, mut trunc) = (vec![0.0; n], vec![0; n], vec![0; n]);
            let mut last = vec![0.0; 5 * n];
            for i in 0..n {
                let out = envs[i].step(&act[i..i + 1], &mut rng);
                r[i] = out.reward;
                envs[i].observe(&mut last[5 * i..5 * i + 5]);
                term[i] = (out.end == End::Failed) as u8;
                trunc[i] = (out.end == End::TimeLimit) as u8;
                if out.end != End::No {
                    envs[i].reset(&mut rng);
                }
                envs[i].observe(&mut obs[5 * i..5 * i + 5]);
            }
            learner.record(&r, &term, &trunc, Some(&last)).unwrap();
        }
        assert!(learner.act(&obs, &mut act).is_err(), "a full rollout must be learned from");
        learner.learn(&obs).unwrap();
    }
    evaluate(&learner.policy, &mut *envs[0], 20, 9)
}

#[test]
fn checkpoints_restore_the_optimizer_and_reject_damage() {
    let new = || Trainer::new(|| envs::make("cartpole").unwrap(), Config::for_env("cartpole"));
    let path = std::env::temp_dir().join(format!("bourbon-ckpt-{}.policy", std::process::id()));
    let mut a = new();
    for _ in 0..3 {
        a.iterate();
    }
    a.save(&path).unwrap();
    let (mut b, mut c) = (new(), new());
    b.resume(&path).unwrap();
    c.resume(&path).unwrap();
    assert_eq!(b.learner.iteration(), 3);
    // Two resumes of one checkpoint are bit-identical.
    for _ in 0..2 {
        b.iterate();
        c.iterate();
    }
    assert_eq!(b.policy(), c.policy());
    let bytes = std::fs::read(&path).unwrap();
    for cut in [0, 7, 11, 100, bytes.len() / 2, bytes.len() - 1] {
        std::fs::write(&path, &bytes[..cut]).unwrap();
        assert!(new().resume(&path).is_err(), "accepted {cut} bytes");
    }
    std::fs::remove_file(&path).unwrap();
}
