//! `bourbon`: train, evaluate, benchmark, and watch the built-in tasks.

mod png;
mod render;
mod viewer;

use learn::env::{End, Env};
use learn::envs;
use learn::policy::Policy;
use learn::ppo::evaluate;
use learn::rng::Rng;
use bourbon_core::run;
use std::path::{Path, PathBuf};
use std::time::Instant;

const USAGE: &str = "\
usage: bourbon <command> [options]

  list                       show the built-in tasks
  train <task>               train, saving policy and log to runs/<task>
      --iters N  --envs N  --seed N  --threads N
      --dir DIR              choose the run directory
      --resume FILE          continue from a saved policy
      --live PORT            watch in a browser while training (add ADDR: for remote access)
      --record KIND          keep clips: off (default), replay (small 3D HTML), video, both
      --record-every N  --clip-seconds N  --keep N (newest clips only)
  replay <task>              save a 3D HTML replay    --policy FILE  --seconds N  --seed N  --out NAME
  video <task>               save an MP4
      --policy FILE  --seconds N  --seed N  --out NAME  --width N  --height N
  view <task>                watch live in a window   --policy FILE  --seed N
  eval <task>                score a policy           --policy FILE  --episodes N
  shot <task>                save one PNG frame       --policy FILE  --seed N  --step N  --out FILE
  bench <task>               measure simulation speed

Without --policy, the most recent run of the task is used, or zero actions.";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(message) = run(&args) {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}

/// `--name value` options after the command and task.
struct Options<'a>(Vec<(&'a str, &'a str)>);

impl<'a> Options<'a> {
    fn parse(args: &'a [String], allowed: &[&str]) -> Result<Self, String> {
        let mut out = vec![];
        for pair in args.chunks(2) {
            let name = pair[0].strip_prefix("--").ok_or(format!("unexpected `{}`", pair[0]))?;
            if !allowed.contains(&name) {
                return Err(format!("unknown option --{name}\n\n{USAGE}"));
            }
            let value = pair.get(1).ok_or(format!("--{name} needs a value"))?;
            out.push((name, value.as_str()));
        }
        Ok(Options(out))
    }
    fn text(&self, name: &str) -> Option<&'a str> {
        self.0.iter().rev().find(|o| o.0 == name).map(|o| o.1)
    }
    fn number(&self, name: &str) -> Result<Option<usize>, String> {
        self.text(name)
            .map(|v| v.parse().map_err(|_| format!("--{name}: `{v}` is not a whole number")))
            .transpose()
    }
    fn positive(&self, name: &str) -> Result<Option<usize>, String> {
        match self.number(name)? {
            Some(0) => Err(format!("--{name} must be at least 1")),
            n => Ok(n),
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let Some(command) = args.first() else {
        println!("{USAGE}");
        return Ok(());
    };
    match command.as_str() {
        "list" => {
            for name in envs::NAMES {
                let e = envs::make(name).unwrap();
                println!("{name:<16} observations {:>3}  actions {:>2}", e.obs_dim(), e.act_dim());
            }
            return Ok(());
        }
        "help" | "-h" | "--help" => {
            println!("{USAGE}");
            return Ok(());
        }
        "train" | "eval" | "bench" | "view" | "shot" | "video" | "replay" => {}
        other => return Err(format!("unknown command `{other}`\n\n{USAGE}")),
    }
    let task = args.get(1).ok_or(format!("`{command}` needs a task: {}", envs::NAMES.join(", ")))?;
    if envs::make(task).is_none() {
        return Err(format!("unknown task `{task}`. Available: {}", envs::NAMES.join(", ")));
    }
    let rest = &args[2..];
    match command.as_str() {
        "train" => {
            let names = ["iters", "envs", "seed", "threads", "dir", "resume", "live", "record",
                "record-every", "clip-seconds", "keep"];
            train(task, &Options::parse(rest, &names)?)
        }
        "video" | "replay" => {
            let names = ["policy", "seconds", "seed", "out", "width", "height"];
            let kind = if command == "video" { run::Record::Video } else { run::Record::Replay };
            save_clip(task, kind, &Options::parse(rest, &names)?)
        }
        "eval" => eval(task, &Options::parse(rest, &["policy", "episodes"])?),
        "view" => {
            let o = Options::parse(rest, &["policy", "seed"])?;
            viewer::run(task, player(task, &o)?)
        }
        "shot" => shot(task, &Options::parse(rest, &["policy", "seed", "step", "out"])?),
        _ => {
            Options::parse(rest, &[])?;
            bench(task);
            Ok(())
        }
    }
}

/// The requested policy, the latest trained one, or none.
fn find_policy(task: &str, o: &Options, env: &dyn Env) -> Result<Option<Policy>, String> {
    match o.text("policy").map(PathBuf::from).or_else(|| run::latest_policy(task)) {
        Some(path) => load_policy(&path, env).map(Some),
        None => Ok(None),
    }
}

fn load_policy(path: &Path, env: &dyn Env) -> Result<Policy, String> {
    let p = Policy::load(path).map_err(|e| format!("cannot load {}: {e}", path.display()))?;
    if p.norm.mean.len() != env.obs_dim() || p.act_dim() != env.act_dim() || !p.choices.is_empty() {
        return Err(format!("{} was trained for a different task", path.display()));
    }
    Ok(p)
}

fn train(task: &str, o: &Options) -> Result<(), String> {
    let mut run = run::Options::for_task(task);
    let c = &mut run.config;
    c.envs = o.positive("envs")?.unwrap_or(c.envs);
    c.threads = o.positive("threads")?.unwrap_or(c.threads);
    c.seed = o.number("seed")?.unwrap_or(c.seed as usize) as u64;
    if let Some(n) = o.positive("iters")? {
        run.iterations = n;
        run.record_every = n.div_ceil(10);
    }
    run.record = o.text("record").map_or(Ok(run.record), run::Record::parse)?;
    run.record_every = o.positive("record-every")?.unwrap_or(run.record_every);
    run.clip_seconds = o.positive("clip-seconds")?.map_or(run.clip_seconds, |s| s as f64);
    run.keep = o.number("keep")?.unwrap_or(run.keep);
    run.live = o.text("live").map(String::from);
    run.dir = Some(o.text("dir").map_or_else(|| run::fresh_dir(task), PathBuf::from));
    run.resume = o.text("resume").map(PathBuf::from);
    let dir = run.dir.clone().unwrap();
    let (envs, threads, iterations) = (run.config.envs, run.config.threads, run.iterations);
    println!("training {task}: {envs} envs, {threads} threads, {iterations} iterations");
    println!("saving to {}", dir.display());
    let start = Instant::now();
    let mut n = 0;
    run::train(task, &run, |s| {
        n += 1;
        if n % 10 == 0 || n == 1 || n == iterations {
            let level = s.level.map_or(String::new(), |l| format!("  level {l:.2}"));
            println!(
                "iter {:>4}  reward/step {:>6.3}  return {:>7.1}  length {:>5.0}{level}  \
                 kl {:.4}  sim {:.2}s learn {:.2}s  {:>5.0}s",
                s.iteration, s.reward_per_step, s.mean_return, s.mean_length, s.kl,
                s.rollout_seconds, s.update_seconds, start.elapsed().as_secs_f64(),
            );
        }
        true
    })?;
    println!("done: {}", dir.display());
    Ok(())
}

fn save_clip(task: &str, kind: run::Record, o: &Options) -> Result<(), String> {
    let policy = find_policy(task, o, &*run::make(task)?)?;
    let seconds = o.positive("seconds")?.unwrap_or(10) as f64;
    let seed = o.number("seed")?.unwrap_or(7) as u64;
    let mut look = run::view(task);
    look.width = o.positive("width")?.unwrap_or(look.width);
    look.height = o.positive("height")?.unwrap_or(look.height);
    let rec = run::record(task, policy.as_ref(), seconds, seed, task)?;
    let base = o.text("out").map_or(PathBuf::from(format!("runs/{task}")), PathBuf::from);
    let start = Instant::now();
    run::save(&rec, &base, kind, &look)?;
    let end = if kind == run::Record::Video { "mp4" } else { "html" };
    println!("saved {}.{end} ({:.1}s)", base.display(), start.elapsed().as_secs_f64());
    Ok(())
}

fn eval(task: &str, o: &Options) -> Result<(), String> {
    let mut env = envs::make(task).unwrap();
    let policy = find_policy(task, o, &*env)?
        .ok_or(format!("no trained policy: run `bourbon train {task}` or pass --policy"))?;
    let episodes = o.positive("episodes")?.unwrap_or(50);
    let s = evaluate(&policy, &mut *env, episodes, 12345);
    println!("{task}: {episodes} episodes, return {:.1}, failures {:.0}%", s.mean_return, 100.0 * s.failure_rate);
    println!("{}: final {:.4}, episode mean {:.4}", env.metric().0, s.final_metric, s.mean_metric);
    Ok(())
}

fn player(task: &str, o: &Options) -> Result<viewer::Player, String> {
    let env = envs::make(task).unwrap();
    let policy = find_policy(task, o, &*env)?;
    if policy.is_none() {
        eprintln!("no trained policy for {task}, using zero actions");
    }
    Ok(viewer::Player::new(env, policy, o.number("seed")?.unwrap_or(1) as u64))
}

fn shot(task: &str, o: &Options) -> Result<(), String> {
    const SIZE: (u32, u32) = (960, 600);
    let mut p = player(task, o)?;
    for _ in 0..o.number("step")?.unwrap_or(100) {
        p.step();
    }
    let rgb = render::snapshot(SIZE, &p.camera(), p.env.sim(), p.env.goal())?;
    let out = o.text("out").map_or(PathBuf::from(format!("runs/{task}.png")), PathBuf::from);
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    std::fs::write(&out, png::encode(SIZE.0, SIZE.1, &rgb))
        .map_err(|e| format!("cannot write {}: {e}", out.display()))?;
    println!("saved {}", out.display());
    Ok(())
}

fn bench(task: &str) {
    let count = |seconds: f64| {
        let mut env = envs::make(task).unwrap();
        let mut rng = Rng::new(7);
        env.reset(&mut rng);
        let mut action = vec![0.0; env.act_dim()];
        let (mut n, start) = (0u64, Instant::now());
        while start.elapsed().as_secs_f64() < seconds {
            for _ in 0..50 {
                action.iter_mut().for_each(|a| *a = 0.3 * rng.normal() as f32);
                if env.step(&action, &mut rng).end != End::No {
                    env.reset(&mut rng);
                }
                n += 1;
            }
        }
        (n as f64 / start.elapsed().as_secs_f64(), env.control_dt())
    };
    let (one, dt) = count(2.0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let all: f64 = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..threads).map(|_| s.spawn(|| count(2.0).0)).collect();
        jobs.into_iter().map(|j| j.join().unwrap()).sum()
    });
    println!(
        "{task:<16} 1 thread {one:>9.0} steps/s   {threads} threads {all:>9.0} steps/s   ({:.0}x real time)",
        all * dt
    );
}
