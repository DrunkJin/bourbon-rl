//! Training runs on disk: checkpoints, a log, and clips recorded while training goes on.
//!
//! runs/<name>/latest.policy   policy plus optimizer state, for `resume`
//! runs/<name>/log.csv         one row per iteration
//! runs/<name>/clips/iter_00050.{html,mp4}   only when recording is on

use crate::live::Live;
use learn::env::{End, Env};
use learn::envs;
use learn::nn::Tape;
use learn::policy::Policy;
use learn::ppo::{Config, Stats, Trainer};
use learn::rng::Rng;
use media::{Recording, VideoOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;

/// Clips show the same start conditions every time, so progress is comparable.
const CLIP_SEED: u64 = 7;

/// What to keep on disk while training. A 3D replay is a small HTML file that costs almost
/// nothing to make; video has to be drawn and encoded on the CPU.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Record {
    #[default]
    Off,
    Replay,
    Video,
    Both,
}

impl Record {
    pub fn parse(s: &str) -> Result<Record, String> {
        Ok(match s {
            "off" => Record::Off,
            "replay" => Record::Replay,
            "video" => Record::Video,
            "both" => Record::Both,
            _ => return Err(format!("record must be off, replay, video, or both, not `{s}`")),
        })
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub config: Config,
    pub iterations: usize,
    /// Run directory. `None` picks a fresh `runs/<task>`.
    pub dir: Option<PathBuf>,
    pub resume: Option<PathBuf>,
    pub record: Record,
    /// Iterations between recorded clips; the first and last policy are always recorded.
    pub record_every: usize,
    pub clip_seconds: f64,
    /// Delete the oldest clips beyond this many. 0 keeps all.
    pub keep: usize,
    /// Serve a live view at this port or address.
    pub live: Option<String>,
}

impl Options {
    pub fn for_task(task: &str) -> Options {
        let iterations = Config::default_iterations(task);
        Options {
            config: Config::for_env(task),
            iterations,
            dir: None,
            resume: None,
            record: Record::Off,
            record_every: iterations.div_ceil(10),
            clip_seconds: 8.0,
            keep: 0,
            live: None,
        }
    }
}

pub fn make(task: &str) -> Result<Box<dyn Env>, String> {
    envs::make(task)
        .ok_or_else(|| format!("unknown task `{task}`. Available: {}", envs::NAMES.join(", ")))
}

/// Train a built-in task. `report` sees every iteration and returns false to stop early.
pub fn train(
    task: &str,
    o: &Options,
    mut report: impl FnMut(&Stats) -> bool,
) -> Result<PathBuf, String> {
    make(task)?;
    crate::batch::fits(o.config.envs, size_of::<physics::Sim>())?;
    let mut trainer = Trainer::new(|| envs::make(task).unwrap(), o.config.clone());
    if let Some(p) = &o.resume {
        let p = if p.is_dir() { &p.join("latest.policy") } else { p };
        trainer.resume(p).map_err(|e| format!("cannot resume from {}: {e}", p.display()))?;
    }
    // Only now: a run that cannot start leaves no empty folder.
    let dir = o.dir.clone().unwrap_or_else(|| fresh_dir(task));
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let same = |a: &Path| a.canonicalize().ok() == dir.canonicalize().ok();
    let own = dir.join("latest.policy").canonicalize().ok();
    if !o.resume.as_ref().is_some_and(|p| same(p) || own.is_some() && p.canonicalize().ok() == own) {
        // An earlier run in this folder stays, under other names.
        for (name, end) in [("latest", "policy"), ("log", "csv")] {
            let file = dir.join(format!("{name}.{end}"));
            if file.exists() {
                let free = (1..).map(|k| dir.join(format!("{name}-{k}.{end}"))).find(|p| !p.exists()).unwrap();
                std::fs::rename(&file, &free).map_err(|e| format!("cannot rename {}: {e}", file.display()))?;
            }
        }
    }
    let mut log = Log::open(&dir)?;
    let live = o.live.as_deref().map(|at| Live::start(at, task, &[])).transpose()?;
    if let Some(l) = &live {
        println!("live view: http://{}", l.address);
    }
    let wanted = o.record != Record::Off || live.is_some();
    let clips = wanted.then(|| ClipWriter::start(task, &dir, o, live.clone()));
    let latest = dir.join("latest.policy");
    let save = |t: &Trainer| {
        t.save(&latest).map_err(|e| format!("cannot write {}: {e}", latest.display()))
    };
    if let Some(c) = &clips {
        c.request(trainer.policy(), trainer.learner.iteration(), o.record != Record::Off);
    }

    for i in 1..=o.iterations {
        let stats = trainer.iterate();
        log.write(&stats)?;
        let last = i == o.iterations;
        let stopped = !report(&stats);
        if i == 1 || i % 25 == 0 || last || stopped {
            save(&trainer)?;
        }
        if let Some(c) = &clips {
            let keep = o.record != Record::Off
                && (last || stopped || i % o.record_every.max(1) == 0);
            let show = live.as_ref().is_some_and(|l| {
                l.stats(&stats);
                l.wants_clip(stats.iteration) && !c.busy.load(Ordering::Relaxed)
            });
            if keep || show || (live.is_some() && (last || stopped)) {
                c.request(trainer.policy(), stats.iteration, keep);
            }
        }
        if stopped {
            break;
        }
    }
    if let Some(c) = clips {
        c.finish();
    }
    if let Some(l) = live {
        l.done();
    }
    Ok(dir)
}

/// `runs/<task>`, or `runs/<task>-2` and so on: never overwrite an earlier run.
pub fn fresh_dir(task: &str) -> PathBuf {
    let name = |k: usize| {
        PathBuf::from("runs").join(if k == 1 { task.to_string() } else { format!("{task}-{k}") })
    };
    (1..).map(name).find(|p| !p.exists()).unwrap()
}

/// Policy of the most recent run of `task`.
pub fn latest_policy(task: &str) -> Option<PathBuf> {
    let mut found = vec![];
    for entry in std::fs::read_dir("runs").ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let suffix = name.strip_prefix(task).map(|s| s.strip_prefix('-').unwrap_or(s).to_string());
        if suffix.is_some_and(|s| s.chars().all(|c| c.is_ascii_digit())) {
            let path = entry.path().join("latest.policy");
            if let Ok(t) = path.metadata().and_then(|m| m.modified()) {
                found.push((t, path));
            }
        }
    }
    found.into_iter().max().map(|f| f.1)
}

struct Log(std::fs::File);

impl Log {
    fn open(dir: &Path) -> Result<Log, String> {
        let path = dir.join("log.csv");
        let new = !path.exists();
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        if new {
            writeln!(file, "iteration,steps,reward_per_step,episode_return,episode_length,kl,lr,std,level,sim_seconds,learn_seconds")
                .map_err(|e| e.to_string())?;
        }
        Ok(Log(file))
    }
    fn write(&mut self, s: &Stats) -> Result<(), String> {
        let level = s.level.map_or(String::new(), |l| format!("{l:.3}"));
        writeln!(
            self.0,
            "{},{},{:.5},{:.3},{:.1},{:.5},{:.2e},{:.3},{level},{:.3},{:.3}",
            s.iteration, s.total_steps, s.reward_per_step, s.mean_return, s.mean_length, s.kl,
            s.lr, s.std, s.rollout_seconds, s.update_seconds
        )
        .map_err(|e| format!("cannot write the log: {e}"))
    }
}

struct Job {
    policy: Policy,
    iteration: usize,
    /// Write it to disk, rather than only showing it live.
    keep: bool,
}

/// Records clips on a background thread, so training does not wait for them.
struct ClipWriter {
    jobs: mpsc::SyncSender<Job>,
    worker: JoinHandle<()>,
    busy: Arc<AtomicBool>,
}

impl ClipWriter {
    fn start(task: &str, dir: &Path, o: &Options, live: Option<Live>) -> ClipWriter {
        let (jobs, inbox) = mpsc::sync_channel::<Job>(64);
        let (task, dir, o) = (task.to_string(), dir.join("clips"), o.clone());
        let busy = Arc::new(AtomicBool::new(false));
        let flag = busy.clone();
        let worker = std::thread::spawn(move || {
            for job in inbox {
                flag.store(true, Ordering::Relaxed);
                let title = format!("{task}  iter {}", job.iteration);
                let result = record(&task, Some(&job.policy), o.clip_seconds, CLIP_SEED, &title)
                    .and_then(|r| {
                        if let Some(l) = &live {
                            l.clip(job.iteration, &r);
                        }
                        if job.keep {
                            let base = dir.join(format!("iter_{:05}", job.iteration));
                            save(&r, &base, o.record, &VideoOptions { threads: 2, ..view(&task) })?;
                            prune(&dir, o.keep);
                        }
                        Ok(())
                    });
                // A failed clip must not end a long training run.
                if let Err(e) = result {
                    eprintln!("clip for iteration {} failed: {e}", job.iteration);
                }
                flag.store(false, Ordering::Relaxed);
            }
        });
        ClipWriter { jobs, worker, busy }
    }
    fn request(&self, policy: &Policy, iteration: usize, keep: bool) {
        let job = Job { policy: policy.clone(), iteration, keep };
        if self.jobs.try_send(job).is_err() {
            eprintln!("clip for iteration {iteration} skipped: the recorder is behind");
        }
    }
    fn finish(self) {
        drop(self.jobs);
        if self.worker.join().is_err() {
            eprintln!("the clip recorder crashed; the policy is saved");
        }
    }
}

/// Delete the oldest `iter_*` clips beyond `keep` iterations.
pub fn prune(dir: &Path, keep: usize) {
    if keep == 0 {
        return;
    }
    let mut stems: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| Some(e.path().file_stem()?.to_str()?.to_string()))
        .filter(|s| s.strip_prefix("iter_").is_some_and(|n| n.parse::<u64>().is_ok()))
        .collect();
    stems.sort();
    stems.dedup();
    for old in &stems[..stems.len().saturating_sub(keep)] {
        for kind in ["html", "mp4"] {
            let _ = std::fs::remove_file(dir.join(format!("{old}.{kind}")));
        }
    }
}

/// Camera defaults that frame each built-in task.
pub fn view(task: &str) -> VideoOptions {
    let distance = match task {
        "cartpole" => 5.0,
        "arm" => 2.2,
        "drone" => 2.4,
        t if t.starts_with("biped") => 3.2,
        _ => 2.2,
    };
    VideoOptions { distance, ..Default::default() }
}

/// Play a policy (or zero actions) and keep its motion.
pub fn record(
    task: &str,
    policy: Option<&Policy>,
    seconds: f64,
    seed: u64,
    title: &str,
) -> Result<Recording, String> {
    let mut env = make(task)?;
    if let Some(p) = policy {
        if p.norm.mean.len() != env.obs_dim() || p.act_dim() != env.act_dim() || !p.choices.is_empty() {
            return Err("the policy was trained for a different task".into());
        }
    }
    if !(seconds > 0.0 && seconds <= 600.0) {
        return Err(format!("clip length must be between 0 and 600 seconds, got {seconds}"));
    }
    let mut rng = Rng::new(seed);
    env.reset(&mut rng);
    let (mut obs, mut act) = (vec![0.0; env.obs_dim()], vec![0.0; env.act_dim()]);
    let mut tape = Tape::default();
    // Record at 25 or 30 fps-like rates by skipping control steps.
    let skip = (1.0 / 30.0 / env.control_dt()).round().max(1.0) as usize;
    let mut r = Recording::new(env.sim(), 1.0 / (skip as f64 * env.control_dt()), title);
    r.distance = view(task).distance;
    for i in 0..(seconds / env.control_dt()).ceil() as usize {
        if i % skip == 0 {
            r.push(env.sim(), env.focus(), env.goal());
        }
        if let Some(p) = policy {
            env.observe(&mut obs);
            p.act(&obs, &mut tape, &mut act);
        }
        if env.step(&act, &mut rng).end != End::No {
            env.reset(&mut rng);
        }
    }
    Ok(r)
}

/// Write `<base>.html`, `<base>.mp4`, or both.
pub fn save(r: &Recording, base: &Path, what: Record, o: &VideoOptions) -> Result<(), String> {
    let fail = |e: std::io::Error| format!("cannot write {}: {e}", base.display());
    if matches!(what, Record::Replay | Record::Both) {
        r.save_html(&base.with_extension("html")).map_err(fail)?;
    }
    if matches!(what, Record::Video | Record::Both) {
        r.save_mp4(&base.with_extension("mp4"), o).map_err(fail)?;
    }
    Ok(())
}
