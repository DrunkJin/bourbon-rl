//! The C ABI. See `include/bourbon.h` for the documented contract.
//!
//! Every fallible function returns 0 or -1 and leaves a message for `rl_last_error`.
//! Array arguments carry their element count, so size mistakes become errors.
#![allow(clippy::missing_safety_doc)] // The header documents pointer rules for all functions.

use crate::batch::{fits, threads_or_all, EnvBatch, Field, SimBatch, StepOut};
use crate::gpu::{Engine, GpuLearner};
use crate::live::Live;
use crate::run;
use learn::ppo::{Config, Learner, Stats};
use learn::{envs, nn::Tape, policy::Policy};
use media::{Recording, VideoOptions};
use physics::*;
use std::cell::RefCell;
use std::ffi::{c_char, c_int, CStr, CString};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Once, PoisonError};

pub const ABI_VERSION: u32 = 1;

thread_local! {
    static ERROR: RefCell<CString> = RefCell::default();
}
/// What went wrong last, on any thread: worlds are stepped on threads of their own.
static PANIC: Mutex<Option<String>> = Mutex::new(None);

/// Run `f`; turn errors and panics into -1 plus a message, never an abort.
fn guard(f: impl FnOnce() -> Result<(), String>) -> c_int {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            let text = info
                .payload()
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| info.payload().downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "internal error".into());
            // Threads that wait for others only repeat that something went wrong there.
            let mut last = PANIC.lock().unwrap_or_else(PoisonError::into_inner);
            if last.is_none() || !text.contains("scoped thread panicked") {
                *last = Some(text);
            }
        }));
    });
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| {
        Err(PANIC.lock().unwrap_or_else(PoisonError::into_inner).take().unwrap_or_else(|| "internal error".into()))
    });
    match result {
        Ok(()) => 0,
        Err(e) => {
            let text = CString::new(e.replace('\0', " ")).unwrap();
            ERROR.with(|x| *x.borrow_mut() = text);
            -1
        }
    }
}

unsafe fn text<'a>(p: *const c_char, what: &str) -> Result<&'a str, String> {
    if p.is_null() {
        return Err(format!("{what} is NULL"));
    }
    CStr::from_ptr(p).to_str().map_err(|_| format!("{what} is not valid UTF-8"))
}
unsafe fn optional<'a>(p: *const c_char, what: &str) -> Result<Option<&'a str>, String> {
    if p.is_null() { Ok(None) } else { text(p, what).map(Some) }
}
unsafe fn handle<'a, T>(p: *const T) -> Result<&'a T, String> {
    p.as_ref().ok_or_else(|| "the handle is NULL".into())
}
unsafe fn handle_mut<'a, T>(p: *mut T) -> Result<&'a mut T, String> {
    p.as_mut().ok_or_else(|| "the handle is NULL".into())
}
fn check<T>(p: *const T, len: usize, want: usize, what: &str) -> Result<(), String> {
    if len != want {
        return Err(format!("{what}: expected {want} values, got {len}"));
    }
    if p.is_null() && want > 0 {
        return Err(format!("{what} is NULL"));
    }
    Ok(())
}
unsafe fn input<'a, T>(p: *const T, len: usize, want: usize, what: &str) -> Result<&'a [T], String> {
    check(p, len, want, what)?;
    Ok(if want == 0 { &[] } else { std::slice::from_raw_parts(p, want) })
}
unsafe fn output<'a, T>(p: *mut T, len: usize, want: usize, what: &str) -> Result<&'a mut [T], String> {
    check(p, len, want, what)?;
    Ok(if want == 0 { &mut [] } else { std::slice::from_raw_parts_mut(p, want) })
}
unsafe fn give<T>(out: *mut *mut T, value: T) -> Result<(), String> {
    *handle_mut(out)? = Box::into_raw(Box::new(value));
    Ok(())
}
unsafe fn vec3(p: *const f64, default: V3) -> Result<V3, String> {
    if p.is_null() {
        return Ok(default);
    }
    let x = [*p, *p.add(1), *p.add(2)];
    finite("each value of a position, axis, or other vector", &x)?;
    Ok(v3(x[0], x[1], x[2]))
}
fn finite(what: &str, x: &[f64]) -> Result<(), String> {
    x.iter().find(|x| !x.is_finite()).map_or(Ok(()), |x| Err(format!("{what} must be a finite number, got {x}")))
}
/// Where `rl_model_*` puts the number of what it made.
unsafe fn number<'a>(id: *mut usize) -> Result<&'a mut usize, String> {
    id.as_mut().ok_or_else(|| "id is NULL".into())
}
/// A policy file, or the one in a run folder.
fn policy_file(path: &str) -> std::path::PathBuf {
    let path = std::path::Path::new(path);
    if path.is_dir() { path.join("latest.policy") } else { path.into() }
}
unsafe fn quat(p: *const f64) -> Result<Quat, String> {
    if p.is_null() {
        return Ok(Quat::IDENTITY);
    }
    let x = [*p, *p.add(1), *p.add(2), *p.add(3)];
    finite("each value of a quaternion", &x)?;
    // Squares of very large or small values would leave the range of numbers.
    let most = x.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
    if most == 0.0 {
        return Err("the quaternion is zero".into());
    }
    Ok(Quat { w: x[0] / most, v: v3(x[1] / most, x[2] / most, x[3] / most) }.normalized())
}

#[no_mangle]
pub extern "C" fn rl_abi_version() -> u32 {
    ABI_VERSION
}

/// Can this processor run a library built with `-C target-cpu=x86-64-v3` (AVX2 and what came with it)?
#[no_mangle]
pub extern "C" fn rl_cpu_is_v3() -> c_int {
    #[cfg(target_arch = "x86_64")]
    macro_rules! has {
        ($($name:tt)*) => { ($(is_x86_feature_detected!($name))&&*) as c_int };
    }
    #[cfg(target_arch = "x86_64")]
    return has!("avx" "avx2" "bmi1" "bmi2" "f16c" "fma" "lzcnt" "movbe");
    #[cfg(not(target_arch = "x86_64"))]
    0
}

/// Message of the last failure on this thread. Valid until the next failing call.
#[no_mangle]
pub extern "C" fn rl_last_error() -> *const c_char {
    ERROR.with(|e| e.borrow().as_ptr())
}

/// Name of built-in task `i`, or NULL past the end.
#[no_mangle]
pub extern "C" fn rl_task_name(i: usize) -> *const c_char {
    static NAMES: std::sync::OnceLock<Vec<CString>> = std::sync::OnceLock::new();
    let names = NAMES.get_or_init(|| envs::NAMES.map(|n| CString::new(n).unwrap()).to_vec());
    names.get(i).map_or(std::ptr::null(), |n| n.as_ptr())
}

/// Default number of training iterations of a built-in task; 0 for an unknown name.
#[no_mangle]
pub unsafe extern "C" fn rl_task_iterations(task: *const c_char) -> usize {
    match text(task, "task") {
        Ok(t) if envs::NAMES.contains(&t) => run::Options::for_task(t).iterations,
        _ => 0,
    }
}

/// Seconds between control steps of a built-in environment; 0 for NULL.
#[no_mangle]
pub unsafe extern "C" fn rl_env_control_dt(env: *const EnvBatch) -> f64 {
    env.as_ref().and_then(|e| e.env(0)).map_or(0.0, |e| e.control_dt())
}

macro_rules! destroy {
    ($($name:ident: $t:ty),* $(,)?) => {$(
        #[no_mangle]
        pub unsafe extern "C" fn $name(p: *mut $t) {
            if !p.is_null() {
                drop(Box::from_raw(p));
            }
        }
    )*};
}
destroy! {
    rl_env_free: EnvBatch, rl_model_free: Model, rl_sim_free: SimBatch,
    rl_learner_free: Learner, rl_policy_free: Policy, rl_recorder_free: Recording,
    rl_live_free: Live,
}

// ---------------------------------------------------------------- built-in environments

#[no_mangle]
pub unsafe extern "C" fn rl_env_create(
    task: *const c_char,
    count: usize,
    seed: u64,
    threads: usize,
    out: *mut *mut EnvBatch,
) -> c_int {
    guard(|| give(out, EnvBatch::new(text(task, "task")?, count, seed, threads)?))
}

#[no_mangle]
pub unsafe extern "C" fn rl_env_size(
    env: *const EnvBatch,
    count: *mut usize,
    obs_dim: *mut usize,
    act_dim: *mut usize,
) -> c_int {
    guard(|| {
        let e = handle(env)?;
        for (p, v) in [(count, e.len()), (obs_dim, e.obs_dim), (act_dim, e.act_dim)] {
            if let Some(p) = p.as_mut() {
                *p = v;
            }
        }
        Ok(())
    })
}

/// Restart all environments. `seed` may be NULL to continue the random streams.
#[no_mangle]
pub unsafe extern "C" fn rl_env_reset(
    env: *mut EnvBatch,
    seed: *const u64,
    obs: *mut f32,
    obs_len: usize,
) -> c_int {
    guard(|| {
        let e = handle_mut(env)?;
        let obs = output(obs, obs_len, e.len() * e.obs_dim, "observations")?;
        e.reset(seed.as_ref().copied(), obs);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn rl_env_step(
    env: *mut EnvBatch,
    actions: *const f32,
    actions_len: usize,
    obs: *mut f32,
    obs_len: usize,
    reward: *mut f32,
    terminated: *mut u8,
    truncated: *mut u8,
    count: usize,
    final_obs: *mut f32,
    final_obs_len: usize,
) -> c_int {
    guard(|| {
        let e = handle_mut(env)?;
        let (n, no) = (e.len(), e.obs_dim);
        let actions = input(actions, actions_len, n * e.act_dim, "actions")?;
        if let Some(i) = actions.iter().position(|a| !a.is_finite()) {
            return Err(format!("action {i} is {}", actions[i]));
        }
        let mut spare = vec![];
        let final_obs = if final_obs.is_null() {
            spare.resize(n * no, 0.0);
            &mut spare[..]
        } else {
            output(final_obs, final_obs_len, n * no, "final observations")?
        };
        let out = StepOut {
            obs: output(obs, obs_len, n * no, "observations")?,
            reward: output(reward, count, n, "rewards")?,
            terminated: output(terminated, count, n, "terminated")?,
            truncated: output(truncated, count, n, "truncated")?,
            final_obs,
        };
        e.step(actions, out);
        Ok(())
    })
}

// ---------------------------------------------------------------- custom models

#[no_mangle]
pub unsafe extern "C" fn rl_model_create(out: *mut *mut Model) -> c_int {
    guard(|| give(out, Model::new()))
}

/// `integrator`: 0 semi-implicit, 1 RK4. `gravity` may be NULL for the default.
#[no_mangle]
pub unsafe extern "C" fn rl_model_options(
    model: *mut Model,
    dt: f64,
    gravity: *const f64,
    integrator: c_int,
    solver_iterations: usize,
    self_collision: c_int,
) -> c_int {
    guard(|| {
        let m = handle_mut(model)?;
        if !(dt > 0.0 && dt <= 0.1) {
            return Err(format!("dt must be between 0 and 0.1 seconds, got {dt}"));
        }
        // Nothing is changed before all of it is known to be right.
        let gravity = vec3(gravity, m.gravity)?;
        let integrator = match integrator {
            0 => Integrator::SemiImplicit,
            1 if m.sleep_speed > 0.0 => return Err("bodies can only sleep with the default integrator, not with rk4".to_string()),
            1 => Integrator::Rk4,
            other => return Err(format!("unknown integrator {other}")),
        };
        if solver_iterations > 100_000 {
            return Err(format!("solver_iterations must be at most 100000, got {solver_iterations}"));
        }
        (m.dt, m.gravity, m.integrator) = (dt, gravity, integrator);
        m.solver_iterations = solver_iterations.max(1);
        m.self_collision = self_collision != 0;
        Ok(())
    })
}

/// Loose bodies that stay slower than `speed` (m/s) for `seconds` fall asleep until something touches or pushes
/// them: see `Model::sleep_speed`. `speed` 0 turns it off, as it is without this call.
#[no_mangle]
pub unsafe extern "C" fn rl_model_sleep(model: *mut Model, speed: f64, seconds: f64) -> c_int {
    guard(|| {
        let m = handle_mut(model)?;
        if !(speed >= 0.0 && speed.is_finite()) {
            return Err(format!("the speed below which bodies fall asleep must be 0 or more, got {speed}"));
        }
        if !(seconds >= 0.0 && seconds.is_finite()) {
            return Err(format!("the time after which bodies fall asleep must be 0 seconds or more, got {seconds}"));
        }
        if speed > 0.0 && m.integrator != Integrator::SemiImplicit {
            return Err("bodies can only sleep with the default integrator, not with rk4".to_string());
        }
        (m.sleep_speed, m.sleep_time) = (speed, seconds);
        Ok(())
    })
}

/// Add a body to `parent` (0 is the world). `position` and `quaternion` may be NULL.
#[no_mangle]
pub unsafe extern "C" fn rl_model_body(
    model: *mut Model,
    parent: usize,
    position: *const f64,
    quaternion: *const f64,
    id: *mut usize,
) -> c_int {
    guard(|| {
        let (m, id) = (handle_mut(model)?, number(id)?);
        let q = quat(quaternion)?;
        let b = m.body(parent, vec3(position, V3::ZERO)?);
        m.bodies[b].local.q = q;
        *id = b;
        Ok(())
    })
}

/// Set mass properties directly: `inertia` is xx, yy, zz, xy, xz, yz about `com`.
#[no_mangle]
pub unsafe extern "C" fn rl_model_mass(
    model: *mut Model,
    body: usize,
    mass: f64,
    com: *const f64,
    inertia: *const f64,
) -> c_int {
    guard(|| {
        let m = handle_mut(model)?;
        let i = input(inertia, 6, 6, "inertia")?;
        finite("the inertia", i)?;
        if !(mass >= 0.0 && mass.is_finite()) {
            return Err(format!("the mass must be 0 or more, got {mass}"));
        }
        let i = M3 { c: [v3(i[0], i[3], i[4]), v3(i[3], i[1], i[5]), v3(i[4], i[5], i[2])] };
        m.set_mass(body, mass, vec3(com, V3::ZERO)?, i);
        Ok(())
    })
}

/// `kind`: 0 free, 1 hinge, 2 slide. No limit when `lower >= upper`.
#[no_mangle]
pub unsafe extern "C" fn rl_model_joint(
    model: *mut Model,
    body: usize,
    kind: c_int,
    axis: *const f64,
    anchor: *const f64,
    lower: f64,
    upper: f64,
    damping: f64,
    stiffness: f64,
    armature: f64,
    id: *mut usize,
) -> c_int {
    guard(|| {
        let axis = vec3(axis, V3::Z)?;
        if !(axis.norm() > 1e-9) {
            return Err("the joint axis is zero".into());
        }
        let mut j = match kind {
            0 => Joint::free(),
            1 => Joint::hinge(axis),
            2 => Joint::slide(axis),
            other => return Err(format!("unknown joint kind {other}")),
        }
        .anchor(vec3(anchor, V3::ZERO)?)
        .damping(damping)
        .stiffness(stiffness)
        .armature(armature);
        finite("damping, stiffness, and armature each", &[damping, stiffness, armature])?;
        if damping < 0.0 || stiffness < 0.0 || armature < 0.0 {
            return Err("damping, stiffness, and armature must not be negative".into());
        }
        if lower.is_nan() || upper.is_nan() {
            return Err(format!("the limits must be numbers, got {lower} and {upper}"));
        }
        if kind == 0 && (stiffness > 0.0 || lower < upper) {
            return Err("a free joint has no spring and no limits".into());
        }
        if lower < upper {
            j = j.limit(lower, upper);
        }
        let id = number(id)?; // Before anything is made.
        *id = handle_mut(model)?.joint(body, j);
        Ok(())
    })
}

/// Passive forces of a hinge or slide: `rest` is where its spring is relaxed, `friction` the dry
/// friction in N or N m.
#[no_mangle]
pub unsafe extern "C" fn rl_model_joint_passive(
    model: *mut Model,
    joint: usize,
    rest: f64,
    friction: f64,
) -> c_int {
    guard(|| {
        let joints = &mut handle_mut(model)?.joints;
        let j = joints.get_mut(joint).ok_or_else(|| format!("joint {joint} does not exist"))?;
        if !(friction >= 0.0 && friction.is_finite() && rest.is_finite()) {
            return Err("rest must be finite, and friction must not be negative".into());
        }
        if j.kind == JointKind::Free {
            return Err("free joints have no springs or dry friction".into());
        }
        (j.rest, j.friction) = (rest, friction);
        Ok(())
    })
}

/// Let two geoms collide. After the first call, only pairs given this way do.
#[no_mangle]
pub unsafe extern "C" fn rl_model_pair(
    model: *mut Model,
    geom_a: usize,
    geom_b: usize,
    friction: f64,
) -> c_int {
    guard(|| {
        if !(friction >= 0.0 && friction.is_finite()) {
            return Err("friction must not be negative".into());
        }
        handle_mut(model)?.pair(geom_a, geom_b, friction);
        Ok(())
    })
}

/// `shape`: 0 plane, 1 sphere (radius), 2 capsule (radius, half length along z),
/// 3 box (half sizes). `size` has three values; unused ones are ignored.
#[no_mangle]
pub unsafe extern "C" fn rl_model_geom(
    model: *mut Model,
    body: usize,
    shape: c_int,
    size: *const f64,
    position: *const f64,
    quaternion: *const f64,
    mass: f64,
    friction: f64,
    bounce: f64,
    color: *const f32,
    collide: c_int,
    id: *mut usize,
) -> c_int {
    guard(|| {
        let s = if shape == 0 { V3::ZERO } else { vec3(input(size, 3, 3, "size")?.as_ptr(), V3::ZERO)? };
        let (shape, used) = match shape {
            0 => (Shape::Plane, 0),
            1 => (Shape::Sphere { r: s.x }, 1),
            2 => (Shape::Capsule { r: s.x, half: s.y }, 2),
            3 => (Shape::Box { half: s }, 3),
            other => return Err(format!("unknown shape {other}")),
        };
        if s.array()[..used].iter().any(|v| !(*v > 0.0 && v.is_finite())) {
            return Err("shape sizes must be positive".into());
        }
        if !(0.0..=1.0).contains(&bounce) {
            return Err(format!("bounce must be between 0 and 1, got {bounce}"));
        }
        finite("mass and friction each", &[mass, friction])?;
        if mass < 0.0 || friction < 0.0 {
            return Err("mass and friction must not be negative".into());
        }
        let mut g = Geom::new(shape, mass)
            .at(vec3(position, V3::ZERO)?)
            .rotated(quat(quaternion)?)
            .friction(friction)
            .bounce(bounce);
        if !color.is_null() {
            g = g.color([*color, *color.add(1), *color.add(2)]);
        }
        g.collide = collide != 0;
        let id = number(id)?;
        *id = handle_mut(model)?.geom(body, g);
        Ok(())
    })
}

/// Convex hull of `count` points (three values each): what a mesh collides as. It gets at most
/// `corners` corners, from 4 to 64; 0 means 64. The pose is that of the frame of the points.
#[no_mangle]
pub unsafe extern "C" fn rl_model_hull(
    model: *mut Model,
    body: usize,
    points: *const f64,
    count: usize,
    corners: usize,
    position: *const f64,
    quaternion: *const f64,
    mass: f64,
    friction: f64,
    bounce: f64,
    color: *const f32,
    collide: c_int,
    id: *mut usize,
) -> c_int {
    guard(|| {
        let len = count.checked_mul(3).ok_or("too many points")?;
        let points: Vec<V3> =
            input(points, len, len, "points")?.chunks_exact(3).map(|p| v3(p[0], p[1], p[2])).collect();
        if !(0.0..=1.0).contains(&bounce) {
            return Err(format!("bounce must be between 0 and 1, got {bounce}"));
        }
        finite("mass and friction each", &[mass, friction])?;
        if mass < 0.0 || friction < 0.0 {
            return Err("mass and friction must not be negative".into());
        }
        let mut g = Geom::hull(&points, if corners == 0 { hull::MAX_CORNERS } else { corners }, mass)?
            .friction(friction)
            .bounce(bounce);
        g.local = Pose { p: vec3(position, V3::ZERO)?, q: quat(quaternion)? } * g.local;
        if !color.is_null() {
            g = g.color([*color, *color.add(1), *color.add(2)]);
        }
        g.collide = collide != 0;
        let id = number(id)?;
        *id = handle_mut(model)?.geom(body, g);
        Ok(())
    })
}

/// Height field: `heights` is ny rows of nx values, first node at (`x`, `y`).
#[no_mangle]
pub unsafe extern "C" fn rl_model_terrain(
    model: *mut Model,
    nx: usize,
    ny: usize,
    cell: f64,
    x: f64,
    y: f64,
    heights: *const f32,
    heights_len: usize,
) -> c_int {
    guard(|| {
        let want = nx.checked_mul(ny).ok_or("terrain is too large")?;
        let h = input(heights, heights_len, want, "heights")?.to_vec();
        if h.iter().any(|h| !h.is_finite()) {
            return Err("terrain heights must be finite".into());
        }
        finite("the cell size and the place of the terrain each", &[cell, x, y])?;
        handle_mut(model)?.add_terrain(Arc::new(Terrain::new(nx, ny, cell, (x, y), h)));
        Ok(())
    })
}

/// `drive`: 0 force (gain * ctrl), 1 position (gain * (ctrl - q)).
#[no_mangle]
pub unsafe extern "C" fn rl_model_actuator(
    model: *mut Model,
    joint: usize,
    drive: c_int,
    gain: f64,
    max_force: f64,
    id: *mut usize,
) -> c_int {
    guard(|| {
        let drive = match drive {
            0 => Drive::Force { gear: gain },
            1 => Drive::Position { kp: gain },
            other => return Err(format!("unknown drive {other}")),
        };
        if !(max_force >= 0.0) {
            return Err("max_force must not be negative".into());
        }
        finite("the gain", &[gain])?;
        let id = number(id)?;
        *id = handle_mut(model)?.actuator(joint, drive, max_force);
        Ok(())
    })
}

/// Let an actuator also pull with -damping times the speed of its joint. All of it together stays within max_force.
#[no_mangle]
pub unsafe extern "C" fn rl_model_actuator_damping(model: *mut Model, id: usize, damping: f64) -> c_int {
    guard(|| {
        if !(damping >= 0.0 && damping.is_finite()) {
            return Err("the damping of a motor must not be negative".into());
        }
        let m = handle_mut(model)?;
        m.actuators.get_mut(id).ok_or_else(|| format!("no actuator {id}"))?.damping = damping;
        Ok(())
    })
}

// ---------------------------------------------------------------- batched simulation

/// Create `count` copies of a model. The model handle stays usable and must still be freed.
#[no_mangle]
pub unsafe extern "C" fn rl_sim_create(
    model: *const Model,
    count: usize,
    threads: usize,
    out: *mut *mut SimBatch,
) -> c_int {
    guard(|| {
        let model = Arc::new(handle(model)?.clone().finalize());
        give(out, SimBatch::new(model, count, threads)?)
    })
}

/// Create `count` copies of a model on the graphics chip. `engine` comes from `rl_gpu_engine` of
/// the bourbon_gpu library, which must stay loaded.
#[no_mangle]
pub unsafe extern "C" fn rl_sim_create_gpu(
    model: *const Model,
    count: usize,
    engine: *const Engine,
    out: *mut *mut SimBatch,
) -> c_int {
    guard(|| {
        let model = Arc::new(handle(model)?.clone().finalize());
        give(out, SimBatch::on_gpu(model, count, *handle(engine)?)?)
    })
}

/// Values per simulation of `field` (0 q, 1 v, 2 position, 3 quaternion, 4 linear velocity,
/// 5 angular velocity, 6 contact force; 7 is the actuator count). 0 for unknown fields.
#[no_mangle]
pub unsafe extern "C" fn rl_sim_width(sim: *const SimBatch, field: c_int) -> usize {
    let Some(s) = sim.as_ref() else { return 0 };
    if field == 7 {
        return s.model.actuators.len();
    }
    usize::try_from(field).ok().and_then(|f| Field::ALL.get(f)).map_or(0, |f| f.width(&s.model))
}

#[no_mangle]
pub unsafe extern "C" fn rl_sim_step(
    sim: *mut SimBatch,
    ctrl: *const f64,
    ctrl_len: usize,
    substeps: usize,
) -> c_int {
    guard(|| {
        let s = handle_mut(sim)?;
        let want = s.len() * s.model.actuators.len();
        let ctrl = input(ctrl, ctrl_len, want, "controls")?;
        if ctrl.iter().any(|c| !c.is_finite()) {
            return Err("controls must be finite".into());
        }
        s.step(ctrl, substeps)
    })
}

#[no_mangle]
pub unsafe extern "C" fn rl_sim_read(
    sim: *const SimBatch,
    field: c_int,
    out: *mut f64,
    out_len: usize,
) -> c_int {
    guard(|| {
        let s = handle(sim)?;
        let f = usize::try_from(field).ok().and_then(|f| Field::ALL.get(f).copied());
        let f = f.ok_or_else(|| format!("unknown field {field}"))?;
        s.read(f, output(out, out_len, s.len() * f.width(&s.model), "state")?)
    })
}

/// Rotate the rows of `v` (x, y, z) by the quaternions `q` (w, x, y, z), or back if `back` is not 0.
#[no_mangle]
pub unsafe extern "C" fn rl_rotate(q: *const f64, q_len: usize, v: *mut f64, v_len: usize, back: c_int) -> c_int {
    guard(|| {
        if !v_len.is_multiple_of(3) {
            return Err(format!("vectors need 3 values each, got {v_len} in total"));
        }
        let q = input(q, q_len, v_len / 3 * 4, "quaternions")?;
        for (q, v) in q.chunks_exact(4).zip(output(v, v_len, v_len, "vectors")?.chunks_exact_mut(3)) {
            let q = quat(q.as_ptr())?;
            let turned = (if back != 0 { q.conj() } else { q }).rotate(v3(v[0], v[1], v[2]));
            v.copy_from_slice(&[turned.x, turned.y, turned.z]);
        }
        Ok(())
    })
}

/// Force on `body` from `other`, averaged over the last step, world frame: count x 3.
#[no_mangle]
pub unsafe extern "C" fn rl_sim_contact(
    sim: *const SimBatch,
    body: usize,
    other: usize,
    out: *mut f64,
    out_len: usize,
) -> c_int {
    guard(|| {
        let s = handle(sim)?;
        let bodies = s.model.bodies.len();
        if body >= bodies || other >= bodies {
            return Err(format!("the model has {bodies} bodies; got {body} and {other}"));
        }
        s.contact(body, other, output(out, out_len, s.len() * 3, "forces")?)
    })
}

/// Fastest approach of two bodies that touched in the last step (m/s), or 0: count values.
#[no_mangle]
pub unsafe extern "C" fn rl_sim_impact(
    sim: *const SimBatch,
    body: usize,
    other: usize,
    out: *mut f64,
    out_len: usize,
) -> c_int {
    guard(|| {
        let s = handle(sim)?;
        let bodies = s.model.bodies.len();
        if body >= bodies || other >= bodies {
            return Err(format!("the model has {bodies} bodies; got {body} and {other}"));
        }
        s.impact(body, other, output(out, out_len, s.len(), "speeds")?)
    })
}

/// Overwrite q and v where `mask` is nonzero. Contacts and time restart there.
#[no_mangle]
pub unsafe extern "C" fn rl_sim_write(
    sim: *mut SimBatch,
    mask: *const u8,
    mask_len: usize,
    q: *const f64,
    q_len: usize,
    v: *const f64,
    v_len: usize,
) -> c_int {
    guard(|| {
        let s = handle_mut(sim)?;
        let n = s.len();
        let mask = input(mask, mask_len, n, "mask")?;
        let q = input(q, q_len, n * s.model.nq, "q")?;
        let v = input(v, v_len, n * s.model.nv, "v")?;
        if q.iter().chain(v).any(|x| !x.is_finite()) {
            return Err("q and v must be finite".into());
        }
        for j in s.model.joints.iter().filter(|j| j.kind == physics::JointKind::Free) {
            let zero = |q: &[f64]| q[j.qadr + 3..j.qadr + 7].iter().map(|x| x * x).sum::<f64>() < 1e-12;
            if q.chunks_exact(s.model.nq).zip(mask).any(|(q, m)| *m != 0 && zero(q)) {
                return Err("the quaternion of a free body must not be all zeros; (1, 0, 0, 0) means not turned".into());
            }
        }
        s.write(mask, q, v)
    })
}

/// Move a body that has no joints and is attached to the world, where `mask` is nonzero.
/// It stays there until the next rl_sim_write. `poses` is count x 7: position, quaternion wxyz.
#[no_mangle]
pub unsafe extern "C" fn rl_sim_place(
    sim: *mut SimBatch,
    mask: *const u8,
    mask_len: usize,
    body: usize,
    poses: *const f64,
    poses_len: usize,
) -> c_int {
    guard(|| {
        let s = handle_mut(sim)?;
        let n = s.len();
        let mask = input(mask, mask_len, n, "mask")?;
        let poses = input(poses, poses_len, n * 7, "poses")?;
        if !s.model.stands_still(body) {
            return Err(format!("body {body} has joints or is not attached to the world"));
        }
        for x in poses.chunks_exact(7).zip(mask).filter(|(_, m)| **m != 0).map(|(x, _)| x) {
            let size: f64 = x[3..].iter().map(|x| x * x).sum();
            if x.iter().any(|x| !x.is_finite()) || size < 1e-12 {
                return Err("poses must be finite, with a nonzero quaternion".into());
            }
        }
        s.place(mask, body, poses)
    })
}

/// Move bodies that have no joints and are attached to the world at a given velocity, whatever
/// they touch or carry, until changed or rl_sim_write: count x bodies x 6 (linear velocity of
/// the origin, angular velocity). Must be zero for all other bodies.
#[no_mangle]
pub unsafe extern "C" fn rl_sim_move(sim: *mut SimBatch, v: *const f64, v_len: usize) -> c_int {
    guard(|| {
        let s = handle_mut(sim)?;
        let nb = s.model.bodies.len();
        let v = input(v, v_len, s.len() * nb * 6, "velocities")?;
        for (i, x) in v.chunks_exact(6).enumerate() {
            if x.iter().any(|x| !x.is_finite()) {
                return Err("velocities must be finite".into());
            }
            if x.iter().any(|x| *x != 0.0) && !s.model.stands_still(i % nb) {
                return Err(format!("body {} has joints or is not attached to the world", i % nb));
            }
        }
        s.glide(v)
    })
}

/// Persistent external force and torque per body, world frame: count x bodies x 6.
#[no_mangle]
pub unsafe extern "C" fn rl_sim_wrench(sim: *mut SimBatch, w: *const f64, w_len: usize) -> c_int {
    guard(|| {
        let s = handle_mut(sim)?;
        let w = input(w, w_len, s.len() * s.model.bodies.len() * 6, "wrenches")?;
        if w.iter().any(|x| !x.is_finite()) {
            return Err("wrenches must be finite".into());
        }
        s.wrench(w)
    })
}

// ---------------------------------------------------------------- learning

/// Training statistics of one iteration. NaN marks values that do not apply.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RlStats {
    pub iteration: f64,
    pub total_steps: f64,
    pub reward_per_step: f64,
    pub episode_return: f64,
    pub episode_length: f64,
    pub kl: f64,
    pub learning_rate: f64,
    pub std: f64,
    pub level: f64,
    pub sim_seconds: f64,
    pub learn_seconds: f64,
}

impl From<&Stats> for RlStats {
    fn from(s: &Stats) -> RlStats {
        RlStats {
            iteration: s.iteration as f64,
            total_steps: s.total_steps as f64,
            reward_per_step: s.reward_per_step as f64,
            episode_return: s.mean_return as f64,
            episode_length: s.mean_length as f64,
            kl: s.kl as f64,
            learning_rate: s.lr as f64,
            std: s.std as f64,
            level: s.level.map_or(f64::NAN, |l| l as f64),
            sim_seconds: s.rollout_seconds,
            learn_seconds: s.update_seconds,
        }
    }
}

/// Learning settings. Zero (or a zeroed struct) selects the default of each field.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RlConfig {
    pub envs: usize,
    pub horizon: usize,
    pub epochs: usize,
    pub minibatches: usize,
    /// Units per hidden layer, and the number of hidden layers.
    pub hidden_units: usize,
    pub hidden_layers: usize,
    pub threads: usize,
    pub seed: u64,
    pub gamma: f64,
    pub lambda: f64,
    pub clip: f64,
    pub learning_rate: f64,
    pub target_kl: f64,
    pub entropy: f64,
}

impl RlConfig {
    fn over(&self, mut c: Config) -> Result<Config, String> {
        let set = |to: &mut usize, v: usize| {
            if v > 0 {
                *to = v;
            }
        };
        set(&mut c.envs, self.envs);
        set(&mut c.horizon, self.horizon);
        fits(c.envs, c.horizon.saturating_mul(4))?;  // The rewards alone.
        set(&mut c.epochs, self.epochs);
        set(&mut c.minibatches, self.minibatches);
        c.threads = threads_or_all(self.threads);
        if self.seed > 0 {
            c.seed = self.seed;
        }
        let units = if self.hidden_units > 0 { self.hidden_units } else { c.hidden[0] };
        let layers = if self.hidden_layers > 0 { self.hidden_layers } else { c.hidden.len() };
        if units > 4096 || layers > 8 {
            return Err(format!("network of {layers} x {units} is too large"));
        }
        c.hidden = vec![units; layers];
        for (to, v, name) in [
            (&mut c.gamma, self.gamma, "gamma"),
            (&mut c.lambda, self.lambda, "lambda"),
            (&mut c.clip, self.clip, "clip"),
            (&mut c.lr, self.learning_rate, "learning_rate"),
            (&mut c.target_kl, self.target_kl, "target_kl"),
            (&mut c.entropy, self.entropy, "entropy"),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("{name} must be between 0 and 1, got {v}"));
            }
            if v > 0.0 {
                *to = v as f32;
            }
        }
        Ok(c)
    }
}

unsafe fn config(p: *const RlConfig, base: Config) -> Result<Config, String> {
    p.as_ref().map_or(Ok(base.clone()), |c| c.over(base))
}

#[no_mangle]
pub unsafe extern "C" fn rl_learner_create(
    obs_dim: usize,
    act_dim: usize,
    settings: *const RlConfig,
    out: *mut *mut Learner,
) -> c_int {
    guard(|| {
        if !(1..=65536).contains(&obs_dim) || !(1..=65536).contains(&act_dim) {
            return Err(format!("unsupported sizes: {obs_dim} observations, {act_dim} actions"));
        }
        give(out, Learner::new(obs_dim, act_dim, config(settings, Config::for_env(""))?))
    })
}

/// Learn to pick one of `choices[k]` options for each of `heads` choices.
#[no_mangle]
pub unsafe extern "C" fn rl_learner_create_choices(
    obs_dim: usize,
    choices: *const usize,
    heads: usize,
    settings: *const RlConfig,
    out: *mut *mut Learner,
) -> c_int {
    guard(|| {
        let choices = input(choices, heads, heads, "choices")?;
        let fits = choices.iter().all(|c| (2..=4096).contains(c));
        if !(1..=65536).contains(&obs_dim) || !(1..=256).contains(&heads) || !fits {
            return Err("every choice needs 2 to 4096 options".into());
        }
        let base = Config { entropy: 0.01, ..Config::for_env("") };
        give(out, Learner::with_choices(obs_dim, choices, config(settings, base)?))
    })
}

/// Environments and steps per iteration that this learner expects.
#[no_mangle]
pub unsafe extern "C" fn rl_learner_size(p: *const Learner, envs: *mut usize, horizon: *mut usize) -> c_int {
    guard(|| {
        let l = handle(p)?;
        *handle_mut(envs)? = l.config.envs;
        *handle_mut(horizon)? = l.config.horizon;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn rl_learner_act(
    p: *mut Learner,
    obs: *const f32,
    obs_len: usize,
    actions: *mut f32,
    actions_len: usize,
) -> c_int {
    guard(|| {
        let l = handle_mut(p)?;
        let (n, no, na) = (l.config.envs, l.policy.obs_dim(), l.policy.act_dim());
        l.act(
            input(obs, obs_len, n * no, "observations")?,
            output(actions, actions_len, n * na, "actions")?,
        )
    })
}

/// `final_obs` may be NULL when no environment was truncated.
#[no_mangle]
pub unsafe extern "C" fn rl_learner_record(
    p: *mut Learner,
    reward: *const f32,
    terminated: *const u8,
    truncated: *const u8,
    count: usize,
    final_obs: *const f32,
    final_obs_len: usize,
) -> c_int {
    guard(|| {
        let l = handle_mut(p)?;
        let (n, no) = (l.config.envs, l.policy.norm.mean.len());
        let last = if final_obs.is_null() {
            None
        } else {
            Some(input(final_obs, final_obs_len, n * no, "final observations")?)
        };
        l.record(
            input(reward, count, n, "rewards")?,
            input(terminated, count, n, "terminated")?,
            input(truncated, count, n, "truncated")?,
            last,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn rl_learner_update(
    p: *mut Learner,
    next_obs: *const f32,
    next_obs_len: usize,
    stats: *mut RlStats,
) -> c_int {
    guard(|| {
        let l = handle_mut(p)?;
        let want = l.config.envs * l.policy.norm.mean.len();
        let s = l.learn(input(next_obs, next_obs_len, want, "observations")?)?;
        if let Some(out) = stats.as_mut() {
            *out = (&s).into();
        }
        Ok(())
    })
}

/// Learn on the graphics chip from now on. `engine` as in `rl_sim_create_gpu`.
#[no_mangle]
pub unsafe extern "C" fn rl_learner_use_gpu(p: *mut Learner, engine: *const Engine) -> c_int {
    guard(|| {
        let l = handle_mut(p)?;
        l.learn_on(Box::new(GpuLearner::new(*handle(engine)?)?));
        Ok(())
    })
}

/// Name of the graphics chip and how it is driven, such as "Apple M1 (Metal)".
#[no_mangle]
pub unsafe extern "C" fn rl_gpu_name(engine: *const Engine, out: *mut c_char, out_len: usize) -> c_int {
    guard(|| {
        let name = crate::gpu::describe(handle(engine)?)?;
        let to = output(out.cast::<u8>(), out_len, out_len, "name")?;
        let n = name.len().min(out_len.saturating_sub(1));
        to[..n].copy_from_slice(&name.as_bytes()[..n]);
        if let Some(end) = to.get_mut(n) {
            *end = 0;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn rl_learner_save(p: *const Learner, path: *const c_char) -> c_int {
    guard(|| {
        let path = text(path, "path")?;
        handle(p)?.save(path.as_ref()).map_err(|e| format!("cannot write {path}: {e}"))
    })
}

#[no_mangle]
pub unsafe extern "C" fn rl_learner_resume(p: *mut Learner, path: *const c_char) -> c_int {
    guard(|| {
        let path = text(path, "path")?;
        let l = handle_mut(p)?;
        l.resume(&policy_file(path)).map(|_| ()).map_err(|e| format!("cannot resume from {path}: {e}"))
    })
}

/// Copy of the learner's current policy, for playing while training continues.
#[no_mangle]
pub unsafe extern "C" fn rl_learner_policy(p: *const Learner, out: *mut *mut Policy) -> c_int {
    guard(|| give(out, handle(p)?.policy.clone()))
}

#[no_mangle]
pub unsafe extern "C" fn rl_policy_load(path: *const c_char, out: *mut *mut Policy) -> c_int {
    guard(|| {
        let path = text(path, "path")?;
        give(out, Policy::load(&policy_file(path)).map_err(|e| format!("cannot load {path}: {e}"))?)
    })
}

/// Write an ONNX model: input "obs", output "action", both with one row per observation.
#[no_mangle]
pub unsafe extern "C" fn rl_policy_export(p: *const Policy, path: *const c_char) -> c_int {
    guard(|| {
        let path = text(path, "path")?;
        if let Some(folder) = std::path::Path::new(path).parent() {
            let _ = std::fs::create_dir_all(folder);
        }
        handle(p)?.export(path.as_ref()).map_err(|e| format!("cannot write {path}: {e}"))
    })
}

#[no_mangle]
pub unsafe extern "C" fn rl_policy_size(p: *const Policy, obs_dim: *mut usize, act_dim: *mut usize) -> c_int {
    guard(|| {
        let p = handle(p)?;
        *handle_mut(obs_dim)? = p.norm.mean.len();
        *handle_mut(act_dim)? = p.act_dim();
        Ok(())
    })
}

/// Best actions (no exploration noise) for `count` observations.
#[no_mangle]
pub unsafe extern "C" fn rl_policy_act(
    p: *const Policy,
    count: usize,
    obs: *const f32,
    obs_len: usize,
    actions: *mut f32,
    actions_len: usize,
) -> c_int {
    guard(|| {
        let p = handle(p)?;
        let (no, na) = (p.obs_dim(), p.act_dim());
        let mut x = input(obs, obs_len, count.checked_mul(no).ok_or("too many observations")?, "observations")?.to_vec();
        if x.iter().any(|x| !x.is_finite()) {
            return Err("observations must be finite".into());
        }
        let out = output(actions, actions_len, count * na, "actions")?;
        p.norm.apply(&mut x);
        let mut tape = Tape::default();
        p.actor.forward(&x, count, &mut tape);
        for (o, a) in tape.output().chunks_exact(p.out_dim()).zip(out.chunks_exact_mut(na)) {
            p.best(o, a);
        }
        Ok(())
    })
}

/// Options for `rl_train`. Zero or NULL selects the default of each field.
#[repr(C)]
pub struct RlTrain {
    pub config: RlConfig,
    pub iterations: usize,
    pub dir: *const c_char,
    pub resume: *const c_char,
    /// Port or address of the live view.
    pub live: *const c_char,
    /// "off", "replay", "video", or "both".
    pub record: *const c_char,
    pub record_every: usize,
    pub clip_seconds: f64,
    pub keep: usize,
}

/// Called after every iteration; return nonzero to stop early.
pub type RlReport = Option<unsafe extern "C" fn(*const RlStats, *mut std::ffi::c_void) -> c_int>;

/// Train a built-in task. Writes the run directory into `dir_out` when it is not NULL.
#[no_mangle]
pub unsafe extern "C" fn rl_train(
    task: *const c_char,
    options: *const RlTrain,
    report: RlReport,
    user: *mut std::ffi::c_void,
    dir_out: *mut c_char,
    dir_len: usize,
) -> c_int {
    guard(|| {
        let task = text(task, "task")?;
        run::make(task)?;
        let mut o = run::Options::for_task(task);
        // Before the work, not after it: the name of a run is short, a directory given has its own length.
        let given = options.as_ref().map_or(Ok(None), |x| optional(x.dir, "dir"))?;
        if !dir_out.is_null() && dir_len < given.map_or(64, |d| d.len() + 1) {
            return Err(format!("the buffer for the run directory is too small: {dir_len} bytes; give 4096"));
        }
        if let Some(x) = options.as_ref() {
            o.config = x.config.over(o.config)?;
            if x.iterations > 0 {
                o.iterations = x.iterations;
                o.record_every = x.iterations.div_ceil(10);
            }
            o.dir = optional(x.dir, "dir")?.map(PathBuf::from);
            o.resume = optional(x.resume, "resume")?.map(PathBuf::from);
            o.live = optional(x.live, "live")?.map(String::from);
            if let Some(r) = optional(x.record, "record")? {
                o.record = run::Record::parse(r)?;
            }
            if x.record_every > 0 {
                o.record_every = x.record_every;
            }
            if x.clip_seconds > 0.0 {
                o.clip_seconds = x.clip_seconds;
            }
            o.keep = x.keep;
        }
        let dir = run::train(task, &o, |s| {
            report.is_none_or(|f| f(&RlStats::from(s), user) == 0)
        })?;
        if !dir_out.is_null() {
            let name = dir.to_string_lossy();
            if name.len() + 1 > dir_len {
                return Err("the buffer for the run directory is too small".into());
            }
            std::ptr::copy_nonoverlapping(name.as_ptr(), dir_out.cast(), name.len());
            *dir_out.add(name.len()) = 0;
        }
        Ok(())
    })
}

// ---------------------------------------------------------------- recording and live view

/// Start a recording of one simulation of a batch.
#[no_mangle]
pub unsafe extern "C" fn rl_recorder_create(
    sim: *const SimBatch,
    fps: f64,
    title: *const c_char,
    distance: f64,
    out: *mut *mut Recording,
) -> c_int {
    guard(|| {
        if !(1.0..=240.0).contains(&fps) {
            return Err(format!("frame rate must be between 1 and 240, got {fps}"));
        }
        let mut r = Recording::new(&*handle(sim)?.view(0)?, fps, text(title, "title")?);
        if distance > 0.0 {
            r.distance = distance;
        }
        give(out, r)
    })
}

/// Same, for a batch of built-in environments.
#[no_mangle]
pub unsafe extern "C" fn rl_recorder_create_env(
    env: *const EnvBatch,
    title: *const c_char,
    out: *mut *mut Recording,
) -> c_int {
    guard(|| {
        let batch = handle(env)?;
        let e = batch.env(0).ok_or("the batch is empty")?;
        let mut r = Recording::new(e.sim(), 1.0 / e.control_dt(), text(title, "title")?);
        r.distance = batch.distance;
        give(out, r)
    })
}

/// Where the camera stands around the focus: `yaw` around z and `pitch` above the ground (rad), and how far away (m); a distance of 0 keeps it.
#[no_mangle]
pub unsafe extern "C" fn rl_recorder_look(r: *mut Recording, yaw: f64, pitch: f64, distance: f64) -> c_int {
    guard(|| {
        if !(yaw.is_finite() && pitch.abs() < 1.5 && distance >= 0.0 && distance.is_finite()) {
            return Err(format!("the camera needs a pitch between -1.5 and 1.5 and a distance that is not negative, got {pitch} and {distance}"));
        }
        let r = handle_mut(r)?;
        (r.yaw, r.pitch) = (yaw, pitch);
        if distance > 0.0 {
            r.distance = distance;
        }
        Ok(())
    })
}

/// Add a frame. The camera follows `focus`; `goal` marks a target and may be NULL.
#[no_mangle]
pub unsafe extern "C" fn rl_recorder_push(
    r: *mut Recording,
    sim: *const SimBatch,
    index: usize,
    focus: *const f64,
    goal: *const f64,
) -> c_int {
    guard(|| {
        let r = handle_mut(r)?;
        let s = &*handle(sim)?.view(index)?;
        if !Arc::ptr_eq(&s.model, &r.model) {
            return Err("the recording belongs to a different batch".into());
        }
        let goal = (!goal.is_null()).then(|| vec3(goal, V3::ZERO)).transpose()?;
        r.push(s, vec3(focus, V3::ZERO)?, goal);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn rl_recorder_push_env(
    r: *mut Recording,
    env: *const EnvBatch,
    index: usize,
) -> c_int {
    guard(|| {
        let e = handle(env)?.env(index).ok_or(format!("no environment {index}"))?;
        let r = handle_mut(r)?;
        if e.sim().model.bodies.len() != r.model.bodies.len() {
            return Err("the recording belongs to a different task".into());
        }
        r.push(e.sim(), e.focus(), e.goal());
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn rl_recorder_save_html(r: *const Recording, path: *const c_char) -> c_int {
    guard(|| {
        let path = text(path, "path")?;
        if handle(r)?.frames.is_empty() {
            return Err("the recording has no frames".into());
        }
        handle(r)?.save_html(path.as_ref()).map_err(|e| format!("cannot write {path}: {e}"))
    })
}

/// Zero selects the default size, camera distance, or thread count.
#[no_mangle]
pub unsafe extern "C" fn rl_recorder_save_mp4(
    r: *const Recording,
    path: *const c_char,
    width: usize,
    height: usize,
    distance: f64,
    threads: usize,
) -> c_int {
    guard(|| {
        let path = text(path, "path")?;
        let r = handle(r)?;
        let d = VideoOptions { distance: r.distance, yaw: r.yaw, pitch: r.pitch, ..Default::default() };
        let o = VideoOptions {
            width: if width > 0 { width } else { d.width },
            height: if height > 0 { height } else { d.height },
            distance: if distance > 0.0 { distance } else { d.distance },
            threads: threads_or_all(threads),
            ..d
        };
        r.save_mp4(path.as_ref(), &o).map_err(|e| format!("cannot write {path}: {e}"))
    })
}

/// Serve a live view at a port ("8080", this machine only) or address ("0.0.0.0:8080").
/// `port_out` receives the port in use; pass port 0 to let the system choose.
#[no_mangle]
pub unsafe extern "C" fn rl_live_create(
    at: *const c_char,
    title: *const c_char,
    curves: *const c_char,
    port_out: *mut u16,
    out: *mut *mut Live,
) -> c_int {
    guard(|| {
        let live = {
            let curves = optional(curves, "curves")?.unwrap_or("");
            let names: Vec<&str> = curves.split(',').filter(|n| !n.is_empty()).collect();
            Live::start(text(at, "address")?, text(title, "title")?, &names)?
        };
        if let Some(p) = port_out.as_mut() {
            *p = live.address.port();
        }
        give(out, live)
    })
}

#[no_mangle]
pub unsafe extern "C" fn rl_live_point(
    l: *const Live,
    iteration: usize,
    rewards: *const f64,
    count: usize,
) -> c_int {
    guard(|| {
        let r = input(rewards, count, count, "rewards")?;
        handle(l)?.point(iteration, r.iter().map(|x| *x as f32).collect());
        Ok(())
    })
}

/// 1 when a browser is watching and would like a clip of `iteration`, otherwise 0.
#[no_mangle]
pub unsafe extern "C" fn rl_live_wanted(l: *const Live, iteration: usize) -> c_int {
    l.as_ref().is_some_and(|l| l.wants_clip(iteration)) as c_int
}

#[no_mangle]
pub unsafe extern "C" fn rl_live_clip(l: *const Live, iteration: usize, r: *const Recording) -> c_int {
    guard(|| {
        handle(l)?.clip(iteration, handle(r)?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn rl_live_done(l: *const Live) -> c_int {
    guard(|| {
        handle(l)?.done();
        Ok(())
    })
}
