"""Find common mistakes in a task before spending time on training."""
import sysconfig
import traceback
from pathlib import Path

import numpy as np

from .env import join, make, misspelled, parts, rounded, split
from .gym import is_gym
from .world import HINGE


def check(task, seconds=4, num_envs=32, seed=1, verbose=True, threads=0):
    """Try a task with still and random actions. Returns a list of (level, message)."""
    found = []

    def say(level, text):
        if (level, text) not in found:
            found.append((level, text))

    try:
        _run(task, seconds, num_envs, seed, threads, say)
    except Exception as e:
        say("error", f"{type(e).__name__}: {e}{_where(e)}")
    if verbose:
        for level, text in found:
            print(f"[{level}] {text}")
        if not found:
            print("no problems found")
    return found


def own_lines(e):
    """The lines of the user's own code that an error went through."""
    others = [str(Path(p).resolve()) for p in (Path(__file__).parent, sysconfig.get_paths()["stdlib"])]
    return [f for f in traceback.extract_tb(e.__traceback__) if f.filename[0] != "<" and "site-packages" not in f.filename
            and not str(Path(f.filename).resolve()).startswith(tuple(others))]


def _where(e):
    steps = own_lines(e)
    return f" (line {steps[-1].lineno} of {Path(steps[-1].filename).name}, in {steps[-1].name})" if steps else ""


def _run(task, seconds, n, seed, threads, say):
    for name in ("seconds", "control_hz", "agents", "roles"):
        if isinstance(task, type) and hasattr(task, "_bourbon") and not callable(getattr(task, name, max)) \
                and getattr(task, name) != task._bourbon[name]:
            say("warning", f"`{name}` inside the class has no effect; write "
                           f"@bb.task(world, {name}={getattr(task, name)!r})")
    if isinstance(task, type) and not is_gym(task):
        for name, meant in misspelled(task):
            say("warning", f"nothing uses {task.__name__}.{name}; did you mean `{meant}`?")
    env = make(task, n, seed, threads)
    commands = _watch(env)
    kept = _arrays(env)
    if text := rounded(env):
        say("note", text)
    n = getattr(env, "worlds", env.num_envs)
    teams = parts(env)
    steps = max(20, round(seconds / env.control_dt))
    first, again = split(env, env.reset(seed)), split(env, env.reset(seed))
    if any(not np.array_equal(first[k], again[k]) for k in teams):
        say("error", "reset(seed) gives different observations each time; "
                     "use the `rng` argument for all randomness")
    if n > 1 and all(np.ptp(first[k].reshape(n, -1), axis=0).max() == 0 for k in teams):
        say("note", "every episode starts the same; use `rng` in reset() for variety, or "
                    "evaluate() repeats one episode with a trained policy")
    if hasattr(env, "sim"):
        _start_pose(env, say)

    rng = np.random.default_rng(seed)
    runs, ended, cut = {}, set(), False
    for mode in ("still", "random"):
        obs = split(env, env.reset(seed))
        seen, rewards = {k: [obs[k]] for k in teams}, {k: [] for k in teams}
        for step in range(steps):
            act = {}
            for k, t in teams.items():
                shape = (t.num_envs, t.act_dim)
                act[k] = np.zeros(shape) if mode == "still" else rng.integers(
                    0, t.choices, shape) if t.choices else rng.uniform(-1, 1, shape)
            _, reward, term, trunc, info = env.step(join(env, act))
            cut |= any(x.any() for x in split(env, trunc).values())
            reward, term = split(env, reward), split(env, term)
            last = split(env, info["final_obs"])
            for k in teams:
                of = f" of {k!r}" if k else ""
                for what, x in (("observe", last[k]), ("reward", reward[k])):
                    if not np.isfinite(x).all():
                        i = int(np.argwhere(~np.isfinite(x.reshape(len(x), -1)))[0][1])
                        where = f" (observation column {i})" if what == "observe" else ""
                        row = int(np.argwhere(~np.isfinite(x.reshape(len(x), -1)))[0][0])
                        say("error", f"{what}{of} returned nan or inf at step {step + 1}{where}, first in "
                                     f"row {row}; look for a division by 0, or a root or logarithm of "
                                     "a number below 0")
                        return
                if term[k].any():
                    ended.add(k)
                seen[k].append(last[k])
                rewards[k].append(reward[k])
                if step == 0 and term[k].mean() > .5:
                    say("error", "most episodes end on the first step; "
                                 "check terminated() against the start pose")
        runs[mode] = seen, rewards
    for name in _leaks(env, _arrays(env) - kept):
        say("warning", f"self.{name} keeps values from one episode to the next, because reset() sees only some of the environments; "
                       f"use memory = {{{name!r}: width}} in the class and s.{name}")
    _judge(env, commands, say)
    if is_gym(task) and not ended and not cut and not getattr(env.spec, "max_episode_steps", None):
        say("note", "no episode ended in this short trial, and nothing limits its length; if it may go on for ever, use "
                    "gymnasium.wrappers.TimeLimit")
    for k, t in teams.items():
        of = f" of {k!r}" if k else ""
        (s_obs, s_rew), (r_obs, r_rew) = (
            (np.array(o[k]), np.array(r[k])) for o, r in (runs["still"], runs["random"]))
        if np.allclose(s_obs, r_obs, atol=1e-7):
            say("error", f"actions do not change the observations{of}; "
                         "check the motors or control(), or observe what they move")
        both = np.concatenate([s_rew, r_rew])
        # The same reward every step still teaches, if episodes can end: survive, or finish soon.
        if np.ptp(both) < 1e-7 and not (k in ended and both.any()):
            if is_gym(task):
                say("note", "the reward never changed in this short trial")
            else:
                say("warning", f"the reward{of} is constant: {both.flat[0]:g} in every step of this short trial, without and with "
                               "random actions. Learning starts only once it changes. A reward for something rare needs luck to "
                               "be found: reward getting closer as well")
        everything = np.concatenate([s_obs, r_obs]).reshape(-1, t.obs_dim)
        flat = np.flatnonzero(np.ptp(everything, axis=0) < 1e-9)
        if len(flat):
            say("note", f"observation columns {flat[:12].tolist()}{of} never change")
        if (big := np.abs(both).max()) > 100:
            say("warning", f"rewards{of} reach {big:.3g}; keep them around 1 per step")


def _arrays(env):
    """Names of arrays that the task keeps on `self`, one row per environment."""
    task = getattr(env, "task", None)
    return {k for k, x in getattr(task, "__dict__", {}).items() if isinstance(x, np.ndarray) and x.ndim and len(x) == env.worlds}


def _kept(x, depth=4):
    """A copy of something on `self`, as far as arrays go, also within some lists and dicts."""
    if not depth:
        return x
    if isinstance(x, np.ndarray):
        return x.copy()
    if type(x) in (list, tuple):
        return type(x)(_kept(v, depth - 1) for v in x)
    return {k: _kept(v, depth - 1) for k, v in x.items()} if type(x) is dict else x


def _leaks(env, names):
    """Those of them that the task reads before it writes them again: spoil them and see what comes out."""
    if not names:
        return []
    found, still = [], join(env, {k: np.zeros((t.num_envs, t.act_dim)) for k, t in parts(env).items()})
    before = {k: _kept(x) for k, x in vars(env.task).items()}
    for name in sorted(names):
        x = getattr(env.task, name)
        if x.dtype.kind != "f":
            continue
        setattr(env.task, name, np.full_like(x, np.nan))
        try:
            for _ in range(2):  # It may reach the results through another one, a step later.
                _, reward, _, _, info = env.step(still)
                results = [*split(env, reward).values(), *split(env, info["final_obs"]).values()]
                if any(np.isnan(r).any() for r in results):
                    found.append(name)
                    break
        except Exception:
            pass  # Something in it takes no nan. That says nothing about where it comes from.
        vars(env.task).clear()  # What the nan reached must not count for the next one.
        vars(env.task).update({k: _kept(v) for k, v in before.items()})
    return found


def _watch(env):
    """Keep the largest and smallest commands that control() gives."""
    seen = []
    if not hasattr(getattr(env, "task", None), "control"):
        return seen
    control = env._control

    def watched():
        ctrl = control()
        if ctrl is not None and np.shape(ctrl) == (env.worlds, env.sim.nu):
            now = np.min(ctrl, 0), np.max(ctrl, 0)
            seen[:] = [np.minimum(seen[0], now[0]), np.maximum(seen[1], now[1])] if seen else now
        return ctrl

    env._control = watched
    return seen


def _judge(env, commands, say):
    """Commands that motors cut off are often newtons or degrees."""
    if not commands:
        return
    limits = {j["name"]: (j["lo"], j["hi"]) for b in env.sim.world.bodies for j in b.joints}
    for m, lo, hi in zip(env.sim.world.motors, *commands):
        name, far = m["joint"], max(-lo, hi)
        if m["kind"] == "force" and far > 1.05:
            say("note", f"control() gives the motor of {name!r} up to {far:.3g}, but commands are cut to -1..1, where 1 is a "
                        f"force of {abs(m['gain']):g}; divide forces by that")
        elif m["kind"] == "position" and limits[name][0] < limits[name][1]:
            low, high = limits[name]
            if lo < low - (high - low) or hi > high + (high - low):
                say("note", f"control() sends the servo of {name!r} to {lo if low - lo > hi - high else hi:.3g}, far outside the "
                            f"limits {low:.3g}..{high:.3g} of the joint; targets are in radians or meters")


def _start_pose(env, say):
    """Contacts and limits at the start: a body stuck in the ground jumps at step one."""
    sim, world = env.sim, env.sim.world
    q = sim.read("q")
    moves = {0: False}
    for b in world.bodies[1:]:
        moves[b.index] = bool(b.joints) or moves[b.parent.index]
        if not moves[b.index] and any(s[4] for s in b.shapes):
            say("warning", f"body {b.name!r} has a mass but nothing lets it move; for a loose body write "
                           f"world.body({b.name!r}, free=True), or give it a hinge() or slide()")
    for b in world.bodies:
        for j in b.joints:
            if j["kind"] == HINGE and max(-j["lo"], j["hi"]) > 12.6:
                say("warning", f"joint {j['name']!r} may turn more than twice around; limits are in radians, "
                               "so for degrees use np.radians()")
            if j["lo"] < j["hi"]:
                x = q[:, sim.q_of[j["name"]]]
                if (x < j["lo"] - 0.02).any() or (x > j["hi"] + 0.02).any():
                    say("error", f"joint {j['name']!r} starts outside its limits "
                                 f"{(j['lo'], j['hi'])}")
    before, first = sim.read("position").copy(), sim.read("linear").copy()
    sim.step(np.tile(env._home, (sim.count, 1)), 1)
    # What overlaps is moved apart without any speed.
    moved, last = sim.read("position") - before, sim.read("linear")
    way = np.linalg.norm(last, axis=2) * world.dt
    # Bodies go with the velocity at the end of a step, or with its mean.
    shift = np.minimum(*(np.linalg.norm(moved - v * world.dt, axis=2) for v in (last, (first + last) / 2))) - .2 * way
    if shift.max() > 1e-3:
        body = world.bodies[int(np.unravel_index(shift.argmax(), shift.shape)[1])]
        some = int((shift.max(1) > 1e-3).sum())
        say("warning" if 2 * some > sim.count else "note",
            f"body {body.name!r} overlaps something at the start in {some} of {sim.count} copies, and is moved out of it over the first "
            "steps; start it in free space, or let shapes that belong inside each other pass with collide=False")
    fast = np.abs(sim.read("v")).max()
    if fast > 50:
        say("warning", f"speeds reach {fast:.3g} after one step; the start pose may be invalid")
