"""Training, playing, recording, and checking tasks."""
import contextlib
import ctypes as C
import csv
import operator
import os
import signal
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from . import _lib
from ._lib import Error, Handle, array, encode, lib
from .env import Env, Role, join, make, parts, rounded, split, tasks
from .gym import is_gym

RECORD = ("off", "replay", "video", "both")
FOREVER = 10 ** 9
PRESETS = {"quick": 0.5, "normal": 1.0, "long": 3.0}


def _config(num_envs, threads, seed, settings):
    # To the library a seed of 0 is "not given" and the same as 1.
    c = _lib.Config(envs=num_envs or 0, threads=threads, seed=seed or 1 << 63)
    hidden = settings.pop("hidden", None)
    if hidden is not None:
        try:
            hidden = [operator.index(n) for n in ((hidden,) if isinstance(hidden, int) else hidden)]
        except TypeError:
            raise TypeError(f"hidden must be layer sizes like (128, 128), not {hidden!r}") from None
        if len(set(hidden)) != 1 or hidden[0] < 1:
            raise ValueError(f"hidden layers must have equal sizes above 0, for example (128, 128), not {tuple(hidden)}")
        c.hidden_units, c.hidden_layers = hidden[0], len(hidden)
    names = {n for n, _ in c._fields_} - {"envs", "threads", "seed", "hidden_units",
                                          "hidden_layers", "lambda_"} | {"lam"}
    for k, v in settings.items():
        if k not in names:
            raise TypeError(f"unknown setting {k!r}; available: {', '.join(sorted(names))}, hidden")
        whole = isinstance(getattr(c, k, None), int)
        try:
            v = operator.index(v) if whole else float(v) if not isinstance(v, (str, bytes)) else None
        except (TypeError, ValueError):
            v = None
        if v is None:
            raise TypeError(f"{k} must be a {'whole ' if whole else ''}number, not {settings[k]!r}")
        if v == 0:
            # The library takes 0 as "not given". Where 0 means something, the least there is does the same.
            if k not in ("gamma", "lam", "entropy"):
                raise ValueError(f"{k} must be more than 0")
            v = 1e-30
        elif isinstance(getattr(c, k, None), int) and v < 0:
            raise ValueError(f"{k} must be at least 1, not {v!r}")
        setattr(c, "lambda_" if k == "lam" else k, v)
    return c


class Learner:
    """PPO for your own loop. n is num_envs; all arrays have one row per environment.

        obs = env.reset()                                  # (n, obs_dim) float
        for _ in range(updates):
            for _ in range(learner.horizon):
                actions = learner.act(obs)                 # (n, act_dim) float32
                obs, reward, terminated, truncated, final_obs = env.step(actions)
                learner.record(reward, terminated, truncated, final_obs)
            stats = learner.update(obs)

    With `choices=(3, 2)`, actions has one column per choice holding the option index as a
    float: use actions[:, 0].astype(int).

    Your environment restarts finished episodes itself, so `obs` already belongs to the new
    episode. `terminated` means the episode really ended: nothing more can be earned.
    `truncated` means only time ran out: the learner then estimates what would have followed
    from `final_obs`, the (n, obs_dim) observations before the restart.
    """

    def __init__(self, obs_dim, act_dim=None, num_envs=64, threads=0, seed=1, choices=(),
                 device="cpu", **settings):
        """Give `act_dim` for continuous actions, or `choices`, such as (3, 2), for options.
        With device="gpu", update() runs on the graphics chip."""
        c = _config(num_envs, threads, seed, settings)
        if len(choices):
            act_dim, options = len(choices), (C.c_size_t * len(choices))(*choices)
            self._h = Handle("learner", lib.rl_learner_create_choices, obs_dim, options, act_dim,
                             C.byref(c))
        elif act_dim:
            self._h = Handle("learner", lib.rl_learner_create, obs_dim, act_dim, C.byref(c))
        else:
            raise ValueError("give act_dim or choices")
        if _lib.check_device(device) == "gpu":
            lib.rl_learner_use_gpu(self._h, _lib.gpu_engine())
        n, h = C.c_size_t(), C.c_size_t()
        lib.rl_learner_size(self._h, C.byref(n), C.byref(h))
        self.num_envs, self.horizon, self.obs_dim, self.act_dim = n.value, h.value, obs_dim, act_dim

    def act(self, obs):
        """Actions with exploration noise: (n, act_dim) float32."""
        o = array(obs, np.float32, (self.num_envs, self.obs_dim), "observations")
        a = np.empty((self.num_envs, self.act_dim), np.float32)
        lib.rl_learner_act(self._h, o.ctypes.data, o.size, a.ctypes.data, a.size)
        return a

    def record(self, reward, terminated, truncated, final_obs=None):
        """Results of the last act(): three arrays of shape (n,), and final_obs (n, obs_dim),
        which is only needed when something was truncated."""
        n = (self.num_envs,)
        r = array(reward, np.float32, n, "rewards")
        t = array(terminated, np.uint8, n, "terminated")
        u = array(truncated, np.uint8, n, "truncated")
        f = None
        if final_obs is not None:
            f = array(final_obs, np.float32, (self.num_envs, self.obs_dim), "final_obs")
        lib.rl_learner_record(self._h, r.ctypes.data, t.ctypes.data, u.ctypes.data, len(r),
                              None if f is None else f.ctypes.data, 0 if f is None else f.size)

    def update(self, next_obs):
        """Learn from the recorded steps; returns a dict of statistics."""
        o = array(next_obs, np.float32, (self.num_envs, self.obs_dim), "observations")
        s = _lib.Stats()
        lib.rl_learner_update(self._h, o.ctypes.data, o.size, C.byref(s))
        return {n: getattr(s, n) for n, _ in s._fields_}

    def save(self, path):
        """Write everything that resume() needs. bourbon.Policy() reads the same file."""
        lib.rl_learner_save(self._h, encode(path))

    def resume(self, path):
        """Go on from what save() wrote, with networks of the same sizes."""
        lib.rl_learner_resume(self._h, encode(path))

    def policy(self):
        """Copy of the current policy."""
        return Policy(Handle("policy", lib.rl_learner_policy, self._h))


class Policy:
    """A trained network: policy(obs) maps (n, obs_dim) to the best actions (n, act_dim).

    `source` is a policy file, a run folder, or what bb.train returned."""

    def __init__(self, source):
        if isinstance(source, Run):
            source = source.policy
        if isinstance(source, Policies):
            raise ValueError(f"this run has one policy per role; take one, as in run.policy[{next(iter(source))!r}]")
        if isinstance(source, Policy):
            source = source._h
        if not isinstance(source, Handle):
            path = Path(source)
            if not path.exists():
                raise Error(f"there is no policy file or run folder {str(path)!r}" + (
                    '; "random" is no trained policy, it only works where a policy plays' if str(source) == "random" else ""))
            if path.is_dir():
                roles = _saved_roles(path)
                if roles:
                    raise ValueError(f"{path} holds one policy per role; give one of {', '.join(str(path / _file(r)) for r in roles)}")
                path = path / "latest.policy"
            source = Handle("policy", lib.rl_policy_load, encode(path))
        self._h = source
        o, a = C.c_size_t(), C.c_size_t()
        lib.rl_policy_size(self._h, C.byref(o), C.byref(a))
        self.obs_dim, self.act_dim = o.value, a.value

    @staticmethod
    def load(path):
        return Policy(path)

    def export(self, path):
        """Write an ONNX model for game engines, browsers, or robots. It maps "obs" (n, obs_dim) to
        "action" (n, act_dim), the same as calling this policy. Continuous actions still have to be clipped
        to -1 to 1, and for a Gymnasium environment mapped to its range: low + (high - low) * (a + 1) / 2.
        Returns the path, which ends in .onnx."""
        path = Path(path) if Path(path).suffix == ".onnx" else Path(f"{path}.onnx")
        path.parent.mkdir(parents=True, exist_ok=True)
        lib.rl_policy_export(self._h, encode(path))
        return path

    def __call__(self, obs):
        """The best actions for one observation or for rows of them. Continuous ones are meant for -1 to 1 and can
        be a little outside: tasks clip them. In a Gymnasium environment use bourbon.actor(env, policy), which also
        maps them to the range of its actions."""
        o = np.ascontiguousarray(obs, np.float32)
        if not np.isfinite(o).all():
            raise ValueError("observations contain nan or inf")
        rows = np.atleast_2d(o)
        if rows.ndim != 2 or rows.shape[1] != self.obs_dim:
            raise ValueError(f"this policy takes {self.obs_dim} observations and got {rows.shape[-1]}; "
                             "was it trained on another task, or did observe() change since? For a Gymnasium "
                             "environment use bourbon.actor(env, policy)")
        a = np.empty((len(rows), self.act_dim), np.float32)
        lib.rl_policy_act(self._h, len(rows), rows.ctypes.data, rows.size, a.ctypes.data, a.size)
        return a[0] if o.ndim == 1 else a


class Policies(dict):
    """One policy per role. Replace an entry by any function to try another opponent."""

    def __call__(self, obs):
        if not isinstance(obs, dict):
            raise TypeError(f"with roles, give the observations by role, or call one policy, as in run.policy[{next(iter(self))!r}](obs)")
        return {role: self[role](o) for role, o in obs.items()}

    def export(self, folder):
        """Write <role>.onnx for each role into a folder; see Policy.export(). Returns the folder."""
        for role, policy in self.items():
            policy.export(Path(folder) / f"{role}.onnx")
        return Path(folder)


class Run:
    """Result of a training: its folder, its policy, and `history`, a dict of statistics per iteration.

    A statistic is nan in iterations that have no value for it, such as "episode_return" when no episode ended.
    The policy is the one that this training ended with, also when a later one writes to the same folder."""

    def __init__(self, task, path, history, stopped):
        self.task, self.path, self.history, self.stopped = task, Path(path), history, stopped
        self._policy = _policy(self.path, _role_names(task))
        self._files = {p: p.read_bytes() for p in (self.path / _file(r) for r in _role_names(task) or (None,))}
        self._copy = None

    @property
    def policy(self):
        return Policies(self._policy) if isinstance(self._policy, Policies) else self._policy

    def _resume(self):
        """A folder to go on training from: its own, or a copy if another training wrote there since."""
        if all(p.exists() and p.read_bytes() == x for p, x in self._files.items()):
            return self.path
        if self._copy is None:
            self._copy = tempfile.TemporaryDirectory(prefix="bourbon-")
            for p, x in self._files.items():
                (Path(self._copy.name) / p.name).write_bytes(x)
        return Path(self._copy.name)

    def record(self, out=None, seconds=10, seed=1, **video):
        """Save a clip of the trained policy; .html (default) or .mp4. The options are those of bourbon.record()."""
        return record(self.task, self.policy, out or self.path / "replay.html", seconds, seed,
                      **video)

    def show(self, seconds=8):
        """Watch the trained policy in the browser or notebook."""
        from .show import show
        return show(self, seconds=seconds)

    def __repr__(self):
        last = "".join(f", {k.replace('_per_', '/')} {v:.3f}" for k, v in (
            self.history[-1] if self.history else {}).items() if k.endswith("reward_per_step"))
        return f"<Run {self.path}{last}>"


class Live:
    """Browser view of a running training."""

    def __init__(self, at, title, curves=()):
        port = C.c_uint16()
        at = str(at)
        try:
            self._h = Handle("live", lib.rl_live_create, encode(at), encode(title), encode(",".join(curves)),
                             C.byref(port))
        except Error as e:
            raise Error(f"{e}; live=True takes a free port") from None
        host = at.rsplit(":", 1)[0] if ":" in at else "127.0.0.1"
        if host in ("0.0.0.0", "[::]"):  # Every address of this machine: name one that works from elsewhere.
            host = socket.gethostname()
        self.url = f"http://{host}:{port.value}"

    def point(self, iteration, *rewards):
        lib.rl_live_point(self._h, iteration, (C.c_double * len(rewards))(*rewards), len(rewards))

    def wanted(self, iteration):
        return bool(lib.rl_live_wanted(self._h, iteration))

    def clip(self, iteration, recorder):
        lib.rl_live_clip(self._h, iteration, recorder._h)

    def done(self):
        lib.rl_live_done(self._h)


class _Ending:
    """Within it, a request to end the process (SIGTERM, as from kill or a cluster) first lets the training save."""

    def __init__(self, act, verbose):
        self._act, self._say, self._hit, self._mine = act, verbose, False, False
        self.saving = False  # From then on it is only noted.

    def _handle(self, *_):
        if not self._hit:
            self._hit = True
            if not self.saving:
                self._act()

    @contextlib.contextmanager
    def later(self):
        """Within it, SIGTERM and Ctrl-C wait: all roles learn from an iteration, or none."""
        here = threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGINT) == signal.default_int_handler
        before, noted = self._hit, []
        self.saving = True
        if here:
            signal.signal(signal.SIGINT, lambda *_: noted.append(1))
        try:
            yield
        finally:
            self.saving = False
            if here:
                signal.signal(signal.SIGINT, signal.default_int_handler)
        if noted or self._hit != before:
            self._act()

    def __enter__(self):
        # A handler of the program itself stays in charge.
        self._mine = threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        if self._mine:
            signal.signal(signal.SIGTERM, self._handle)
        return self

    def __exit__(self, *_):
        if self._mine:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            if self._hit:
                if self._say:
                    print("told to end (SIGTERM); saved first")
                sys.stdout.flush()
                os.kill(os.getpid(), signal.SIGTERM)


def _interrupt():
    raise KeyboardInterrupt


def _saved_roles(folder):
    """Roles whose policies a run folder holds; empty for a run without roles."""
    if (folder / "latest.policy").exists():
        return []
    return sorted(p.stem for p in folder.glob("*.policy") if p.stem.isidentifier())


def _fresh(name):
    i = 1
    while True:
        p = Path("runs") / (name if i == 1 else f"{name}-{i}")
        try:
            p.mkdir(parents=True)
            return p
        except FileExistsError:
            i += 1


def _keep(file):
    """Move a file of an earlier run aside. Returns its new name, or None if there was no file."""
    if not file.exists():
        return None
    k = 1
    while (old := file.with_name(f"{file.stem}-{k}{file.suffix}")).exists():
        k += 1
    file.rename(old)
    return old.name


def _line(s, roles=()):
    if VERSUS in s:
        text = "" if np.isnan(s[VERSUS]) else f"  return against random {s[VERSUS]:8.1f}"
        if not np.isnan(s["episode_length"]):
            text += f"  length {s['episode_length']:5.0f}"
    elif roles:
        text = "".join(f"  {r} {s[r + '/reward_per_step']:7.3f}" for r in roles)
        length = s[f"{next(iter(roles))}/episode_length"]
        text = f"  reward/step{text}" + ("" if np.isnan(length) else f"  length {length:5.0f}")
    else:
        text = f"  reward/step {s['reward_per_step']:7.3f}"
        if not np.isnan(s["episode_return"]):
            text += f"  return {s['episode_return']:8.1f}  length {s['episode_length']:5.0f}"
    known = {n for n, _ in _lib.Stats._fields_}
    for k, v in s.items():
        if k not in known and k != VERSUS and "/" not in k and not np.isnan(v):
            text += f"  {k} {v:.2f}"
    print(f"iter {s['iteration']:5.0f}{text}", flush=True)


class _Pace:
    """When to stop, and when to print a line: about 20 times in a run."""

    def __init__(self, iterations, minutes):
        self.iterations, self.seconds = iterations, minutes and 60 * minutes
        self.start, self.done, self.lines = time.monotonic(), 0, 0

    def step(self):
        """After each iteration: (was it the last one, print it)."""
        self.done += 1
        part = self.done / self.iterations
        if self.seconds:
            part = max(part, (time.monotonic() - self.start) / self.seconds)
        last = part >= 1
        say = self.done == 1 or last or part * 20 >= self.lines + 1
        if say:
            self.lines = int(part * 20)
        return last, say


def train(task, iterations=None, num_envs=None, preset="normal", dir=None, resume=None, live=None,
          record="off", record_every=0, clip_seconds=8.0, keep=0, seed=1, threads=0, device="cpu",
          verbose=True, callback=None, minutes=None, **settings):
    """Train a built-in task (by name), a @task class, a Gymnasium environment, or any Env.
    Ctrl-C stops and saves, and so does a request to end the process (SIGTERM). The policy is also saved after the
    first iteration and then every 30 seconds.

    A Gymnasium environment is copied num_envs times (64 unless given). A function that makes one
    works too, and so does a VectorEnv. Such environments run in Python, one after the other.

    preset      "quick", "normal", or "long": how many iterations, unless given
    minutes     stop after this time instead, or after `iterations` if that comes first
    live        True: watch in a browser while training. Or a port, or "address:port"
    record      "off", "replay" (small 3D pages), "video" (MP4), or "both"
    keep        keep only this many newest clips; 0 keeps all
    resume      policy file or run folder to continue from
    device      "gpu" simulates a @task class and learns on the graphics chip. With an Env,
                as in train(make(Task, 1024), device="gpu"), only the learning moves. Try both on
                your machine: on Apple chips the CPU alone is often the fastest
    callback    called with the statistics of each iteration; return False to stop
    settings    learning_rate, gamma, lam, clip, entropy, target_kl, horizon, epochs,
                minibatches, hidden=(64, 64)

    The run is saved in runs/<name>, or in runs/<name>-2 and so on if there is one already, or in
    `dir`. If `dir` holds an earlier run that this one does not continue, its files are renamed.

    With `agents`, what one player wins another may lose. The average reward then stays at 0, so
    the lines show the return of one player with the policy against others that act at random.

    A task with roles trains one policy per role, saved as <role>.policy. Statistics are then
    named "<role>/reward_per_step" and so on, and a setting may be a dict by role, as in
    hidden={"striker": (128, 128)}; roles that it leaves out get the usual value.
    """
    if record not in RECORD:
        raise ValueError(f"record must be one of {', '.join(RECORD)}, not {record!r}")
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {', '.join(PRESETS)}, not {preset!r}")
    if minutes is not None and not minutes > 0:
        raise ValueError(f"minutes must be more than 0, not {minutes!r}")
    iterations, num_envs = (x if x is None else _lib.whole(x, name) for name, x in (
        ("iterations", iterations), ("num_envs", num_envs)))
    page = None
    if live is True:
        from .show import free_port
        live = free_port()
        page = f"http://127.0.0.1:{live}"
    elif live is False:
        live = None
    source = resume  # A run may hold the files: it has to stay until they are read.
    if resume is not None:
        resume = Path(resume._resume() if isinstance(resume, Run) else resume)
    if _lib.check_device(device) == "gpu" and isinstance(task, str):
        raise ValueError('device="gpu" works with @bourbon.task classes. Built-in tasks run on the CPU')
    if isinstance(task, str):
        if resume is not None and resume.is_dir():
            resume = resume / "latest.policy"
        usual = max(1, round(_default_iterations(task) * PRESETS[preset]))
        record_every = record_every or -(-(iterations or usual) // 10)
        iterations = iterations or (FOREVER if minutes else usual)
        return _train_builtin(task, iterations, num_envs, dir, resume, live, record, record_every,
                              clip_seconds, keep, seed, threads, verbose, callback, settings, page, minutes)
    usual = round(200 * PRESETS[preset])
    record_every = record_every or -(-(iterations or usual) // 10)
    iterations = iterations or (FOREVER if minutes else usual)
    if num_envs and getattr(task, "num_envs", num_envs) != num_envs and is_gym(task):
        raise ValueError(f"this VectorEnv has {task.num_envs} environments, not num_envs={num_envs}; leave num_envs out")
    return _train_env(task, iterations, num_envs or (64 if is_gym(task) else 256), dir, resume, live, record,
                      record_every, clip_seconds, keep, seed, threads,
                      device, verbose, callback, settings, page, minutes)


def _default_iterations(task):
    n = lib.rl_task_iterations(encode(task))
    if n == 0:
        raise ValueError(f"unknown task {task!r}; built in are {', '.join(tasks())}. Give your own as its "
                         "class, and one of Gymnasium as gym.make(name)")
    return n


def _train_builtin(task, iterations, num_envs, dir, resume, live, record, record_every,
                   clip_seconds, keep, seed, threads, verbose, callback, settings, page, minutes):
    o = _lib.Train(config=_config(num_envs, threads, seed, settings), iterations=iterations,
                   dir=encode(dir), resume=encode(resume), live=encode(live),
                   record=encode(record), record_every=record_every, clip_seconds=clip_seconds,
                   keep=keep)
    history, failure, pace = [], [], _Pace(iterations, minutes)

    @_lib.Report
    def report(stats, _user):
        try:  # An exception must not travel through the native code.
            s = {n: getattr(stats.contents, n) for n, _ in _lib.Stats._fields_}
            history.append(s)
            if page and len(history) == 1:
                _open(page)
            last, say = pace.step()
            if verbose and say:
                _line(s)
            return int(callback is not None and callback(s) is False or last or bool(failure))
        except BaseException as e:
            failure.append(e)
            return 1

    out = C.create_string_buffer(4096)
    # Ctrl-C only leaves a note: raised inside the native code's call of report(), it would print an error.
    main = threading.current_thread() is threading.main_thread()
    usual = signal.signal(signal.SIGINT, lambda *_: failure.append(KeyboardInterrupt())) if main else None
    with _Ending(lambda: failure.append(KeyboardInterrupt()), verbose):
        try:
            lib.rl_train(encode(task), C.byref(o), report, None, out, len(out))
        finally:
            if main:
                signal.signal(signal.SIGINT, usual or signal.default_int_handler)
    if failure and not isinstance(failure[0], KeyboardInterrupt):
        raise failure[0]
    run = Run(task, out.value.decode(), history, bool(failure))
    if verbose:
        print(f"{'stopped, ' if failure else ''}saved to {run.path}")
    return run


def _train_env(task, iterations, num_envs, dir, resume, live, record, record_every, clip_seconds,
               keep, seed, threads, device, verbose, callback, settings, page, minutes):
    unseen = isinstance(task, Env) or is_gym(task)
    if unseen and (record != "off" or live is not None):
        raise ValueError("live and record need a task class or name, not an Env object or a "
                         "Gymnasium environment")
    env = task if isinstance(task, Env) else make(task, num_envs, seed, threads, device)
    teams, learners = parts(env), {}
    for k, v in settings.items():
        if isinstance(v, dict) and not set(v) <= set(env.roles):
            raise ValueError(f"{k} by role needs the roles {', '.join(env.roles)}, not {', '.join(map(str, v))}" if env.roles else
                             f"{k} is a dict, which only works in a task with roles")
    if resume and env.roles and not resume.is_dir():
        raise ValueError(f"with roles, resume needs the run folder, which has one policy per role, not {str(resume)!r}")
    for i, (role, t) in enumerate(teams.items()):
        mine = {k: v[role] if isinstance(v, dict) else v for k, v in settings.items() if not isinstance(v, dict) or role in v}
        learners[role] = Learner(t.obs_dim, t.act_dim, t.num_envs, threads, seed + i, t.choices,
                                 device, **mine)
        if resume:
            single = role is None and not resume.is_dir()
            learners[role].resume(resume if single else resume / _file(role))
    horizons = {l.horizon for l in learners.values()}
    if len(horizons) > 1:
        raise ValueError("all roles need the same horizon")
    if verbose and (text := rounded(env)):
        print(text)
    path = Path(dir) if dir else _fresh(env.name)
    path.mkdir(parents=True, exist_ok=True)
    if verbose and not dir and path.name != env.name:
        print(f"runs/{env.name} holds an earlier run; this one goes to {path}")
    if not resume or resume.resolve() not in (path.resolve(), *(path.resolve() / _file(r) for r in learners)):
        # Also those of other roles, or of a training without roles.
        old = [n for n in map(_keep, (*sorted(p for p in path.glob("*.policy") if p.stem.isidentifier()), path / "log.csv")) if n]
        if old and verbose:
            print(f"{path} holds an earlier run; kept its files as {', '.join(old)}")
    view = Live(live, env.name, env.roles) if live is not None else None
    if view and verbose:
        print(f"live view: {view.url}")
    if page:
        _open(page)
    show = None if unseen else make(task, 1, seed + 1, 1)
    saving = None  # Video encoding runs beside training; at most one at a time.
    history, stopped = [], False
    # Only the first iteration tells whether players win what others lose.
    versus, matches, zero_sum = None, 0.0, not unseen and getattr(env, "agents", 1) > 1

    def save():
        for role, learner in learners.items():
            learner.save(path / _file(role))

    def clip(iteration, keep_it):
        nonlocal saving
        now = Policies({role: l.policy() for role, l in learners.items()})
        r = _rollout(show, join(env, now), clip_seconds, f"{env.name}  iter {iteration}", seed)
        if view:
            view.clip(iteration, r)
        if keep_it:
            if saving:
                saving.join()
            saving = threading.Thread(
                target=_save_clip, args=(r, path / "clips", iteration, record, keep))
            saving.start()

    log = _Log(path / "log.csv", resume)
    with _Ending(_interrupt, verbose) as ending:
        try:
            obs, saved = env.reset(), time.monotonic()
            pace = _Pace(iterations, minutes)
            for k in range(iterations):
                ended = {}
                for _ in range(*horizons):
                    view_of = split(env, obs)
                    act = {role: l.act(view_of[role]) for role, l in learners.items()}
                    obs, reward, term, trunc, info = env.step(join(env, act))
                    if zero_sum and versus is None:
                        each = reward.reshape(env.worlds, -1)
                        zero_sum = bool((abs(each.sum(1)) <= 1e-5 * (1 + abs(each).max())).all())
                    got = [split(env, x) for x in (reward, term, trunc, info["final_obs"])]
                    for role, learner in learners.items():
                        learner.record(*(x[role] for x in got))
                    if info.get("metrics"):
                        done = _finished(env, term, trunc)
                        for name, x in info["metrics"].items():
                            ended.setdefault(name, []).extend(x[done])
                with ending.later():
                    s = _merge({role: l.update(split(env, obs)[role]) for role, l in learners.items()})
                s.update({k: float(np.mean(x)) if x else float("nan") for k, x in ended.items()})
                (last, say), i = pace.step(), int(s["iteration"])
                if zero_sum:
                    # Matches against random players take at most a tenth of the time, and one is at the end.
                    versus, begin = versus or make(task, 32, seed + 2, threads), time.monotonic()
                    play = last or verbose and say and matches <= .1 * (begin - pace.start)
                    s[VERSUS] = _against_random(versus, learners[None].policy()) if play else float("nan")
                    matches += time.monotonic() - begin
                history.append(s)
                log.write(s)
                if verbose and say:
                    _line(s, env.roles)
                if k == 0 or time.monotonic() - saved > 30:
                    save()
                    log.flush()
                    saved = time.monotonic()
                if view:
                    view.point(i, *(s[k] for k in s if k.endswith("reward_per_step")))
                keep_it = record != "off" and (k == 0 or last or (k + 1) % record_every == 0)
                if keep_it or view and (last or view.wanted(i)):
                    clip(i, keep_it)
                if callback is not None and callback(s) is False or last:
                    break
        except KeyboardInterrupt:
            stopped = True
        finally:
            ending.saving = True
            save()
            log.close()
            if saving:
                saving.join()
            if view:
                view.done()
    if verbose:
        print(f"{'stopped, ' if stopped else ''}saved to {path}")
    return Run(task, path, history, stopped)


class _Log:
    """One line of statistics per iteration. A resumed run in the same folder goes on in the same file."""

    def __init__(self, path, resume):
        self._path, self._resume, self._file = path, resume, None

    def write(self, s):
        if self._file is None:
            goes_on = False
            if self._resume and self._path.exists():
                with open(self._path, newline="", encoding="utf-8") as f:
                    goes_on = next(csv.reader(f), None) == list(s)
                if not goes_on:  # Other metrics than before: keep the old file beside the new one.
                    _keep(self._path)
            self._file = open(self._path, "a" if goes_on else "w", newline="", encoding="utf-8")
            self._rows = csv.DictWriter(self._file, s.keys())
            if not goes_on:
                self._rows.writeheader()
        self._rows.writerow(s)

    def flush(self):
        if self._file:
            self._file.flush()

    def close(self):
        if self._file:
            self._file.close()


VERSUS = "return_against_random"


def _against_random(env, policy, seed=1, most=1000):
    """Mean return of one player with this policy, in every seat, while the others act at random."""
    rows = np.arange(env.worlds) * env.agents + np.arange(env.worlds) % env.agents
    others, obs = _player("random", env, seed), env.reset(seed)
    total, on = np.zeros(env.worlds), np.ones(env.worlds, bool)
    for _ in range(min(most, env.max_steps)):
        act = others(obs)
        act[rows] = policy(obs[rows])
        obs, reward, term, trunc, _ = env.step(act)
        total += reward[rows] * on
        on &= ~(term | trunc)[rows]
        if not on.any():
            break
    return float(total.mean())


def _finished(env, term, trunc):
    """Worlds whose episode ended: all players of a world end together."""
    role = next(iter(parts(env)))
    done = split(env, term)[role] | split(env, trunc)[role]
    return done.reshape(env.worlds, -1)[:, 0]


def _file(role):
    return f"{role or 'latest'}.policy"


def _merge(stats):
    """Statistics of all roles in one flat dict."""
    if None in stats:
        return stats[None]
    first = next(iter(stats.values()))
    out = {"iteration": first["iteration"],
           "total_steps": sum(s["total_steps"] for s in stats.values())}
    for role, s in stats.items():
        out.update({f"{role}/{k}": v for k, v in s.items() if k not in out})
    return out


def _open(page):
    from .show import open_page
    open_page(page)


def _save_clip(r, folder, iteration, kind, keep):
    try:
        folder.mkdir(exist_ok=True)
        base = folder / f"iter_{iteration:05d}"
        if kind in ("replay", "both"):
            r.save(f"{base}.html")
        if kind in ("video", "both"):
            r.save(f"{base}.mp4", threads=2)
        if keep:
            stems = sorted({p.stem for p in folder.glob("iter_*")
                            if p.stem[5:].isdigit() and p.suffix in (".html", ".mp4")})
            for old in stems[:-keep]:
                for end in (".html", ".mp4"):
                    (folder / (old + end)).unlink(missing_ok=True)
    except Exception as e:  # A failed clip must not end a long training run.
        print(f"clip for iteration {iteration} failed: {e}", file=sys.stderr)


def _rollout(env, policy, seconds, title, seed):
    if hasattr(env, "linger"):  # Show what happens right after a hit or a fall.
        env.linger = round(.6 / env.control_dt)
    obs = env.reset(seed)
    r = env.recorder(title)
    r.push()
    for _ in range(max(1, round(seconds / env.control_dt))):
        obs, *_ = env.step(policy(obs))
        r.push()
    return r


def _role_names(task):
    if isinstance(task, Env):
        return tuple(task.roles)
    return tuple(getattr(task, "_bourbon", {}).get("roles", ()))


def _policy(policy, roles=(), role=None):
    """Accept a run, a folder, a file, a function, or (with roles) a dict of those. `role` takes one of several."""
    if isinstance(policy, Run):
        policy = policy.policy
    if role is not None and not callable(policy) and Path(policy).is_dir() and _saved_roles(Path(policy)):
        policy = Path(policy) / _file(role)
    if role is not None and isinstance(policy, Policies):
        if role not in policy:
            raise ValueError(f"there is no policy for the role {role!r}, only for {', '.join(policy)}")
        policy = policy[role]
    if roles and isinstance(policy, Policy) or roles and not callable(policy) and not Path(policy).is_dir():
        raise ValueError(_by_role(roles))
    if roles and not callable(policy):
        return Policies({r: Policy.load(Path(policy) / _file(r)) for r in roles})
    return policy if callable(policy) else Policy.load(policy)


def _by_role(roles):
    return "this task has roles; give a policy for each, as in {" + ", ".join(
        f"{r!r}: " + ('"random"' if i else "run") for i, r in enumerate(roles)) + "}"


def _fits(p, t):
    """A trained policy must have the actions of the task, or of the player's role."""
    if isinstance(p, Policy) and p.act_dim != t.act_dim:
        raise ValueError(f"this policy gives {p.act_dim} actions and the task takes {t.act_dim}; was it trained on another "
                         "task, or did its motors, `actions`, or `choices` change since?")
    return p


_MISSING = object()


def _player(policy, env, seed):
    """Like _policy, plus None (no action) and "random", for everyone or by role."""
    teams = parts(env)

    def simple(kind, t):
        if kind is None:
            return lambda obs: np.zeros((len(obs), t.act_dim), np.float32)
        rng = np.random.default_rng([seed, 1])  # Not the numbers that reset() draws.
        if t.choices:
            return lambda obs: rng.integers(0, t.choices, (len(obs), t.act_dim)).astype(np.float32)
        return lambda obs: rng.uniform(-1, 1, (len(obs), t.act_dim)).astype(np.float32)

    agents = getattr(env, "agents", 1)
    if agents > 1 and isinstance(policy, (dict, list, tuple)) and not isinstance(policy, Policies):
        each = [policy.get(i, _MISSING) for i in range(agents)] if isinstance(policy, dict) else list(policy)
        if len(policy) != agents or _MISSING in each:
            raise ValueError(f'give one policy per player, {agents} in all, such as [run, "random"]')
        one = Role(env.worlds, env.obs_dim, env.act_dim, env.choices)
        each = [simple(p, one) if p is None or isinstance(p, str) and p == "random" else _fits(_policy(p), one) for p in each]

        def everyone(obs):
            return np.stack([p(obs[i::agents]) for i, p in enumerate(each)], 1).reshape(len(obs), -1)
        everyone.apart = True
        return everyone
    if env.roles and isinstance(policy, dict):
        if set(policy) != set(teams):
            raise ValueError(f"policies are needed for the roles {', '.join(teams)}")
        return Policies({r: simple(p, teams[r]) if p is None or isinstance(p, str)
                         and p == "random" else _fits(_policy(p, role=r), teams[r]) for r, p in policy.items()})
    if isinstance(policy, (dict, list, tuple)) and not isinstance(policy, Policies):
        raise ValueError(_by_role(env.roles) if env.roles else "several policies need a task with `agents` or `roles`")
    if policy is None or isinstance(policy, str) and policy == "random":
        out = Policies({k: simple(policy, t) for k, t in teams.items()})
        return out if env.roles else out[None]
    p = _policy(policy, tuple(env.roles))
    if isinstance(p, Policies):
        return Policies({r: _fits(x, teams[r]) for r, x in p.items()}) if set(p) == set(teams) else p
    return _fits(p, env)


def record(task, policy=None, out="replay.html", seconds=10, seed=1, threads=0, width=640, height=360, distance=None,
           yaw=None, pitch=None, **unknown):
    """Play a policy and save a clip as .html or .mp4. See evaluate() for what a policy can be.

    width, height   size of an .mp4 in pixels
    distance        of the camera (m); usually `view` of the task, or what shows everything that moves
    yaw, pitch      where the camera stands, in radians around z and above the ground; usually -1 and 0.3, and -pi/2
                    and 0.12 (from the side) if everything moves in the x-z plane
    threads         for encoding an .mp4; 0 uses all cores

    There is one frame per control step, so `control_hz` of the task sets the frame rate."""
    if unknown:
        raise TypeError(f"unknown option {next(iter(unknown))!r}; available: width, height, distance, yaw, pitch, threads. "
                        "A task can also have view = 8 (camera distance) and camera(self, s), the point to look at")
    if not seconds > 0:
        raise ValueError(f"seconds must be more than 0, not {seconds!r}")
    env = make(task, 1, seed, 1)
    clip = _rollout(env, _player(policy, env, seed), seconds, env.name, seed)
    clip.look(yaw, pitch, distance)
    return clip.save(out, width, height, threads=threads)


def evaluate(task, policy, episodes=100, seed=1, threads=0, device="cpu"):
    """Play `episodes` episodes without exploration noise and return the average results.

    policy      a Run, run folder, policy file, Policy, or function from observations to
                actions; "random"; or None for no action (all 0; with `choices` the first options). With roles also a dict by role, as in
                {"left": run, "right": "random"}. With agents=2 also one for each
                player, as in [run, "random"]; the result then has a dict per player: 0, 1, ...

    The result has "return" (sum of rewards), "length" (steps), "failure_rate" (share that ended
    through terminated()), "success_rate" if the task has succeeded(), and every value of the
    task's metrics(). A task with roles gives the first three per role.

    A Gymnasium environment does not say whether an end is good or bad, so there "terminated_rate" stands
    in place of "failure_rate".

    A Gymnasium VectorEnv plays one episode in each of its environments, whatever `episodes` says.

    `seed` drives reset() and "random". If reset() uses no randomness, a trained policy plays the
    same episode every time.
    """
    episodes = _lib.whole(episodes, "episodes")
    env = make(task, episodes, seed, threads, device)
    if is_gym(task):
        episodes = env.num_envs  # A VectorEnv has its own number.
    p, teams = _player(policy, env, seed), parts(env)
    obs = env.reset(seed)
    total = {k: np.zeros(t.num_envs) for k, t in teams.items()}
    length = {k: np.zeros(t.num_envs, int) for k, t in teams.items()}
    failed = {k: np.zeros(t.num_envs, bool) for k, t in teams.items()}
    active = {k: np.ones(t.num_envs, bool) for k, t in teams.items()}
    playing, metrics = np.ones(episodes, bool), {}
    while any(a.any() for a in active.values()):
        if is_gym(task) and max(x.max() for x in length.values()) >= 100_000:
            raise ValueError("an episode did not end within 100000 steps; limit it with "
                             "gymnasium.wrappers.TimeLimit")
        obs, *result, info = env.step(p(obs))
        reward, term, trunc = (split(env, x) for x in result)
        if info.get("metrics"):
            done = _finished(env, *result[1:]) & playing
            for name, x in info["metrics"].items():
                metrics.setdefault(name, np.zeros(episodes))[done] = x[done]
            playing &= ~done
        for k, on in active.items():
            total[k] += reward[k] * on
            length[k] += on
            won = info.get("metrics", {}).get("success_rate", np.zeros(episodes))
            failed[k] |= term[k] & on & ~np.repeat(won > 0, len(on) // len(won))
            on &= ~(term[k] | trunc[k])
    if getattr(p, "apart", False):
        rows, k = range(env.agents), None
        out = {i: {"return": float(total[k][i::len(rows)].mean()), "length": float(length[k][i::len(rows)].mean()),
                   "failure_rate": float(failed[k][i::len(rows)].mean())} for i in rows}
    else:
        out = join(env, {k: {"return": float(total[k].mean()), "length": float(length[k].mean()),
                             "failure_rate": float(failed[k].mean())} for k in teams})
    if is_gym(task):
        out["terminated_rate"] = out.pop("failure_rate")
    out.update({k: float(x.mean()) for k, x in metrics.items()})
    return out
