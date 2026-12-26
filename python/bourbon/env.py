"""Vectorized environments: built-in tasks and tasks written in Python."""
import ctypes as C
import difflib
import inspect
import warnings
from pathlib import Path

import numpy as np

from ._lib import Error, Handle, Stats, array, check_device, encode, gpu_engine, lib, whole
from .world import FREE, SLIDE, World


def tasks():
    """Names of the built-in tasks."""
    names, i = [], 0
    while (n := lib.rl_task_name(i)) is not None:
        names.append(n.decode())
        i += 1
    return names


class Env:
    """`num_envs` environments stepped together; finished episodes restart by themselves.

    step() returns (obs, reward, terminated, truncated, info). info["final_obs"] holds the
    observations before those restarts. `choices` lists the number of options of each action
    when actions are option indices; it is empty for continuous actions.
    """

    name, num_envs, obs_dim, act_dim, control_dt = "task", 0, 0, 0, 0.02
    choices = ()  # Options per action, when actions are option indices.
    roles = {}  # Role per name. With roles, step() takes and returns dicts keyed by name.

    def reset(self, seed=None):
        """Restart all environments; returns the observations (num_envs, obs_dim)."""
        raise NotImplementedError

    def step(self, actions):
        """One control step with actions (num_envs, act_dim); see the class for what it returns."""
        raise NotImplementedError

    def recorder(self, title=None):
        """A Recorder that follows environment 0."""
        raise NotImplementedError


class Role:
    """Sizes of one role: rows (environments times players), observation, and actions."""

    def __init__(self, num_envs, obs_dim, act_dim, choices=()):
        self.num_envs, self.obs_dim, self.act_dim = num_envs, obs_dim, act_dim
        self.choices = tuple(choices)


def parts(env):
    """The roles of an environment; {None: env} when it has none."""
    return env.roles or {None: env}


def split(env, x):
    return x if env.roles else {None: x}


def join(env, d):
    return d if env.roles else d[None]


class BuiltinEnv(Env):
    def __init__(self, task, num_envs, seed, threads):
        self._h = Handle("env", lib.rl_env_create, encode(task), num_envs, seed, threads)
        n, o, a = C.c_size_t(), C.c_size_t(), C.c_size_t()
        lib.rl_env_size(self._h, C.byref(n), C.byref(o), C.byref(a))
        self.name, self.num_envs, self.obs_dim, self.act_dim = task, n.value, o.value, a.value
        self.control_dt = lib.rl_env_control_dt(self._h)

    def reset(self, seed=None):
        obs = np.empty((self.num_envs, self.obs_dim), np.float32)
        s = None if seed is None else C.byref(C.c_uint64(seed))
        lib.rl_env_reset(self._h, s, obs.ctypes.data, obs.size)
        return obs

    def step(self, actions):
        n = self.num_envs
        a = array(actions, np.float32, (n, self.act_dim), "actions")
        obs, last = (np.empty((n, self.obs_dim), np.float32) for _ in range(2))
        reward = np.empty(n, np.float32)
        term, trunc = np.empty(n, bool), np.empty(n, bool)
        lib.rl_env_step(self._h, a.ctypes.data, a.size, obs.ctypes.data, obs.size,
                        reward.ctypes.data, term.ctypes.data, trunc.ctypes.data, n,
                        last.ctypes.data, last.size)
        return obs, reward, term, trunc, {"final_obs": last}

    def recorder(self, title=None):
        h = Handle("recorder", lib.rl_recorder_create_env, self._h, encode(title or self.name))
        return Recorder(h, lambda: lib.rl_recorder_push_env(h, self._h, 0))


class Recorder:
    """Collects motion; save as a 3D web page (small) or an MP4 video."""

    def __init__(self, handle, push):
        self._h, self._push, self.frames, self._angles = handle, push, 0, (-1.0, .3)

    def push(self):
        """Add a frame: how things are now."""
        self._push()
        self.frames += 1

    def look(self, yaw=None, pitch=None, distance=None):
        """Place the camera: angle around z, angle above the ground (radians), and distance (m). None keeps one."""
        if distance is not None and not distance > 0:
            raise ValueError(f"the distance of the camera must be more than 0, not {distance!r}")
        angles = tuple(old if x is None else float(x) for x, old in zip((yaw, pitch), self._angles))
        lib.rl_recorder_look(self._h, *angles, distance or 0.0)
        self._angles = angles

    def save(self, path, width=640, height=360, distance=None, threads=0):
        """Write .html (interactive 3D replay) or .mp4, chosen by the file name. Width and height are for .mp4."""
        path = str(path)
        width, height = whole(width, "width"), whole(height, "height")
        self.look(distance=distance or None)
        if path.endswith(".html"):
            lib.rl_recorder_save_html(self._h, encode(path))
        elif path.endswith(".mp4"):
            lib.rl_recorder_save_mp4(self._h, encode(path), width, height, 0.0, threads)
        else:
            raise ValueError("the file name must end in .html or .mp4")
        return path


# Names that training statistics and evaluation already use.
RESERVED = {"return", "length", "failure_rate", "success_rate", *(n for n, _ in Stats._fields_)}
FIELDS = ("q", "v", "position", "quaternion", "linear", "angular", "contact")


class Sim:
    """`count` independent copies of a world, without any task. It takes the world as it is now: what you change
    in it later shows in the next Sim.

    device="gpu" runs them on the graphics chip, in single precision. It pays off
    with several thousand copies; with fewer the processor is faster.
    """

    def __init__(self, world, count=1, threads=0, device="cpu"):
        self.world, self.count, self.device = world, whole(count, "count"), check_device(device)
        count = self.count
        if device == "gpu":
            self._h = Handle("sim", lib.rl_sim_create_gpu, world.build(), count, gpu_engine())
        else:
            self._h = Handle("sim", lib.rl_sim_create, world.build(), count, threads)
        self.nq, self.nv = (lib.rl_sim_width(self._h, i) for i in (0, 1))
        self.nu, self.nb = lib.rl_sim_width(self._h, 7), len(world.bodies)
        self.bodies = {n: i for i, n in enumerate(world.body_names())}
        self.q_of, self.v_of, q, v = {}, {}, 0, 0
        for b in world.bodies:
            for j in b.joints:
                free = j["kind"] == FREE
                self.q_of[j["name"]] = slice(q, q + 7) if free else q
                self.v_of[j["name"]] = slice(v, v + 6) if free else v
                q, v = q + (7 if free else 1), v + (6 if free else 1)
        self.q0 = self.read("q")[0].copy()
        for m in world.motors:  # Servos start at their home position.
            if m["kind"] == "position":
                self.q0[self.q_of[m["joint"]]] = m["home"]
        for joint, x in world.start.items():
            self.q0[_index(self.q_of, joint, "joint")] = x
        # Commands beyond the range of a motor, if it has one, count as the end of the range.
        self._ranges = np.array([m.get("range") or (-np.inf, np.inf) for m in world.motors]).T
        self._ranges = self._ranges if np.isfinite(self._ranges).any() else None
        # Motor commands at rest: no force, or the home position of servos.
        self.home = np.tile([m["home"] for m in world.motors], (count, 1))
        self.write(np.ones(count, bool), np.tile(self.q0, (count, 1)), np.zeros((count, self.nv)))

    def recorder(self, title=None, dt=0.02, view=0, focus=None, goal=None):
        """Record simulation 0, with `dt` seconds between frames."""
        h = Handle("recorder", lib.rl_recorder_create, self._h, 1 / dt, encode(title or self.world.name),
                   float(view or self._view()))

        def point(f):
            p = None if f is None else np.asarray(f(), float)
            return None if p is None else (C.c_double * 3)(*(p[0] if p.ndim == 2 else p))

        def push():
            center = point(focus or (lambda: self.read("position")[0, min(1, self.nb - 1)]))
            lib.rl_recorder_push(h, self._h, 0, center, point(goal))

        out = Recorder(h, push)
        if self._flat():
            out.look(-np.pi / 2, .12)  # From the side.
        return out

    def _flat(self):
        """Does everything that moves stay in the x-z plane?"""
        turned, some = self.read("quaternion")[0], False
        for b in self.world.bodies:
            for j in b.joints:
                if j["kind"] == FREE:
                    return False
                w, *u = turned[b.index]
                axis = np.asarray(j["axis"], float) / np.linalg.norm(j["axis"])
                axis = axis + 2 * np.cross(u, np.cross(u, axis) + w * axis)
                some = True
                if abs(axis[1]) > 1e-6 if j["kind"] == SLIDE else abs(axis[1]) < 1 - 1e-6:
                    return False
        return some

    def _view(self):
        """Camera distance that shows everything that can move."""
        at, reach = self.read("position")[0], 0.3
        for b in self.world.bodies[1:]:
            for s in b.shapes:
                # A mesh is given by its points, the others by up to three lengths.
                size = np.linalg.norm(s[1], axis=-1).max() + np.linalg.norm(s[2])
                reach = max(reach, np.linalg.norm(at[b.index] - at[1]) + size)
        return min(max(2.5 * reach, 1.5), 25)

    def read(self, field):
        """"q" or "v": joint positions and speeds, (count, nq) and (count, nv). "position", "quaternion", "linear",
        "angular" (velocities), or "contact" (force): one row per body, (count, bodies, 3 or 4). bodies[name], q_of[joint],
        and v_of[joint] tell the places. Joint positions count from the pose in which the world was built."""
        if field not in FIELDS:
            raise ValueError(f"cannot read {field!r}; available: {', '.join(FIELDS)}")
        i = FIELDS.index(field)
        out = np.empty((self.count, lib.rl_sim_width(self._h, i)))
        lib.rl_sim_read(self._h, i, out.ctypes.data, out.size)
        if i < 2:
            return out
        return out.reshape(self.count, self.nb, -1)

    def write(self, mask, q, v):
        """Overwrite q and v of the simulations selected by `mask`, one True or False each."""
        mask = array(mask, np.uint8, (self.count,), "mask")
        q = array(q, float, (self.count, self.nq), "q")
        v = array(v, float, (self.count, self.nv), "v")
        lib.rl_sim_write(self._h, mask.ctypes.data, mask.size, q.ctypes.data, q.size,
                         v.ctypes.data, v.size)

    def place(self, mask, body, poses):
        """Move a body without joints until the next write(): (count, 7) position, quaternion."""
        mask = array(mask, np.uint8, (self.count,), "mask")
        x = array(poses, float, (self.count, 7), "poses")
        lib.rl_sim_place(self._h, mask.ctypes.data, mask.size,
                         _index(self.bodies, body, "body"), x.ctypes.data, x.size)

    def move(self, velocities):
        """Velocity(3) and angular velocity(3) of bodies without joints until changed or
        write(): (count, bodies, 6), zero for all others. Nothing slows them down."""
        w = array(velocities, float, (self.count, self.nb, 6), "velocities")
        lib.rl_sim_move(self._h, w.ctypes.data, w.size)

    def step(self, ctrl=None, substeps=1):
        """ctrl per motor: a fraction of the maximum force, or a servo target position."""
        if substeps != int(substeps) or substeps < 1:
            raise ValueError(f"substeps must be a whole number of at least 1, not {substeps!r}")
        ctrl = np.zeros((self.count, self.nu)) if ctrl is None else ctrl
        c = array(ctrl, float, (self.count, self.nu), "ctrl")
        if self._ranges is not None:
            c = np.ascontiguousarray(np.clip(c, *self._ranges))
        lib.rl_sim_step(self._h, c.ctypes.data, c.size, int(substeps))

    def push(self, wrench):
        """External force(3) and torque(3) on each body until changed: (count, bodies, 6)."""
        w = array(wrench, float, (self.count, self.nb, 6), "wrench")
        lib.rl_sim_wrench(self._h, w.ctypes.data, w.size)


def _index(table, name, what):
    if name not in table:
        raise KeyError(f"no {what} named {name!r}; available: {', '.join(map(str, table))}")
    return table[name]


class Part:
    """One body in every environment. All vectors are in the world frame."""

    def __init__(self, state, index):
        self._s, self._i = state, index

    position = property(lambda self: self._s._field("position")[:, self._i])
    quaternion = property(lambda self: self._s._field("quaternion")[:, self._i])
    velocity = property(lambda self: self._s._field("linear")[:, self._i])

    def __getattr__(self, name):  # Only called for names that do not exist.
        near = {"pos": "position", "xpos": "position", "vel": "velocity", "quat": "quaternion", "rotation": "quaternion",
                "omega": "angular_velocity"}.get(name)
        raise AttributeError(f"a body has no `{name}`" + (f"; did you mean `{near}`?" if near else ""))
    angular_velocity = property(lambda self: self._s._field("angular")[:, self._i])

    @property
    def contact_force(self):
        """Total force from everything it touches, averaged over the last control step (N)."""
        return self._s._field("contact")[:, self._i]

    def _rotated(self, vectors, back):
        q = np.ascontiguousarray(self.quaternion)
        x = np.empty((len(q), 3))
        x[:] = vectors
        lib.rl_rotate(q.ctypes.data, q.size, x.ctypes.data, x.size, back)
        return x

    def to_local(self, vectors):
        """Rotate world vectors into this body's frame."""
        return self._rotated(vectors, True)

    def to_world(self, vectors):
        """Rotate vectors from this body's frame into the world."""
        return self._rotated(vectors, False)

    def point(self, offset):
        """World position of a point fixed to this body, given in its frame."""
        return self.position + self.to_world(offset)

    @property
    def up(self):
        """World up direction seen from the body: (0, 0, 1) when upright."""
        return self.to_local((0, 0, 1))


class State:
    """What a task sees: one row per environment. Values are read when first used."""

    def __init__(self, sim, teams, dt):
        self._sim, self._cache, self._teams, self.n = sim, {}, teams, sim.count
        now, before = ({k: getattr(t, a) for k, t in teams.items()} for a in ("now", "before"))
        # One array, or one per role: action["runner"] has shape (n, players, actions).
        self.action = now[None] if None in teams else now
        self.last_action = before[None] if None in teams else before
        self.steps = np.zeros(sim.count, int)
        self.time = np.zeros(sim.count)
        self.dt = dt  # Seconds per control step.
        self._glide, self._moved = np.zeros((sim.count, sim.nb, 6)), False
        self._wrench, self._pushed = np.zeros((sim.count, sim.nb, 6)), False

    def _field(self, name):
        if name not in self._cache:
            a = self._sim.read(name)
            a.flags.writeable = False  # Writing here would not change the simulation.
            self._cache[name] = a
        return self._cache[name]

    q = property(lambda self: self._field("q"))
    v = property(lambda self: self._field("v"))

    def body(self, name):
        return Part(self, _index(self._sim.bodies, name, "body"))

    def angle(self, joint):
        """Position of a joint (rad or m)."""
        return self.q[:, _index(self._sim.q_of, joint, "joint")]

    def speed(self, joint):
        """Velocity of a joint (rad/s or m/s)."""
        return self.v[:, _index(self._sim.v_of, joint, "joint")]

    def chose(self, choice, option, role=None):
        """True where `option` of `choice` was picked (one column per player, if several)."""
        team = _index(self._teams, role, "role")
        names, options = list(team.options), _index(team.options, choice, "choice")
        if option not in options:
            raise KeyError(f"choice {choice!r} has no option {option!r}; "
                           f"available: {', '.join(map(str, options))}")
        return team.now[..., names.index(choice)] == options.index(option)

    def contact(self, body, other):
        """Force on `body` from `other`, averaged over the last control step: (n, 3).

        "world" stands for the ground, terrain, and everything in world.fixed.
        """
        return self._pair(lib.rl_sim_contact, "force", body, other, (self.n, 3))

    def impact(self, body, other):
        """How fast two bodies ran into each other during the last control step (m/s): (n,).

        This is the speed just before the contact slowed them down, along the direction of the
        contact. It is 0 where they did not touch, and close to 0 while one rests on the other.
        """
        return self._pair(lib.rl_sim_impact, "impact", body, other, (self.n,))

    def _pair(self, read, what, body, other, shape):
        for name in (body, other):
            if name in ("ground", "floor", "terrain") and name not in self._sim.bodies:
                raise KeyError(f"no body named {name!r}; the ground is called 'world' here")
        pair = (_index(self._sim.bodies, body, "body"), _index(self._sim.bodies, other, "body"))
        if (what, *pair) not in self._cache:
            out = np.empty(shape)
            read(self._sim._h, *pair, out.ctypes.data, out.size)
            self._cache[(what, *pair)] = out
        return self._cache[(what, *pair)]

    def touching(self, body, other):
        """True where two bodies touched at any moment of the last control step."""
        return self.contact(body, other).any(1)

    def __getattr__(self, name):  # Only called for names that do not exist.
        raise AttributeError(_no_memory(name, self.__dict__.get("_memory", ())))

    def __setattr__(self, name, value):
        """`s.last = x` for something in `memory` keeps x: restarts write there, too."""
        memory = self.__dict__.get("_memory", ())
        if name in memory:
            x, old = np.array(value, float), memory[name]
            if x.shape != old.shape:
                try:
                    x = np.broadcast_to(x, old.shape).copy()
                except ValueError:
                    raise ValueError(f"s.{name} has shape {old.shape}, as declared in `memory`; it cannot take shape "
                                     f"{x.shape}" + (". Write x[:, None] for one number per environment"
                                                     if x.shape == old.shape[:1] else "")) from None
            memory[name] = value = x
        object.__setattr__(self, name, value)

    def push(self, body, force=(0, 0, 0), torque=(0, 0, 0)):
        """Apply a world-frame force (N) and torque (N m) until the next control step."""
        w = self._wrench[:, _index(self._sim.bodies, body, "body")]
        w[:, :3] += _rows(force, self.n, 3)
        w[:, 3:] += _rows(torque, self.n, 3)
        self._pushed = True

    def move(self, body, position=None, velocity=None, rotation=None, angular_velocity=None):
        """Move a still body (one without joints) during this control step: lifts, doors, belts.

        Call it in control(), in every step in which it should move. Give either where it should
        be at the end of the step, s.dt from now, or how fast it goes: `position` (m) or
        `velocity` (m/s), and `rotation` (quaternion) or `angular_velocity` (rad/s). World frame,
        one vector for all or one row per environment.

        It moves exactly like that, pushes what is in its way, and carries what lies on it. A
        position far away means a high speed: to start somewhere else, use s.place() in reset().
        """
        i = _index(self._sim.bodies, body, "body")
        _need_still(self._sim.world.bodies[i], "moved")
        if position is not None and velocity is not None:
            raise ValueError("give either position or velocity, not both")
        if rotation is not None and angular_velocity is not None:
            raise ValueError("give either rotation or angular_velocity, not both")
        w = self._glide[:, i]
        if position is not None:
            w[:, :3] = (_rows(position, self.n, 3) - self._field("position")[:, i]) / self.dt
        if velocity is not None:
            w[:, :3] = _rows(velocity, self.n, 3)
        if rotation is not None:
            w[:, 3:] = _turn(self._field("quaternion")[:, i], _rows(rotation, self.n, 4)) / self.dt
        if angular_velocity is not None:
            w[:, 3:] = _rows(angular_velocity, self.n, 3)
        self._moved = True


# What people who know MuJoCo or Gymnasium look for, and what it is here.
OTHER_NAMES = {"qpos": "s.q", "qvel": "s.v", "data": "s.q, s.v, and s.body(name)", "ctrl": "s.action",
               "sensor": "s.q, s.v, and s.body(name)", "sensordata": "s.q, s.v, and s.body(name)", "xpos": "s.body(name).position",
               "obs": "what observe() returns", "t": "s.time", "num_envs": "s.n"}
OTHER_METHODS = {"step": "control", "_get_obs": "observe", "get_obs": "observe", "observation": "observe", "done": "terminated",
                 "is_done": "terminated", "is_terminated": "terminated", "get_reward": "reward", "compute_reward": "reward",
                 "reset_model": "reset", "is_success": "succeeded", "info": "metrics", "truncated": "seconds= in @bb.task", "get_info": "metrics", "_get_info": "metrics"}


def _no_memory(name, memory, value=None, start=False):
    if name in OTHER_NAMES and (value is None and not start or name in ("qpos", "qvel")):
        return f"there is no s.{name}; here it is {OTHER_NAMES[name]}"
    if start and (hasattr(State, name) or name in ("time", "steps", "dt", "action", "last_action")):
        return (f"s.{name} is not there in reset(), where the new episode is only being made: change s.q and s.v, or use s.set() and "
                "s.place()")
    if not start and hasattr(Start, name):
        return f"s.{name}() is only there in reset()"
    known = f" Declared: {', '.join(memory)}." if memory else ""
    width = 3 if value is None else 1 if np.ndim(value) < 2 else np.shape(value)[-1]
    return (f"there is no s.{name}. To keep a value through the episode, declare it in the class with its "
            f"width: memory = {{{name!r}: {width}}}.{known}")


def _turn(a, b):
    """Rotation vector that takes quaternions `a` to `b`, the short way."""
    w, u, x, v = a[:, :1], -a[:, 1:], b[:, :1], b[:, 1:]  # b times the inverse of a
    size = np.linalg.norm(b, axis=1, keepdims=True)
    if not (size > 1e-6).all():
        raise ValueError("rotation must be a quaternion (w, x, y, z) that is not zero")
    real = (x * w - (v * u).sum(1, keepdims=True)) / size
    imag = (x * u + w * v + np.cross(v, u)) / size
    imag = np.where(real < 0, -imag, imag)
    s = np.linalg.norm(imag, axis=1, keepdims=True)
    return imag * np.where(s > 1e-9, 2 * np.arctan2(s, np.abs(real)) / np.maximum(s, 1e-9), 2)


def _is_still(b):
    return b.index != 0 and not b.joints and b.parent.index == 0


def _need_still(b, what):
    if not _is_still(b):
        joints = ", ".join(j["name"] for j in b.joints)
        raise ValueError(f"{b.name!r} cannot be {what}: " + (
            f"use its joints instead: {joints}" if joints else
            "shapes of world.fixed never move; use world.body(name) without joints"
            if b.index == 0 else f"it is attached to {b.parent.name!r}; use that instead"))


def _rows(x, n, width):
    x = np.asarray(x, float)
    if x.shape not in ((width,), (n, width)):
        raise ValueError(f"expected shape ({width},) or ({n}, {width}), got {x.shape}")
    return np.broadcast_to(x, (n, width))


class Start:
    """Initial state of the restarting environments: change q, v, and your own memory."""

    def __init__(self, sim, ids, memory):
        self._sim, self.n, self._still = sim, len(ids), {}
        self.q = np.tile(sim.q0, (self.n, 1))
        self.v = np.zeros((self.n, sim.nv))
        self._memory = memory
        for k, a in memory.items():
            setattr(self, k, a[ids])

    def __setattr__(self, name, value):
        if name[0] != "_" and name not in ("n", "q", "v") and name not in self._memory:
            raise AttributeError(_no_memory(name, self._memory, value, True))
        object.__setattr__(self, name, value)

    def __getattr__(self, name):  # Only called for names that do not exist.
        raise AttributeError(_no_memory(name, self.__dict__.get("_memory", ()), start=True))

    def set(self, joint, position, velocity=0.0):
        """Position (rad or m) and velocity of a joint: one number for all, or one per environment."""
        if isinstance(self._sim.q_of.get(joint), slice) and np.shape(position)[-1:] != (7,):
            raise ValueError(f"{joint!r} moves freely, so it has no single position; use "
                             f"s.place({joint!r}, position=...)")
        self.q[:, _index(self._sim.q_of, joint, "joint")] = position
        self.v[:, _index(self._sim.v_of, joint, "joint")] = velocity

    def place(self, body, position=None, velocity=None, rotation=None, angular_velocity=None):
        """Put a still, free, or planar body somewhere. World frame.

        Values are one vector for all, or one row per restarting environment: position (m),
        velocity (m/s), and angular_velocity (rad/s) have 3 numbers, rotation (w, x, y, z) has 4.
        What is not given stays as the world describes it. A planar body uses x, z, and the
        rotation about y; for its angle use set("<body>_angle", ...).

        A still body is one without joints, attached to the world: a platform, a wall, the base of
        an arm. It stays where it is put, whatever hits it, unless control() calls s.move().
        """
        b = self._sim.world.bodies[_index(self._sim.bodies, body, "body")]
        kinds = [j["name"] for j in b.joints]
        if _is_still(b):
            if velocity is not None or angular_velocity is not None:
                raise ValueError(f"{body!r} stands still at the start; move it with "
                                 f"s.move({body!r}, velocity=...) in control()")
            if body not in self._still:
                self._still[body] = np.tile(np.array(
                    [*b.at, *((1, 0, 0, 0) if b.rotation is None else b.rotation)], float), (self.n, 1))
            pose = self._still[body]
            if position is not None:
                pose[:, :3] = self._rows(position, 3)
            if rotation is not None:
                pose[:, 3:] = self._rows(rotation, 4)
        elif b.joints and b.joints[0]["kind"] == FREE:
            q, v = self._sim.q_of[kinds[0]].start, self._sim.v_of[kinds[0]].start
            for x, to, width in ((position, self.q[:, q:q + 3], 3), (rotation, self.q[:, q + 3:q + 7], 4),
                                 (velocity, self.v[:, v:v + 3], 3),
                                 (angular_velocity, self.v[:, v + 3:v + 6], 3)):
                if x is not None:
                    to[:] = self._rows(x, width)
        elif kinds == [f"{body}_x", f"{body}_z", f"{body}_angle"]:
            if rotation is not None:
                raise ValueError(f'use set("{body}_angle", ...) to turn a planar body')
            for x, to, index, start in ((position, self.q, self._sim.q_of, b.at),
                                        (velocity, self.v, self._sim.v_of, (0, 0, 0))):
                if x is not None:
                    x = self._rows(x, 3)
                    to[:, index[kinds[0]]], to[:, index[kinds[1]]] = (
                        x[:, 0] - start[0], x[:, 2] - start[2])
            if angular_velocity is not None:
                self.v[:, self._sim.v_of[kinds[2]]] = self._rows(angular_velocity, 3)[:, 1]
        else:
            _need_still(b, "placed")

    def _rows(self, x, width):
        return _rows(x, self.n, width)


KNOWN = ("observe", "reward", "terminated", "succeeded", "reset", "metrics", "control", "camera", "goal",
         "choices", "actions", "view", "memory")


def rounded(env):
    """What to say where control_hz does not fit the time step of the world, or None."""
    if not isinstance(env, TaskEnv) or abs((hz := env.task._bourbon["control_hz"]) * env.control_dt - 1) <= .01:
        return None
    return (f"control_hz={hz:g} becomes {1 / env.control_dt:.4g}: a control step is a whole number of "
            f"steps of dt={env.sim.world.dt:g} s")


def misspelled(cls):
    """Names in a task class that nothing uses and that look like one that is missing: [(name, meant)]."""
    out = []
    # What other methods use is a helper, whatever its name.
    used = {n for f in vars(cls).values() if hasattr(f, "__code__") for n in f.__code__.co_names}
    for name in vars(cls):
        if name in used:
            continue
        if name in OTHER_METHODS and callable(getattr(cls, name)) and not hasattr(cls, OTHER_METHODS[name]):
            out.append((name, OTHER_METHODS[name]))
            continue
        near = [] if name[0] == "_" or name in KNOWN else difflib.get_close_matches(name, KNOWN, 1, .8)
        if near and not hasattr(cls, near[0]):
            out.append((name, near[0]))
    return out


def task(world, control_hz=50, seconds=10, agents=1, roles=None):
    """Turn a class into a task.

    Methods get a State `s` with one row per environment and return arrays of that length:
      observe(s)         list of arrays, joined into the observation   (required)
      reward(s)          one number per environment                    (required)
      terminated(s)      True where the episode failed; ends it
      succeeded(s)       True where the goal is reached; ends the episode as a success
      reset(s, rng)      change the Start `s` of restarting environments: s.set(joint, position,
                         velocity), s.place(body, position, velocity), or s.q and s.v
      metrics(s)         dict of results to report, such as {"hit": array}. True/False counts if
                         it was True at any time in the episode, a number counts as it ends.
                         Use flag.astype(float) for "true at the end"
      control(s)         runs before every step: call s.push(...) or s.move(...), and return motor
                         commands or None. After None, actions drive the motors as without
                         control(), or with `actions` or `choices`, motors stay at rest
      camera(s), goal(s) points (3 numbers) for recordings of environment 0

    `control_hz` is rounded so that a control step is a whole number of steps of the world's `dt` (5 ms unless given).
    Forces from s.push(...) stay the same for a whole control step.

    Class attributes:
      choices = {"move": ["left", "stay", "right"]}   pick options, read with s.chose(...)
      actions = 2                 number of continuous actions, when not one per motor
      view = 8                    camera distance in recordings (m)
      memory = {"goal": 3}        an array s.goal of shape (n, 3) that lasts for the episode

    With `agents` above 1, one policy plays every agent: observe(s, me) and reward(s, me) are
    called for me = 0, 1, ..., and s.action has shape (n, agents, actions).

    `roles={"tagger": 1, "runner": 2}` trains one policy per role, against or with each other.
    The numbers count the players of a role. Then `actions` and `choices` are dicts by role,
    methods are observe(s, role, me) and reward(s, role, me), and actions are read with
    s.action["tagger"][:, me] and s.chose("move", "left", "runner")[:, me].
    """
    if isinstance(world, type) and callable(getattr(world, "observe", None)):
        raise TypeError(f"@bb.task needs the world: write @bb.task(world) above class {world.__name__}")
    if not isinstance(world, World) and not callable(world):
        raise TypeError("the first argument of @task must be a World")
    if not seconds > 0 or not control_hz > 0:
        raise ValueError(f"seconds and control_hz must be more than 0, not {seconds!r} and {control_hz!r}")
    if agents < 1:
        raise ValueError("agents must be at least 1")
    if roles is not None:
        if agents != 1:
            raise ValueError("use either `agents` or `roles`, not both")
        if not isinstance(roles, dict) or not roles or any(not isinstance(k, str) or not k.isidentifier() for k in roles):
            raise ValueError(f"roles must map simple names to player counts, as in {{\"tagger\": 1, \"runner\": 2}}, not {roles!r}")
        if "latest" in roles:
            raise ValueError("a role cannot be named 'latest': tasks without roles save their policy under that name")
        if any(int(n) != n or n < 1 for n in roles.values()):
            raise ValueError("every role needs at least one player")

    def wrap(cls):
        for name, meant in misspelled(cls):
            warnings.warn(f"nothing uses {cls.__name__}.{name}; did you mean `{meant}`?", stacklevel=2)
        for need in ("observe", "reward"):
            if not callable(getattr(cls, need, None)):
                raise TypeError(f"task {cls.__name__} needs a method {need}")
        for name in ("observe", "reward", "terminated", "reset", "control", "camera", "goal",
                     "metrics", "succeeded"):
            f = getattr(cls, name, None)
            if f is not None:
                want = ["self", "s"]
                if name == "reset":
                    want.append("rng")
                if name in ("observe", "reward"):
                    want += ["role", "me"] if roles else ["me"] if agents > 1 else []
                if len(inspect.signature(f).parameters) != len(want):
                    raise TypeError(f"{cls.__name__}.{name} must take ({', '.join(want)})")
        if isinstance(world, World):
            real = 1 / (max(1, round(1 / (control_hz * world.dt))) * world.dt)
            if abs(control_hz / real - 1) > .05:
                warnings.warn(f"control_hz={control_hz:g} becomes {real:.4g}: a control step is a whole number of steps of "
                              f"dt={world.dt:g} s", stacklevel=2)
        cls._bourbon = dict(world=world, control_hz=control_hz, seconds=seconds, agents=agents,
                          roles=dict(roles or {}))
        return cls

    return wrap


def _options(choices):
    """Choices with every option list spelled out."""
    out = {}
    for name, options in choices.items():
        out[name] = list(range(options)) if isinstance(options, int) else list(options)
        if len(out[name]) < 2:
            raise ValueError(f"choice {name!r} needs at least two options")
    return out


class _Team:
    """The players of one role: their action layout and current actions."""

    def __init__(self, worlds, players, actions, options, flat):
        self.players, self.options = players, options
        self.choices = tuple(len(o) for o in options.values())
        self.act_dim, self.rows = actions, worlds * players
        shape = (worlds, actions) if flat else (worlds, players, actions)
        self.now, self.before = np.zeros(shape), np.zeros(shape)

    def set(self, actions):
        a = array(actions, float, (self.rows, self.act_dim), "actions")
        if self.choices:
            if ((a < 0) | (a >= self.choices) | (a != np.floor(a))).any():
                raise ValueError(f"actions must be option indices below {self.choices}")
        else:
            a = np.clip(a, -1, 1)
        self.before[:] = self.now
        self.now[:] = a.reshape(self.now.shape)


class TaskEnv(Env):
    def __init__(self, cls, num_envs, seed, threads, device):
        spec = cls._bourbon
        world = spec["world"] if isinstance(spec["world"], World) else spec["world"]()
        self.task, self.name, self.worlds = cls(), cls.__name__, num_envs
        self.sim = Sim(world, num_envs, threads, device)
        self.substeps = max(1, round(1 / (spec["control_hz"] * world.dt)))
        self.control_dt = self.substeps * world.dt
        self.max_steps = max(1, round(spec["seconds"] / self.control_dt))
        self._home = np.array([m["home"] for m in world.motors])
        self._span = np.array([m["span"] for m in world.motors])
        self._teams = self._make_teams(cls, spec, world)
        self.state = State(self.sim, self._teams, self.control_dt)
        self.memory, self._same, self._widths = {}, {}, {}
        self.agents = spec["agents"]
        for k, w in getattr(cls, "memory", {}).items():
            if hasattr(self.state, k) or hasattr(Start, k):
                raise ValueError(f"memory name {k!r} is reserved")
            self.memory[k] = np.zeros((num_envs,) + ((w,) if np.isscalar(w) else tuple(w)))
        self.state._memory = self.memory
        for k, x in self.memory.items():
            setattr(self.state, k, x)
        self.linger, self._late = 0, 0  # Steps a recording runs on after an episode ends.
        self._seen = {}
        self.rng = np.random.default_rng(seed)
        obs = self.reset()
        if spec["roles"]:
            self.roles = {k: Role(t.rows, obs[k].shape[1], t.act_dim, t.choices)
                          for k, t in self._teams.items()}
            self.num_envs = sum(t.rows for t in self._teams.values())
        else:
            t = self._teams[None]
            self.num_envs, self.obs_dim, self.act_dim = t.rows, obs.shape[1], t.act_dim
            self.choices = t.choices

    def _make_teams(self, cls, spec, world):
        roles, custom = spec["roles"], hasattr(cls, "control")
        actions, choices = getattr(cls, "actions", None), getattr(cls, "choices", {})
        # Actions drive the motors one to one, unless control() returns something else.
        self._direct = not custom or (actions is None and not choices)
        if roles:
            actions = {} if actions is None else actions
            for what, table in (("actions", actions), ("choices", choices)):
                if not isinstance(table, dict) or not set(table) <= set(roles):
                    raise ValueError(f"`{what}` must be a dict with the roles {', '.join(roles)}")
            for k in roles:
                if (k in actions) == (k in choices):
                    raise ValueError(f"role {k!r} needs either `actions` or `choices`, such as actions = "
                                     "{" + ", ".join(f"{r!r}: 1" for r in roles) + "} for one number each")
        else:
            roles = {None: spec["agents"]}
            if choices and actions is not None:
                raise ValueError("use either `choices` or `actions`, not both")
            if actions is None and not choices:
                if self.sim.nu == 0:
                    raise Error(f"world {world.name!r} has no motors; add some with motor() or "
                                "servo(), or set `actions` or `choices` and write "
                                "control(self, s)")
                if self.sim.nu % roles[None]:
                    raise Error(f"{self.sim.nu} motors cannot be shared by {roles[None]} agents")
                actions = self.sim.nu // roles[None]
            actions, choices = {None: actions}, {None: choices}
        teams, flat = {}, not spec["roles"] and spec["agents"] == 1
        for k, players in roles.items():
            options = _options(choices.get(k) or {})
            count = len(options) or actions[k]
            teams[k] = _Team(self.worlds, players, count, options, flat)
        total = sum(t.players * t.act_dim for t in teams.values())
        if not custom and (any(t.options for t in teams.values()) or total != self.sim.nu):
            raise Error(f"task {self.name} needs control(self, s) to use its actions")
        return teams

    def _start(self, ids):
        s = Start(self.sim, ids, self.memory)
        if hasattr(self.task, "reset"):
            self.task.reset(s, self.rng)
        q, v = np.tile(self.sim.q0, (self.worlds, 1)), np.zeros((self.worlds, self.sim.nv))
        q[ids], v[ids] = s.q, s.v
        mask = np.zeros(self.worlds, bool)
        mask[ids] = True
        self.sim.write(mask, q, v)
        for body, pose in s._still.items():
            poses = np.zeros((self.worlds, 7))
            poses[ids] = pose
            self.sim.place(mask, body, poses)
        for k, a in self.memory.items():
            x = np.asarray(getattr(s, k), float)
            try:
                a[ids] = x
            except ValueError:
                raise ValueError(f"{self.name}.reset: s.{k} has shape {a[ids].shape}, as declared in `memory`; "
                                 f"it cannot take shape {x.shape}") from None
        t = self.state
        t._cache.clear()
        t.steps[ids] = t.time[ids] = 0
        for a in self._seen.values():
            a[ids] = 0
        for team in self._teams.values():
            team.now[ids] = team.before[ids] = 0

    def _vector(self, value, what, dtype=np.float32, who=()):
        if value is None:
            raise ValueError(f"{self.name}.{what} returned nothing; is a `return` missing?")
        a = np.asarray(value)
        if dtype is bool and a.dtype != bool and not np.isin(a, (0, 1)).all():
            raise ValueError(f"{self.name}.{what} must return True or False per environment, such as "
                             f"`height < 0.2`, not numbers like {a.flat[np.argmax(~np.isin(a, (0, 1)))]:.3g}")
        if a.ndim == 0:
            # A constant is fine. A value that depends on the state must not be mixed over the environments.
            if self.worlds > 1 and (dtype is bool and a or self._same.setdefault((what, *who), a) != a):
                raise ValueError(f"{self.name}.{what} returned a single {a} for all {self.worlds} environments. "
                                 "Return one value for each: no mean(), any() or max() over all of them")
            a = np.full(self.worlds, a)
        if a.shape != (self.worlds,):
            raise ValueError(f"{self.name}.{what} must return one value per environment, "
                             f"shape ({self.worlds},), got {a.shape}")
        return a.astype(dtype)

    def _each(self, method, use):
        """Call `method` for every player; one row per (world, player), by role."""
        out = {}
        for role, t in self._teams.items():
            if t.now.ndim == 2:  # A single player.
                out[role] = use(method(self.state), (role, 0))
                continue
            who = () if role is None else (role,)
            rows = np.stack([use(method(self.state, *who, i), (role, i)) for i in range(t.players)], 1)
            out[role] = rows.reshape(t.rows, *rows.shape[2:])
        return self._pack(out)

    def _pack(self, d):
        return d[None] if None in d else d

    def _join(self, parts, who):
        if parts is None:
            raise ValueError(f"{self.name}.observe returned nothing; is a `return` missing?")
        if isinstance(parts, dict):
            raise TypeError(f"{self.name}.observe must return a list of arrays, not a dict; for example [s.q, s.v]")
        parts = [parts] if isinstance(parts, np.ndarray) else list(parts)
        columns = []
        for i, p in enumerate(parts):
            p = np.asarray(p, np.float32)
            if p.ndim == 0 or p.shape[0] != self.worlds:
                raise ValueError(f"{self.name}.observe: item {i} has shape {p.shape}, "
                                 f"but the first size must be {self.worlds}")
            columns.append(p.reshape(self.worlds, -1))
        out = np.concatenate(columns, 1)
        width = self._widths.setdefault(who[0], out.shape[1])
        if out.shape[1] != width:
            raise ValueError(f"{self.name}.observe returned {out.shape[1]} numbers per environment, but {width} "
                             "before; it must always be the same number, for every player of a role too")
        return out

    def _observe(self):
        return self._each(self.task.observe, self._join)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        return self.restart(np.arange(self.worlds))

    def restart(self, ids, seed=None):
        """Restart some of the environments. Returns the observations of all."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._start(np.asarray(ids, int))
        return self._observe()

    def _control(self):
        s = self.state
        if s._pushed:
            s._wrench[:] = 0
        if s._moved:
            s._glide[:] = 0
        ctrl, was, moved = None, s._pushed, s._moved
        s._pushed = s._moved = False
        if hasattr(self.task, "control"):
            ctrl = self.task.control(s)
            if ctrl is None and self.sim.nu and not self._direct:
                ctrl = np.tile(self._home, (self.worlds, 1))
        if ctrl is None and self._direct:
            ctrl = self._home + self._span * np.concatenate(
                [t.now.reshape(self.worlds, -1) for t in self._teams.values()], 1)
        if s._pushed or was:
            self._given("a force", s._wrench)
            self.sim.push(s._wrench)
        if s._moved or moved:
            self._given("a velocity", s._glide)
            self.sim.move(s._glide)
        self._given("a motor command", ctrl)
        return ctrl

    def _sound(self):
        """Stop with the cause where speeds grew without end: the observations would overflow next."""
        v = self.state.v
        if v.size == 0 or v.max() < 1e15 and v.min() > -1e15:  # Not true for nan either.
            return
        world, column = np.argwhere(~(np.abs(v) < 1e15))[0]
        joint = next(j for j, at in self.sim.v_of.items()
                     if (at.start <= column < at.stop if isinstance(at, slice) else at == column))
        body = next(b.name for b in self.sim.world.bodies for j in b.joints if j["name"] == joint)
        raise Error(f"the simulation blew up {self._when(world)}: the speed of {body!r} grew to {abs(v[world, column]):.2g}. "
                    + self._stiff())

    def _when(self, world):
        return f"in step {int(self.state.steps[world]) + 1} of environment {world}"

    def _stiff(self):
        if hasattr(self.task, "control"):
            return ("Often a force from control() is too stiff: it holds for a whole control step, so `-c * speed` grows "
                    f"without end if c is above 2 * mass (or inertia) * {1 / self.control_dt:.4g}, the control_hz. Lower c, "
                    "raise control_hz, or use a servo or the damping of a joint")
        return ("Look for bodies that start inside each other, very light bodies with strong motors, or try a smaller "
                "`dt` in the World")

    def _given(self, what, x):
        """What control() asks for must be numbers."""
        if x is None or np.isfinite(x).all():
            return
        world = np.argwhere(~np.isfinite(x))[0][0]
        fast = np.abs(self.state.v[world]).max()
        if fast > 1e4:
            raise Error(f"the simulation blew up {self._when(world)}: speeds reached {fast:.2g}. " + self._stiff())
        raise ValueError(f"{self.name}.control gave nan or inf as {what} {self._when(world)}; look for a division by 0, "
                         "or a root or logarithm of a number below 0")

    def step(self, actions):
        if self.roles and set(actions) != set(self.roles):
            raise ValueError(f"actions must be a dict with the roles {', '.join(self.roles)}")
        for role, t in self._teams.items():
            t.set(actions if role is None else actions[role])
        s = self.state
        self.sim.step(self._control(), self.substeps)
        s._cache.clear()
        self._sound()
        s.steps += 1
        s.time[:] = s.steps * self.control_dt
        term = np.zeros(self.worlds, bool)
        if hasattr(self.task, "terminated"):
            term = self._vector(self.task.terminated(s), "terminated", bool)
        won = None
        if hasattr(self.task, "succeeded"):
            won = self._vector(self.task.succeeded(s), "succeeded", bool)
            term = term | won
        reward = self._each(self.task.reward, lambda r, who: self._vector(r, "reward", who=who))
        trunc = ~term & (s.steps >= self.max_steps)
        obs = last = self._observe()
        metrics = self._metrics()
        if won is not None:
            metrics["success_rate"] = won.astype(float)
        if self.linger:
            term, trunc = self._wait(term, trunc)
        done = np.flatnonzero(term | trunc)
        if len(done):
            self._start(done)
            obs = self._observe()
        # Episodes of all players in one world end together.
        term, trunc = (self._pack({k: np.repeat(x, t.players) for k, t in self._teams.items()})
                       for x in (term, trunc))
        return obs, reward, term, trunc, {"final_obs": last, "metrics": metrics}

    def _metrics(self):
        """Results of the current episodes, one value per world."""
        if not hasattr(self.task, "metrics"):
            return {}
        found = self.task.metrics(self.state)
        if not isinstance(found, dict):
            raise TypeError(f'{self.name}.metrics must return a dict such as {{"hit": array}}, not '
                            f"{type(found).__name__}")
        for name, x in found.items():
            if name in RESERVED or "/" in name:
                raise ValueError(f"metric name {name!r} is reserved")
            flag = np.asarray(x).dtype == bool
            x = self._vector(x, f"metrics[{name!r}]", float)
            old = self._seen.setdefault(name, np.zeros(self.worlds))
            old[:] = np.maximum(old, x) if flag else x
        return {k: a.copy() for k, a in self._seen.items()}

    def _wait(self, term, trunc):
        """For recordings of one world: let the scene play on before it restarts."""
        if self._late == 0 and term[0]:
            self._late = self.linger
            return term & False, trunc & False
        if self._late:
            self._late -= 1
            return np.array([self._late == 0]), trunc & False
        return term, trunc

    def recorder(self, title=None):
        def point(name):
            f = getattr(self.task, name, None)
            return f and (lambda: f(self.state))
        return self.sim.recorder(title or self.name, self.control_dt,
                                 getattr(self.task, "view", 0), point("camera"), point("goal"))


def make(task, num_envs=1, seed=1, threads=0, device="cpu"):
    """Create environments of a built-in task (by name), of a @task class, or of a Gymnasium
    environment, which is copied. A VectorEnv keeps its own number of environments.

    device="gpu" simulates a @task class on the graphics chip; see Sim.
    """
    from .gym import GymEnv, is_gym
    check_device(device)
    num_envs = whole(num_envs, "num_envs")
    if is_gym(task):
        return GymEnv(task, num_envs, seed)
    if isinstance(task, str):
        if Path(task).exists():
            raise ValueError(f"{task!r} is a file or folder; give the task first, and then its policy")
        if device == "gpu":
            raise ValueError(f"the built-in task {task!r} runs on the CPU only; "
                             'device="gpu" works with your own @bourbon.task classes')
        return BuiltinEnv(task, num_envs, seed, threads)
    if hasattr(task, "_bourbon"):
        if not isinstance(task, type):
            raise TypeError(f"give the class itself, {type(task).__name__}, not {type(task).__name__}()")
        return TaskEnv(task, num_envs, seed, threads, device)
    if isinstance(task, Env):
        raise TypeError("this needs the task itself (its class or name), not the environment "
                        "that make() returned")
    raise TypeError("expected a built-in task name, a class decorated with @bourbon.task, or a "
                    "Gymnasium environment")
