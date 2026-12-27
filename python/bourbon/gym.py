"""Gymnasium in both directions: train its environments here, or use our tasks elsewhere."""
import copy
import sys

import numpy as np

from .env import Env, make


def is_gym(task):
    """A Gymnasium environment (one or a VectorEnv), its class, or a function that makes one?"""
    if isinstance(task, (str, Env)) or hasattr(task, "_bourbon"):
        return False
    gym = sys.modules.get("gymnasium")
    if isinstance(task, type):
        return gym is not None and issubclass(task, gym.Env)
    return callable(task) or gym is not None and isinstance(task, (gym.Env, gym.vector.VectorEnv))


def _single(make_one):
    env = make_one()
    gym = sys.modules.get("gymnasium")
    if gym is None or not isinstance(env, gym.Env):
        raise TypeError("the function must return a gymnasium.Env, not "
                        f"{type(env).__module__}.{type(env).__name__}")
    return env


def _copies(task, n):
    if callable(task):
        return [_single(task) for _ in range(n)]
    try:
        return [copy.deepcopy(task) for _ in range(n)]
    except Exception as e:
        raise ValueError("this environment cannot be copied; give a function that makes one, such as "
                         'train(lambda: gymnasium.make("CartPole-v1"))') from e


class GymEnv(Env):
    """Gymnasium environments as one Env.

    Observations are flattened to one row of numbers. Continuous actions from -1 to 1 cover the
    range of the action space, or pass unchanged where it has no limits.
    """

    def __init__(self, task, num_envs=1, seed=1):
        from gymnasium.vector import SyncVectorEnv, VectorEnv
        self.envs, self.vector = None, None
        if type(task) is SyncVectorEnv:  # Its parts can be stepped here, whatever its reset mode.
            self.envs = task.envs
        elif isinstance(task, VectorEnv):
            mode = task.metadata.get("autoreset_mode")
            if getattr(mode, "value", mode) != "SameStep":
                raise ValueError("a VectorEnv must restart episodes in the same step: create it with "
                                 "autoreset_mode=gymnasium.vector.AutoresetMode.SAME_STEP, or give "
                                 "train() a single environment, which it copies itself")
            self.vector = task
        else:
            self.envs = _copies(task, num_envs)
        self.num_envs = self.vector.num_envs if self.vector else len(self.envs)
        self._spaces(self.vector or self.envs[0])
        one = self.vector or self.envs[0]
        self.spec = one.spec
        self.name = (self.spec.id if self.spec else type(one.unwrapped).__name__)
        self.name = self.name.replace("/", "-").replace(":", "-")
        self.control_dt = 1 / (one.metadata.get("render_fps") or 50)
        self.seed, self.first = seed, True

    def _spaces(self, one):
        from gymnasium import spaces
        self.seen = one.single_observation_space if self.vector else one.observation_space
        self.acts = a = one.single_action_space if self.vector else one.action_space
        try:
            self.obs_dim = spaces.flatdim(self.seen)
        except (NotImplementedError, ValueError) as e:
            raise ValueError(f"observations of the kind {self.seen} have no fixed size") from e
        if isinstance(a, spaces.Discrete):
            self.choices, self.start = (int(a.n),), int(a.start)
        elif isinstance(a, spaces.MultiDiscrete):
            self.choices = tuple(int(n) for n in a.nvec.ravel())
            self.start = np.ravel(getattr(a, "start", 0))
        elif isinstance(a, spaces.MultiBinary):
            self.choices, self.start = (2,) * int(np.prod(a.shape)), 0
        elif isinstance(a, spaces.Box):
            self.low, self.high = (x.ravel().astype(float) for x in (a.low, a.high))
            self.scaled = np.isfinite(self.low) & np.isfinite(self.high)
        else:
            raise ValueError(f"actions of the kind {type(a).__name__} are not supported; "
                             "use Box, Discrete, MultiDiscrete, or MultiBinary")
        self.act_dim = len(self.choices) or len(self.low)

    def _row(self, obs):
        from gymnasium import spaces
        if isinstance(self.seen, spaces.Box):
            try:
                x = np.asarray(obs, np.float32)
            except (TypeError, ValueError):
                x = None
            if x is None or x.size != self.obs_dim:
                got = f"{type(obs).__name__} {str(obs)[:60]}" if x is None else f"shape {x.shape}"
                raise ValueError(f"{self.name}: expected an observation of shape {self.seen.shape}, got {got}. "
                                 "reset() must return (observation, info), and step() (observation, reward, "
                                 "terminated, truncated, info)")
            return x.ravel()
        return spaces.flatten(self.seen, obs)

    def _rows(self, obs):
        from gymnasium import spaces
        from gymnasium.vector.utils import iterate
        if isinstance(self.seen, spaces.Box):
            return np.array(obs, np.float32).reshape(self.num_envs, -1)
        return np.array([self._row(o) for o in iterate(self.vector.observation_space, obs)], np.float32)

    def actions(self, actions):
        """Rows of policy actions as a batch for the action space."""
        x = np.asarray(actions, float).reshape(self.num_envs, self.act_dim)
        if self.choices:
            x = np.rint(x) + self.start
        else:
            middle, half = np.zeros_like(self.low), np.ones_like(self.low)
            s = self.scaled
            middle[s], half[s] = (self.high[s] + self.low[s]) / 2, (self.high[s] - self.low[s]) / 2
            x = np.clip(middle + half * np.where(s, np.clip(x, -1, 1), x), self.low, self.high)
            if np.issubdtype(self.acts.dtype, np.integer):
                x = np.rint(x)
        return x.astype(self.acts.dtype).reshape(self.num_envs, *self.acts.shape)

    def reset(self, seed=None):
        if seed is None and self.first:
            seed = self.seed
        self.first = False
        if self.vector:
            return self._rows(self.vector.reset(seed=seed)[0])
        return np.array([self._row(e.reset(seed=None if seed is None else seed + i)[0])
                         for i, e in enumerate(self.envs)], np.float32)

    def step(self, actions):
        a = self.actions(actions)
        if self.vector:
            obs, reward, term, trunc, info = self.vector.step(a)
            term, trunc = np.array(term, bool), np.array(trunc, bool)
            obs = self._rows(obs)
            last = obs.copy()
            for i in np.flatnonzero(term | trunc):
                last[i] = self._row(_take(info["final_obs"], i))
            return obs, np.array(reward, np.float32), term, trunc, {"final_obs": last}
        n = self.num_envs
        last, reward = np.empty((n, self.obs_dim), np.float32), np.empty(n, np.float32)
        term, trunc, new = np.empty(n, bool), np.empty(n, bool), {}
        for i, e in enumerate(self.envs):
            result = e.step(a[i])
            if not isinstance(result, tuple) or len(result) != 5:
                got = f"{len(result)} values" if isinstance(result, tuple) else type(result).__name__
                raise ValueError(f"{self.name}: step() must return (obs, reward, terminated, truncated, info), got {got}. Environments for "
                                 "the old gym package return 4: give `done` as terminated, and True for truncated where only time ran out")
            o, r, term[i], trunc[i], _ = result
            if np.size(r) != 1:
                raise ValueError(f"{self.name}: step() must return one number as the reward, got shape {np.shape(r)}")
            reward[i] = np.ravel(r)[0]
            last[i] = self._row(o)
            if term[i] or trunc[i]:
                new[i] = self._row(e.reset()[0])
        obs = last.copy()
        for i, o in new.items():
            obs[i] = o
        return obs, reward, term, trunc, {"final_obs": last}

    def recorder(self, title=None):
        raise ValueError("replays, videos, and the live view need a bourbon world. For a Gymnasium "
                         "environment use bourbon.show(run) or gymnasium.wrappers.RecordVideo")


def actor(env, policy, seed=1):
    """The policy as a function from an observation of a Gymnasium environment to an action for its step().

        act = bourbon.actor(env, run)
        obs, info = env.reset()
        obs, reward, terminated, truncated, info = env.step(act(obs))

    The policy itself takes flat rows of numbers and answers with numbers from about -1 to 1. This
    flattens the observation, and maps the answer to the range of the action space, as training does.
    `env` is one environment or a VectorEnv; `policy` is what evaluate() takes.
    """
    from gymnasium.vector import VectorEnv
    from .train import _player
    if not is_gym(env) or isinstance(env, type) or not hasattr(env, "action_space"):
        raise TypeError(f"actor() needs a Gymnasium environment, not {type(env).__name__}; for a task of bourbon call "
                        "run.policy(obs), or use to_gym(task)")
    one = GymEnv.__new__(GymEnv)
    one.vector = env if isinstance(env, VectorEnv) else None
    one.num_envs, one.name = env.num_envs if one.vector else 1, type(env.unwrapped).__name__
    one._spaces(env)
    play = _player(policy, one, seed)
    if one.vector:
        return lambda obs: one.actions(play(one._rows(obs)))
    return lambda obs: one.actions(play(one._row(obs)[None].astype(np.float32)))[0]


def _take(x, i):
    return {k: _take(v, i) for k, v in x.items() if not k.startswith("_")} if isinstance(x, dict) else x[i]


def play(task, policy, seconds, seed):
    """Play in the window of the environment itself."""
    import gymnasium
    from .train import _player
    spec = GymEnv(task, 1, seed).spec
    if spec is None:
        raise ValueError("show() can open a window only for environments from gymnasium.make()")
    env = GymEnv(lambda: gymnasium.make(spec, render_mode="human"), 1, seed)
    try:
        act, obs = _player(policy, env, seed), env.reset(seed)
        for _ in range(max(1, round(seconds / env.control_dt))):
            obs, *_ = env.step(act(obs))
    finally:
        env.envs[0].close()


def to_gym(task, num_envs=None, seed=1, threads=0, device="cpu"):
    """A gymnasium.Env, or a gymnasium VectorEnv when `num_envs` is given."""
    try:
        import gymnasium as gym
    except ImportError as e:
        raise ImportError("to_gym needs Gymnasium 1.1 or newer: pip install gymnasium") from e
    from gymnasium import spaces
    from gymnasium.vector import AutoresetMode, VectorEnv
    from gymnasium.vector.utils import batch_space

    env = make(task, num_envs or 1, seed, threads, device)
    if env.roles or env.num_envs != (num_envs or 1):
        raise ValueError("Gymnasium has no notion of several players; use bourbon.train instead")
    seen = spaces.Box(-np.inf, np.inf, (env.obs_dim,), np.float32)
    single = len(env.choices) == 1  # Most libraries know Discrete better than MultiDiscrete.
    if single:
        acts = spaces.Discrete(env.choices[0])
    elif env.choices:
        acts = spaces.MultiDiscrete(env.choices)
    else:
        acts = spaces.Box(-1.0, 1.0, (env.act_dim,), np.float32)

    def rows(actions):
        a = np.asarray(actions)
        if a.size != env.num_envs * env.act_dim:
            raise ValueError(f"actions must have shape {(env.act_dim,) if num_envs is None else (num_envs, env.act_dim)}, "
                             f"got {a.shape}")
        return a.reshape(env.num_envs, env.act_dim)

    if num_envs is None:
        class One(gym.Env):
            observation_space, action_space = seen, acts

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                return env.reset(seed)[0], {}

            def step(self, action):
                _, reward, term, trunc, info = env.step(rows(action))
                extra = {}
                if term[0] or trunc[0]:
                    extra = {k: float(x[0]) for k, x in info.get("metrics", {}).items()}
                    if "success_rate" in extra:  # The name that Stable-Baselines3 counts.
                        extra["is_success"] = bool(extra.pop("success_rate"))
                return info["final_obs"][0], float(reward[0]), bool(term[0]), bool(trunc[0]), extra

            def render(self):
                raise NotImplementedError("to_gym() draws no pictures; use bourbon.show(task) or bourbon.record(task)")
        return One()

    class Many(VectorEnv):
        metadata = {"autoreset_mode": AutoresetMode.SAME_STEP}

        def __init__(self):
            self.num_envs = num_envs
            self.single_observation_space, self.single_action_space = seen, acts
            self.observation_space = batch_space(seen, num_envs)
            self.action_space = batch_space(acts, num_envs)

        def reset(self, *, seed=None, options=None):
            """`seed` is one for all copies. options={"reset_mask": mask} restarts only the chosen ones."""
            mask = (options or {}).get("reset_mask")
            if mask is None:
                return env.reset(seed), {}
            if not hasattr(env, "restart"):
                raise ValueError(f"the built-in task {env.name!r} cannot restart single copies on request; those whose "
                                 "episode ends restart by themselves")
            mask = np.asarray(mask)
            if mask.shape != (num_envs,) or mask.dtype != bool:
                raise ValueError(f"reset_mask must be {num_envs} times True or False, got {mask.dtype} of shape {mask.shape}")
            return env.restart(np.flatnonzero(mask), seed), {}

        def step(self, actions):
            obs, reward, term, trunc, info = env.step(rows(actions))
            done, extra = term | trunc, {}
            if done.any():
                final = np.full(num_envs, None, object)
                for i in np.flatnonzero(done):
                    final[i] = info["final_obs"][i]
                extra = {"final_obs": final, "_final_obs": done}
                if more := info.get("metrics"):
                    last = {k: x for k, x in more.items() if k != "success_rate"}
                    if "success_rate" in more:
                        last["is_success"] = more["success_rate"].astype(bool)
                    extra["final_info"] = last | {"_" + k: done for k in last}  # A mask wins over a metric of that name.
                    extra["_final_info"] = done
            return obs, reward, term, trunc, extra
    return Many()
