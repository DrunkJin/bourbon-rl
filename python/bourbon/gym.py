"""Use any bourbon task with libraries that expect Gymnasium environments."""
import numpy as np

from .train import make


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
        return np.asarray(actions).reshape(env.num_envs, env.act_dim)

    if num_envs is None:
        class One(gym.Env):
            observation_space, action_space = seen, acts

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                return env.reset(seed)[0], {}

            def step(self, action):
                _, reward, term, trunc, info = env.step(rows(action))
                return (info["final_obs"][0], float(reward[0]), bool(term[0]), bool(trunc[0]), {})
        return One()

    class Many(VectorEnv):
        metadata = {"autoreset_mode": AutoresetMode.SAME_STEP}

        def __init__(self):
            self.num_envs = num_envs
            self.single_observation_space, self.single_action_space = seen, acts
            self.observation_space = batch_space(seen, num_envs)
            self.action_space = batch_space(acts, num_envs)

        def reset(self, *, seed=None, options=None):
            return env.reset(seed), {}

        def step(self, actions):
            obs, reward, term, trunc, info = env.step(rows(actions))
            done, extra = term | trunc, {}
            if done.any():
                final = np.full(num_envs, None, object)
                for i in np.flatnonzero(done):
                    final[i] = info["final_obs"][i]
                extra = {"final_obs": final, "_final_obs": done}
            return obs, reward, term, trunc, extra
    return Many()
