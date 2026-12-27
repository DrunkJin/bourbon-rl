"""Gymnasium environments go straight into train, evaluate, and check."""
import numpy as np
import pytest

import bourbon as bb

gym = pytest.importorskip("gymnasium")
from gymnasium import spaces  # noqa: E402
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv  # noqa: E402


class Toy(gym.Env):
    """Remembers its actions. Observation: steps so far. Ends after 3 steps, or is cut after 5."""

    def __init__(self, acts, seen=None, cut=False):
        self.action_space, self.cut, self.got = acts, cut, []
        self.observation_space = seen or spaces.Box(-9, 9, (2, 1), np.float32)

    def _see(self):
        if isinstance(self.observation_space, spaces.Box):
            return np.full((2, 1), self.t, np.float32)
        return {"kind": self.t % 3, "at": np.full(2, self.t, np.float32)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._see(), {}

    def step(self, a):
        assert self.action_space.contains(a), a
        self.got.append(a)
        self.t += 1
        return self._see(), float(self.t), self.t == 3 and not self.cut, self.t == 5, {}


BOX = spaces.Box(np.float32([0, -4]), np.float32([10, np.inf]), dtype=np.float32)


def test_actions_cover_the_space():
    def sent(acts, row):
        env = bb.make(Toy(acts), 1)
        env.reset()
        env.step([row])
        return np.asarray(env.envs[0].got[0]).tolist()
    assert sent(BOX, [-1, 7]) == [0, 7] and sent(BOX, [3, -9]) == [10, -4]
    assert sent(spaces.Discrete(3, start=5), [2]) == 7
    assert sent(spaces.MultiDiscrete([2, 4]), [1, 3]) == [1, 3]
    assert sent(spaces.MultiBinary(2), [1, 0]) == [1, 0]
    with pytest.raises(ValueError, match="not supported"):
        bb.make(Toy(spaces.Dict(a=BOX)), 1)


def vectors(toy):
    yield toy
    yield lambda: Toy(BOX, toy.observation_space, toy.cut)
    yield SyncVectorEnv([lambda: toy, lambda: Toy(BOX, toy.observation_space, toy.cut)])
    yield AsyncVectorEnv([lambda: Toy(BOX, toy.observation_space, toy.cut)] * 2,
                         autoreset_mode=AutoresetMode.SAME_STEP)


@pytest.mark.parametrize("seen", [None, spaces.Dict(kind=spaces.Discrete(3),
                                                   at=spaces.Box(-9, 9, (2,), np.float32))])
@pytest.mark.parametrize("cut", [False, True])
def test_restarts(seen, cut):
    for given in vectors(Toy(BOX, seen, cut)):
        env = bb.make(given, 2)
        try:
            start = env.reset()
            assert start.shape == (2, 2 if seen is None else 5)
            for t in range(1, 6 if cut else 4):
                obs, reward, term, trunc, info = env.step(np.zeros((2, 2)))
                assert (reward == t).all() and (info["final_obs"][:, -1] == t).all()
            assert (term == (not cut)).all() and (trunc == cut).all()
            assert np.array_equal(obs, start)
        finally:
            if env.vector:
                env.vector.close()


def test_wrong_input():
    late = AsyncVectorEnv([lambda: Toy(BOX)])
    try:
        with pytest.raises(ValueError, match="SAME_STEP"):
            bb.train(late, 1)
    finally:
        late.close()
    with pytest.raises(TypeError, match="must return"):
        bb.train(lambda: 3, 1)
    with pytest.raises(TypeError, match="Gymnasium"):
        bb.train(object(), 1)
    with pytest.raises(ValueError, match="live and record"):
        bb.train(Toy(BOX), 1, live=8099)

    class Old(Toy):
        def step(self, action):
            obs, reward, term, trunc, info = super().step(action)
            return obs, reward, term or trunc, info

    with pytest.raises(ValueError, match="got 4 values.*old gym"):
        bb.train(Old(BOX), 1)
    assert not any("did you mean" in text for _, text in bb.check(Toy, seconds=1, verbose=False))


def test_train(tmp_path):
    env = gym.make("CartPole-v1")
    assert not [m for level, m in bb.check(env, verbose=False) if level == "error"]
    run = bb.train(env, 40, dir=tmp_path / "a", verbose=False)
    trained, luck = bb.evaluate(env, run, 20), bb.evaluate(env, "random", 20)
    assert trained["return"] > 300 > 60 > luck["return"]
    assert bb.train(env, 1, dir=tmp_path / "b", resume=run, verbose=False).history[0]["reward_per_step"] == 1
    bb.train(lambda: gym.make("Pendulum-v1"), 2, num_envs=4, dir=tmp_path / "c", verbose=False)
