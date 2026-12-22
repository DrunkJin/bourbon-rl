"""An exported policy must act like the original in the reference runtime."""
import numpy as np
import pytest

import bourbon as bb

onnx = pytest.importorskip("onnx")
runtime = pytest.importorskip("onnxruntime")


@pytest.mark.parametrize("sizes", [
    dict(act_dim=3, hidden=(30, 30)), dict(act_dim=1, hidden=(8,)), dict(choices=(3, 2, 5)), dict(choices=(4,)),
])
def test_exported_policy_acts_the_same(sizes, tmp_path):
    n, rng = 16, np.random.default_rng(0)
    learner = bb.Learner(6, num_envs=n, horizon=16, **sizes)
    observe = lambda rows: rng.normal([0, 5, -3, 0, 100, 0], [1, 2, .1, 9, 50, 0], (rows, 6)).astype("f")
    for _ in range(3):  # So that weights and normalization are not what they start as.
        for _ in range(learner.horizon):
            obs = observe(n)
            learner.act(obs)
            learner.record(obs[:, 0], np.zeros(n), np.zeros(n))
        learner.update(observe(n))
    policy = learner.policy()
    path = policy.export(tmp_path / "p.onnx")
    onnx.checker.check_model(str(path), full_check=True)
    session = runtime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for rows in (1, 500):
        obs = observe(rows)
        a, (b,) = policy(obs), session.run(["action"], {"obs": obs})
        assert a.shape == b.shape and b.dtype == np.float32
        assert (a == b).mean() > .99 if "choices" in sizes else np.abs(a - b).max() < 1e-3


def test_command_line(tmp_path, capsys):
    from bourbon.__main__ import main
    bb.train("cartpole", 1, 8, dir=tmp_path / "run", verbose=False)
    assert main(["export", str(tmp_path / "run"), "--out", str(tmp_path / "c.onnx")]) == 0
    assert (tmp_path / "c.onnx").stat().st_size > 1000
