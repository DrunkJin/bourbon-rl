import json
import math
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pytest

import bourbon as bb
from bourbon.train import _config


def test_the_package_tells_its_version():
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert f'\nversion = "{bb.__version__}"\n' in text


def pendulum(**options):
    r = bb.World("pendulum", dt=0.001, integrator="rk4", ground=False, **options)
    r.body("arm").hinge("pivot", "y").capsule((0, 0, 0), (0, 0, -1), 0.02, mass=1)
    return r.motor("pivot", 5)


def balance(**methods):
    """A small valid task; keyword arguments replace its methods."""
    r = bb.World("cart", dt=0.01, ground=False)
    cart = r.body("cart").slide("x", "x", (-2, 2)).box((.3, .2, .1), mass=1)
    cart.body("pole").hinge("tilt", "y").capsule((0, 0, 0), (0, 0, .8), .03, mass=.1)
    r.motor("x", 20)
    base = dict(
        reset=lambda self, s, rng: s.set("tilt", rng.uniform(-.05, .05, s.n)),
        observe=lambda self, s: [s.q, s.v],
        reward=lambda self, s: 1 - np.abs(s.angle("tilt")),
        terminated=lambda self, s: np.abs(s.angle("tilt")) > .4)
    base.update(methods)
    base = {k: v for k, v in base.items() if v is not None}
    return bb.task(r, control_hz=50, seconds=4)(type("Balance", (), base))


@pytest.mark.parametrize("name", bb.tasks())
def test_builtin_environments(name):
    env = bb.make(name, 8, seed=3)
    a = env.reset(5)
    assert a.shape == (8, env.obs_dim) and np.array_equal(a, env.reset(5))
    for _ in range(5):
        obs, reward, term, trunc, info = env.step(np.zeros((8, env.act_dim)))
    assert np.isfinite(obs).all() and np.isfinite(reward).all()
    assert env.control_dt > 0


def test_wrong_input_is_a_readable_error():
    env = bb.make("cartpole", 4)
    with pytest.raises(ValueError, match=r"\(4, 1\)"):
        env.step(np.zeros((3, 1)))
    with pytest.raises(bb.Error, match="nan|NaN"):
        env.step(np.full((4, 1), np.nan))
    with pytest.raises(bb.Error, match="cartpol"):
        bb.make("cartpol")
    with pytest.raises(bb.Error, match="no mass"):
        r = bb.World()
        r.body("ghost").hinge("h")
        bb.Sim(r)
    with pytest.raises(ValueError, match="joints: pivot"):
        pendulum().motor("wrong", 1)
    with pytest.raises(TypeError, match="learning_rate"):
        bb.train("cartpole", iterations=1, learning_rat=1)


def test_pendulum_period():
    """Small swings of a thin rod: T = 2 pi sqrt(2 L / 3 g), plus the capsule's own inertia."""
    sim = bb.Sim(pendulum())
    sim.write([1], [[0.01]], [[0]])
    crossings, before = [], 0.01
    for k in range(4000):
        sim.step()
        q = sim.read("q")[0, 0]
        if before > 0 >= q:
            crossings.append(k + before / (before - q))
        before = q
    period = np.diff(crossings).mean() * 0.001
    assert period == pytest.approx(2 * math.pi * math.sqrt(2 / 3 / 9.81), rel=0.01)


def test_planar_body_stays_in_plane_and_falls():
    r = bb.World("box", ground=False)
    r.body("b", at=(0, 0, 5), planar=True).box((1, 1, 1), mass=1)
    sim = bb.Sim(r)
    sim.push([[[0] * 6, [3, 7, 0, 1, 0, 2]]])  # Sideways force and torque must be resisted.
    sim.step(substeps=100)
    p = sim.read("position")[0, 1]
    assert p[1] == 0 and p[0] > 0.3 and p[2] < 4
    assert sim.read("quaternion")[0, 1][[1, 3]] == pytest.approx([0, 0], abs=1e-12)


def test_contact_force_carries_weight():
    r = bb.World("ball")
    r.body("ball", at=(0, 0, .1), free=True).sphere(.1, mass=2)
    sim = bb.Sim(r)
    sim.step(substeps=400)
    assert sim.read("contact")[0, 1] == pytest.approx([0, 0, 2 * 9.81], abs=0.05)


def test_quadruped_stands():
    robot = bb.quadruped()
    sim = bb.Sim(robot, 2)
    home = np.array([[m["home"] for m in robot.motors]] * 2)
    sim.step(home, 500)
    assert (sim.read("position")[:, 1, 2] > 0.2).all()


def test_frames():
    env = bb.make(balance(), 3)
    part = env.state.body("cart")
    assert part.up == pytest.approx(np.tile([0, 0, 1], (3, 1)))
    env = bb.make(balance(reset=lambda self, s, rng: s.set("tilt", .3)), 3)
    pole = env.state.body("pole")
    assert pole.point((0, 0, 1))[0] == pytest.approx([np.sin(.3), 0, np.cos(.3)])
    assert pole.to_local(pole.to_world((1, 2, 3)))[1] == pytest.approx([1, 2, 3])
    with pytest.raises(KeyError, match="cart"):
        env.state.body("wheel")


def test_results_do_not_depend_on_threads():
    out = []
    for threads in (1, 4):
        env = bb.make(balance(), 40, seed=2, threads=threads)
        rng = np.random.default_rng(0)
        for _ in range(60):
            obs = env.step(rng.uniform(-1, 1, (40, 1)))[0]
        out.append(obs)
    assert np.array_equal(*out)


def test_episode_bookkeeping():
    env = bb.make(balance(), 6, seed=1)
    for k in range(200):
        obs, _, term, trunc, info = env.step(np.zeros((6, 1)))
        done = term | trunc
        assert (np.abs(info["final_obs"][term][:, 1]) > .4).all()
        assert (np.abs(obs[done][:, 1]) <= .05).all()
        assert np.array_equal(obs[~done], info["final_obs"][~done])


def test_memory_lasts_for_the_episode():
    def reset(self, s, rng):
        s.goal[:] = rng.uniform(1, 2, s.goal.shape)
    cls = balance(memory={"goal": 2}, reset=reset, terminated=None,
                  observe=lambda self, s: [s.goal, s.q])
    env = bb.make(cls, 3)
    first = env.reset(1)[:, :2]
    obs = env.step(np.ones((3, 1)))[0]
    assert (first >= 1).all() and np.array_equal(first, obs[:, :2])


def test_check_accepts_good_and_explains_bad_tasks():
    def messages(**m):
        return " ".join(t for _, t in bb.check(balance(**m), seconds=1, verbose=False))
    assert messages() == ""
    assert "reward is constant: 0 in every step" in messages(reward=lambda self, s: 0.0)
    assert "constant" not in messages(reward=lambda self, s: 1.0)  # Survive: episodes can end.
    assert "first step" in messages(terminated=lambda self, s: s.time > 0)
    assert "nan" in messages(reward=lambda self, s: np.full(s.n, np.nan))
    assert "actions do not change" in messages(observe=lambda self, s: s.q * 0)
    assert "one value per environment" in messages(reward=lambda self, s: s.q)
    assert "different observations" in messages(
        reset=lambda self, s, rng: s.set("tilt", np.random.uniform(-.1, .1, s.n)))
    with pytest.raises(TypeError, match="observe"):
        balance(observe=None)


def test_custom_task_trains_records_and_resumes(tmp_path):
    cls = balance()
    run = bb.train(cls, iterations=25, num_envs=64, dir=tmp_path / "a", record="replay",
                   record_every=5, keep=2, clip_seconds=1, verbose=False)
    before = bb.evaluate(cls, lambda obs: np.zeros((len(obs), 1), np.float32), 20)
    after = bb.evaluate(cls, run.policy, 20)
    assert after["return"] > 2 * before["return"] and after["failure_rate"] < 0.1
    assert len(list((tmp_path / "a/clips").glob("*.html"))) == 2
    more = bb.train(cls, iterations=1, num_envs=64, dir=tmp_path / "b", verbose=False,
                    resume=run.path / "latest.policy")
    assert more.history[0]["iteration"] == 26
    video = tmp_path / "clip.mp4"
    run.record(video, seconds=0.2, width=160, height=96)
    assert video.read_bytes()[4:8] == b"ftyp"


def test_callback_stops_and_exceptions_pass_through(tmp_path):
    run = bb.train("cartpole", 20, dir=tmp_path / "a", verbose=False,
                   callback=lambda s: s["iteration"] < 3)
    assert len(run.history) == 3 and run.policy.obs_dim == 4 or run.policy.obs_dim > 0

    def fail(_):
        raise RuntimeError("mine")
    with pytest.raises(RuntimeError, match="mine"):
        bb.train("cartpole", 20, dir=tmp_path / "b", verbose=False, callback=fail)


def test_live_view(tmp_path):
    seen = {}

    def get(path, port):
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
            return r.read().decode()

    view = bb.Live(0, "test")
    port = int(view.url.rsplit(":", 1)[1])
    assert not view.wanted(1)  # Nobody is watching yet.
    assert json.loads(get("/stats", port)) == {
        "done": False, "clip": -1, "names": [], "rows": []}
    assert view.wanted(1)
    env = bb.make("cartpole", 1)
    r = env.recorder("clip")
    r.push()
    view.point(1, 0.5)
    view.clip(1, r)
    view.done()
    assert json.loads(get("/stats", port)) == {
        "done": True, "clip": 1, "names": [], "rows": [[1, 0.5]]}
    clip = json.loads(get("/clip", port))
    assert clip["frames"] == 1 and clip["title"] == "clip"
    assert "<canvas" in get("/", port)
    with pytest.raises(bb.Error, match="cannot open"):
        bb.Live(port, "busy")


URDF = """<robot name="two">
  <link name="base"><inertial><mass value="2"/><inertia ixx=".1" iyy=".2" izz=".3"/></inertial>
    <collision><geometry><box size=".2 .2 .2"/></geometry></collision></link>
  <link name="arm"><inertial><origin xyz="0 0 -.5" rpy="1.5707963267948966 0 0"/>
    <mass value="1"/><inertia ixx=".1" iyy=".2" izz=".3"/></inertial>{shape}</link>
  <joint name="elbow" type="{kind}"><parent link="base"/><child link="arm"/>
    <origin xyz="0 0 -.1"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="7"/></joint>
</robot>"""


def test_urdf(tmp_path):
    f = tmp_path / "r.urdf"
    f.write_text(URDF.format(shape="", kind="revolute"))
    r = bb.load_urdf(f, floating=False)
    assert r.joint_names() == ["elbow"] and r.efforts == {"elbow": 7}
    # Inertia turned by 90 degrees about x swaps yy and zz.
    assert r.bodies[2].mass_properties[2][:3] == pytest.approx((.1, .3, .2))
    r.dt, r.integrator = 0.001, "rk4"
    sim = bb.Sim(r)
    sim.write([1], [[0.1]], [[0]])
    sim.step(substeps=1)
    expected = -9.81 * 0.5 * math.sin(0.1) / (0.3 + 0.25)
    assert sim.read("v")[0, 0] / 0.001 == pytest.approx(expected, rel=1e-3)
    mesh = '<collision><geometry><mesh filename="a.stl"/></geometry></collision>'
    f.write_text(URDF.format(shape=mesh, kind="revolute"))
    with pytest.raises(ValueError, match="skip_meshes"):
        bb.load_urdf(f)
    with pytest.warns(UserWarning, match="skipped"):
        bb.load_urdf(f, skip_meshes=True)
    f.write_text(URDF.format(shape="", kind="planar"))
    with pytest.raises(ValueError, match="planar"):
        bb.load_urdf(f)


def test_terrain():
    h = np.fromfunction(lambda y, x: 0.1 * x, (11, 11))
    r = bb.World("ball").terrain(h, 0.5)
    r.body("ball", at=(0, 0, .75), free=True).sphere(.1, mass=1)
    sim = bb.Sim(r)
    sim.step(substeps=200)
    assert sim.read("position")[0, 1, 0] < -0.3  # Rolls down toward -x.


def test_bouncing_ball():
    w = bb.World(dt=0.001)
    w.body("ball", at=(0, 0, 1.1), free=True).sphere(.1, mass=1, bounce=.7)
    sim, top = bb.Sim(w), 0
    sim.step(substeps=460)
    for _ in range(600):
        sim.step()
        top = max(top, sim.read("position")[0, 1, 2] - .1)
    assert top == pytest.approx(.49, abs=.03)
    with pytest.raises(bb.Error, match="bounce"):
        w.body("bad", at=(0, 0, 9), free=True).sphere(.1, mass=1, bounce=2)
        bb.Sim(w)


def walker_1d(**extra):
    """Pick left, stay, or right to reach a goal on a line. No motors at all."""
    w = bb.World(gravity=(0, 0, 0), ground=False)
    w.body("dot").slide("x", damping=5).sphere(.1, mass=1)
    base = dict(
        choices={"move": ["left", "stay", "right"], "color": 2}, memory={"goal": 1},
        reset=lambda self, s, rng: s.goal.__setitem__(..., rng.choice([-1, 1], s.goal.shape)),
        control=lambda self, s: s.push("dot", np.outer(
            10.0 * s.chose("move", "right") - 10.0 * s.chose("move", "left"), [1, 0, 0])),
        observe=lambda self, s: [s.q, s.v, s.goal],
        reward=lambda self, s: -np.abs(s.angle("x") - s.goal[:, 0]))
    base.update(extra)
    return bb.task(w, control_hz=20, seconds=3)(type("Walker", (), base))


def test_choices_learn_and_survive_saving(tmp_path):
    cls = walker_1d()
    assert bb.check(cls, seconds=1, verbose=False) == []
    run = bb.train(cls, 40, num_envs=64, dir=tmp_path, verbose=False)
    policy = bb.Policy.load(run.path)
    ones = np.ones((3, policy.obs_dim), np.float32)
    for source in (run, run.path, str(run.path / "latest.policy")):
        assert np.array_equal(bb.Policy(source)(ones), policy(ones))
    with pytest.raises(bb.Error, match="nowhere"):
        bb.Policy("nowhere")
    with pytest.raises(TypeError):
        bb.Policy(None)
    actions = policy(np.random.default_rng(0).normal(size=(500, 3)))
    assert set(np.unique(actions[:, 0])) <= {0, 1, 2} and set(np.unique(actions[:, 1])) <= {0, 1}
    # Standing still costs 1 per step for 60 steps.
    assert bb.evaluate(cls, policy, 50)["return"] > -25
    env = bb.make(cls, 2)
    with pytest.raises(ValueError, match="option indices"):
        env.step([[3, 0], [0, 0]])
    with pytest.raises(ValueError, match="option indices"):
        env.step([[.5, 0], [0, 0]])
    with pytest.raises(bb.Error, match="control"):
        w = bb.World()
        w.body("b").slide("x").sphere(.1, mass=1)
        bb.make(bb.task(w)(type("T", (), dict(choices={"a": 2}, observe=lambda self, s: s.q,
                                              reward=lambda self, s: 0.0))))
    with pytest.raises(KeyError, match="left, stay, right"):
        env.state.chose("move", "up")


def test_push_lasts_one_control_step():
    def control(self, s):
        if s.steps[0] == 0:
            s.push("dot", (1, 0, 0))
    w = bb.World(gravity=(0, 0, 0), ground=False)
    w.body("dot").slide("x").sphere(.1, mass=1)
    cls = bb.task(w, control_hz=20)(type("P", (), dict(
        actions=1, control=control, observe=lambda self, s: s.v, reward=lambda self, s: 0.0)))
    env = bb.make(cls)
    speeds = [env.step([[0]])[0][0, 0] for _ in range(3)]
    assert speeds == pytest.approx([.05] * 3)


def test_agents_get_their_own_rows():
    w = bb.World(gravity=(0, 0, 0), ground=False)
    for i in range(2):
        w.body(f"p{i}", at=(0, i * 2.0, 0)).slide(f"x{i}").sphere(.1, mass=1)
        w.motor(f"x{i}", 1)
    cls = bb.task(w, agents=2, seconds=1)(type("Duel", (), dict(
        observe=lambda self, s, me: [s.angle(f"x{me}"), s.angle(f"x{1 - me}")],
        reward=lambda self, s, me: s.angle(f"x{me}") - s.angle(f"x{1 - me}"))))
    env = bb.make(cls, 3)
    assert env.num_envs == 6 and env.act_dim == 1
    a = np.tile([[1], [-1]], (3, 1))
    for _ in range(10):
        obs, reward, *_ = env.step(a)
    assert (obs[::2, 0] > 0).all() and (obs[1::2, 0] < 0).all()
    assert np.array_equal(obs[::2], obs[1::2, ::-1])
    assert reward[::2] == pytest.approx(-reward[1::2])
    with pytest.raises(TypeError, match="me"):
        bb.task(w, agents=2)(type("Bad", (), dict(observe=lambda self, s: s.q,
                                                  reward=lambda self, s: 0.0)))


def test_an_environment_without_physics():
    """Any Env subclass trains, such as a small grid game."""
    class Grid(bb.Env):
        name, num_envs, obs_dim, act_dim, choices = "grid", 32, 2, 1, (3,)

        def reset(self, seed=None):
            self.at, self.goal, self.t = np.full(32, 4), np.tile([0, 8], 16), 0
            return self.look()

        def look(self):
            return np.stack([self.at, self.goal], 1).astype(np.float32)

        def step(self, a):
            self.at = np.clip(self.at + a[:, 0].astype(int) - 1, 0, 8)
            self.t += 1
            reward, last = (self.at == self.goal) * 1.0, self.look()
            over = np.full(32, self.t == 16)
            obs = self.reset() if over[0] else last
            return obs, reward, np.zeros(32, bool), over, {"final_obs": last}
    learner = bb.Learner(2, choices=(3,), num_envs=32)
    env = Grid()
    obs = env.reset()
    for _ in range(25):
        for _ in range(learner.horizon):
            obs, reward, term, trunc, info = env.step(learner.act(obs))
            learner.record(reward, term, trunc, info["final_obs"])
        stats = learner.update(obs)
    assert stats["reward_per_step"] > 0.7  # 13 of 16 steps is the best possible.


def pull(**extra):
    """A cart pulled by one "right" player (continuous) and two "left" players (choices)."""
    w = bb.World(gravity=(0, 0, 0), ground=False)
    w.body("cart").slide("x", damping=5).sphere(.1, mass=1)

    def control(self, s):
        right = 6 * s.action["right"][:, 0, 0]
        left = 2 * s.chose("pull", "yes", "left").sum(1)
        s.push("cart", np.outer(right - left, [1, 0, 0]))
    base = dict(
        actions={"right": 1}, choices={"left": {"pull": ["no", "yes"]}}, control=control,
        observe=lambda self, s, role, me: [s.q, s.v] if role == "right" else [
            s.q, s.v, np.full(s.n, me)],
        reward=lambda self, s, role, me: s.speed("x") * (1 if role == "right" else -1))
    base.update(extra)
    return bb.task(w, control_hz=20, seconds=1, roles={"right": 1, "left": 2})(
        type("Pull", (), base))


def test_roles_have_their_own_sizes_and_rows():
    env = bb.make(pull(), 3)
    assert {k: (r.num_envs, r.obs_dim, r.act_dim, r.choices) for k, r in env.roles.items()} == {
        "right": (3, 2, 1, ()), "left": (6, 3, 1, (2,))}
    obs = env.reset(1)
    assert obs["left"][:, 2].tolist() == [0, 1] * 3
    pulls = np.array([[0], [0], [1], [0], [1], [1]])  # none, one, and both per world
    for _ in range(19):
        obs, reward, term, trunc, info = env.step({"right": np.zeros((3, 1)), "left": pulls})
    x = obs["right"][:, 0]
    assert x[0] == 0 and x[2] == pytest.approx(2 * x[1]) and x[1] < 0
    assert reward["left"][::2] == pytest.approx(-reward["right"])
    *_, trunc, info = env.step({"right": np.zeros((3, 1)), "left": pulls})
    assert trunc["left"].shape == (6,) and trunc["left"].all() and trunc["right"].all()
    with pytest.raises(ValueError, match="right, left"):
        env.step({"right": np.zeros((3, 1))})


def test_likely_mistakes_are_named():
    def cart(**joint):
        w = bb.World()
        w.body("cart", at=(0, 0, 1)).hinge("j", **joint).sphere(.1, mass=1)
        w.motor("j", force=1)
        return w

    part = bb.World().body("part")
    sim = bb.Sim(cart(), 2)
    for call, error, words in [
        (lambda: part.box((-.1, .1, .1)), ValueError, "'part': the edges of a box must be more than 0"),
        (lambda: part.box(.1), ValueError, "'part': a box needs three edge lengths"),
        (lambda: part.sphere(float("nan")), ValueError, "'part': the radius must be more than 0, not nan"),
        (lambda: part.cylinder((0, 0, 0), (0, 0, 1), -.1), ValueError, "'part': the radius"),
        (lambda: part.hinge("j", axis=(0, 0, 0)), ValueError, "'j': the axis must not be zero"),
        (lambda: bb.World().body("a", free=True).hinge("k"), ValueError, "'a' is free"),
        (lambda: bb.World().body("a", rotation=(0, 0, 1)), ValueError, "bb.euler"),
        (lambda: bb.World().body("a", parent="b"), TypeError, "parent must be what body"),
        (lambda: sim.step(substeps=-1), ValueError, "substeps must be a whole number of at least 1, not -1"),
        (lambda: sim.step(substeps=2.5), ValueError, "substeps"),
        (lambda: bb.World(solver_iterations=-1), ValueError, "solver_iterations must be a whole number from 1"),
        (lambda: bb.World(solver_iterations=10_737_418_236), ValueError, "solver_iterations"),
        (lambda: sim.read("pos"), ValueError, "available: q, v, position"),
        (lambda: bb.task(cart(), seconds=0), ValueError, "seconds"),
        (lambda: bb.train("cartpole", 0), ValueError, "iterations must be a whole number of at least 1, not 0"),
        (lambda: bb.train("cartpole", 1, num_envs=0), ValueError, "num_envs must be a whole number of at least 1"),
        (lambda: bb.evaluate("cartpole", "random", 0), ValueError, "episodes must be a whole number of at least 1"),
        # More than any computer has: refused at once, before anything takes memory.
        (lambda: bb.Sim(cart(), 2**60), bb.Error, "copies need more than .* use fewer"),
        (lambda: bb.make("cartpole", 2**60), bb.Error, "copies need more than .* use fewer"),
        (lambda: bb.train("cartpole", 1, num_envs=2**60), bb.Error, "copies need more than .* use fewer"),
        (lambda: bb.Learner(4, 1, num_envs=2**60), bb.Error, "copies need more than .* use fewer"),
    ]:
        with pytest.raises(error, match=words):
            call()
    w = bb.World()
    w.body("a", free=True).sphere(.1, mass=1, color=(255, 0, 0))
    with pytest.raises(ValueError, match="from 0 to 1"):
        bb.Sim(w)

    class Turn:
        seconds = 3

        def observe(self, s):
            return [s.q]

        def reward(self, s):
            return s.angle("j")

    class Forgot(Turn):
        def reward(self, s):
            s.angle("j")

    class Number(Turn):
        def terminated(self, s):
            return s.angle("j") + .5

    class ZeroOrOne(Turn):
        def terminated(self, s):
            return np.zeros(len(s.q), int)

    for x, stuck in ((.16, False), (.14, True), (0, True)):
        w = cart()
        w.fixed.box((.1, 1, 1), at=(5, 0, .5))
        w.body("ball", at=(5 + x, 0, .1), free=True).sphere(.1, mass=1)
        assert stuck == any("'ball' overlaps" in text for _, text in bb.check(bb.task(w)(Turn), verbose=False)), x
    # With RK4 what falls goes with the mean of its velocities.
    w = bb.World(dt=.025, integrator="rk4", ground=False)
    w.body("ball").hinge("j").sphere(.1, 1)
    w.body("falls", free=True, at=(1, 0, 0)).sphere(.1, 1)
    w.motor("j", 1)
    assert not any("overlaps" in text for _, text in bb.check(bb.task(w, control_hz=40)(Turn), verbose=False))
    found = " ".join(text for _, text in bb.check(bb.task(cart(limits=(-90, 90)))(Turn), verbose=False))
    assert "np.radians" in found and "@bb.task(world, seconds=3)" in found
    with pytest.raises(TypeError, match="give the class itself, Turn"):
        bb.make(Turn())
    for cls, words in ((Forgot, "returned nothing"), (Number, "must return True or False")):
        with pytest.raises(ValueError, match=words):
            bb.make(bb.task(cart())(cls), 2).step(np.zeros((2, 1)))
    bb.make(bb.task(cart())(ZeroOrOne), 2).step(np.zeros((2, 1)))


def test_a_zero_is_no_missing_value(tmp_path):
    def rewards(**k):
        return [h["reward_per_step"] for h in bb.train("cartpole", 2, num_envs=32, dir=tmp_path, verbose=False, **k).history]

    assert rewards(seed=0) != rewards(seed=1) and rewards(seed=0) == rewards(seed=0)

    def spread(**k):  # Of the choices after updates in which all rewards are equal: only entropy acts.
        l = bb.Learner(1, choices=(2,), num_envs=64, horizon=8, learning_rate=.01, **k)
        for _ in range(3):
            for _ in range(8):
                l.act(np.ones((64, 1)))
                l.record(np.zeros(64), np.ones(64, bool), np.zeros(64, bool), np.ones((64, 1)))
            l.update(np.ones((64, 1)))
        l.save(tmp_path / "p.policy")
        return (tmp_path / "p.policy").read_bytes()

    assert spread(entropy=0) != spread() and spread(entropy=0.01) == spread()
    for name in ("horizon", "minibatches", "epochs", "clip", "learning_rate", "target_kl"):
        with pytest.raises(ValueError, match=f"{name} must be more than 0"):
            bb.Learner(3, 1, **{name: 0})
    for name, value in (("learning_rate", "1e-3"), ("learning_rate", None), ("epochs", 2.5), ("epochs", "3")):
        with pytest.raises(TypeError, match=f"{name} must be a .*number, not"):
            bb.Learner(3, 1, **{name: value})
    bb.Learner(3, 1, learning_rate=np.float32(1e-3), epochs=np.int64(2))
    with pytest.raises(ValueError, match="built in are cartpole"):
        bb.train("cartpol", 1)
    with pytest.raises(ValueError, match="nan or inf"):
        bb.Learner(3, 1).policy()(np.full((1, 3), np.nan))
    (tmp_path / "cut.xml").write_text("<mujoco><worldbody>")
    for load in (bb.load_mjcf, bb.load_urdf):
        with pytest.raises(ValueError, match="cut.xml is not complete XML"):
            load(tmp_path / "cut.xml")


def test_a_resumed_run_keeps_its_log_and_a_wrong_network_is_explained(tmp_path):
    def rows(name="log.csv"):
        return [line.split(",")[0] for line in (tmp_path / name).read_text().splitlines()]

    w = bb.World()
    w.body("cart", at=(0, 0, 1)).slide("x", axis="x").box((.4, .2, .2), mass=1)
    w.motor("x", force=5)

    class Slide:
        seconds = 1

        def observe(self, s):
            return [s.q, s.v]

        def reward(self, s):
            return -np.abs(s.angle("x"))

    class Measured(Slide):
        def metrics(self, s):
            return {"far": np.abs(s.angle("x"))}

    plain, measured = bb.task(w)(Slide), bb.task(w)(Measured)
    o = dict(num_envs=16, horizon=8, verbose=False)
    run = bb.train(plain, 2, dir=tmp_path, **o)
    bb.train(plain, 1, dir=tmp_path, resume=run, **o)
    assert rows() == ["iteration", "1.0", "2.0", "3.0"]
    more = bb.train(plain, 1, dir=tmp_path, resume=tmp_path, **o)
    assert rows() == ["iteration", "1.0", "2.0", "3.0", "4.0"]
    bb.train(measured, 1, dir=tmp_path, resume=more, **o)  # Has one column more.
    assert rows() == ["iteration", "5.0"] and len(rows("log-1.csv")) == 5
    bb.train(plain, 1, dir=tmp_path, resume=run, **o)  # Not from what the others wrote there.
    assert rows() == ["iteration", "3.0"] and (tmp_path / "latest-1.policy").exists()
    with pytest.raises(bb.Error, match=r"hidden=\(64, 64\), not \(32,\)"):
        bb.train(plain, 1, dir=tmp_path / "b", resume=run, hidden=(32,), **o)
    with pytest.raises(bb.Error, match="takes 2 observations and gives 1 outputs, but this task has 5 and 1"):
        bb.train("cartpole", 1, dir=tmp_path / "c", resume=run, verbose=False)


def test_roles_train_separately_save_and_resume(tmp_path):
    cls = pull()
    assert all(level == "note" for level, _ in bb.check(cls, seconds=1, verbose=False))
    run = bb.train(cls, 50, num_envs=32, dir=tmp_path / "a", verbose=False, live=0,
                   learning_rate={"right": 1e-3, "left": 2e-3})
    assert sorted(p.name for p in run.path.glob("*.policy")) == ["left.policy", "right.policy"]
    assert {"iteration", "left/reward_per_step", "right/kl"} <= set(run.history[-1])
    # Both sides pull with nearly all their strength: 6 N against 4 N.
    act = run.policy({"right": np.zeros((1, 2)), "left": np.array([[0, 0, 0], [0, 0, 1.0]])})
    assert act["right"][0, 0] > .7 and act["left"].tolist() == [[1], [1]]
    lazy = dict(run.policy, left=lambda o: np.zeros((len(o), 1)))
    assert (bb.evaluate(cls, lazy, 5)["right"]["return"]
            > bb.evaluate(cls, run, 5)["right"]["return"] > 0)
    more = bb.train(cls, 1, num_envs=32, dir=tmp_path / "b", verbose=False, resume=run)
    assert more.history[0]["iteration"] == 51
    assert run.record(tmp_path / "r.html", seconds=.5).endswith("r.html")


def test_role_mistakes_are_explained():
    with pytest.raises(ValueError, match="'left' needs either"):
        bb.make(pull(choices={}))
    with pytest.raises(TypeError, match="role, me"):
        pull(reward=lambda self, s: 0)
    with pytest.raises(ValueError, match="not both"):
        bb.task(bb.World(), agents=2, roles={"a": 1})
    text = " ".join(t for _, t in bb.check(
        pull(reward=lambda self, s, role, me: s.speed("x") if role == "right" else 0.0),
        seconds=1, verbose=False))
    assert "reward of 'left' is constant" in text and "'right'" not in text


def test_show_makes_a_page(tmp_path):
    from pathlib import Path
    w = bb.World()
    w.body("ball", at=(0, 0, 2), free=True).sphere(.2, mass=1)
    for what in (w, balance(), "cartpole"):
        path = Path(bb.show(what, seconds=.5, open=False))
        assert "<canvas" in path.read_text(encoding="utf-8")
        path.unlink()


def test_command_line_from_template_to_policy(tmp_path, monkeypatch, capsys):
    from bourbon.__main__ import main
    monkeypatch.chdir(tmp_path)
    assert main(["new", "mine.py"]) == 0
    assert main(["new", "mine.py"]) == 1 and "already exists" in capsys.readouterr().err
    assert main(["check", "mine.py"]) == 0
    assert main(["train", "mine.py", "--iterations", "2", "--num-envs", "8"]) == 0
    assert main(["record", "mine.py", "runs/Balance", "--seconds", "1"]) == 0
    assert (tmp_path / "replay.html").is_file()
    assert main(["check", "missing.py"]) == 1 and "no file" in capsys.readouterr().err


def test_gymnasium():
    gym = pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    check_env(bb.to_gym("cartpole"), skip_render_check=True)
    check_env(bb.to_gym(balance()), skip_render_check=True)
    env = bb.to_gym(walker_1d(choices={"move": ["left", "stay", "right"]}), 4)
    assert env.single_action_space == gym.spaces.Discrete(3)
    env.reset(seed=1)
    for _ in range(60):
        obs, reward, term, trunc, info = env.step(env.action_space.sample())
    assert trunc.all() and info["final_obs"][0].shape == (3,)
    with pytest.raises(ValueError, match="players"):
        bb.to_gym(pull())


def test_place_free_and_planar_bodies():
    w = bb.World(gravity=(0, 0, 0), ground=False)
    w.body("ball", at=(0, 0, 1), free=True).sphere(.1, mass=1)
    w.body("card", at=(5, 1, 2), planar=True).box((1, .1, 1), mass=1)
    w.body("cart", at=(0, 9, 0)).slide("rail").sphere(.1, mass=1)

    def reset(self, s, rng):
        s.place("ball", np.outer(np.arange(1, s.n + 1), [1, 0, 0]), velocity=(0, 0, 2))
        s.place("card", (6, 1, 3), velocity=(1, 0, 0), angular_velocity=(0, 1, 0))
    make = lambda reset: bb.make(bb.task(w)(type("T", (), dict(
        actions=1, reset=reset, control=lambda self, s: None, observe=lambda self, s: s.v,
        reward=lambda self, s: 0.0))), 2)
    s = make(reset).state
    assert s.body("ball").position.tolist() == [[1, 0, 0], [2, 0, 0]]
    assert s.body("ball").velocity[1].tolist() == [0, 0, 2]
    assert s.body("card").position[0] == pytest.approx([6, 1, 3])
    assert s.speed("card_angle")[0] == 1
    with pytest.raises(ValueError, match="rail"):
        make(lambda self, s, rng: s.place("cart", (0, 0, 0)))
    with pytest.raises(ValueError, match=r"\(2, 3\)"):
        make(lambda self, s, rng: s.place("ball", np.zeros((5, 3))))


def test_metrics_and_reference_players(tmp_path):
    metrics = lambda self, s: {"moved": np.abs(s.speed("x")) > .5, "seconds": s.time}
    cls = balance(metrics=metrics)
    still, wild = bb.evaluate(cls, None, 20), bb.evaluate(cls, "random", 20)
    assert still["moved"] < wild["moved"]
    assert still["seconds"] == pytest.approx(still["length"] * .02)
    run = bb.train(cls, 3, num_envs=32, dir=tmp_path, verbose=False)
    assert 0 <= run.history[-1]["moved"] <= 1 and "seconds" in (run.path / "log.csv").read_text()
    with pytest.raises(ValueError, match="reserved"):
        bb.evaluate(balance(metrics=lambda self, s: {"return": s.time}), None, 2)
    r = bb.evaluate(pull(metrics=lambda self, s: {"x": s.angle("x")}),
                    {"right": None, "left": "random"}, 4)
    assert r["x"] < 0 and set(r) == {"right", "left", "x"}


def test_recordings_play_on_after_the_end():
    from bourbon.train import _rollout
    env, starts = bb.make(balance(terminated=lambda self, s: s.time > .3)), []
    begin = env._start
    env._start = lambda ids: (starts.append(int(env.state.steps[0])), begin(ids))
    _rollout(env, lambda o: np.zeros((1, 1)), 2, "t", 1)
    assert starts[1] == 16 + 30  # .3 s until the end, then .6 s more


def test_examples_are_valid(tmp_path, monkeypatch):
    from bourbon.__main__ import examples, find, main
    monkeypatch.chdir(tmp_path)
    assert {"pong", "throw", "tag", "lander", "crawler", "ferry_2d"} <= set(examples())
    for name in examples():
        assert main(["new", f"{name}.py", "--example", name]) == 0
        problems = [t for level, t in bb.check(find(f"{name}.py"), seconds=1, verbose=False)
                    if level != "note"]
        assert problems == [], name


def test_short_hits_are_not_missed_and_know_their_partner():
    w = bb.World(dt=.001)
    w.body("ball", at=(0, 0, .6), free=True).sphere(.1, mass=2, bounce=1)
    w.body("far", at=(3, 0, .1), free=True).sphere(.1, mass=1)
    cls = bb.task(w, control_hz=20)(type("T", (), dict(
        actions=1, control=lambda self, s: None, observe=lambda self, s: s.q,
        reward=lambda self, s: 0.0)))
    env, hits = bb.make(cls), []
    for _ in range(12):
        env.step([[0]])
        s = env.state
        hits.append(s.touching("ball", "world")[0])
        assert not s.touching("ball", "far")[0]
        if hits[-1]:  # Reversing 3.13 m/s takes 12.5 N s, seen as a mean over 0.05 s.
            assert s.contact("ball", "world")[0, 2] == pytest.approx(2 * 2 * 3.13 / .05, rel=.03)
            assert s.contact("world", "ball")[0, 2] == -s.contact("ball", "world")[0, 2]
            assert s.body("ball").contact_force[0, 2] == s.contact("ball", "world")[0, 2]
    assert sum(hits) == 1


def test_random_play_follows_the_seed():
    play = lambda seed: bb.evaluate(balance(), "random", 5, seed)["return"]
    assert play(1) == play(1) and len({play(1), play(2), play(3)}) == 3
    with pytest.raises(TypeError, match="make"):
        bb.evaluate(bb.make(balance()), None)
    assert bb.evaluate(balance(), None, 3, threads=1) == bb.evaluate(balance(), None, 3, threads=2)


def test_success_is_not_failure(tmp_path):
    late = lambda self, s: s.time > .3
    r = bb.evaluate(balance(terminated=late, succeeded=lambda self, s: s.angle("x") > 0), "random", 50)
    assert 0 < r["success_rate"] < 1
    assert r["success_rate"] + r["failure_rate"] == pytest.approx(1)
    assert r["length"] < 16
    run = bb.train(balance(succeeded=late, terminated=lambda self, s: s.time < 0), 2, num_envs=8, dir=tmp_path, verbose=False)
    assert run.history[-1]["success_rate"] == 1
    r = bb.evaluate(pull(succeeded=late), None, 3)
    assert r["success_rate"] == 1 and r["left"]["failure_rate"] == 0


def test_impact_is_the_speed_before_the_contact():
    w = bb.World(dt=.001)
    w.body("ball", at=(0, 0, .6), free=True).sphere(.1, mass=2)
    env = bb.make(bb.task(w, control_hz=20)(type("T", (), dict(
        actions=1, control=lambda self, s: None, observe=lambda self, s: s.q,
        reward=lambda self, s: 0.0))))
    speeds = []
    for _ in range(20):
        env.step([[0]])
        speeds.append(env.state.impact("ball", "world")[0])
    assert max(speeds) == pytest.approx(np.sqrt(2 * 9.81 * .5), rel=.01)
    assert sum(v > .05 for v in speeds) == 1  # Resting is not an impact.


def test_urdf_from_text_and_check_notes():
    from bourbon.__main__ import examples, find
    crawl = find(str(examples()["crawler"]))
    assert bb.make(crawl).act_dim == 4
    same = balance(reset=lambda self, s, rng: None)
    assert any("starts the same" in t for _, t in bb.check(same, seconds=1, verbose=False))


def test_ground_goes_on_beyond_the_terrain():
    w = bb.World()
    w.terrain(np.tile(np.linspace(0, .2, 11), (11, 1)), .1)  # rises along x to .2 at x = .5
    w.body("ball", at=(3, 0, .5), free=True).sphere(.1, mass=1)
    w.body("low", at=(-3, 2, .5), free=True).sphere(.1, mass=1)
    w.body("rod", at=(3, 3, .5), free=True).capsule((-.2, 0, 0), (.2, 0, 0), radius=.1, mass=1)
    w.body("box", at=(3, -3, .5), free=True).box((.2, .2, .2), mass=1)
    s = bb.Sim(w)
    s.step(s.home, 400)
    p = s.read("position")[0, 1:]
    assert p[:, 2] == pytest.approx([.3, .1, .3, .3], abs=2e-3)
    assert p[:, 0] == pytest.approx([3, -3, 3, 3], abs=1e-3)


def test_still_bodies_stand_where_reset_puts_them():
    w = bb.World(ground=False)
    w.body("pad").box((1, 1, .2))
    arm = w.body("base", at=(0, 5, 0))
    arm.box((.1, .1, .1))
    arm.body("rod", at=(0, 0, .5)).hinge("turn", "z").sphere(.1, mass=1)
    arm.body("lamp", at=(0, 0, 1)).sphere(.1)
    w.body("ball", free=True).sphere(.1, mass=50)
    tilt = bb.world.euler(0, .3, 0)

    def reset(self, s, rng):
        x = rng.uniform(5, 9, s.n)
        s.place("pad", np.outer(x, [1, 0, 0]))
        s.place("ball", np.outer(x, [1, 0, 0]) + [0, 0, 1])
        s.place("base", (0, 7, 1), rotation=tilt)

    def make(reset=reset):
        return bb.make(bb.task(w)(type("T", (), dict(
            actions=1, reset=reset, control=lambda self, s: None, observe=lambda self, s: s.v,
            terminated=lambda self, s: s.time > .8 + .1 * np.arange(s.n),
            reward=lambda self, s: 0.0))), 3)
    env = make()
    s, first = env.state, env.state.body("pad").position.copy()
    assert len(set(first[:, 0])) == 3 and (first[:, 0] >= 5).all()
    assert s.body("rod").position[0] == pytest.approx([.5 * np.sin(.3), 7, 1 + .5 * np.cos(.3)])
    for _ in range(40):  # 0.8 s: the heavy ball lands and lies on the pad.
        env.step(np.zeros((3, 1)))
    assert s.body("ball").position[:, 2] == pytest.approx(.2, abs=2e-3)
    assert (first % 1 != 0)[:, 0].all()
    assert (s.body("pad").position == first).all() and not s.body("pad").velocity.any()
    assert s.touching("ball", "pad").all()
    env.step(np.zeros((3, 1)))  # Only the first world restarts, with its pad somewhere else.
    now = s.body("pad").position
    assert now[0, 0] != first[0, 0] and (now[1:] == first[1:]).all()

    for body, kw, text in (("pad", dict(velocity=(1, 0, 0)), "s.move"),
                           ("lamp", {}, "attached to 'base'"), ("world", {}, "world.fixed"),
                           ("rod", {}, "turn")):
        with pytest.raises(ValueError, match=text):
            make(lambda self, s, rng: s.place(body, (0, 0, 0), **kw))
    back = make(lambda self, s, rng: None)
    assert back.state.body("pad").position[0].tolist() == [0, 0, 0]


def lift(control, seconds=2, actions=1, **more):
    w = bb.World(ground=False)
    w.body("lift").box((2, 2, .2))
    w.body("crate", at=(0, 0, .2), free=True).box((.2, .2, .2), mass=300)
    return bb.make(bb.task(w, seconds=seconds)(type("T", (), dict(
        actions=actions, control=control, observe=lambda self, s: s.v,
        reward=lambda self, s: 0.0, **more))), 2)


def test_moving_platforms_follow_their_path_and_carry():
    path = lambda t: np.stack([.3 - .3 * np.cos(2 * t), 0 * t, .2 * t * t], 1)
    spin = lambda t: np.stack([np.cos(t / 2), 0 * t, 0 * t, np.sin(t / 2)], 1)  # 1 rad/s about z

    def control(self, s):
        s.move("lift", position=path(s.time + s.dt), rotation=spin(s.time + s.dt))
    env = lift(control)
    s = env.state
    for _ in range(90):
        env.step(np.zeros((2, 1)))
        p, crate = s.body("lift"), s.body("crate")
        assert p.position == pytest.approx(path(s.time), abs=1e-9)
        assert np.abs((p.quaternion * spin(s.time)).sum(1)) == pytest.approx(1, abs=1e-9)
        assert crate.position[0] - p.position[0] == pytest.approx([0, 0, .2], abs=2e-3)
    assert p.angular_velocity[0] == pytest.approx([0, 0, 1], abs=1e-9)
    assert p.velocity[0, 2] == pytest.approx(.4 * 1.79, abs=1e-9)  # mean over the last step
    for _ in range(10):
        env.step(np.zeros((2, 1)))  # A new episode starts at the usual place.
    assert s.steps[0] == 0 and s.body("lift").position[0].tolist() == [0, 0, 0]


def test_a_platform_stops_when_it_is_not_moved():
    env = lift(lambda self, s: s.move("lift", velocity=(0, 0, 1)) if s.time[0] < .5 else None)
    for _ in range(50):
        env.step(np.zeros((2, 1)))
    assert env.state.body("lift").position[0, 2] == pytest.approx(.5)
    assert not env.state.body("lift").velocity.any()
    for kw, text in ((dict(body="crate"), "crate"), (dict(body="world"), "world.fixed"),
                     (dict(body="lift", position=(0, 0, 0), velocity=(0, 0, 0)), "either"),
                     (dict(body="lift", rotation=(0, 0, 0, 0)), "quaternion")):
        with pytest.raises(ValueError, match=text):
            lift(lambda self, s: s.move(**kw)).step(np.zeros((2, 1)))


def test_actions_still_reach_the_motors_beside_a_moving_platform():
    def world():
        w = bb.World(ground=False)
        w.body("cart").slide("x").sphere(.1, mass=1)
        w.body("lift", at=(0, 5, 0)).box((1, 1, .2))
        return w.motor("x", force=10) and w
    parts = dict(observe=lambda self, s: s.v, reward=lambda self, s: 0.0)
    plain = bb.make(bb.task(world())(type("T", (), parts)), 1)
    moving = bb.make(bb.task(world())(type("T", (), dict(
        parts, control=lambda self, s: s.move("lift", velocity=(0, 0, 1))))), 1)
    for env in (plain, moving):
        for _ in range(10):
            env.step([[.5]])
    assert plain.state.speed("x")[0] == moving.state.speed("x")[0] > .5


def test_rotating_vectors_into_a_body_and_back():
    w = bb.World(gravity=(0, 0, 0))
    w.body("box", at=(0, 0, 1), free=True).box((.1, .2, .3), mass=1)
    w.body("arm", at=(3, 0, 1)).hinge("turn").box((.1, .1, .1), mass=1)
    w.motor("turn", force=1)

    @bb.task(w, control_hz=50, seconds=1)
    class Spin:
        def observe(self, s):
            return s.q

        def reward(self, s):
            return np.zeros(s.n)

    env = bb.make(Spin, 5)
    env.reset(0)
    q = np.random.default_rng(0).normal(size=(5, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    at = env.sim.read("q")
    at[:, 3:7] = q
    env.sim.write(np.ones(5, bool), at, np.zeros((5, 7)))
    env.state._cache.clear()
    box, v = env.state.body("box"), np.arange(15.).reshape(5, 3)
    w, u = box.quaternion[:, :1], box.quaternion[:, 1:]
    t = 2 * np.cross(u, v)
    assert np.allclose(box.to_world(v), v + w * t + np.cross(u, t), atol=1e-12)
    assert np.allclose(box.to_local(box.to_world(v)), v, atol=1e-12)
    assert np.allclose(box.up, box.to_local(np.tile([0, 0, 1], (5, 1))), atol=0)
    with pytest.raises(ValueError):
        box.to_local(np.zeros((5, 4)))


@pytest.mark.parametrize("hidden, error", [(0, ValueError), ((0,), ValueError), ((-1, -1), ValueError), ((), ValueError),
                                           ((64, 32), ValueError), ("big", TypeError), (64.5, TypeError)])
def test_wrong_layer_sizes_are_said(hidden, error):
    with pytest.raises(error, match="hidden"):
        _config(4, 1, 0, dict(hidden=hidden))


def test_one_number_is_one_hidden_layer():
    c = _config(4, 1, 0, dict(hidden=64))
    assert (c.hidden_units, c.hidden_layers) == (64, 1)


def test_training_stops_after_the_given_time(tmp_path):
    w = bb.World()
    w.body("cart", at=(0, 0, .2)).slide("x").box((.2, .2, .2), mass=1)
    w.motor("x", force=5)

    @bb.task(w)
    class Center:
        def observe(self, s):
            return [s.q, s.v]

        def reward(self, s):
            return 1 - np.abs(s.q[:, 0])

    begin = time.monotonic()
    for task in ("cartpole", Center):
        run = bb.train(task, minutes=.02, num_envs=16, dir=tmp_path / ("a" if task is Center else "b"), verbose=False)
        assert 1 <= len(run.history) < 10_000 and (run.path / "latest.policy").exists()
    assert time.monotonic() - begin < 20
    with pytest.raises(ValueError, match="more than 0"):
        bb.train(Center, minutes=0)


def test_check_names_a_body_that_cannot_move():
    w = bb.World()
    w.body("ball", at=(0, 0, 1)).sphere(.1, mass=1)
    w.body("cart", at=(0, 3, .2)).slide("x").box((.2, .2, .2), mass=1)
    w.motor("x", force=5)

    @bb.task(w)
    class Watch:
        def observe(self, s):
            return [s.q, s.v]

        def reward(self, s):
            return s.body("ball").position[:, 2]

    found = bb.check(Watch, seconds=.2, verbose=False)
    assert any("'ball'" in text and "free=True" in text for _, text in found)
    assert not any("'cart'" in text for _, text in found)


def test_mistakes_in_masses_name_the_body():
    with pytest.raises(ValueError, match="body 'ball': mass must be 0 or more, not -1"):
        bb.World().body("ball", free=True).sphere(.1, mass=-1)


@pytest.mark.parametrize("bounce", [.5, 1])
def test_balls_in_2d_rise_as_high_as_they_should(bounce):
    for dt in (.002, .01):
        w, n = bb.World(dt=dt), 16
        w.body("ball", at=(0, 0, 1.05), planar=True).sphere(.05, mass=1, bounce=bounce)
        s, top = bb.Sim(w, n), np.zeros(n)
        start = np.linspace(0, .05, n)
        q = np.tile(s.q0, (n, 1))
        q[:, 1] += start
        s.write(np.ones(n, bool), q, np.zeros((n, s.nv)))
        for i in range(round(.95 / dt)):
            s.step()
            if i * dt > .5:
                top = np.maximum(top, s.read("q")[:, 1] - s.q0[1] + 1)
        np.testing.assert_allclose(top / (1 + start), bounce**2, atol=2e-3)


def _arm(control_hz=50, **members):
    w = bb.World()
    w.body("b", at=(0, 0, .5), free=True).sphere(.1, mass=1)
    w.body("arm", at=(1, 0, .5)).hinge("h", axis="y").capsule((0, 0, 0), (.2, 0, 0), radius=.02, mass=.1, collide=False)
    w.motor("h", 1)
    members = {"observe": lambda self, s: [s.angle("h"), s.speed("h")],
               "reward": lambda self, s: -abs(s.angle("h")), **members}
    return bb.task(w, control_hz=control_hz)(type("Arm", (), members))


@pytest.mark.parametrize("members, message", [
    ({"terminated": lambda self, s: np.any(s.angle("h") > .01)}, "single True for all"),
    ({"reward": lambda self, s: float(np.mean(s.angle("h")))}, "no mean"),
    ({"reset": lambda self, s, rng: setattr(s, "goal", np.zeros((s.n, 2)))}, "memory = {'goal': 2}"),
    ({"reset": lambda self, s, rng: setattr(s, "goal", np.zeros((s.n, 2))), "memory": {"goal": 3}}, "as declared"),
    ({"reset": lambda self, s, rng: s.set("b", 7.)}, "s.place"),
    ({"reward": lambda self, s: s.target}, "memory = {'target'"),
    ({"reward": lambda self, s: s.touching("b", "ground") * 1.}, "'world'"),
    ({"observe": lambda self, s: None}, "return"),
    ({"observe": lambda self, s: [s.q] * (1 + int(s.steps[0] > 3))}, "always be the same number"),
    ({"metrics": lambda self, s: s.angle("h")}, "must return a dict"),
])
def test_common_mistakes_are_explained(members, message):
    found = bb.check(_arm(**members), verbose=False)
    assert any(level == "error" and message in text for level, text in found), found


def test_misspelled_members_and_rounded_rates_are_reported():
    with pytest.warns(UserWarning, match="did you mean `terminated`"):
        cls = _arm(terminate=lambda self, s: s.angle("h") > 9)
    assert any("did you mean `terminated`" in text for _, text in bb.check(cls, verbose=False))
    assert any("becomes 200" in text for _, text in bb.check(_arm(control_hz=300), verbose=False))
    assert not any("nothing uses" in text or "becomes" in text for _, text in bb.check(_arm(), verbose=False))


def test_self_play_is_compared_with_random_players(tmp_path, capsys):
    from bourbon.__main__ import examples, find
    Sumo = find(str(examples()["sumo"]))
    run = bb.train(Sumo, iterations=3, num_envs=64, dir=tmp_path / "a")
    assert "return against random" in capsys.readouterr().out
    assert run.history[-1]["return_against_random"] > 0
    first, second = (bb.evaluate(Sumo, p, episodes=50) for p in ([run, "random"], {0: "random", 1: run}))
    assert first[0]["return"] > 0 > first[1]["return"] and second[1]["return"] > 0 > second[0]["return"]
    with pytest.raises(ValueError, match="one policy per player"):
        bb.evaluate(Sumo, [run])


def test_an_earlier_run_in_the_same_folder_is_kept(tmp_path, capsys):
    cls = _arm()
    bb.train(cls, iterations=1, num_envs=8, dir=tmp_path / "a")
    old = (tmp_path / "a" / "latest.policy").read_bytes()
    bb.train(cls, iterations=1, num_envs=8, dir=tmp_path / "a", seed=9)
    assert (tmp_path / "a" / "latest-1.policy").read_bytes() == old and "kept its files" in capsys.readouterr().out
    bb.train(cls, iterations=1, num_envs=8, dir=tmp_path / "a", resume=tmp_path / "a")
    assert not (tmp_path / "a" / "latest-2.policy").exists()


def _cart(motors=1, **settings):
    w = bb.World("cart", dt=.005)
    w.body("cart", at=(0, 0, 1)).slide("x", axis="x").box((.2, .2, .2), mass=1)
    for _ in range(motors):
        w.motor("x", force=5)

    @bb.task(w, **settings)
    class Cart:
        def reset(self, s, rng):
            s.set("x", rng.uniform(-1, 1, s.n))

        def observe(self, s):
            return [s.angle("x")]

        def reward(self, s):
            return -abs(s.angle("x"))
    return Cart


def test_a_simulation_that_blows_up_says_so():
    for speed, text in ((1e3, "blew up in step .* control_hz"), (None, "gave nan or inf as a force")):
        cart = _cart()
        cart.control = (lambda self, s: s.push("cart", np.stack([-speed * s.speed("x") + 1, 0 * s.time, 0 * s.time], 1))) \
            if speed else (lambda self, s: s.push("cart", np.full((s.n, 3), np.nan)))
        with pytest.raises((bb.Error, ValueError), match=text):
            bb.evaluate(cart, None, episodes=2)
        assert any(re.search(text, t) for _, t in bb.check(cart, seconds=10, verbose=False))


def test_a_quaternion_of_zeros_is_an_error():
    w = bb.World()
    w.body("a", at=(0, 0, 1), free=True).sphere(.1, mass=1)
    s = bb.Sim(w, 2)
    with pytest.raises(bb.Error, match="quaternion"):
        s.write([True, True], np.zeros((2, 7)), np.zeros((2, 6)))
    s.write([False, False], np.zeros((2, 7)), np.zeros((2, 6)))  # Not used.


def test_wrong_numbers_and_policies_are_named(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    run = bb.train(_cart(control_hz=1000), iterations=1, num_envs=4)
    assert "control_hz=1000 becomes 200" in capsys.readouterr().out
    with pytest.raises(ValueError, match="gives 1 actions and the task takes 2"):
        bb.evaluate(_cart(2), run)
    for call in (lambda: bb.train(_cart(), num_envs=2.5), lambda: bb.train(_cart(), iterations="3"),
                 lambda: bb.evaluate(_cart(), run, episodes=0)):
        with pytest.raises(ValueError, match="must be a whole number of at least 1"):
            call()
    with pytest.raises(bb.Error, match="another task"):
        bb.train("cartpole", resume=run, iterations=1)
    assert not Path("runs/cartpole").exists()
    assert run.policy.export("new/folder/a.onnx").exists()
    with pytest.raises(TypeError, match=r"@bb.task\(world\)"):
        bb.task(_cart())


def test_the_command_line_shows_the_lines_of_a_broken_task(tmp_path, monkeypatch, capsys):
    from bourbon.__main__ import main
    monkeypatch.chdir(tmp_path)
    for text, says in (("def f(:\n", "line 1 of"), ("import bourbon\nx = nothing\n", "NameError"), ("1 / 0\n", "ZeroDivisionError")):
        Path("a.py").write_text(text)
        assert main(["check", "a.py"]) == 1
        said = capsys.readouterr().err
        assert says in said and "a.py" in said and "importlib" not in said
    assert main(["new", "game"]) == 0 and Path("game.py").exists()


def cart(control=None, **more):
    w = bb.World(dt=.01)
    w.body("cart", at=(0, 0, 1)).slide("x", axis="x", limits=(-5, 5)).box((.2, .2, .2), mass=1)
    w.motor("x", force=20)
    body = dict(observe=lambda self, s: [s.q, s.v], reward=lambda self, s: -abs(s.q[:, 0]), **more)
    if control:
        body["control"] = control
    return bb.task(w, control_hz=50, seconds=1)(type("Cart", (), body))


def test_names_from_mujoco_and_gymnasium():
    with pytest.raises(AttributeError, match="s.qpos; here it is s.q"):
        bb.make(cart(terminated=lambda self, s: s.qpos[:, 0] > 1), 2).step(np.zeros((2, 1)))
    with pytest.raises(AttributeError, match="s.body is not there in reset"):
        bb.make(cart(reset=lambda self, s, rng: s.body("cart")), 2)
    with pytest.raises(AttributeError, match="only there in reset"):
        bb.make(cart(terminated=lambda self, s: s.place("cart", (0, 0, 0))), 2).step(np.zeros((2, 1)))
    with pytest.raises(AttributeError, match="mean `position`"):
        bb.make(cart(terminated=lambda self, s: s.body("cart").pos[:, 0] > 1), 2).step(np.zeros((2, 1)))
    with pytest.warns(UserWarning, match="Cart.step; did you mean `control`"):
        cart(step=lambda self, s: None)
    with pytest.raises(TypeError, match="a list of arrays, not a dict"):
        t = cart()
        t.observe = lambda self, s: {"q": s.q}
        bb.make(t, 2)
    with pytest.warns(UserWarning, match="control_hz=60 becomes 50"):
        w = bb.World(dt=.01)
        bb.task(w, control_hz=60)(type("Task", (), dict(observe=lambda self, s: [s.q], reward=lambda self, s: 0)))


def test_check_finds_newtons_and_values_kept_on_self():
    say = lambda t: " ".join(m for _, m in bb.check(t, verbose=False))
    assert "commands are cut to -1..1, where 1 is a force of 20" in say(cart(lambda self, s: 5 * s.action))

    def reward(self, s):
        last, self.prev = getattr(self, "prev", 0), s.q[:, 0].copy()
        return s.q[:, 0] - last
    t = cart()
    assert "self." not in say(t) and "commands" not in say(t)
    t.reward = reward
    assert "self.prev keeps values from one episode to the next" in say(t)

    def reward(self, s):
        self.far, self.groups = abs(s.q[:, 0]), [[1], [2, 3]]
        return -self.far
    t.reward = reward
    assert "self." not in say(t)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cart(truncated=lambda self, s: s.time > 1, terminated=lambda self, s: self.truncated(s))


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_the_damping_of_a_servo_stays_within_its_force(device):
    if device == "gpu":
        try:
            bb.gpu_name()
        except bb.Error as e:
            pytest.skip(f"no usable GPU: {e}")
    # 87 N m turn an inertia of 2 for .1 s: that is 4.35 rad/s, whatever the damping would like. Then it settles.
    w = bb.World(dt=.002, gravity=(0, 0, 0), ground=False)
    w.body("arm").hinge("j", axis="z", armature=2).sphere(.01, mass=1e-6)
    w.servo("j", stiffness=4500, damping=450, force=87)
    s = bb.Sim(w, 1, device=device)
    s.step([[3.]], substeps=50)
    assert abs(s.read("v")[0, 0] - 4.35) < .01
    s.step([[3.]], substeps=2000)
    assert abs(s.read("q")[0, 0] - 3) < 1e-3
    # A motor without a spring gives no more than its force either, whatever else pulls.
    w = bb.World(dt=.01, gravity=(0, 0, 0), ground=False)
    w.body("cart").slide("x", axis="x").sphere(.1, mass=1)
    w.servo("x", stiffness=0, damping=100, force=1)
    pulled = bb.Sim(w, 1, device=device)
    pulled.push([[[0] * 6, [100, 0, 0, 0, 0, 0]]])
    pulled.step([[0]])
    assert pulled.read("v")[0, 0] == pytest.approx(.99)
    # Trees whose joints take turns.
    w = bb.World(dt=.01, gravity=(0, 0, 0), ground=False)
    a = w.body("a").slide("ax", axis="x", stiffness=1e5).sphere(.1, mass=1)
    w.body("b", at=(0, 1, 0)).slide("bx", axis="x", stiffness=1e5).sphere(.1, mass=1)
    a.body("c", at=(0, 0, 1)).slide("cx", axis="x", stiffness=1e5).sphere(.1, mass=1)
    three = bb.Sim(w, 1, device=device)
    three.write([True], [[.1, .1, .1]], np.zeros((1, 3)))
    three.step(substeps=500)
    assert np.abs(three.read("q")).max() < 1e-3
    # A push that the motor cannot hold moves it with what is left.
    s.push([[[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 187.]]])
    before = s.read("v")[0, 0]
    s.step([[3.]], substeps=100)
    assert 5 < s.read("v")[0, 0] - before < 10.1


def test_copies_with_stiff_springs_are_the_same_alone():
    for seed in range(60):
        r = np.random.default_rng(seed)
        w = bb.World(dt=.01)
        b = w
        for i in range(3):
            b = b.body(f"l{i}", at=(0, 0, .5) if i == 0 else (.2, 0, 0)).hinge(f"j{i}", axis="yxz"[i], stiffness=10**r.uniform(1, 6))
            b.capsule((0, 0, 0), (.2, 0, 0), radius=.03, mass=10**r.uniform(-1, 1), bounce=.5)
        w.fixed.box((.5, .5, .3), at=(.4, 0, .1))
        s, one = bb.Sim(w, 5), bb.Sim(w, 1)
        v = r.normal(0, 30, (5, 3))
        s.write(np.ones(5, bool), np.zeros((5, 3)), v)
        one.write([True], np.zeros((1, 3)), v[:1])
        s.step(substeps=90)
        one.step(substeps=90)
        assert (s.read("q")[0] == one.read("q")[0]).all(), seed


def test_a_run_keeps_its_own_policy_when_another_training_uses_its_folder(tmp_path):
    t, o = cart(), dict(num_envs=16, horizon=8, verbose=False, dir=tmp_path)
    obs = np.random.default_rng(1).normal(size=(20, bb.make(t, 1).obs_dim))
    first = bb.train(t, 1, seed=1, **o)
    mine = first.policy(obs)
    second = bb.train(t, 3, seed=5, **o)
    assert not np.array_equal(second.policy(obs), mine)
    assert np.array_equal(first.policy(obs), mine) and np.array_equal(bb.Policy(first)(obs), mine)
    # Going on from the first one goes on from its own file.
    more = bb.train(t, 1, resume=first, num_envs=16, horizon=8, verbose=False, dir=tmp_path / "more")
    assert more.history[-1]["iteration"] == 2


def pair():
    w = bb.World()
    for name, y in (("a", 0), ("b", 1)):
        w.body(name, at=(0, y, 1)).slide(name, axis="x").box((.4, .2, .2), mass=1)
        w.motor(name, force=5)

    @bb.task(w, seconds=1, roles={"left": 1, "right": 1})
    class Pair:
        actions = {"left": 1, "right": 1}

        def control(self, s):
            return np.stack([s.action[r][:, 0, 0] for r in ("left", "right")], 1)

        def observe(self, s, role, me):
            return [s.q, s.v]

        def reward(self, s, role, me):
            return -np.abs(s.angle("a" if role == "left" else "b"))
    return Pair


def test_roles_take_runs_and_explain_what_does_not_fit(tmp_path):
    t, o = pair(), dict(num_envs=16, horizon=8, verbose=False)
    run = bb.train(t, 1, dir=tmp_path / "pair", hidden={"right": (32, 32)}, **o)
    for p in (run, run.path, run.policy, {"left": run, "right": "random"}, {"left": run.path, "right": None}):
        assert set(bb.evaluate(t, p, 4)) == {"left", "right"}
    for p in ([run, "random"], run.policy["left"], run.path / "left.policy"):
        with pytest.raises(ValueError, match="roles; give a policy for each, as in {'left': run"):
            bb.evaluate(t, p, 4)
    with pytest.raises(ValueError, match="one policy per role; give one of .*left.policy"):
        bb.Policy(run.path)
    with pytest.raises(ValueError, match="one policy per role; take one"):
        bb.Policy(run)
    with pytest.raises(TypeError, match="observations by role"):
        run.policy(np.zeros((1, 4)))
    with pytest.raises(ValueError, match="resume needs the run folder"):
        bb.train(t, 1, resume=run.path / "left.policy", dir=tmp_path / "x", **o)
    with pytest.raises(ValueError, match="hidden by role needs the roles left, right, not middle"):
        bb.train(t, 1, hidden={"middle": (32,)}, dir=tmp_path / "x", **o)
    with pytest.raises(ValueError, match="roles must map simple names"):
        bb.task(bb.World(), roles=["left", "right"])
    run.policy.export(tmp_path / "out")
    assert {p.name for p in (tmp_path / "out").iterdir()} == {"left.onnx", "right.onnx"}


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a process at once")
@pytest.mark.parametrize("task", ["'cartpole'", "Task"])
def test_a_request_to_end_the_process_saves_first(tmp_path, task):
    code = f"""
import numpy as np, bourbon as bb
w = bb.World(); w.body("c", at=(0, 0, 1)).slide("x").box((.4, .2, .2), mass=1); w.motor("x", 5)
@bb.task(w)
class Task:
    def observe(self, s): return [s.q, s.v]
    def reward(self, s): return -np.abs(s.angle("x"))
bb.train({task}, minutes=5, num_envs=32, dir={str(tmp_path / "run")!r}, callback=lambda s: print("one", flush=True))
print("goes on")
"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    while "one" not in p.stdout.readline():
        pass
    p.send_signal(signal.SIGTERM)
    out = p.communicate(timeout=60)[0]
    assert p.returncode == -signal.SIGTERM and "saved first" in out and "goes on" not in out
    assert bb.Policy(tmp_path / "run").act_dim == 1


def test_a_request_to_end_while_saving_waits_for_it(tmp_path, monkeypatch):
    train = sys.modules["bourbon.train"]
    saved, killed, close = [], [], train._Log.close

    def closing(log):
        signal.raise_signal(signal.SIGTERM)
        close(log)
        saved.append((tmp_path / "latest.policy").stat().st_size)
    monkeypatch.setattr(train._Log, "close", closing)
    monkeypatch.setattr(train.os, "kill", lambda *a: killed.append(a))
    run = bb.train(cart(), 2, dir=tmp_path, num_envs=8, horizon=8, verbose=False)
    assert saved and killed and bb.train(cart(), 1, dir=tmp_path / "b", resume=run, num_envs=8, horizon=8,
                                         verbose=False).history[-1]["iteration"] == 3


def test_a_wrong_camera_angle_leaves_the_last_one(tmp_path):
    w = bb.World()
    w.body("a", at=(0, 0, 1), free=True).sphere(.1, mass=1)
    r = bb.Sim(w).recorder()
    r.push()
    with pytest.raises(bb.Error, match="pitch between"):
        r.look(pitch=2)
    r.look(distance=5)
    assert '"dist":5,"yaw":-1,"pitch":0.3' in open(r.save(tmp_path / "a.html")).read()


def test_native_functions_take_no_nan():
    w = bb.World(gravity=(0, 0, np.nan))
    w.body("a", at=(0, 0, 1), free=True).sphere(.1, mass=1)
    with pytest.raises(bb.Error, match="must be a finite number, got NaN"):
        bb.Sim(w)
    with pytest.raises(ValueError, match="a role cannot be named 'latest'"):
        bb.task(bb.World(), roles={"latest": 1, "b": 1})


def test_built_in_tasks_keep_an_earlier_run_in_the_same_folder(tmp_path):
    o = dict(num_envs=16, verbose=False, dir=tmp_path)
    run = bb.train("cartpole", 1, **o)
    bb.train("cartpole", 2, resume=run, **o)
    assert not (tmp_path / "latest-1.policy").exists() and len((tmp_path / "log.csv").read_text().splitlines()) == 4
    bb.train("cartpole", 1, **o)
    assert (tmp_path / "latest-1.policy").exists() and len((tmp_path / "log.csv").read_text().splitlines()) == 2


def test_an_open_page_hears_that_the_training_is_done():
    from bourbon.train import Live
    live, heard = Live("0", "x"), []
    get = lambda: json.load(urllib.request.urlopen(live.url + "/stats"))["done"]
    assert get() is False
    page = threading.Timer(.5, lambda: heard.append(get()))
    page.start()
    live.done()
    page.join()
    assert heard == [True]


def test_clips_from_the_side_and_wrong_options(tmp_path):
    def camera(world):
        page = open(bb.show(world, seconds=.1, open=False)).read()
        return float(re.search('"yaw":([-.0-9]+)', page)[1])
    flat, turned, free = bb.World(), bb.World(), bb.World()
    flat.body("a", at=(0, 0, 1), planar=True).sphere(.1, mass=1)
    turned.body("a", at=(0, 0, 1), rotation=bb.euler(0, 0, np.pi / 2)).hinge("j", "x").sphere(.1, mass=1, at=(0, .3, 0))
    free.body("a", at=(0, 0, 1), free=True).sphere(.1, mass=1)
    assert [round(camera(w), 2) for w in (flat, turned, free)] == [-1.57, -1.57, -1.0]
    t = cart()
    with pytest.raises(TypeError, match="unknown option 'fps'; available: width"):
        bb.record(t, None, tmp_path / "a.mp4", 1, fps=30)
    with pytest.raises(ValueError, match="width must be a whole number"):
        bb.record(t, None, tmp_path / "a.mp4", 1, width=0)
    bb.record(t, None, tmp_path / "a.html", .1, yaw=.5, distance=7)
    assert '"dist":7,"yaw":0.5,' in (tmp_path / "a.html").read_text()


def test_urdf_says_what_it_leaves_out():
    def robot(link="", joint="", more="", kind="revolute", name="b"):
        return f"""<robot name="r"><link name="a"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1"/></inertial></link>
            <link name="{name}">{link or '<inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1"/></inertial>'}</link>
            <joint name="j" type="{kind}"><parent link="a"/><child link="{name}"/>
            <limit lower="0" upper="1" effort="5" velocity="2"/>{joint}</joint>{more}</robot>"""
    r = bb.load_urdf(robot())
    assert r.efforts == {"j": 5} and r.speeds == {"j": 2}
    assert bb.load_urdf(robot(kind="fixed")).efforts == {}
    with pytest.raises(ValueError, match="xacro file; expand it first"):
        bb.load_urdf(robot(link='<inertial><mass value="${m}"/></inertial>'))
    with pytest.raises(ValueError, match="link 'b': <inertial> needs a <mass> and an <inertia>"):
        bb.load_urdf(robot(link='<inertial><mass value="1"/></inertial>'))
    with pytest.raises(ValueError, match="2 links named 'a'"):
        bb.load_urdf(robot(name="a"))
    with pytest.raises(ValueError, match="link 'b': expected a number, not 'x'"):
        bb.load_urdf(robot(link='<collision><geometry><sphere radius="x"/></geometry></collision>'))
    with pytest.raises(ValueError, match="joint 'j': expected 3 numbers, not '1 0'"):
        bb.load_urdf(robot(joint='<axis xyz="1 0"/>'))
    with pytest.raises(ValueError, match="'b': mass must be 0 or more"):
        bb.load_urdf(robot(link='<inertial><mass value="-1"/><inertia ixx="1" iyy="1" izz="1"/></inertial>'))
    with pytest.warns(UserWarning, match="link 'b': no body can have this inertia"):
        bb.load_urdf(robot(link='<inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="5"/></inertial>'))
    with pytest.warns(UserWarning, match="<gazebo> are not used"):
        bb.load_urdf(robot(more='<gazebo reference="b"><mu1>0.2</mu1></gazebo>'))


def test_urdf_friction_by_link():
    text = """<robot name="r"><link name="a"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1"/></inertial>
        <collision><geometry><box size="1 1 1"/></geometry></collision></link><link name="b">
        <collision><geometry><sphere radius="1"/></geometry></collision></link>
        <joint name="j" type="fixed"><parent link="a"/><child link="b"/></joint></robot>"""
    grips = lambda **o: [b.shapes[0][5] for b in bb.load_urdf(text, **o).bodies[1:]]
    assert grips() == [.8, .8] and grips(friction=.3) == [.3, .3] and grips(friction={"b": 2}) == [.8, 2]
    with pytest.raises(ValueError, match="unknown links: c"):
        grips(friction={"c": 1})


def test_degrees_and_empty_terrain_are_noticed():
    w = bb.World()
    with pytest.warns(UserWarning, match="use math.radians"):
        w.body("a").hinge("j", limits=(-90, 90))
    with pytest.raises(ValueError, match="limits must be .low, high., got 1"):
        w.body("b").hinge("k", limits=1)
    with pytest.warns(UserWarning, match="use math.radians"):
        bb.euler(0, 0, 90)
    with pytest.raises(ValueError, match="must be more than 0, not 0"):
        w.terrain(np.zeros((3, 3)), cell=0)


def test_check_follows_values_through_each_other():
    def reward(self, s):
        out = getattr(self, "z", s.q[:, 0])
        self.z = getattr(self, "a", s.q[:, 0]) * 1.0
        self.a = getattr(self, "a", 0 * s.q[:, 0]) + s.q[:, 0]
        return out
    t = cart()
    t.reward = reward
    found = " ".join(m for _, m in bb.check(t, verbose=False))
    assert "self.a keeps" in found and "self.z keeps" in found

    def reward(self, s):  # Only one of the two is read before it is written.
        self.log = []
        self.log.append(self.log)
        last, self.prev = getattr(self, "prev", 0), s.q[:, 0].copy()
        self.zone = np.abs(last) + s.q[:, 0]
        return self.zone
    t.reward = reward
    found = " ".join(m for _, m in bb.check(t, verbose=False))
    assert "self.prev keeps" in found and "self.zone" not in found


def test_the_command_line_takes_the_task_after_live(monkeypatch):
    from bourbon.__main__ import main
    seen = []
    monkeypatch.setattr(bb, "train", lambda task, **a: seen.append((task, a["live"])))
    for line in ("train --live cartpole", "train cartpole --live", "train --live 8080 cartpole", "train cartpole --live 0.0.0.0:1", "train cartpole"):
        assert main(line.split()) == 0
    assert seen == [("cartpole", x) for x in (True, True, "8080", "0.0.0.0:1", None)]


def test_going_on_from_a_kept_policy_does_not_write_over_the_current_one(tmp_path):
    options = dict(dir=tmp_path, num_envs=8, threads=1, verbose=False)
    bb.train("cartpole", 1, seed=1, **options)
    bb.train("cartpole", 2, seed=2, **options)
    current = (tmp_path / "latest.policy").read_bytes()
    bb.train("cartpole", 1, resume=tmp_path / "latest-1.policy", **options)
    assert any(f.read_bytes() == current for f in tmp_path.glob("*.policy"))
    assert len((tmp_path / "log.csv").read_text().splitlines()) == 2


def test_a_run_that_nobody_else_holds_can_be_gone_on_from(tmp_path):
    options = dict(num_envs=8, threads=1, verbose=False)
    runs = [bb.train("cartpole", 1, dir=tmp_path, **options)]
    bb.train("cartpole", 2, dir=tmp_path, **options)
    result = bb.train("cartpole", 1, dir=tmp_path / "next", resume=runs.pop(), **options)
    assert result.history[-1]["iteration"] == 2


@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT"])
def test_all_roles_are_saved_after_the_same_iteration(tmp_path, monkeypatch, name):
    import importlib
    train = importlib.import_module("bourbon.train")
    if name == "SIGTERM" and signal.getsignal(signal.SIGTERM) != signal.SIG_DFL:
        pytest.skip("this process has a handler of its own")

    class Two(bb.Env):
        roles = {r: bb.Role(8, 1, 1) for r in "ab"}

        def reset(self):
            return {r: np.zeros((8, 1)) for r in self.roles}

        def step(self, actions):
            x = {r: np.zeros(8) for r in self.roles}
            return self.reset(), x, x, x, {"final_obs": self.reset()}

    update, killed = train.Learner.update, []

    def interrupted(learner, obs):
        s = update(learner, obs)
        signal.raise_signal(getattr(signal, name))
        return s

    monkeypatch.setattr(train.Learner, "update", interrupted)
    monkeypatch.setattr(train.os, "kill", lambda *a: killed.append(a))
    before = signal.signal(signal.SIGINT, signal.default_int_handler)  # A shell that starts this in the background ignores it.
    try:
        bb.train(Two(), 3, dir=tmp_path, horizon=8, threads=1, verbose=False)
    finally:
        signal.signal(signal.SIGINT, before)
    monkeypatch.setattr(train.Learner, "update", update)
    r = bb.train(Two(), 1, dir=tmp_path, resume=tmp_path, horizon=8, threads=1, verbose=False)
    assert r.history[-1]["iteration"] == 2 and bool(killed) == (name == "SIGTERM")
    # Both files are of the same iteration, not only the first.
    ends = []
    for role in "ab":
        l = train.Learner(1, 1, 8, 1, 1, horizon=8)
        l.resume(tmp_path / f"{role}.policy")
        for _ in range(8):
            l.act(np.zeros((8, 1)))
            l.record(np.zeros(8), np.zeros(8), np.zeros(8), np.zeros((8, 1)))
        ends.append(update(l, np.zeros((8, 1)))["iteration"])
    assert ends == [3, 3]


def test_the_c_interface_checks_before_it_changes_a_model():
    import ctypes as C
    from bourbon._lib import lib
    p, i = C.c_void_p(), C.c_size_t()
    lib.rl_model_create(C.byref(p))
    with pytest.raises(bb.Error, match="id is NULL"):
        lib.rl_model_body(p, 0, None, None, None)
    lib.rl_model_body(p, 0, None, None, C.byref(i))
    assert i.value == 1
    for speed, seconds in ((-1, .5), (np.nan, .5), (.001, -1), (.001, np.inf)):
        with pytest.raises(bb.Error, match="fall asleep must be"):
            lib.rl_model_sleep(p, speed, seconds)
    lib.rl_model_sleep(p, .001, .5)
    with pytest.raises(bb.Error, match="not with rk4"):
        lib.rl_model_options(p, .002, None, 1, 50, 0)
    lib.rl_model_sleep(p, 0, .5)
    lib.rl_model_options(p, .002, None, 1, 50, 0)
    with pytest.raises(bb.Error, match="not with rk4"):
        lib.rl_model_sleep(p, .001, .5)
    lib.rl_model_free(p)
    for scale in (1., 1e-7, 1e-200, 1e200):
        q, v = np.array([0., 0., 0., scale]), np.array([1., 0., 0.])
        lib.rl_rotate(q.ctypes.data, 4, v.ctypes.data, 3, 0)
        assert np.allclose(v, [-1, 0, 0])
    for cell, x in ((1, np.nan), (np.inf, 0)):
        with pytest.raises((bb.Error, ValueError)):
            bb.Sim(bb.World().terrain([[1, 1], [1, 1]], cell, (x, 0)))


def test_memory_that_is_assigned_restarts():
    w = bb.World("m", ground=False)
    w.body("a").slide("x").box((.1, .1, .1), mass=1)
    w.motor("x", 1)

    def values(change):
        @bb.task(w, control_hz=10, seconds=.5)
        class Count:
            memory = {"left": 1, "right": 1}

            def reset(self, s, rng):
                s.left, s.right = np.full((s.n, 1), 100.), np.zeros((s.n, 1))

            def observe(self, s):
                return [s.left, s.right]

            def reward(self, s):
                change(s)
                return np.zeros(s.n)
        env = bb.make(Count, 2)
        return [env.reset()[1].tolist()] + [env.step(np.zeros((2, 1)))[0][1].tolist() for _ in range(6)]

    def assign(s):
        s.left = s.left - 1

    def write(s):
        s.left[:] = s.left - 1

    def swap(s):
        s.left, s.right = s.right, s.left

    def flat(s):
        s.left = s.left[:, 0]
    assert values(assign) == values(write)
    assert [x[0] for x in values(assign)] == [100, 99, 98, 97, 96, 100, 99]
    assert values(swap)[:3] == [[100, 0], [0, 100], [100, 0]]
    with pytest.raises(ValueError, match=r"s.left has shape \(2, 1\).*None"):
        values(flat)


def test_policies_act_in_gymnasium_loops():
    gym = pytest.importorskip("gymnasium")

    class Aim(gym.Env):
        """The best action is the observation, in a range that is not -1 to 1."""
        observation_space = gym.spaces.Dict({"at": gym.spaces.Box(0, 5, (2,), np.float32)})
        action_space = gym.spaces.Box(np.array([0, -1], np.float32), np.array([5, 9], np.float32))

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.left, self.at = 8, self.np_random.uniform(0, 5, 2).astype(np.float32)
            return {"at": self.at}, {}

        def step(self, action):
            assert self.action_space.contains(action)
            self.left -= 1
            cost = float(np.abs(action - self.at).sum())
            return {"at": self.at}, -cost, self.left == 0, False, {}
    env = Aim()
    policy = lambda o: 3 * o - 4  # Leaves -1 to 1 often.
    r = bb.evaluate(env, policy, episodes=5, seed=3)
    assert "failure_rate" not in r and r["terminated_rate"] == 1
    act, total = bb.actor(env, policy), 0
    for i in range(5):
        obs, done = env.reset(seed=3 + i)[0], False
        while not done:
            obs, reward, done, _, _ = env.step(act(obs))
            total += reward
    assert total / 5 == pytest.approx(r["return"], rel=1e-5)
    many = gym.vector.SyncVectorEnv([Aim] * 3)
    assert many.action_space.contains(bb.actor(many, policy)(many.reset(seed=1)[0]))
    lake = gym.make("CliffWalking-v1")
    assert lake.action_space.contains(bb.actor(lake, None)(lake.reset()[0]))
    with pytest.raises(TypeError, match="to_gym"):
        bb.actor("cartpole", None)


def test_masked_restarts_in_gymnasium():
    pytest.importorskip("gymnasium")
    with pytest.raises(ValueError, match="cartpole"):
        bb.to_gym("cartpole", 4).reset(options={"reset_mask": np.ones(4, bool)})
    env = bb.to_gym(balance(reset=lambda self, s, rng: s.set("x", rng.uniform(-.1, .1, s.n))), 4)
    first = env.reset(seed=1)[0]
    for _ in range(3):
        seen = env.step(np.ones((4, 1), np.float32))[0]
    new = env.reset(options={"reset_mask": np.array([True, False, False, True])})[0]
    assert (new[1:3] == seen[1:3]).all() and (new[[0, 3]] != seen[[0, 3]]).any(1).all() and first.shape == new.shape
    with pytest.raises(ValueError, match="reset_mask"):
        env.reset(options={"reset_mask": [1, 0]})


def test_a_policy_takes_no_row_that_is_too_long(tmp_path):
    run = bb.train("cartpole", 1, dir=tmp_path, num_envs=16, verbose=False)
    size = run.policy.obs_dim
    assert run.policy(np.zeros(size)).shape == (1,) and run.policy(np.zeros((2, size))).shape == (2, 1)
    with pytest.raises(ValueError, match="takes"):
        run.policy(np.zeros(2 * size))


@pytest.mark.parametrize("substeps", [1, 4])
def test_a_fast_link_meets_a_still_ball_the_same_alone_and_in_groups(substeps):
    # Nothing touches before, and the ball rests away from the origin, where groups of worlds once looked for it.
    def run(count, stroke):
        w = bb.World(dt=.005, gravity=(0, 0, 0), ground=False)
        w.body("ram").slide("x", axis="x").sphere(.1, mass=1)
        w.motor("x", force=100)
        w.body("target", at=(3, .02, 0), free=True).sphere(.1, mass=1)
        s = bb.Sim(w, count, 1)
        for _ in range(stroke):
            s.step(np.ones((count, 1)))
        states = []
        for _ in range(120 // substeps):
            s.step(np.zeros((count, 1)), substeps)
            states.append(np.concatenate([s.read("q"), s.read("v")], 1))
        return np.array(states)
    for stroke in (36, 41, 44, 47, 52):
        one, five = run(1, stroke), run(5, stroke)
        assert np.array_equal(one[:, 0], five[:, 3]) and np.array_equal(one[:, 0], five[:, 4]), stroke
        # They share the speed of the ram, 100 m/s^2 for the time of the stroke.
        assert one[-1, 0, 8] + one[-1, 0, 9] == pytest.approx(stroke * .5, rel=1e-6), stroke
        assert one[-1, 0, 9] > .4 * stroke * .5


def tower(sleep=True, **options):
    w = bb.World(dt=.004, sleep=sleep, **options)
    w.body("table", at=(0, 0, .5)).box((1, 1, .1))
    for i in range(3):
        w.body(f"b{i}", at=(0, 0, .65 + .2 * i), free=True).box((.2, .2, .2), mass=1)
    w.body("ball", at=(-3, 0, .1), free=True).sphere(.1, mass=2)
    w.body("far", at=(3, 0, .1), free=True).sphere(.1, mass=1)
    return w


def asleep(count=4, world=None):
    s = bb.Sim(world or tower(), count, 1)
    for _ in range(300):
        s.step()
    q = s.read("q")
    assert not s.read("v").any()
    return s, q


@pytest.mark.parametrize("count", [1, 4])
def test_bodies_that_lie_still_fall_asleep_and_do_not_move(count):
    s, q = asleep(count)
    weight = s.read("contact")
    assert abs(weight[0, s.bodies["table"], 2]) == pytest.approx(3 * 9.81, rel=1e-6)
    for _ in range(100):
        s.step()
    assert np.array_equal(s.read("q"), q) and not s.read("v").any()
    assert np.array_equal(s.read("contact"), weight)
    # Without the option they never stop to the bit, and nothing is left out.
    s = bb.Sim(tower(False), count, 1)
    for _ in range(300):
        s.step()
    assert s.read("v").any()
    assert np.abs(s.read("q") - q).max() < 1e-6


@pytest.mark.parametrize("count", [1, 4])
def test_sleepers_wake_when_something_changes(count):
    everyone = np.ones(count, bool)
    # A force on the lowest box: those on it go along, a ball far away sleeps on.
    s, q = asleep(count)
    push = np.zeros((count, s.nb, 6))
    push[:, s.bodies["b0"], 0] = 30
    s.push(push)
    s.step()
    v = s.read("v")
    assert all(v[:, s.v_of[b]].any(1).all() for b in ("b0", "b1", "b2")) and not v[:, s.v_of["ball"]].any()
    for _ in range(99):
        s.step()
    x = s.read("position")
    assert (x[:, s.bodies["b0"], 0] > .05).all() and (np.abs(x[:, s.bodies["b2"]] - [0, 0, 1.05]).max(1) > .01).all()
    assert np.array_equal(s.read("q")[:, s.q_of["far"]], q[:, s.q_of["far"]])
    # Their table is taken away.
    s, q = asleep(count)
    s.place(everyone, "table", np.tile([5., 5, .5, 1, 0, 0, 0], (count, 1)))
    for _ in range(150):
        s.step()
    assert (s.read("position")[:, s.bodies["b2"], 2] < .7).all()
    # Their table starts to move.
    s, q = asleep(count)
    move = np.zeros((count, s.nb, 6))
    move[:, s.bodies["table"], 0] = .5
    s.move(move)
    for _ in range(100):
        s.step()
    assert s.read("position")[:, s.bodies["b0"], 0] == pytest.approx(.2, abs=.01)
    # One world is written: the others sleep on.
    if count > 1:
        s, q = asleep(count)
        new = q.copy()
        new[1, 2] += .5
        s.write(np.arange(count) == 1, new, np.zeros((count, s.nv)))
        for _ in range(20):
            s.step()
        assert np.array_equal(s.read("q")[[0, 2, 3]], q[[0, 2, 3]]) and s.read("v")[1].any()
    # A force too small to move anything wakes them without a jolt.
    s, q = asleep(count)
    push = np.zeros((count, s.nb, 6))
    push[:, s.bodies["b2"], 2] = -1e-3
    s.push(push)
    fastest = 0
    for _ in range(50):
        s.step()
        v = s.read("v")
        assert all(v[:, s.v_of[b]].any(1).all() for b in ("b0", "b1", "b2"))  # The boxes below are awake too.
        fastest = max(fastest, np.abs(v).max())
    assert fastest < 1e-6


@pytest.mark.parametrize("count", [1, 4])
def test_a_ball_wakes_the_tower_that_it_hits(count):
    def run(sleep):
        w = bb.World(dt=.004, sleep=sleep)
        for i in range(3):
            w.body(f"b{i}", at=(0, 0, .1 + .2 * i), free=True).box((.2, .2, .2), mass=1)
        w.body("ball", at=(-6, 0, .1), free=True).sphere(.1, mass=2)
        s = bb.Sim(w, count, 1)
        q, v = s.read("q"), s.read("v")
        v[:, s.v_of["ball"]] = [3, 0, 0, 0, 30, 0]  # It rolls.
        s.write(np.ones(count, bool), q, v)
        for _ in range(350):
            s.step()
        still = s.read("v")[:, :18].copy()
        for _ in range(400):
            s.step()
        return still, s.read("position")
    still, x = run(True)
    awake, y = run(False)
    assert not still.any() and awake.any()  # The tower slept when the ball was on its way.
    # It pushes the lowest box away, as without sleep, and the boxes on it go along.
    for at in (x, y):
        assert (at[:, 1, 0] > .05).all() and (at[:, 3, 0] > .05).all()
    assert np.abs(x - y).max() < .05


@pytest.mark.parametrize("substeps", [1, 4])
@pytest.mark.parametrize("neighbor", [True, False])
def test_a_fast_ball_wakes_the_sleeper_that_it_reaches_within_a_step(substeps, neighbor):
    # At 20 m/s the ball comes from further away than contacts are looked for, so it is found late in the step.
    def run(count, sleep):
        w = bb.World(dt=.005, gravity=(0, 0, 0), ground=False, sleep=sleep)
        w.body("target", at=(0, 0, 0), free=True).sphere(.1, mass=1)
        # Without a neighbor the target never needed the solver before it is hit.
        w.body("behind", at=(.2005, 0, 0) if neighbor else (0, 3, 0), free=True).sphere(.1, mass=1)
        w.body("ball", at=(-5, 0, 0), free=True).sphere(.1, mass=1)
        s = bb.Sim(w, count, 1)
        for _ in range(200):
            s.step()
        # A force sends the ball, as writing its speed would wake everyone.
        push = np.zeros((count, s.nb, 6))
        push[:, s.bodies["ball"], 0] = 20 / .05
        s.push(push)
        s.step(substeps=10)
        s.push(0 * push)
        assert not s.read("v")[:, :12].any()  # Nothing acts on the others: exactly still, asleep or not.
        states = []
        for _ in range(240 // substeps):
            s.step(substeps=substeps)
            states.append(np.concatenate([s.read("q"), s.read("v")], 1))
        return np.array(states)
    asleep, awake, four = run(1, True), run(1, False), run(5, True)
    # All momentum arrives: the three, or two, balls share 20 kg m/s.
    assert asleep[-1, 0, -18::6] == pytest.approx([20 / 3] * 3 if neighbor else [10, 0, 10], abs=1e-6)
    assert np.abs(asleep - awake).max() < 1e-6
    assert np.array_equal(four[:, 3], asleep[:, 0]) and np.array_equal(four[:, 4], asleep[:, 0])


def test_a_ball_that_falls_on_a_sleeper_does_not_sink_into_it():
    # The sleeper does not fall by the speed that gravity gives it within a step: with long steps that was 4 mm.
    def deepest(sleep, gap):
        w = bb.World(dt=.02, sleep=sleep)
        w.body("low", at=(0, 0, .1), free=True).sphere(.1, mass=1)
        w.body("high", at=(0, 0, .3 + gap), free=True).sphere(.1, mass=1)
        s = bb.Sim(w, 1, 1)
        hold = np.zeros((1, s.nb, 6))
        hold[0, 2, 2] = 9.81  # Held, until the lower one sleeps.
        s.push(hold)
        for _ in range(40):
            s.step()
        assert not s.read("v")[0, :6].any()
        s.push(0 * hold)
        deep = 0
        for _ in range(30):
            s.step()
            x = s.read("position")[0]
            deep = max(deep, .2 - np.linalg.norm(x[2] - x[1]))
        return deep
    for gap in np.linspace(.04, .07, 31):
        assert deepest(True, gap) < deepest(False, gap) + 1e-5, gap


def test_sleep_gives_the_same_bits_alone_and_in_groups():
    def heap(sleep):
        w, r = bb.World(dt=.004, sleep=sleep), np.random.default_rng(3)
        for i in range(8):
            at = (r.uniform(-.15, .15), r.uniform(-.15, .15), .2 + .25 * i)
            w.body(f"b{i}", at=at, free=True).box(tuple(r.uniform(.1, .25, 3)), mass=1)
        return w
    one, four, five = (bb.Sim(heap(True), n, 1) for n in (1, 4, 5))
    slept = False
    for k in range(900):
        for s in (one, four, five):
            s.step()
        for s in (four, five):
            for field in "qv":
                assert np.array_equal(one.read(field)[0], s.read(field)[-1]), k
        slept |= not one.read("v")[0, :6].any()
    assert slept
    plain = bb.Sim(heap(False), 1, 1)
    for k in range(900):
        plain.step()
    assert np.abs(plain.read("q") - one.read("q")).max() < 1e-3


def test_nothing_falls_asleep_in_the_air():
    w = bb.World(dt=.004, sleep=True)
    w.body("up", at=(0, 0, 50), free=True).sphere(.1, mass=1)
    s = bb.Sim(w, 4, 1)
    q, v = s.read("q"), s.read("v")
    v[:, 2] = 9.81
    s.write(np.ones(4, bool), q, v)
    slowest = 1.0
    for _ in range(500):
        s.step()
        slowest = min(slowest, np.abs(s.read("v")[0]).max())
    assert slowest < .02 and s.read("position")[0, 1, 2] == pytest.approx(50 + 9.81 * 2 - 9.81 / 2 * 4, abs=.1)


def test_what_is_moved_out_of_another_body_does_not_fall_asleep_on_the_way():
    def run(sleep):
        w = bb.World(dt=.004, sleep=sleep)
        w.body("pad", at=(0, 0, -1)).box((1, 1, .1))
        w.body("box", at=(0, 0, .1), free=True).box((.2, .2, .2), mass=1)
        s = bb.Sim(w, 4, 1)
        for _ in range(120):  # Still for almost as long as it takes to fall asleep.
            s.step()
        s.place(np.ones(4, bool), "pad", np.tile([0., 0, .07, 1, 0, 0, 0], (4, 1)))  # Now it is inside the pad.
        heights = []
        for _ in range(400):
            s.step()
            heights.append(s.read("position")[0, 2, 2])
        return np.array(heights)
    asleep, awake = run(True), run(False)
    assert awake[-1] == pytest.approx(.22, abs=.002) and np.abs(asleep - awake).max() < 1e-3


@pytest.mark.parametrize("gravity, sleep, count", [(.1, True, 1), (.1, True, 4), (9.81, .05, 1), (9.81, .05, 4)])
def test_what_is_let_go_does_not_fall_asleep_in_the_air(gravity, sleep, count):
    # Held by a force for almost the time that it takes to fall asleep. In its first step of falling it is slow.
    w = bb.World(dt=.005, gravity=(0, 0, -gravity), ground=False, sleep=sleep)
    w.body("ball", at=(0, 0, 1), free=True).sphere(.1, mass=1)
    s = bb.Sim(w, count, 1)
    hold = np.zeros((count, 2, 6))
    hold[:, 1, 2] = gravity
    for held in (99, 100, 300):
        s.write(np.ones(count, bool), s.read("q") * 0 + s.q0, np.zeros((count, s.nv)))
        s.push(hold)
        for _ in range(held):
            s.step()
        assert np.abs(s.read("q") - s.q0).max() < 1e-9 and np.abs(s.read("v")).max() < 1e-9
        s.push(0 * hold)
        for _ in range(200):
            s.step()
        assert s.read("v")[:, 2] == pytest.approx(-gravity, rel=1e-6), held
        assert s.read("position")[:, 1, 2] == pytest.approx(1 - gravity / 2, abs=.01 * gravity), held


def test_nothing_sleeps_that_nothing_holds_up():
    # In gravity so weak that half a second of falling is slower than what counts as still.
    for gravity in (.0009, .0002):
        w = bb.World(dt=.005, gravity=(0, 0, -gravity), ground=False, sleep=True)
        w.body("one", at=(0, 0, 1), free=True).sphere(.1, mass=1)
        w.body("low", at=(1, 0, 1), free=True).box((.2, .2, .2), mass=1)
        w.body("top", at=(1, 0, 1.2), free=True).box((.2, .2, .2), mass=1)  # These two touch, and fall together.
        s = bb.Sim(w, 1, 1)
        for _ in range(2000):
            s.step()
        assert s.read("v")[0, [2, 8, 14]] == pytest.approx(-gravity * 10, rel=1e-6)
    # Without any gravity, what floats at rest may sleep.
    w = bb.World(dt=.005, gravity=(0, 0, 0), ground=False, sleep=True)
    w.body("one", at=(0, 0, 1), free=True).sphere(.1, mass=1)
    s = bb.Sim(w, 1, 1)
    s.write([True], s.read("q"), np.full((1, 6), 1e-5))
    for _ in range(200):
        s.step()
    assert not s.read("v").any()


@pytest.mark.parametrize("count", [1, 4])
def test_a_ball_that_leaves_an_edge_does_not_sleep_in_the_air(count):
    # Long steps and a high speed that still counts as slow: in the step in which it would fall asleep, the ball
    # goes 18 mm, from the top of the box to beyond its edge. It sleeps where the box holds it, or it falls.
    for start in np.linspace(-.12, -.06, 31):
        w = bb.World(dt=.1, ground=False, sleep=.2)
        w.fixed.box((1, 1, 1), at=(-.5, 0, -.5), friction=0)
        w.body("ball", at=(start, 0, .005), free=True).sphere(.005, mass=1, friction=0)
        s = bb.Sim(w, count, 1)
        v = np.zeros((count, 6))
        v[:, 0] = .18
        s.write(np.ones(count, bool), s.read("q"), v)
        for _ in range(60):
            s.step()
        q, v = s.read("q"), s.read("v")
        assert (q == q[0]).all() and (v == v[0]).all()
        if v[0].any():
            assert q[0, 0] > 0 and q[0, 2] < -10, start
        else:
            assert q[0, 0] < 1e-9 and q[0, 2] == pytest.approx(.005, abs=1e-6), start
            assert s.read("contact")[0, 1, 2] == pytest.approx(9.81, rel=1e-6), start


@pytest.mark.parametrize("count", [1, 4])
def test_a_contact_that_holds_nothing_up_puts_nothing_to_sleep(count):
    # Three ways to be slow, to touch something, and still to fall, in weak gravity or with long steps.
    def end(sleep, steps, **options):
        w = bb.World(sleep=sleep, **options) if sleep else bb.World(**options)
        yield w
        s = bb.Sim(w, count, 1)
        for _ in range(steps):
            s.step()
        q, v, f = s.read("position"), s.read("v"), s.read("contact")
        assert (q == q[0]).all() and (v == v[0]).all()
        yield q[0], v[0], f[0]

    def both(sleep, steps, build, **options):
        ends = []
        for sleep in (sleep, False):
            run = end(sleep, steps, **options)
            build(next(run))
            ends.append(next(run))
        return ends

    # Near a ball that rests, within the margin of contacts, but not on it.
    def near(w):
        w.body("low", at=(0, 0, .1), free=True).sphere(.1, mass=1)
        w.body("top", at=(0, 0, .305), free=True).sphere(.1, mass=1)
    (q, v, _), (q0, v0, _) = both(True, 400, near, dt=.005, gravity=(0, 0, -.0005))
    assert v[8] == pytest.approx(-.001, rel=1e-6) and q[2, 2] == pytest.approx(q0[2, 2], abs=1e-9)

    # Braked by the ground before it touches: it lands and carries its weight, not what braked it.
    def drop(height):
        return lambda w: w.body("one", at=(0, 0, height), free=True).sphere(.1, mass=1)
    for sleep, height, weight in ((.2, .117001, .1), (True, .1000851, .0005)):
        (q, v, f), (q0, _, f0) = both(sleep, 40, drop(height), dt=.1, gravity=(0, 0, -weight))
        assert not v.any() and q[1, 2] == pytest.approx(q0[1, 2], abs=1e-9)
        assert f[1, 2] == pytest.approx(weight, rel=1e-6) and f0[1, 2] == pytest.approx(weight, rel=1e-6)

    # Pressed against a smooth wall, and falling along it.
    def wall(w):
        w.fixed.box((1, 1, 10), at=(-.5, 0, 0), friction=0)
        w.body("ball", at=(.1, 0, 1), free=True).sphere(.1, mass=1, friction=0)
    (q, v, _), (q0, v0, _) = both(True, 400, wall, dt=.005, gravity=(-.0005, 0, -.0005), ground=False)
    assert v[2] == pytest.approx(-.001, rel=1e-6) and q[1, 2] == pytest.approx(q0[1, 2], abs=1e-9)


@pytest.mark.parametrize("count", [1, 4])
def test_a_ball_that_the_ground_brakes_across_a_gap_does_not_sleep_above_it(count):
    # It has been slow on a ledge for long enough. In the step in which it has left the ledge, the ground 1 mm
    # below brakes it, by less than what counts as gaining speed. It lands before it sleeps.
    def end(sleep):
        w = bb.World(dt=.1, sleep=sleep, ground_friction=0) if sleep else bb.World(dt=.1, ground_friction=0)
        w.fixed.box((1, 1, 1), at=(-.5, 0, -.499), friction=0)
        w.body("ball", at=(-.075, 0, .006), free=True).sphere(.005, mass=1, friction=0)
        s = bb.Sim(w, count, 1)
        v = s.read("v")
        v[:, 0] = .18
        s.write(np.ones(count, bool), s.read("q"), v)
        s.step(substeps=101)
        q = s.read("q")
        assert (q == q[0]).all()
        return q[0, 2], s.read("v")[0], s.read("contact")[0, 1, 2]
    (z, v, force), (z0, _, _) = end(.25), end(False)
    assert not v.any() and z == pytest.approx(z0, abs=1e-9) and z < .0051
    assert force == pytest.approx(9.81, rel=.011)  # What it sleeps with may be off by the hundredth that counts as calm.


def test_without_waiting_time_nothing_sleeps_above_the_ground(monkeypatch):
    # Only C and Rust can ask for no waiting time. Dropped from where the second step brakes it to the speed it had.
    import bourbon.world as world
    real = world.lib.rl_model_sleep
    monkeypatch.setattr(world.lib, "rl_model_sleep", lambda model, speed, _: real(model, speed, 0.))
    w = bb.World(dt=.02, sleep=.25)
    w.body("ball", at=(0, 0, .1 + 2.001 * 9.81 * .02**2), free=True).sphere(.1, mass=1)
    s = bb.Sim(w, 1, 1)
    s.step(substeps=30)
    assert not s.read("v").any() and s.read("q")[0, 2] - .1 < 1e-5
    assert s.read("contact")[0, 1, 2] == pytest.approx(9.81, rel=.011)
    # What is slow sleeps in its second step.
    w = bb.World(dt=.02, gravity=(0, 0, 0), ground=False, sleep=.25)
    w.body("ball", at=(0, 0, 1), free=True).sphere(.1, mass=1)
    s = bb.Sim(w, 1, 1)
    v = s.read("v")
    v[0, 0] = .0005
    s.write([True], s.read("q"), v)
    s.step()
    assert s.read("v")[0, 0] == .0005
    s.step()
    assert not s.read("v").any()


def test_robots_do_not_sleep():
    # Nothing tells a sleeper that a motor pulls, so what has joints stays awake, and what lies on it as well.
    w = bb.World(dt=.004, sleep=True)
    w.body("arm", at=(0, 0, .5)).hinge("pivot", "y").box((1, .3, .04), mass=1)
    w.servo("pivot", stiffness=200, damping=20, force=100)
    w.body("load", at=(.3, 0, .57), free=True).box((.1, .1, .1), mass=.2)
    box = w.body("box", at=(2, 0, .1), free=True).box((.2, .2, .2), mass=1)
    box.body("lid", at=(0, 0, .13)).hinge("lid", "y", limits=(-1, 0)).box((.2, .2, .05), mass=.2)
    w.motor("lid", 5)
    s = bb.Sim(w, 4, 1)
    for _ in range(500):
        s.step()
    q = s.read("q")
    assert np.abs(s.read("v")).max() < 1e-3
    for _ in range(100):
        s.step(np.tile([.4, -1.0], (4, 1)))
    now = s.read("q")
    assert (now[:, s.q_of["pivot"]] > .2).all() and (now[:, s.q_of["lid"]] < -.5).all()
    assert (np.abs(now[:, s.q_of["load"]] - q[:, s.q_of["load"]]).max(1) > .01).all()


def test_sleep_takes_true_false_or_a_speed():
    for wrong in (-1, 0.0, "yes", None, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="sleep must be"):
            bb.World(sleep=wrong)
    with pytest.raises(ValueError, match="default integrator"):
        bb.World(sleep=True, integrator="rk4")
    w = tower(False)
    w.sleep = "yes"
    with pytest.raises(ValueError, match="sleep must be"):
        bb.Sim(w)
    # What turns sleeps as little as what flies, also without any shape.
    w = bb.World(dt=.005, gravity=(0, 0, 0), ground=False, sleep=True)
    w.body("top", free=True).inertial(1.0, (0, 0, 0), (.1, .1, .1, 0, 0, 0))
    w.body("off", at=(3, 0, 0), free=True).sphere(.01, at=(1, 0, 0), mass=1)
    s = bb.Sim(w, 1, 1)
    q, v = s.read("q"), s.read("v")
    v[0, 5], v[0, 11] = 100, 5e-3  # The ball of the second one goes around at 5 mm/s, far from its origin.
    s.write([True], q, v)
    for _ in range(300):
        s.step()
    assert s.read("v")[0, 5] == pytest.approx(100) and s.read("v")[0, 11] == pytest.approx(5e-3)
    v[0, 11] = 5e-4  # At 0.5 mm/s it is still.
    s.write([True], q, v)
    for _ in range(300):
        s.step()
    assert s.read("v")[0, 5] == pytest.approx(100) and not s.read("v")[0, 6:].any()
    # A higher speed puts to sleep what rolls slowly.
    def rolling(sleep):
        w = bb.World(dt=.004, sleep=sleep)
        w.body("ball", at=(0, 0, .1), free=True).sphere(.1, mass=1)
        s = bb.Sim(w, 1, 1)
        q, v = s.read("q"), s.read("v")
        v[0, [0, 4]] = .02, .2
        s.write([True], q, v)
        for _ in range(300):
            s.step()
        return s.read("v")[0]
    assert rolling(True)[0] == pytest.approx(.02, rel=.01) and not rolling(.05).any()


def test_nothing_sleeps_at_once_after_a_base_has_moved():
    w = bb.World(dt=.004, sleep=True)
    w.body("pad", at=(3, 0, .3)).box((1, 1, .1))
    w.body("box", at=(0, 0, .1), free=True).box((.2, .2, .2), mass=1)
    s = bb.Sim(w, 4, 1)
    for _ in range(120):  # Almost long enough to fall asleep.
        s.step()
    move = np.zeros((4, s.nb, 6))
    move[:, 1, 0] = .1
    s.move(move)
    push = np.zeros((4, s.nb, 6))
    push[:, 2, 0] = 20
    s.push(push)
    for _ in range(50):
        s.step()
    s.push(0 * push)
    for _ in range(200):  # The box has come to rest again when the pad stops.
        s.step()
    assert np.abs(s.read("v")).max() < 1e-3 and s.read("position")[0, 2, 0] > .2
    s.move(0 * move)
    asleep = []
    for _ in range(140):
        s.step()
        asleep.append(not s.read("v").any())
    assert 120 <= asleep.index(True) <= 130
