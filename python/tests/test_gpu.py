"""The graphics chip must do what the processor does, within single precision."""
import os

import numpy as np
import pytest

import bourbon as bb

try:
    _w = bb.World(ground=False)
    _w.body("a", free=True).sphere(.1, mass=1)
    bb.Sim(_w, 1, device="gpu")
except bb.Error as e:
    # CI asks for these tests, and a program that the driver refuses is our mistake: do not skip them then.
    if os.environ.get("BOURBON_GPU_SOFTWARE") or "refused the program" in str(e):
        raise
    pytest.skip(f"no usable GPU: {e}", allow_module_level=True)

COPIES = 70  # More than one group of 64.


def both(world, copies=COPIES):
    return bb.Sim(world, copies), bb.Sim(world, copies, device="gpu")


def compare(world, seconds=.5, near=1e-3, start=None, ctrl=None, prepare=None, fields=("q", "v")):
    """Run a world on both, from slightly different starts, and compare every copy."""
    sims = both(world)
    rng = np.random.default_rng(0)
    q = np.tile(sims[0].q0, (COPIES, 1))
    v = rng.uniform(-.3, .3, (COPIES, sims[0].nv))
    if start:
        start(q, v, rng)
    ctrl = rng.uniform(-1, 1, (COPIES, sims[0].nu)) if ctrl is None else ctrl
    for s in sims:
        s.write(np.ones(COPIES, bool), q, v)
        if prepare:
            prepare(s)
    for _ in range(round(seconds / world.dt / 5)):
        for s in sims:
            s.step(ctrl, 5)
    for f in fields:
        a, b = (s.read(f) for s in sims)
        # Contacts amplify rounding, so a few copies may take another turn.
        error = np.abs(a - b).reshape(COPIES, -1).max(1)
        assert np.isfinite(b).all()
        assert np.median(error) < near and np.quantile(error, .8) < 10 * near, (f, np.sort(error)[::10])
    return sims


def arm():
    w = bb.World(dt=.002, ground=False)
    b = w.body("base", at=(3, 1, .5)).box((.1, .1, .1), mass=1)
    for i, axis in enumerate("zyxy"):
        b = b.body(f"l{i}", at=(0, 0, .2)).hinge(f"j{i}", axis, damping=.05).capsule((0, 0, 0), (0, .02, .2), .02, mass=.5)
        if i % 2:
            w.servo(f"j{i}", stiffness=20, force=10)
        else:
            w.motor(f"j{i}", 1)
    b.body("rail", at=(0, 0, .2)).slide("s", "x", (-.1, .1)).sphere(.03, mass=.2)
    return w


def test_free_motion_agrees():
    s = compare(arm(), near=3e-4, fields=("q", "v", "position", "quaternion", "linear", "angular"))
    assert s[1].device == "gpu"


@pytest.mark.parametrize("floating", [False, True])
def test_fast_chains_keep_their_energy(floating):
    # What a chain's own motion does to it changes within a step. Taken from the start only, energy grows until numbers end.
    w = bb.World(dt=.01, gravity=(0, 0, 0), ground=False)
    b = w.body("a", at=(0, 0, 1), free=True) if floating else w.body("a", at=(0, 0, 1)).hinge("j", "y")
    for i, axis in enumerate("xy"):
        b.capsule((0, 0, 0), (0, 0, -.3), .03, mass=1)
        b = b.body(f"l{i}", at=(0, 0, -.3)).hinge(f"j{i}", axis)
    b.capsule((0, 0, 0), (0, 0, -.3), .03, mass=1)
    sims = both(w)
    q, v = sims[0].read("q"), np.random.default_rng(0).normal(0, 30, sims[0].read("v").shape)
    for s in sims:
        s.write(np.ones(COPIES, bool), q, v)
        s.step(substeps=50)
    a, b = (s.read("v") for s in sims)
    assert np.isfinite(b).all() and np.abs(b).max() < 1e3
    assert np.median(np.abs(a - b).max(1)) < .02


def three_rods(world, stiffness=0, free=False):
    """Rods that swing freely about crossed axes, hung from a world or a body, and never touch anything."""
    b = world.body("a", at=(0, 0, 1), free=True) if free else world.body("a", at=(.5, 0, 0)).hinge("j", "y", stiffness=stiffness)
    for i, axis in enumerate("xy"):
        b.capsule((0, 0, 0), (0, 0, -.3), .03, mass=1, collide=False)
        b = b.body(f"l{i}", at=(0, 0, -.3)).hinge(f"j{i}", axis, stiffness=stiffness)
    b.capsule((0, 0, 0), (0, 0, -.3), .03, mass=1, collide=False)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("stiffness, free", [(0, False), (0, True), (3e3, False)])
def test_a_base_that_moves_elsewhere_changes_nothing(device, stiffness, free):
    # One moving base used to switch off, for all chains of a world, what keeps their energy.
    out = []
    for base in (False, True):
        w = bb.World(dt=.004, gravity=(0, 0, 0), ground=False)
        three_rods(w, stiffness, free)
        if base:
            w.body("base", at=(100, 0, 0)).box((1, 1, .1), mass=1)
        s = bb.Sim(w, 64, device=device)
        s.write(np.ones(64, bool), np.tile(s.q0, (64, 1)), np.random.default_rng(0).normal(0, 20, (64, s.nv)))
        if base:
            move = np.zeros((64, s.nb, 6))
            move[:, s.bodies["base"], 0] = 1
            s.move(move)
        s.step(substeps=100)
        out.append(s.read("v"))
        if base:
            assert np.allclose(s.read("position")[:, s.bodies["base"], 0], 100.4, atol=1e-3)
    if device == "cpu":
        assert np.array_equal(*out)
    assert np.isfinite(out[1]).all() and np.median(np.abs(out[0] - out[1]).max(1)) < .05


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_chains_on_a_base_swing_as_seen_from_it(device):
    w = bb.World(dt=.004, gravity=(0, 0, 0), ground=False)
    three_rods(w.body("base", at=(0, 0, 2)).box((2, 2, .2), mass=1, collide=False))
    glides, stands, turns = (bb.Sim(w, 64, device=device) for _ in range(3))
    every, v = np.ones(64, bool), np.random.default_rng(0).normal(0, 20, (64, 3))
    for s, way in ((glides, (3, 1, 2, 0, 0, 0)), (turns, (0, 0, 0, 0, 0, 1))):
        s.write(every, np.zeros((64, 3)), v)
        move = np.zeros((64, s.nb, 6))
        move[:, s.bodies["base"]] = way
        s.move(move)
        s.step()  # The base starts, and takes the chain along.
    stands.write(every, glides.read("q"), glides.read("v"))
    for s in (glides, stands, turns):
        s.step(substeps=25)
    # On a base that glides evenly nothing is different.
    near = 1e-6 if device == "cpu" else 1e-2
    assert np.median(np.abs(glides.read("v") - stands.read("v")).max(1)) < near
    for s in (glides, turns):
        s.step(substeps=1000)
        assert np.isfinite(s.read("v")).all() and np.abs(s.read("v")).max() < 1e3


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_robots_bounce_as_high_next_to_a_base_that_moves(device):
    w = bb.World(dt=.01)
    b = w.body("a", at=(0, 0, 1), free=True).sphere(.1, mass=1, bounce=.5)
    b.body("t", at=(0, 0, .3)).hinge("j", axis="y", damping=.1, stiffness=100).sphere(.05, mass=.1)
    w.body("base", at=(5, 0, 1)).box((1, 1, .1), mass=1)
    s = bb.Sim(w, 64, device=device)
    q, move = np.tile(s.q0, (64, 1)), np.zeros((64, s.nb, 6))
    q[:, 2], move[:, s.bodies["base"], 1] = np.linspace(1, 1.05, 64), .5
    s.write(np.ones(64, bool), q, np.zeros((64, s.nv)))
    s.move(move)
    top, up = np.zeros(64), np.zeros(64, bool)
    for _ in range(85):
        s.step()
        up |= s.read("v")[:, 2] > 0
        top = np.where(up, np.maximum(top, s.read("position")[:, 1, 2]), 0)
    assert np.abs((top - .1) / (q[:, 2] - .1) - .25).max() < .005


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("case", ["other-moves", "starts", "stops"])
def test_what_hangs_on_a_base_does_not_sink_into_the_ground(device, case):
    # At 4 m/s it goes 40 mm in a step, and starts 20 mm above the ground.
    w = bb.World(dt=.01, gravity=(0, 0, 0))
    a = w.body("a", at=(0, 0, 1)).box((.2, .2, .1), mass=1, collide=False)
    a.body("s", at=(0, 0, 0)).slide("z", axis="z").sphere(.05, mass=1, bounce=.8)
    w.body("b", at=(50, 0, 1)).box((1, 1, .1), mass=1)
    s = bb.Sim(w, 1, device=device)

    def move(body, speed):
        x = np.zeros((1, s.nb, 6))
        x[0, s.bodies[body], 2] = speed
        s.move(x)
    s.write([True], [[-.93 if case != "stops" else -.89]], [[-4]])
    if case == "other-moves":
        move("b", 1)
    else:
        move("a", 4)
    if case == "stops":
        s.step()
        assert abs(s.read("linear")[0, s.bodies["s"], 2] + 4) < 1e-4
        move("a", 0)
    s.step()
    height, speed = s.read("position")[0, s.bodies["s"], 2], s.read("linear")[0, s.bodies["s"], 2]
    assert height > .049 and abs(speed - 3.2) < 1e-3, (height, speed)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_a_robot_that_is_hit_does_not_slow_down_another(device):
    # The energy that chains may have after a hit was once counted for all robots of a world together.
    out = []
    for high in (5, 0):
        w = bb.World(dt=.01)
        for name, x, z in (("a", 0, .8 + high), ("b", 20, .8)):
            b = w.body(name, at=(x, 0, z)).hinge(f"{name}h", axis="y")
            for i in range(3):
                if i:
                    b = b.body(f"{name}{i}", at=(.3, 0, 0)).hinge(f"{name}j{i}", axis="y")
                b.capsule((0, 0, 0), (.3, 0, 0), radius=.02, mass=1 / 3**i, bounce=.5, friction=0, collide=name == "a")
        s, r = bb.Sim(w, 256, device=device), np.random.default_rng(0)
        q, v = r.normal(0, .5, (256, 6)), np.c_[r.normal(0, 30, (256, 3)), r.normal(0, 3, (256, 3))]
        s.write(np.ones(256, bool), q, v)
        s.step(substeps=30)
        out.append(s.read("v")[:, 3:])
    # It was 1 rad/s in the median and up to 30 on the graphics chip. What is left: next to a fast chain all are followed more closely.
    off = np.abs(out[0] - out[1]).max(1)
    assert np.median(off) < .01 and off.max() < 1, (np.median(off), off.max())


@pytest.mark.parametrize("stiffness", [0, 1000])
def test_floating_chains_keep_their_momentum(stiffness):
    # The same speeds of joints have another momentum in another pose.
    mass = np.array([0, 1, .3, .6, .2])
    w = bb.World(dt=.004, gravity=(0, 0, 0), ground=False)
    b = w.body("a", at=(0, 0, 0), free=True).sphere(.05, mass=1)
    for i, axis in enumerate("yzx"):
        b = b.body(f"a{i}", at=(.3, 0, .05)).hinge(f"j{i}", axis, stiffness=stiffness).sphere(.05, mass=mass[i + 2])
    sims = both(w)
    for speed in (5, 30, 100):
        v = np.random.default_rng(1).normal(0, speed, (COPIES, sims[0].nv))
        v[:, :3] /= 20
        for sim, near in zip(sims, (1e-9, 1e-4)):
            sim.write(np.ones(COPIES, bool), np.tile(sim.q0, (COPIES, 1)), v)
            q, before = sim.read("q"), np.einsum("b,nbx->nx", mass, sim.read("linear"))
            size = np.linalg.norm(sim.read("linear"), axis=2) @ mass
            sim.step(substeps=250)
            off = np.linalg.norm(np.einsum("b,nbx->nx", mass, sim.read("linear")) - before, axis=1) / size
            assert off.max() < near, (speed, off.max())
            assert np.abs(sim.read("q") - q).max(1).min() > .01


@pytest.mark.parametrize("prop", ['armature="1"', 'damping="10"'])
def test_what_joints_add_to_a_free_body_is_no_momentum(prop):
    w = bb.load_mjcf(f"""<mujoco><option gravity="0 0 0" timestep=".01"/><worldbody><body name="a" pos="0 1 0">
        <joint type="free" {prop}/><geom size=".1" mass="1"/>
        <body name="c" pos=".4 0 0"><joint/><geom size=".1" mass="1"/></body></body></worldbody></mujoco>""")
    for device in ("cpu", "gpu"):
        s = bb.Sim(w, 2, device=device)
        s.write([1, 1], [s.q0] * 2, [[1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 5]])  # The child spins about its own center.
        s.step(substeps=20)
        still, spins = s.read("v")[:, 0]
        assert abs(still - spins) < 1e-5 and abs(still - (1 if "armature" in prop else (1 / 1.05) ** 20)) < 1e-5, (device, still, spins)


def test_a_torque_that_stops_a_chain_gives_it_no_momentum():
    # It acted in the pose at the start of the step, where the body still turned.
    w = bb.World(dt=1 / 128, gravity=(0, 0, 0), ground=False)
    a = w.body("a", free=True).inertial(1, (1, 0, 0), (1, 1, 1, 0, 0, 0))
    a.body("c", at=(1, 0, 0)).hinge("h", axis="x").inertial(1, (0, 0, 0), (1, 1, 1, 0, 0, 0))
    for sim in both(w, 1):
        sim.write([1], [sim.q0], [[0, -1, 0, 0, 0, 1, 0]])
        push = np.zeros((1, 3, 6))
        push[0, 1, 5] = -256
        sim.push(push)
        sim.step()
        assert np.abs(sim.read("v")).max() < 1e-6


def test_moving_apart_turns_no_chain_far():
    w = bb.World(dt=.005, gravity=(0, 0, 0))
    a = w.body("a", free=True).sphere(.01, 1, collide=False).sphere(.05, 0, at=(.005, .005, 0))
    a.body("c").hinge("h", armature=1)
    for sim in both(w, 1):
        sim.step()
        assert .09 < 2 * np.arccos(sim.read("q")[0, 3]) < .1001


def test_copies_with_fast_chains_finish_their_step():
    # Such copies stop in the middle of a step and another program goes on with them. Forces, sums, and contacts must not notice.
    w = bb.World(dt=.004)
    a = w.body("a", at=(0, 0, .8), free=True).capsule((0, 0, 0), (0, 0, -.3), .05, mass=1)
    b = a.body("b", at=(0, 0, -.3)).hinge("j", "x").capsule((0, 0, 0), (0, 0, -.3), .05, mass=1)
    w.motor("j", 1)
    c, g = both(w)
    ctrl = np.random.default_rng(1).uniform(-1, 1, (COPIES, 1))
    q, v = np.tile(c.q0, (COPIES, 1)), np.random.default_rng(0).normal(0, 1, (COPIES, c.nv))
    v[COPIES // 2:, 3:] *= 30
    ends = []
    for sim, parts in ((c, [30]), (g, [30]), (g, [7, 1, 1, 21])):  # The third time that program is there already.
        sim.write(np.ones(COPIES, bool), q, v)
        for k in parts:
            sim.step(ctrl, k)
        ends.append((sim.read("q"), sim.read("v"), sim.read("contact")))
    (q0, v0, _), (q1, v1, _), (q2, v2, _) = ends
    assert np.median(np.abs(q1 - q0).max(1)) < 1e-3 and np.quantile(np.abs(q1 - q0).max(1), .8) < 1e-2
    assert np.median(np.abs(v2 - v1).max(1)) < 1e-3 and np.quantile(np.abs(q2 - q1).max(1), .8) < 1e-2


def test_free_bodies_tumble_the_same():
    w = bb.World(dt=.004, gravity=(0, 0, 0), ground=False)
    w.body("plank", at=(0, 0, 0), free=True).box((.05, .1, .4), mass=1)
    w.body("hammer", at=(5, 0, 0), free=True).box((.05, .1, .4), mass=1, at=(.2, 0, .1), rotation=bb.euler(.3, .5, 0))
    sims = [bb.Sim(w, 4, device=d) for d in ("cpu", "gpu")]
    for s in sims:
        v = s.read("v")
        v[:, 3:6] = v[:, 9:12] = (3, 2, 5)
        s.write(np.ones(4, bool), s.read("q"), v)
        s.step(substeps=500)
    for field in ("q", "v"):
        a, b = (s.read(field) for s in sims)
        assert np.abs(a - b).max() < 1e-3


def test_bounces_rise_as_high_as_they_should():
    for dt in (.004, .01):
        w = bb.World(dt=dt)
        w.body("b", at=(0, 0, 1.05), free=True).sphere(.05, mass=1, bounce=.5)
        for s in both(w):
            q = np.tile(s.q0, (COPIES, 1))
            q[:, 2] += np.linspace(0, .05, COPIES)
            s.write(np.ones(COPIES, bool), q, np.zeros((COPIES, 6)))
            top = np.zeros(COPIES)
            for k in range(round(.9 / dt)):
                s.step()
                if k * dt > .5:
                    top = np.maximum(top, s.read("q")[:, 2] - .05)
            assert np.abs(top / (q[:, 2] - .05) - .25).max() < 2e-3


def test_hits_of_turning_bodies_keep_momentum():
    # A plate that turns falls on the ground with one corner. From there it turns by itself with its new momentum.
    w = bb.World(dt=.004, gravity=(0, 0, 0), solver_iterations=2500)  # Solve every impact fully.
    w.body("plate", at=(0, 0, .1), free=True).box((.3, .1, .02), mass=1)
    sims = both(w)
    rng = np.random.default_rng(3)
    q, v = sims[0].read("q"), sims[0].read("v")
    turn = rng.normal(size=(COPIES, 4))
    turn /= np.linalg.norm(turn, axis=1, keepdims=True)
    x, y, z, r = turn[:, 1], turn[:, 2], turn[:, 3], turn[:, 0]
    up = np.stack([2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)], 1)
    q[:, 2] = np.abs(up) @ (.15, .05, .01) + .001
    q[:, 3:7] = turn
    v[:, 2], v[:, 3:6] = -.6, rng.uniform(-6, 6, (COPIES, 3))
    for s in sims:
        s.write(np.ones(COPIES, bool), q, v)
        s.step()
    a, b = (s.read("v") for s in sims)
    assert np.abs(a - v).max() > .5  # They did hit it.
    assert np.abs(a - b).max() < 2e-4


def legged(**options):
    w = bb.World(dt=.004, solver_iterations=2500, **options)  # Solve every impact fully.
    base = w.body("base", at=(0, 0, .43), free=True).box((.4, .2, .1), mass=5)
    for i, (x, y) in enumerate(((.2, .12), (.2, -.12), (-.2, .12), (-.2, -.12))):
        t = base.body(f"t{i}", at=(x, y, 0)).hinge(f"h{i}", "y", (-.6, .6), damping=.2).capsule((0, 0, 0), (0, 0, -.2), .02, mass=.5)
        t.body(f"s{i}", at=(0, 0, -.2)).hinge(f"k{i}", "y", (-1, .2), damping=.2).capsule((0, 0, 0), (0, 0, -.2), .02, mass=.2)
        w.motor(f"h{i}", 8)
        w.motor(f"k{i}", 8)
    return w


def test_legged_robot_with_limits_and_ground_agrees():
    compare(legged(), seconds=.2, near=1e-3, fields=("q",))
    compare(legged(self_collision=True), seconds=.2, near=1e-3, fields=("q",))


STONE = np.random.default_rng(1).normal(size=(40, 3))
STONE *= .1 / np.linalg.norm(STONE, axis=1, keepdims=True)
SHAPES = {
    "sphere": lambda b: b.sphere(.1, mass=1),
    "capsule": lambda b: b.capsule((-.1, 0, 0), (.1, 0, 0), .08, mass=1),
    "box": lambda b: b.box((.3, .2, .16), mass=1),
    "stone": lambda b: b.mesh(STONE, mass=1),
    "can": lambda b: b.cylinder((0, 0, -.1), (0, 0, .1), .09, mass=1),
}


def test_dry_friction_and_springs_agree():
    w = bb.World(dt=.002, gravity=(0, 0, -9.81))
    b = w.body("base", at=(0, 0, .6), free=True).box((.3, .2, .1), mass=3)
    for i, axis in enumerate("xyzy"):
        b = b.body(f"l{i}", at=(0, 0, .12)).hinge(f"j{i}", axis, friction=.02 * i, stiffness=2, rest=.3, damping=.01,
                                                  limits=(-.5, .5) if i == 2 else None)
        b.capsule((0, 0, 0), (0, .01, .1), .02, mass=.3)
    compare(w, near=2e-3)


def test_loaded_contact_rules_agree():
    text = """<mujoco><option timestep=".002"/><default><geom friction=".5"/></default><worldbody>
      <geom type="plane" size="1 1 1" friction="0.1"/>
      <body pos="0 0 .3"><freejoint/><geom type="box" size=".1 .1 .1"/>
        <body pos="0 0 .25"><joint axis="0 1 0" frictionloss=".1"/><geom type="capsule" size=".04 .1"/>
          <body pos="0 0 .2"><joint axis="1 0 0"/><geom size=".05" friction="2"/></body></body></body>
      <body pos="0 .5 .3"><freejoint/><geom size=".1" conaffinity="0" contype="2"/></body>
    </worldbody></mujoco>"""
    sims = compare(bb.load_mjcf(text), seconds=.6, near=5e-3, fields=("position",))
    assert (sims[1].read("position")[:, -1, 2] < 0).all()  # Its mask lets it fall through the floor.


@pytest.mark.parametrize("low", SHAPES)
@pytest.mark.parametrize("high", SHAPES)
def test_every_pair_of_shapes_collides_the_same(low, high):
    # Many corners share the load of a hull, and the GPU stops sooner. Let both finish, to see
    # whether the contacts are the same.
    w = bb.World(dt=.002, solver_iterations=500 if {low, high} & {"stone", "can"} else 50)
    SHAPES[low](w.body("low", at=(0, 0, .13), free=True))
    SHAPES[high](w.body("high", at=(.02, .01, .38), free=True))

    def turned(q, v, rng):
        q[:, 3:7] = [1, 0, 0, 0] + rng.uniform(-.1, .1, (COPIES, 4))
        q[:, 10:14] = [1, 0, 0, 0] + rng.uniform(-.4, .4, (COPIES, 4))
        q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
        q[:, 10:14] /= np.linalg.norm(q[:, 10:14], axis=1, keepdims=True)
    compare(w, seconds=.2, near=2e-3, start=turned, fields=("q",))


@pytest.mark.parametrize("shape", SHAPES)
def test_terrain_agrees(shape):
    x = np.linspace(-2, 2, 21)
    # As above: the many corners of a hull need more iterations to agree.
    w = bb.World(dt=.002, ground=False, solver_iterations=500 if shape in ("stone", "can") else 50)
    w.terrain(.15 * np.sin(3 * x)[:, None] * np.cos(2 * x), .2)
    SHAPES[shape](w.body("b", at=(0, 0, .35), free=True))

    def spread(q, v, rng):
        q[:, :2] = rng.uniform(-1.5, 1.5, (COPIES, 2))
    compare(w, seconds=.5, near=5e-3, start=spread, fields=("q",))


def test_bodies_inside_each_other_part_without_flying_off():
    w = bb.World(dt=.004)
    for i in range(6):
        w.body(f"b{i}", at=(.01 * i, 0, .08 + .11 * i), free=True).sphere(.08, mass=1)
    for device in ("cpu", "gpu"):
        s = bb.Sim(w, COPIES, device=device)
        fastest = 0
        for _ in range(100):
            s.step(substeps=2)
            fastest = max(fastest, np.abs(s.read("linear")).max())
        p = s.read("position").reshape(COPIES, -1, 3)[:, 1:]
        apart = np.linalg.norm(p[:, :, None] - p[:, None], axis=-1) + np.eye(6)
        assert apart.min() > .158 and p[..., 2].min() > .078, device
        assert fastest < 3, device  # Falling from the top gives 3.3.


def test_dry_friction_does_not_keep_a_joint_out_of_its_range():
    w = bb.World(dt=.004, gravity=(0, 0, 0))
    b = w.body("b", at=(0, 0, 1))
    b.sphere(.1, mass=1)
    b.slide("j", axis="x", limits=(0, 1), friction=1000)
    for device in ("cpu", "gpu"):
        s = bb.Sim(w, 2, device=device)
        s.write(np.ones(2, bool), np.array([[-.021], [1.021]]), np.zeros((2, 1)))
        s.step()
        assert np.allclose(s.read("q")[:, 0], [-.017, 1.017], atol=1e-5), device
        s.step(substeps=100)
        assert np.allclose(s.read("q")[:, 0], [-.0005, 1.0005], atol=5e-5), device


def test_a_tower_stands_and_presses_with_its_weight():
    w = bb.World(dt=.004)
    for i in range(5):
        w.body(f"b{i}", at=(0, 0, .1 + .2 * i), free=True).box((.2, .2, .2), mass=1)
    s = bb.Sim(w, COPIES, device="gpu")
    for _ in range(100):
        s.step(substeps=5)
    assert np.abs(s.read("position")[:, 1:, 2] - (.1 + .2 * np.arange(5))).max() < 2e-3
    force = s.read("contact")
    assert np.allclose(force[:, 0, 2], -5 * 9.81, rtol=.02)
    assert np.allclose(force[:, 1:, 2], 9.81, atol=.5)


def test_far_away_is_as_good_as_near():
    w = bb.World(dt=.002)
    w.body("b", at=(2000, -3000, .1), free=True).box((.2, .2, .2), mass=1)
    s = bb.Sim(w, 2, device="gpu")
    s.step(substeps=1000)
    assert np.abs(s.read("q")[0] - s.q0).max() < 2e-3


def test_pushes_agree():
    push = np.zeros((COPIES, 3, 6))
    w = bb.World(dt=.002)
    w.body("a", at=(0, 0, .1), free=True).box((.2, .2, .2), mass=1)
    w.body("b", at=(1, 0, .5), free=True).sphere(.1, mass=2)
    push[:, 1, 0], push[:, 2, 2], push[:, 2, 3:] = 12, 25, (.02, .01, -.03)
    compare(w, near=2e-3, prepare=lambda s: s.push(push))


def test_moving_and_placed_platforms_agree():
    w = bb.World(dt=.002)
    w.body("lift", at=(0, 0, .2)).box((.6, .6, .1), mass=1)
    w.body("load", at=(0, 0, .36), free=True).box((.2, .2, .2), mass=1)
    pose = np.tile([.1, 0, .2, 1, 0, 0, 0], (COPIES, 1))
    speed = np.zeros((COPIES, 3, 6))
    speed[:, 1] = (.2, 0, .3, 0, 0, .5)

    def prepare(s):
        s.place(np.ones(COPIES, bool), "lift", pose)
        s.move(speed)
    cpu, gpu = compare(w, near=2e-3, prepare=prepare, fields=("q", "position", "quaternion", "linear"))
    assert np.allclose(gpu.read("position")[:, 1], [.2, 0, .35], atol=1e-3)
    assert np.allclose(gpu.read("position")[:, 2, 2], .5, atol=5e-3)  # Carried up.
    gpu.write(np.arange(COPIES) == 0, np.tile(gpu.q0, (COPIES, 1)), np.zeros((COPIES, gpu.nv)))
    at = gpu.read("position")[:, 1]
    assert np.allclose(at[0], [0, 0, .2]) and np.allclose(at[1], [.2, 0, .35], atol=1e-3)


def test_crowded_worlds_get_room_for_more_contacts():
    w = bb.World(dt=.004)
    w.body("table", at=(0, 0, .5), free=True).box((1, 1, .1), mass=5)
    for i in range(4):  # A single body with many shapes: more contacts than first planned.
        w.bodies[-1].box((.1, .1, .4), mass=1, at=(.4 * (-1) ** i, .4 * (-1) ** (i // 2), -.25))
    s = bb.Sim(w, 3, device="gpu")
    for _ in range(200):
        s.step(substeps=5)
        s.read("q")
    assert abs(s.read("contact")[0, 1, 2] - 9 * 9.81) < 2


def test_tasks_train_and_record_on_the_gpu(tmp_path):
    w = bb.World(dt=.01)
    w.body("floor", at=(0, 0, .5)).box((4, 1, .1), mass=1)
    ball = w.body("ball", at=(0, 0, .7), free=True).sphere(.1, mass=1)
    assert ball

    @bb.task(w, seconds=1)
    class Hold:
        choices = {"push": ["left", "no", "right"]}

        def reset(self, s, rng):
            s.place("floor", position=[0, 0, .5])
            s.place("ball", position=(0, 0, .7), velocity=rng.normal(size=(s.n, 3)) * [1, 0, 0])

        def control(self, s):
            s.push("ball", force=(s.action - 1) * [5, 0, 0])

        def observe(self, s):
            return [s.body("ball").position, s.body("ball").velocity]

        def reward(self, s):
            return 1 - np.abs(s.body("ball").position[:, 0])

        def terminated(self, s):
            return ~s.touching("ball", "floor") & (s.steps > 40) & (s.body("ball").position[:, 2] < .4)

    run = bb.train(Hold, 3, 128, device="gpu", dir=tmp_path, verbose=False)
    assert len(run.history) == 3
    a = bb.evaluate(Hold, run, 64, device="gpu")
    b = bb.evaluate(Hold, run, 64)
    assert abs(a["return"] - b["return"]) < .05 * abs(b["return"]) + .5
    env = bb.make(Hold, 5, device="gpu")
    r = env.recorder()
    for _ in range(5):
        env.step(np.ones((5, 1)))
        r.push()
    r.save(tmp_path / "x.html")


def test_what_the_gpu_cannot_do_is_said():
    w = bb.World(integrator="rk4")
    w.body("b", free=True).sphere(.1, mass=1)
    with pytest.raises(bb.Error, match="rk4"):
        bb.Sim(w, device="gpu")
    with pytest.raises(ValueError, match="built-in"):
        bb.make("cartpole", device="gpu")
    with pytest.raises(ValueError, match="cpu"):
        bb.Sim(w, device="cuda")


@pytest.mark.parametrize("sizes", [
    dict(act_dim=3, hidden=(30, 30)),               # not multiples of four
    dict(act_dim=17, hidden=(64, 64, 64), entropy=.01),
    dict(choices=(3, 2, 5), hidden=(64, 64)),
])
def test_learning_gives_the_same_policy(sizes, tmp_path):
    def learn(device, clip, resume=None):
        rng = np.random.default_rng(0)
        # Minibatches of 9100 steps: longer than one piece of the GPU's, and no multiple of it.
        n, last = (2800, 13), None
        l = bb.Learner(7, num_envs=n[0], horizon=n[1], device=device, clip=clip, **sizes)
        if resume:
            l.resume(resume)
        for _ in range(2):
            for _ in range(n[1]):
                obs = rng.normal(size=(n[0], 7))
                l.act(obs)
                l.record(obs[:, 0] + rng.normal(size=n[0]), rng.random(n[0]) < .02, np.zeros(n[0]))
            last = l.update(obs)
        l.save(tmp_path / f"{device}.policy")
        return last, l.policy()(np.random.default_rng(1).normal(size=(500, 7)))

    def apart(x, y):
        return (x != y).mean() if "choices" in sizes else np.sqrt(((x - y) ** 2).mean() / (x ** 2).mean())

    # Practically without clipping, only rounding differs.
    (a, x), (b, y) = learn("cpu", .999), learn("gpu", .999)
    assert abs(a["kl"] - b["kl"]) < .01 * a["kl"]
    assert apart(x, y) < .005
    # With it, one sample at the edge that is cut on one device only already moves the policy by
    # some percent. It must stay much closer to the other device than to learning without clipping.
    (a, cut), (b, y) = learn("cpu", .05), learn("gpu", .05)
    assert abs(a["kl"] - b["kl"]) < .1 * a["kl"]
    print("apart", apart(cut, y), "clipping changes", apart(cut, x))
    assert apart(cut, y) < .4 * apart(cut, x)
    # A checkpoint moves between devices.
    c, _ = learn("cpu", .2, tmp_path / "gpu.policy")
    assert c["iteration"] == 4 and np.isfinite(c["kl"])


def test_only_the_learning_on_the_gpu(tmp_path):
    w = bb.World(ground=False)
    w.body("cart").slide("x", (1, 0, 0), damping=1).box((.1, .1, .1), mass=1)
    w.motor("x", 5)

    @bb.task(w, seconds=1)
    class Stay:
        def observe(self, s): return [s.q, s.v]
        def reward(self, s): return -s.q[:, 0]**2

    env = bb.make(Stay, 64)
    assert len(bb.train(env, 2, device="gpu", dir=tmp_path, verbose=False).history) == 2
    assert "(" in bb.gpu_name()


def heap(masses, sizes, gap, shift=0.0, count=16):
    w = bb.World(dt=0.004, ground=True)
    for i, (m, s) in enumerate(zip(masses, sizes)):
        w.body(f"b{i}", at=(shift * i, 0, gap + (gap + s) * i + s / 2), free=True).box((s, s, s), mass=m)
    return bb.Sim(w, count, device="gpu")


def test_a_tower_of_eight_boxes_stands():
    s = heap([1.0] * 8, [0.2] * 8, 0.01, shift=0.02)
    v = s.read("v")
    v += np.random.default_rng(3).normal(0, 0.02, v.shape)
    s.write(np.ones(16, bool), s.read("q"), v)
    s.step(substeps=300)
    z = s.read("q").reshape(16, 8, 7)[..., 2]
    assert np.abs(z - (0.1 + 0.2 * np.arange(8))).max() < 0.01


def test_heavy_bodies_on_light_ones_gain_no_energy():
    mass, size = np.array([0.1, 100.0] * 3), [0.15, 0.2] * 3
    s = heap(mass, size, 0.1, shift=0.03)
    last = None
    for _ in range(250):
        s.step()
        q, v = (s.read(x).astype(float).reshape(16, 6, -1) for x in "qv")
        moving = (v[..., :3] ** 2).sum(-1) / 2 + np.array(size) ** 2 / 12 * (v[..., 3:] ** 2).sum(-1)
        energy = (mass * (moving + 9.81 * q[..., 2])).sum(1)
        # As much as lifts all bodies by 2 mm.
        assert last is None or (energy - last).max() < mass.sum() * 9.81 * 0.002
        last = energy


def test_a_pair_of_still_shapes_changes_nothing():
    w = bb.load_mjcf("""<mujoco><worldbody>
        <body name="wall"><geom name="a" type="box" size=".5 .5 .5" pos="3 0 .5"/></body>
        <body name="shelf"><geom name="b" type="box" size=".5 .5 .5" pos="3.4 0 .5"/></body>
        <body name="cart" pos="0 0 1"><joint name="x" type="slide" axis="1 0 0"/><joint name="z" type="slide" axis="0 0 1"/>
          <geom name="c" type="sphere" size=".1" mass="1"/></body>
        </worldbody><contact><pair geom1="a" geom2="b"/><pair geom1="a" geom2="c"/></contact></mujoco>""", ground=False)
    for s in both(w):
        s.write(np.ones(COPIES, bool), s.read("q"), np.tile([1.0, 0.0], (COPIES, 1)))
        s.step(substeps=100)
        t = 100 * w.dt
        assert np.abs(s.read("q")[:, 0] - t).max() < 1e-4
        assert np.abs(s.read("v")[:, 1] + 9.81 * t).max() < 1e-3


def test_crowded_copies_get_as_much_room_as_the_chip_has():
    """Room for twice as many contacts is more than some chips can build a program for."""
    w, d = bb.World(dt=.004), .35
    w.fixed.box((2, 2, .2), at=(0, 0, -.1))
    for a in np.arange(4) * np.pi / 2:
        w.fixed.box((.2, 2, 6), at=((d + .1) * np.cos(a), (d + .1) * np.sin(a), 3), rotation=bb.euler(0, 0, a))
    for i in range(12):
        w.body(f"b{i}", at=((i % 2 - .5) * .3, (i // 2 % 2 - .5) * .3, .15 + .22 * (i // 4)), free=True).box((.16,) * 3, mass=1)
    sim = bb.Sim(w, 64, device="gpu")
    v = np.random.default_rng(2).normal(0, 1.5, (64, sim.nv))
    sim.write(np.ones(64, bool), np.tile(sim.q0, (64, 1)), v)
    for _ in range(300):
        sim.step()
        q = sim.read("q")
    assert np.isfinite(q).all() and (q[:, 2::7] > 0).all() and (np.abs(q[:, 0::7]) < d).all()


def test_heaps_larger_than_the_memory_of_a_thread():
    """The program for that many contacts keeps most of what it knows of them in a buffer."""
    w, d = bb.World(dt=.004), .35
    w.fixed.box((2, 2, .2), at=(0, 0, -.1))
    for a in np.arange(4) * np.pi / 2:
        w.fixed.box((.2, 2, 9), at=((d + .1) * np.cos(a), (d + .1) * np.sin(a), 4.5), rotation=bb.euler(0, 0, a))
    for i in range(48):
        w.body(f"b{i}", at=((i % 2 - .5) * .3, (i // 2 % 2 - .5) * .3, .085 + .165 * (i // 4)), free=True).box((.16,) * 3, mass=1)
    try:
        sim = bb.Sim(w, 32, device="gpu")
    except bb.Error as e:
        # The chip of a virtual Mac: its driver gives no reason. Real ones build it.
        if "Paravirtual" in bb.gpu_name() and "could not build the program" in str(e):
            pytest.skip("the driver of virtual Macs does not build this program")
        raise
    v = np.random.default_rng(2).normal(0, .5, (32, sim.nv))
    sim.write(np.ones(32, bool), np.tile(sim.q0, (32, 1)), v)
    for _ in range(60):
        sim.step()
        q = sim.read("q")
    assert np.isfinite(q).all() and (q[:, 2::7] > .05).all() and (np.abs(q[:, 0::7]) < d).all()


def spring_heap(shape, copies=64, push=0.0):
    """Springy bodies without weight in a closed box, thrown about. Returns the energy of motion after each step."""
    o = dict(friction=.3, bounce=1.0)
    w = bb.World(dt=.004, gravity=(0, 0, 0), ground=False)
    for i in range(3):
        for side in (-1, 1):
            at, size = np.zeros(3), np.full(3, 2.0)
            at[i], size[i] = side * .6, .2
            w.body(f"wall{i}{side}", at=at).box(size, **o)
    size = np.array({"ball": (.14,) * 3, "cube": (.14,) * 3, "plate": (.24, .16, .06)}[shape])
    for i in range(8):
        b = w.body(f"b{i}", at=((i % 2 - .5) * .4, (i // 2 % 2 - .5) * .4, (i // 4 - .5) * .4), free=True)
        b.sphere(size[0] / 2, mass=1 + i % 3, **o) if shape == "ball" else b.box(size, mass=1 + i % 3, **o)
    m = 1.0 + np.arange(8) % 3
    inertia = np.full(3, .4 * .07 ** 2) if shape == "ball" else (size @ size - size ** 2) / 12
    energies = []
    for device in ("cpu", "gpu"):
        sim = bb.Sim(w, copies, device=device)
        sim.write(np.ones(copies, bool), np.tile(sim.q0, (copies, 1)), np.random.default_rng(3).normal(0, 2, (copies, sim.nv)))
        seen = []
        for _ in range(300):
            q, v = (sim.read(k).reshape(copies, 8, -1) for k in "qv")
            u, r = v[..., 3:], q[..., 4:]  # Turn the angular velocity into the axes of the body.
            t = 2 * np.cross(-r, u)
            u = u + q[..., 3:4] * t + np.cross(-r, t)
            seen.append((m * ((v[..., :3] ** 2).sum(-1) + (inertia * u ** 2).sum(-1))).sum(1) / 2)
            sim.step()
        energies.append(np.array(seen))
    return energies


@pytest.mark.parametrize("shape", ["ball", "cube", "plate"])
def test_springy_heaps_gain_no_energy(shape):
    cpu, gpu = spring_heap(shape)
    for e, most in (cpu, 1e-9), (gpu, 2e-5):
        gain = (np.diff(e, axis=0) / e[:-1]).max()
        assert gain < most, gain
    # They are not simply damped: about as much is left as on the processor.
    assert abs(np.median(gpu[-1] / cpu[-1]) - 1) < .2, np.median(gpu[-1] / cpu[-1])


def test_light_balls_carry_heavy_ones():
    """Loads a thousand times as heavy need more passes than others: with as many, they sank in by 3 cm."""
    w = bb.World(dt=.004)
    for x in (-1, 1):
        w.fixed.box((.2, 2, 2), at=(x * .35, 0, 1))
        w.fixed.box((2, .2, 2), at=(0, x * .35, 1))
    for i in range(8):
        w.body(f"b{i}", at=(.02 * (i % 3), .02 * (i % 2), .1 + .19 * i), free=True).sphere(.08, mass=100 if i >= 4 else .1)
    sim = bb.Sim(w, 64, device="gpu")
    v = np.random.default_rng(0).normal(0, .3, (64, sim.nv))
    sim.write(np.ones(64, bool), np.tile(sim.q0, (64, 1)), v)
    i, j = np.triu_indices(8, 1)
    deep = []
    for _ in range(150):
        sim.step(substeps=5)
        at = sim.read("q").reshape(64, 8, 7)[..., :3]
        deep.append(np.maximum((.16 - np.linalg.norm(at[:, i] - at[:, j], axis=-1)).max(1), (.08 - at[..., 2]).max(1)))
    assert np.quantile(deep, .99) < .012, np.quantile(deep, .99)


@pytest.mark.parametrize("shape", ["ball", "box", "capsule", "mesh"])
def test_fast_bodies_do_not_go_through_walls(shape):
    n, speed = 256, 30
    w = bb.World(dt=.004, gravity=(0, 0, 0), ground=False)
    w.fixed.box((.02, 2, 2), at=(0, 0, 0))
    b = w.body("b", at=(-1, 0, 0), free=True)
    if shape == "ball":
        b.sphere(.05, mass=1)
    elif shape == "box":
        b.box((.1, .1, .1), mass=1)
    elif shape == "capsule":
        b.capsule((0, 0, -.1), (0, 0, .1), radius=.03, mass=1)
    else:
        b.mesh([(.06, 0, 0), (-.06, 0, 0), (0, .06, 0), (0, -.06, 0), (0, 0, .06), (0, 0, -.06)], mass=1)
    s, r = bb.Sim(w, n, device="gpu"), np.random.default_rng(0)
    q, v = np.tile(s.q0, (n, 1)), np.zeros((n, 6))
    turn = r.normal(size=(n, 4))
    q[:, 0], q[:, 3:7], v[:, 0] = -.2 - r.uniform(0, speed * .004, n), turn / np.linalg.norm(turn, axis=1)[:, None], speed
    s.write(np.ones(n, bool), q, v)
    for _ in range(12):
        s.step()
        assert (s.read("q")[:, 0] < 0).all()


@pytest.mark.parametrize("held", [False, True])
def test_fast_balls_do_not_go_through_arms(held):
    # A paddle on an arm swings at the ball, or dry friction holds the arm: then it must not give way.
    n, swing = 256, 0 if held else 20
    w = bb.World(dt=.004, gravity=(0, 0, 0), ground=False)
    arm = w.body("arm", at=(0, 0, 0)).hinge("swing", axis="y", friction=1e4 if held else 0)
    arm.capsule((0, 0, 0), (0, 0, .4), radius=.015, mass=.5).box((.01, .16, .16), at=(0, 0, .5), mass=.1)
    w.body("ball", at=(1, 0, .5), free=True).sphere(.02, mass=.003, bounce=.8)
    for speed in (10, 40):
        found = []
        for device in ("cpu", "gpu"):
            s = bb.Sim(w, n, device=device)
            q, v, time = np.tile(s.q0, (n, 1)), np.zeros((n, s.nv)), .024 + np.linspace(0, .004, n)
            q[:, 0], q[:, 1], v[:, 0], v[:, 1] = -swing * time, speed * time + .025, swing, -speed
            s.write(np.ones(n, bool), q, v)
            for _ in range(12):
                s.step()
            found.append((s.read("q"), s.read("v")))
        (_, cpu), (q, gpu) = found
        assert (gpu[:, 1] > .7 * speed).all()
        np.testing.assert_allclose(gpu[:, 1], cpu[:, 1], rtol=.01)
        if held:
            assert np.abs(q[:, 0]).max() < 1e-3


@pytest.mark.parametrize("post", [False, True])
def test_fast_arms_do_not_go_through_each_other(post):
    # Two rods swing against each other, or one against a post. Once all of them went through at 60 rad/s.
    n = 256
    w = bb.World(dt=.004, gravity=(0, 0, 0), ground=False)
    w.body("a", at=(0, 0, .5)).hinge("one", axis="z").capsule((0, 0, 0), (.6, 0, 0), radius=.01, mass=1)
    if post:
        w.body("post", at=(.5, 0, 0)).capsule((0, 0, 0), (0, 0, 1), radius=.01)
    else:
        w.body("b", at=(1, 0, .5)).hinge("two", axis="z").capsule((0, 0, 0), (-.6, 0, 0), radius=.01, mass=1)
    for s in both(w):
        n = len(s.read("q"))
        for swing in (10, 30, 60):
            q, v = np.tile(s.q0, (n, 1)), np.zeros((n, s.nv))
            q[:], v[:] = (-.15 - swing * np.linspace(.006, .008, n))[:, None], swing
            s.write(np.ones(n, bool), q, v)
            for _ in range(20):
                s.step()
            assert (s.read("q").min(1) < .05).all()


def test_chains_that_hit_the_ground_do_not_gain_energy():
    # Elastic hits of a chain with ever lighter links: in the worst of these the speeds once grew without end.
    w, length, n = bb.World(dt=.004), .3, 128
    b = w.body("l0", at=(0, 0, .8)).hinge("j0", axis="y")
    for i in range(4):
        if i:
            b = b.body(f"l{i}", at=(length, 0, 0)).hinge(f"j{i}", axis="y")
        b.capsule((0, 0, 0), (length, 0, 0), radius=.02, mass=1 / 3**i, bounce=1, friction=0)
    r = np.random.default_rng(0)
    q, v = r.normal(0, .5, (n, 4)), r.normal(0, 10, (n, 4))

    def speed(s):
        # Of the lightest link, the fastest.
        turn, spin = np.cumsum(s.read("q"), 1), np.cumsum(s.read("v"), 1)
        return np.hypot(*(length * (spin * f(turn)).sum(1) for f in (np.sin, np.cos)))
    for device in ("cpu", "gpu"):
        s = bb.Sim(w, n, device=device)
        s.write(np.ones(n, bool), q, v)
        first, top = speed(s).max(), 0
        for _ in range(20):
            s.step(substeps=25)
            top = max(top, speed(s).max())
        assert top < 4 * first


def test_fast_hits_keep_momentum_and_gain_no_energy():
    # Balls that hit each other off center on the way through a step: friction makes them spin.
    n = 256
    w = bb.World(dt=.004, gravity=(0, 0, 0), ground=False)
    for name in "ab":
        w.body(name, at=(0, 0, 0), free=True).sphere(.05, mass=1)
    s, r = bb.Sim(w, n, device="gpu"), np.random.default_rng(0)
    q, v = np.tile(s.q0, (n, 1)), np.zeros((n, 12))
    q[:, 7], q[:, 1:3], v[:, 0], v[:, 6] = .2 + r.uniform(0, .08, n), r.uniform(-.06, .06, (n, 2)), 10, -10
    s.write(np.ones(n, bool), q, v)

    def state():
        q, v = s.read("q").astype(float), s.read("v").astype(float)
        p, u, spin = q.reshape(n, 2, 7)[:, :, :3], v.reshape(n, 2, 6)[:, :, :3], v.reshape(n, 2, 6)[:, :, 3:]
        inertia = .4 * .05 ** 2
        return u.sum(1), (np.cross(p, u) + inertia * spin).sum(1), (u ** 2).sum((1, 2)) + inertia * (spin ** 2).sum((1, 2))

    push, turn, energy = state()
    for _ in range(8):
        s.step()
        p, l, e = state()
        assert np.abs(p - push).max() < 1e-4 and np.abs(l - turn).max() < 1e-4 and (e < energy * 1.0001).all()
    assert (np.abs(s.read("v") - v).max(1) > .1).all()  # all of them hit


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("shape", ["ball", "box", "capsule"])
def test_fast_bodies_do_not_sink_into_hills(shape, device):
    n, cell = 256, .25
    x = (np.arange(41) - 20) * cell
    heights = (.4 * np.sin(1.3 * x[:, None]) * np.cos(1.1 * x[None])).astype(np.float32)
    w = bb.World(dt=.004).terrain(heights, cell)
    b = w.body("b", at=(0, 0, 3), free=True)
    if shape == "ball":
        b.sphere(.05, mass=1)
    elif shape == "box":
        b.box((.1, .1, .1), mass=1)
    else:
        b.capsule((0, 0, -.05), (0, 0, .05), radius=.05, mass=1)
    s, r = bb.Sim(w, n, device=device), np.random.default_rng(1)
    q, v = np.tile(s.q0, (n, 1)), np.zeros((n, 6))
    q[:, :2] = r.uniform(-3, 3, (n, 2))
    ground = lambda q: .4 * np.sin(1.3 * q[:, 1]) * np.cos(1.1 * q[:, 0])
    q[:, 2], v[:, 2] = ground(q) + .3 + r.uniform(0, .1, n), -25
    s.write(np.ones(n, bool), q, v)
    low = np.zeros(n)
    for _ in range(8):
        s.step()
        q = s.read("q")
        low = np.maximum(low, ground(q) - q[:, 2])
    assert (low > .02).mean() < .01  # The centre: 2 cm allow for the flat triangles.


def test_a_struck_arm_with_a_long_slide_stays_finite():
    """What the motion by itself changes can be most of the energy of such an arm: then its limit was left out."""
    w = bb.World(dt=.01)
    a = w.body("a", at=(0, 0, .8), free=True)
    a.capsule((0, 0, -.1), (0, 0, .1), radius=.02, mass=.43, bounce=1)
    b = a.body("b", at=(0, -.1, -.07)).hinge("h", "x")
    b.capsule((0, 0, -.15), (0, 0, .15), radius=.02, mass=.28, bounce=.5)
    c = b.body("c", at=(.15, -.07, 0)).hinge("k", "z")
    c.sphere(.06, mass=.05)
    c.body("d", at=(.02, .11, -.17)).slide("l", "y").box((.3, .3, .01), mass=.35)
    n = 512
    for device in ("cpu", "gpu"):
        s = bb.Sim(w, n, device=device)
        v = np.random.default_rng(1).normal(0, 30, (n, s.nv))
        s.write(np.ones(n, bool), np.tile(s.q0, (n, 1)), v)
        s.step(substeps=90)
        assert np.isfinite(s.read("v")).all() and np.abs(s.read("v")).max() < 5000, device


@pytest.mark.parametrize("bounce", [.5, 1])
@pytest.mark.parametrize("dt", [.002, .01])
@pytest.mark.parametrize("floor", ["plane", "box"])
def test_balls_in_2d_rise_as_high_as_they_should(bounce, floor, dt):
    w, n = bb.World(dt=dt, ground=floor == "plane"), 16
    if floor == "box":
        w.fixed.box((2, 2, .2), at=(0, 0, -.1))
    w.body("ball", at=(0, 0, 1.05), planar=True).sphere(.05, mass=1, bounce=bounce)
    s, top, start = bb.Sim(w, n, device="gpu"), np.zeros(n), np.linspace(0, .05, n)
    q = np.tile(s.q0, (n, 1))
    q[:, 1] += start
    s.write(np.ones(n, bool), q, np.zeros((n, s.nv)))
    for i in range(round(.95 / dt)):
        s.step()
        if i * dt > .5:
            top = np.maximum(top, s.read("q")[:, 1] - s.q0[1] + 1)
    np.testing.assert_allclose(top / (1 + start), bounce**2, atol=4e-3)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("friction", [.9, 1.5, 3, 4])
def test_a_ball_that_spins_in_a_corner_stays_there(device, friction):
    # Above 1, the friction of the floor and of the wall press on each other: solved in turns they go in circles.
    w, r = bb.World(dt=.002, ground_friction=friction), .1
    w.fixed.box((.2, 4, 2), at=(-.1 - r, 0, 1), friction=friction)
    w.body("ball", at=(0, 0, r), free=True).sphere(r, mass=1, friction=friction)
    s, v = bb.Sim(w, 1, device=device), np.zeros((1, 6))
    v[0, 4] = -400
    s.write(np.ones(1, bool), s.q0[None], v)
    for _ in range(50):
        s.step()
        assert abs(s.read("q")[0, [0, 2]] - (0, r)).max() < 1e-4
    slower = friction * (1 + friction) / (1 + friction**2) * 9.81 / (.4 * r) * .1
    np.testing.assert_allclose(400 + s.read("v")[0, 4], slower, rtol=.01)


def test_an_undamped_pendulum_with_two_links_does_not_run_away():
    # Small gains of each step add up where no damping takes them: over 60 s this once had up to 120 times its energy.
    w, n = bb.World(dt=.004, ground=False), 128
    a = w.body("a").hinge("h", axis="y")
    a.capsule((0, 0, 0), (0, 0, -.3), radius=.02, mass=1, collide=False)
    a.body("b", at=(0, 0, -.3)).hinge("k", axis="y").capsule((0, 0, 0), (0, 0, -.3), radius=.02, mass=1, collide=False)
    v = np.random.default_rng(0).normal(0, 5, (n, 2))
    for device in ("cpu", "gpu"):
        s = bb.Sim(w, n, device=device)
        s.write(np.ones(n, bool), np.zeros((n, 2)), v)
        first = np.abs(s.read("v")).max()
        s.step(substeps=15_000)
        assert np.abs(s.read("v")).max() < 6 * first, device


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_springs_swing_on_without_damping(device):
    # Springs that act with their force at the end of a step are always stable, but the swing faded: 99% of it in 5 s.
    for turn, left in ((.02, .99), (.1, .99), (.3, .99)):  # Angular frequency times dt.
        w = bb.World(dt=.004, ground=False, gravity=(0, 0, 0))
        w.body("a").slide("x", axis="x", stiffness=(turn / .004)**2).sphere(.1, mass=1)
        s, top = bb.Sim(w, 1, device=device), 0
        s.write([True], [[.1]], [[0.]])
        s.step(substeps=1000)
        for _ in range(250):
            s.step()
            top = max(top, abs(s.read("q")[0, 0]))
        assert .1 * left < top < .102, turn
    # However stiff they are, and however many.
    w = bb.World(dt=.004, ground=False, gravity=(0, 0, 0))
    b = w
    for i in range(6):
        b = b.body(f"b{i}", at=(0, 0, -.2)).hinge(f"j{i}", axis="xy"[i % 2], stiffness=10.**(6 - i))
        b.capsule((0, 0, 0), (0, 0, -.2), radius=.02, mass=.1 + i % 3, collide=False)
    s = bb.Sim(w, 1, device=device)
    s.write([True], np.full((1, 6), .01), np.zeros((1, 6)))
    s.step(substeps=5000)
    assert np.abs(s.read("q")).max() < .5


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_stiff_servos_hold_still(device):
    # The force was the one at the start of the step: above angular frequency times dt = 2 joints shook without end.
    for turn in (1.9, 3, 30, 300):
        for most in (.05, 1e-3):  # A motor that is strong enough for all of the way, and one that is not.
            w = bb.World(dt=.004, ground=False, gravity=(0, 0, 0))
            w.body("a").slide("x", axis="x", damping=.1 * turn / .004).sphere(.1, mass=1)
            w.servo("x", stiffness=(turn / .004)**2, force=most * (turn / .004)**2)
            s = bb.Sim(w, 1, device=device)
            s.write([True], [[.02]], [[0.]])
            s.step([[.01]], substeps=2000)
            assert abs(s.read("q")[0, 0] - .01) < 1e-5 and abs(s.read("v")[0, 0]) < 1e-3, (turn, most)
    # An arm with stiff servos in all joints, held against gravity.
    w = bb.World(dt=.004, ground=False)
    b = w
    for i in range(6):
        b = b.body(f"b{i}", at=(0, 0, 2) if i == 0 else (.2, 0, 0)).hinge(f"j{i}", axis="yz"[i % 2], damping=2)
        b.capsule((0, 0, 0), (.2, 0, 0), radius=.03, mass=.5, collide=False)
        w.servo(f"j{i}", stiffness=1e5, force=500)
    s = bb.Sim(w, 1, device=device)
    s.step(np.full((1, 6), .3), substeps=2000)
    assert np.abs(s.read("q") - .3).max() < 2e-3 and np.abs(s.read("v")).max() < 1e-3


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_arms_at_the_limit_of_their_servos_stay_calm(device):
    # Several motors at their limit at once: which ones must be found for all together, or arms gain speed without end.
    for kp, force in ((1e3, 500), (1e5, 50), (1e5, 5000), (1e7, 500)):
        w = bb.World(dt=.004, ground=False)
        b = w
        for i in range(6):
            b = b.body(f"b{i}", at=(0, 0, 2) if i == 0 else (.2, 0, 0)).hinge(f"j{i}", axis="yz"[i % 2])
            b.capsule((0, 0, 0), (.2, 0, 0), radius=.03, mass=.5, collide=False)
            w.servo(f"j{i}", stiffness=kp, force=force, damping=50)
        s = bb.Sim(w, 1, device=device)
        top = 0
        for _ in range(200):  # The weak ones come to rest after 3.6 to 4.4 s.
            s.step(np.full((1, 6), .3), substeps=10)
            top = max(top, np.abs(s.read("v")).max())
        assert top < 60 and np.abs(s.read("v")).max() < .01, (kp, force, top)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_fast_chains_on_springs_do_not_run_away(device):
    def swing(speed, dt):
        w = bb.World(dt=dt, gravity=(0, 0, 0), ground=False)
        b = w
        for i in range(3):
            b = b.body(f"b{i}", at=(0, 0, 0) if i == 0 else (0, 0, -.4)).hinge(f"j{i}", axis="yxy"[i], stiffness=3e3)
            b.capsule((0, 0, 0), (0, 0, -.4), radius=.05, mass=1, collide=False)
        s = bb.Sim(w, 32, device=device)
        v = np.random.default_rng(1).normal(0, speed, (32, 3))
        s.write(np.ones(32, bool), np.zeros((32, 3)), v)
        s.step(substeps=round(2 / dt))
        late = 0
        for _ in range(100):
            s.step(substeps=round(.004 / dt))
            late = np.maximum(late, np.abs(s.read("v")).max(1))
        return late / np.abs(v).max(1)

    # They had 1e20 times the speed.
    assert swing(20, .004).max() < 10 and swing(60, .002).max() < 10
    # Nor do they stop.
    assert .8 < np.median(swing(20, .001)) < 1.3
