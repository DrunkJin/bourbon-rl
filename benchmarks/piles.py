"""Speed of a robot and of random piles of loose bodies, against MuJoCo on the same models.

    python benchmarks/piles.py               all four families (pip install mujoco)
    python benchmarks/piles.py --models 4    fewer random models of each

Each model has its own number of bodies, sizes, masses (0.2 to 5 kg), and friction, and each of its 16 copies its
own start. The robot is that of examples/hound.py with the same friction everywhere, and new random commands every 5
steps; for it a "model" is another set of starts and commands. Both engines run the same models from the same starts for 500 steps of 4 ms on one thread, by turns in
random order. The table shows how many times as fast bourbon is, as a geometric mean over the models, with a 95 %
interval over models (bootstrap). MuJoCo takes all steps in one native call, its fastest way from Python. It gets
the friction of each pair in a list; finding the pairs by itself instead made it 1 to 3 % slower.
"""
import argparse
import copy
import itertools
import sys
import time
from pathlib import Path

import mujoco
import mujoco.rollout
import numpy as np

import bourbon as bb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
COPIES, STEPS, HOLD, DT, ROUNDS = 16, 500, 5, .004, 6
FAMILIES = {"tower": "boxes on top of each other", "loose": "boxes, balls, and capsules on the floor",
            "walls": "the same, dropped between four walls"}


def shapes(family, seed):
    """[(kind, size, mass, friction, position)]"""
    r = np.random.default_rng([list(FAMILIES).index(family) + 1, seed])
    out, top = [], 0
    for _ in range(int(r.integers(3, 11)) if family == "tower" else 8 if family == "loose" else 16):
        mass, friction = float(np.exp(r.uniform(np.log(.2), np.log(5)))), float(r.uniform(.3, 1.2))
        kind = "box" if family == "tower" else str(r.choice(["box", "sphere", "capsule"]))
        if kind == "box":
            size = r.uniform(.1, .2, 3) if family == "walls" else r.uniform(.15, .3, 3)
            half = size[2] / 2
        else:
            size = r.uniform(.05, .09), r.uniform(.1, .2)
            half = size[0] + size[1] / 2 * (kind == "capsule")
        spread = .02 if family == "tower" else .15
        top += half if family == "tower" else .3
        out.append((kind, [float(x) for x in size], mass, friction, (*(float(x) for x in r.uniform(-spread, spread, 2)), float(top))))
        top += half if family == "tower" else 0
    return out


def walls(family):
    if family == "walls":
        for a in np.arange(4) * np.pi / 2:
            yield (.45 * np.cos(a), .45 * np.sin(a), .4), bb.euler(0, 0, a + np.pi / 2)


def ours(family, bodies):
    w = bb.World(dt=DT)
    for i, (kind, size, mass, friction, at) in enumerate(bodies):
        b = w.body(f"b{i}", at=at, free=True)
        if kind == "box":
            b.box(size, mass=mass, friction=friction)
        elif kind == "sphere":
            b.sphere(size[0], mass=mass, friction=friction)
        else:
            b.capsule((0, 0, -size[1] / 2), (0, 0, size[1] / 2), radius=size[0], mass=mass, friction=friction)
    for at, turn in walls(family):
        w.fixed.box((.9, .05, .8), at=at, rotation=turn)
    return bb.Sim(w, COPIES, 1)


def theirs(family, bodies, cone):
    spec, G = mujoco.MjSpec(), mujoco.mjtGeom
    spec.option.timestep, spec.option.cone = DT, cone
    # Friction of a pair is the root of the product here, and the larger one there: say it pair by pair.
    geoms = [(spec.worldbody.add_geom(type=G.mjGEOM_PLANE, size=[0, 0, 1]), .8, 0)]
    for at, turn in walls(family):
        geoms.append((spec.worldbody.add_geom(type=G.mjGEOM_BOX, size=[.45, .025, .4], pos=at, quat=turn), .8, 0))
    for i, (kind, size, mass, friction, at) in enumerate(bodies):
        b = spec.worldbody.add_body(pos=at)
        b.add_freejoint()
        kinds = {"box": (G.mjGEOM_BOX, [x / 2 for x in size]), "sphere": (G.mjGEOM_SPHERE, [size[0], 0, 0]),
                 "capsule": (G.mjGEOM_CAPSULE, [size[0], size[-1] / 2, 0])}
        geoms.append((b.add_geom(type=kinds[kind][0], size=kinds[kind][1], mass=mass), friction, i + 1))
    for i, (g, _, _) in enumerate(geoms):
        g.name, g.contype, g.conaffinity = f"g{i}", 0, 0
    for (g, f, a), (h, e, b) in itertools.combinations(geoms, 2):
        if a != b:
            mu = (f * e) ** .5
            spec.add_pair(geomname1=g.name, geomname2=h.name, friction=[mu, mu, 0, 0, 0], condim=3)
    return spec.compile()


def starts(family, seed, q, v):
    r = np.random.default_rng([99, seed, len(q)])
    for i in range(q.shape[1] // 7):
        at, turn = q[:, 7 * i:7 * i + 3], r.normal(size=(len(q), 4))
        q[:, 7 * i:7 * i + 2] += r.uniform(-.02, .02, (len(q), 2))
        at[:, 2] += .002 * (i + 1) if family == "tower" else r.uniform(-.03, .03, len(q))
        if family == "tower":
            half = r.uniform(-.25, .25, len(q))
            turn = np.stack([np.cos(half), 0 * half, 0 * half, np.sin(half)], 1)
        q[:, 7 * i + 3:7 * i + 7] = turn / np.linalg.norm(turn, axis=1)[:, None]
    v += r.normal(0, .05 if family == "tower" else .5, v.shape)
    return q, v


def own_axes(q, v):
    """The velocities for MuJoCo, whose free bodies turn about their own axes. Here they turn about those of the world."""
    v = v.copy()
    for i in range(v.shape[1] // 6):
        w, u = q[:, 7 * i + 3, None], -q[:, 7 * i + 4:7 * i + 7]
        x = v[:, 6 * i + 3:6 * i + 6]
        v[:, 6 * i + 3:6 * i + 6] = x + 2 * np.cross(u, np.cross(u, x) + w * x)
    return v


def robot(seed):
    """The simulation, the model of MuJoCo, starts, and a command for every `HOLD` steps"""
    from hound import MJCF
    text = MJCF.replace('friction=".8"', 'friction="1"')
    sim, r = bb.Sim(bb.load_mjcf(text, keyframe="stand"), COPIES, 1), np.random.default_rng([98, seed])
    q, v = sim.read("q"), sim.read("v")
    q[:, 7:] += r.uniform(-.1, .1, q[:, 7:].shape)
    commands = sim.home + r.uniform(-.5, .5, (STEPS // HOLD, COPIES, sim.nu))
    return sim, mujoco.MjModel.from_xml_string(text), q, v, commands.astype(np.float32)


def runs(family, seed):
    """name: a function that runs the model once and returns the seconds"""
    if family == "robot":
        sim, model, q, v, commands = robot(seed)
    else:
        bodies = shapes(family, seed)
        sim, commands = ours(family, bodies), None
        q, v = starts(family, seed, sim.read("q"), sim.read("v"))

    def bourbon():
        sim.write(np.ones(COPIES, bool), q, v)
        start = time.perf_counter()
        if commands is None:
            sim.step(substeps=STEPS)
        else:
            for x in commands:
                sim.step(x, HOLD)
        end = sim.read("q")
        seconds = time.perf_counter() - start
        assert np.isfinite(end).all()
        return seconds

    def other(cone):
        if commands is None:
            m, held = theirs(family, bodies, cone), None
        else:
            m, held = copy.copy(model), np.repeat(commands.transpose(1, 0, 2), HOLD, 1).astype(float)
            m.opt.cone = cone
        data, state = [mujoco.MjData(m)], np.concatenate([np.zeros((COPIES, 1)), q, own_axes(q, v)], 1)
        roll = mujoco.rollout.Rollout(nthread=0)

        def run():
            start = time.perf_counter()
            roll.rollout([m] * COPIES, data, state, held, nstep=STEPS)
            return time.perf_counter() - start
        return run
    return {"bourbon": bourbon, "cones": other(mujoco.mjtCone.mjCONE_ELLIPTIC),
            "pyramids": other(mujoco.mjtCone.mjCONE_PYRAMIDAL)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", type=int, default=12)
    models, r = p.parse_args().models, np.random.default_rng(0)
    print(f"bourbon against MuJoCo {mujoco.__version__}, {models} random models each\n")
    print(f"{'':44}{'steps/s':>10}   {'friction cones there':24}pyramids there (its default)")
    for family, text in {"robot": "four-legged robot, random commands", **FAMILIES}.items():
        ratios, speeds = [], []
        for seed in range(models):
            run = runs(family, seed)
            for f in run.values():
                f()  # Warm up.
            seconds = {name: [] for name in run}
            for _ in range(ROUNDS):
                for name in r.permutation(list(run)):
                    seconds[name].append(run[name]())
            own = np.array(seconds["bourbon"])
            ratios.append([np.median(np.log(np.array(seconds[x]) / own)) for x in ("cones", "pyramids")])
            speeds.append(np.log(COPIES * STEPS / np.median(own)))
        ratios = np.array(ratios)
        boot = np.exp(ratios[r.integers(0, models, (4000, models))].mean(1))
        low, high = np.percentile(boot, (2.5, 97.5), axis=0)
        mid = np.exp(ratios.mean(0))
        cells = "".join(f"{f'x{m:.2f} ({a:.2f} to {b:.2f})':24}" for m, a, b in zip(mid, low, high))
        print(f"{text:44}{np.exp(np.mean(speeds)):10,.0f}   {cells}", flush=True)


if __name__ == "__main__":
    main()
