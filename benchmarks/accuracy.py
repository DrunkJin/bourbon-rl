"""Contact accuracy against answers known from textbook mechanics.

    python benchmarks/accuracy.py            this simulator
    python benchmarks/accuracy.py --mujoco   the same scenes in MuJoCo as well (pip install mujoco)

Slopes are modeled by tilting gravity, so the ground is a flat plane in both engines.
"""
import argparse
import math
import time

import numpy as np

G, TILT = 9.81, math.radians(20)
SLOPE = (G * math.sin(TILT), 0, -G * math.cos(TILT))
DOWN = (0, 0, -G)
STEPS = (0.001, 0.002, 0.004, 0.008)


class Ours:
    def __init__(self, bodies, gravity, mu, dt, **options):
        import bourbon as bb
        w = bb.World(dt=dt, gravity=gravity, ground_friction=mu, **options)
        for i, (kind, size, mass, z) in enumerate(bodies):
            b = w.body(f"b{i}", at=(0, 0, z), free=True)
            if kind == "box":
                b.box((size,) * 3, mass=mass, friction=mu)
            else:
                b.sphere(size, mass=mass, friction=mu)
        self.sim, self.n = bb.Sim(w, threads=1), len(bodies)

    def push(self, vx):
        v = self.sim.read("v")
        v[0, 0] = vx
        self.sim.write([1], self.sim.read("q"), v)

    def run(self, steps):
        self.sim.step(substeps=steps)

    def position(self):
        return self.sim.read("position")[0, 1:]

    def velocity(self):
        return self.sim.read("linear")[0, 1:]


class MuJoCo:
    def __init__(self, bodies, gravity, mu, dt, **options):
        import mujoco
        self.mj = mujoco
        inner = ""
        for kind, size, mass, z in bodies:
            s = f"{size / 2} {size / 2} {size / 2}" if kind == "box" else f"{size}"
            inner += (f'<body pos="0 0 {z}"><freejoint/><geom type="{kind}" size="{s}" '
                      f'mass="{mass}" friction="{mu} 0 0" condim="3"/></body>')
        extra = " ".join(f'{k}="{v}"' for k, v in options.items())
        self.m = mujoco.MjModel.from_xml_string(
            f'<mujoco><option timestep="{dt}" gravity="{gravity[0]} {gravity[1]} {gravity[2]}" '
            f'cone="elliptic" {extra}/><worldbody><geom type="plane" size="0 0 1" '
            f'friction="{mu} 0 0" condim="3"/>{inner}</worldbody></mujoco>')
        self.d = mujoco.MjData(self.m)

    def push(self, vx):
        self.d.qvel[0] = vx

    def run(self, steps):
        self.mj.mj_step(self.m, self.d, steps)

    def position(self):
        return self.d.xpos[1:].copy()

    def velocity(self):
        return self.d.qvel.reshape(-1, 6)[:, :3].copy()


def slide(make, dt):
    """A box slides 2 s down a 20 degree slope, friction 0.2: relative error of the distance."""
    e = make([("box", .2, 1, .1)], SLOPE, .2, dt)
    e.run(round(2 / dt))
    want = .5 * (G * math.sin(TILT) - .2 * G * math.cos(TILT)) * 4
    return abs(e.position()[0, 0] - want) / want


def stick(make, dt):
    """The same slope with friction 0.8 for 10 s: the box must not move (m)."""
    e = make([("box", .2, 1, .1)], SLOPE, .8, dt)
    e.run(round(10 / dt))
    return abs(e.position()[0, 0])


def roll(make, dt):
    """A ball rolls 2 s down the slope without slipping: relative error of the distance."""
    e = make([("sphere", .1, 1, .1)], SLOPE, .8, dt)
    e.run(round(2 / dt))
    want = .5 * 5 / 7 * G * math.sin(TILT) * 4
    return abs(e.position()[0, 0] - want) / want


def skid(make, dt):
    """A ball thrown at 5 m/s skids until it rolls at 5/7 of that: relative speed error."""
    e = make([("sphere", .1, 1, .1)], DOWN, .3, dt)
    e.push(5.0)
    e.run(round(2 / dt))
    return abs(e.velocity()[0, 0] - 25 / 7) / (25 / 7)


def stack(make, dt):
    """Ten 20 cm boxes stand for 20 s: largest distance from the exact position (m)."""
    e = make([("box", .2, 1, .1 + .2 * i) for i in range(10)], DOWN, .8, dt)
    e.run(round(20 / dt))
    want = np.array([[0, 0, .1 + .2 * i] for i in range(10)])
    return np.linalg.norm(e.position() - want, axis=1).max()


def heavy(make, dt):
    """A 100 kg box stands on a 1 kg box for 5 s: largest distance from the exact position (m)."""
    e = make([("box", .2, 1, .1), ("box", .2, 100, .3)], DOWN, .8, dt)
    e.run(round(5 / dt))
    return np.linalg.norm(e.position() - [[0, 0, .1], [0, 0, .3]], axis=1).max()


SCENES = (slide, stick, roll, skid, stack, heavy)


def speed(make, dt=.002):
    """Steps per second of the settled ten-box stack on one thread."""
    e = make([("box", .2, 1, .1 + .2 * i) for i in range(10)], DOWN, .8, dt)
    e.run(500)
    t = time.perf_counter()
    e.run(3000)
    return 3000 / (time.perf_counter() - t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mujoco", action="store_true")
    a = p.parse_args()
    engines = {"bourbon": Ours, "bourbon rk4": lambda *x: Ours(*x, integrator="rk4")}
    if a.mujoco:
        engines["MuJoCo default"] = MuJoCo
        engines["MuJoCo strict friction"] = lambda *x: MuJoCo(
            *x, impratio=10, noslip_iterations=10)
    for scene in SCENES:
        print(f"\n{scene.__name__}: {scene.__doc__}")
        print(f"{'time step':24}" + "".join(f"{1000 * dt:>10.0f} ms" for dt in STEPS))
        for name, make in engines.items():
            print(f"{name:24}" + "".join(f"{scene(make, dt):13.2e}" for dt in STEPS), flush=True)
    print("\nspeed: steps per second of the ten-box stack, one thread")
    for name, make in engines.items():
        print(f"{name:24}{speed(make):13.0f}")


if __name__ == "__main__":
    main()
