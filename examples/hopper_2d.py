"""A 2D one-legged hopper: a complete custom task in one file."""
import numpy as np
import bourbon as bb

world = bb.World("hopper")
body = world.body("body", at=(0, 0, 1.0), planar=True)  # 2D: x, z, and one angle
body.capsule((0, 0, 0), (0, 0, 0.4), radius=0.05, mass=3.5, color="blue")
thigh = body.body("thigh").hinge("hip", limits=(-1.0, 1.0), damping=1, armature=0.02)
thigh.capsule((0, 0, 0), (0, 0, -0.45), radius=0.05, mass=4)
shin = thigh.body("shin", at=(0, 0, -0.45)).hinge("knee", limits=(0, 2.4), damping=1, armature=0.02)
shin.capsule((0, 0, 0), (0, 0, -0.45), radius=0.04, mass=2.5)
foot = shin.body("foot", at=(0, 0, -0.45)).hinge("ankle", limits=(-0.8, 0.8), damping=1, armature=0.02)
foot.capsule((-0.1, 0, 0), (0.2, 0, 0), radius=0.05, mass=1.5, friction=1.5, color="red")
world.motor("hip", 100).motor("knee", 100).motor("ankle", 50)


@bb.task(world, control_hz=50, seconds=10)
class Hopper:
    def reset(self, s, rng):
        s.q += rng.uniform(-0.01, 0.01, s.q.shape)

    def observe(self, s):
        return [s.q[:, 1:], np.clip(s.v, -10, 10)]  # everything but the distance covered

    def reward(self, s):
        effort = 0.001 * np.square(s.action).sum(1)
        return 0.5 + np.minimum(s.speed("body_x"), 2.0) - effort

    def terminated(self, s):
        fallen = s.body("body").position[:, 2] < 0.7
        return fallen | (np.abs(s.angle("body_angle")) > 0.6)


if __name__ == "__main__":
    bb.check(Hopper)
    run = bb.train(Hopper, iterations=150, live=8080)
    print(bb.evaluate(Hopper, run.policy))
    print("open", run.record(seconds=10))
