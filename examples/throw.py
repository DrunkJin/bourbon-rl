"""A three-joint arm swats a ball thrown at it. Shows how to launch a free body."""
import numpy as np
import bourbon as bb

FLIGHT = .8  # seconds until the ball reaches the arm

world = bb.World("throw", dt=.004)
world.fixed.box((.4, .4, .5), at=(0, 0, .25), color="gray", collide=False)
arm = world.body("shoulder", at=(0, 0, .5)).hinge("turn", "z", (-2, 2), damping=2, armature=.05)
arm.sphere(.1, mass=1, color="black", collide=False)
upper = arm.body("upper").hinge("lift", "y", (-2, 1), damping=2, armature=.05)
upper.capsule((0, 0, 0), (.5, 0, 0), radius=.05, mass=1, color="orange", collide=False)
fore = upper.body("fore", at=(.5, 0, 0)).hinge("elbow", "y", (-2.4, 2.4), damping=1, armature=.02)
fore.capsule((0, 0, 0), (.4, 0, 0), radius=.04, mass=.5, color="orange", collide=False)
fore.sphere(.13, mass=.2, at=(.45, 0, 0), bounce=.8, color="red")
world.body("ball", free=True).sphere(.08, mass=.05, color="white")
world.servo("turn", 80, force=60, span=1.5)
world.servo("lift", 80, force=60, home=-.6, span=1.2).servo("elbow", 40, force=30, home=.8, span=1.4)


@bb.task(world, control_hz=50, seconds=1.4)
class Throw:
    view = 4

    def reset(self, s, rng):
        angle = rng.uniform(-1, 1, s.n)
        start = np.stack([4 * np.cos(angle), 4 * np.sin(angle), rng.uniform(.5, 1.5, s.n)], 1)
        aim = np.stack([.6 * np.cos(angle), .6 * np.sin(angle), rng.uniform(.5, 1.1, s.n)], 1)
        velocity = (aim - start) / FLIGHT + np.array([0, 0, .5 * 9.81 * FLIGHT])
        s.place("ball", start, velocity=velocity)

    def hand(self, s):
        return s.body("fore").point((.45, 0, 0))

    def observe(self, s):
        b = s.body("ball")
        return [s.q[:, :3], s.v[:, :3] / 5, b.position - self.hand(s), b.position, b.velocity / 5]

    def hit(self, s):
        return s.touching("ball", "fore")

    def reward(self, s):  # no reward for merely staying alive, or it would avoid the ball
        gap = np.linalg.norm(s.body("ball").position - self.hand(s), axis=1)
        return .1 * np.exp(-3 * gap) + 10.0 * self.hit(s) - .01 * np.square(s.action - s.last_action).sum(1)

    def terminated(self, s):
        return self.hit(s)

    def metrics(self, s):
        return {"hit": self.hit(s)}

    def camera(self, s):
        return (.8, 0, .6)


if __name__ == "__main__":
    bb.show(world)
    bb.check(Throw)
    print("random:", bb.evaluate(Throw, "random"))
    run = bb.train(Throw, iterations=100, live=True)
    print("trained:", bb.evaluate(Throw, run))
    run.show()
