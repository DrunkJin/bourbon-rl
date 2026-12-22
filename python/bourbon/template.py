"""My first task: balance a pole on a cart.

    python THIS_FILE          look at it, check it, train it, and watch
"""
import numpy as np
import bourbon as bb

# 1. The world. Lengths in meters, masses in kilograms, z points up.
world = bb.World("cart", ground=False)
cart = world.body("cart").slide("x", axis="x", limits=(-2, 2)).box((.3, .2, .1), mass=1, color="blue")
pole = cart.body("pole").hinge("tilt", axis="y")
pole.capsule((0, 0, 0), (0, 0, .8), radius=.03, mass=.1, color="orange")
world.motor("x", force=20)  # one action between -1 and 1


# 2. The task. `s` holds many copies of the world at once: s.angle("tilt") is an array with one
#    number per copy, so write formulas for arrays (np.abs, not abs; & and |, not and/or).
@bb.task(world, control_hz=50, seconds=10)
class Balance:
    def reset(self, s, rng):  # how an episode starts
        s.set("tilt", rng.uniform(-.1, .1, s.n))

    def observe(self, s):  # what the policy sees
        return [s.angle("x"), s.speed("x"), s.angle("tilt"), s.speed("tilt")]

    def reward(self, s):  # what is good, about 1 per step
        return 1 - np.abs(s.angle("tilt")) - .1 * np.abs(s.angle("x"))

    def terminated(self, s):  # when the episode has failed
        return np.abs(s.angle("tilt")) > .5


# 3. Train and watch.
if __name__ == "__main__":
    bb.show(world)                # the world on its own
    bb.check(Balance)             # finds common mistakes
    run = bb.train(Balance, iterations=60, live=True)
    print(bb.evaluate(Balance, run))
    bb.show(run)                  # the trained policy
