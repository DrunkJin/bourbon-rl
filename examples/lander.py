"""2D moon lander with three on/off engines. Shows thrust in the craft's own frame and success."""
import numpy as np
import bourbon as bb

world = bb.World("moon", dt=.01, gravity=(0, 0, -1.62), ground=False)
world.fixed.box((16, 2, .4), at=(0, 0, -.4), color="gray")
world.body("pad").box((2, 1, .2), color="green")  # no joints: stands still where reset() puts it
ship = world.body("ship", planar=True)  # joints ship_x, ship_z, ship_angle
ship.box((.7, .5, .6), mass=1, color="orange")
for x in (-.35, .35):
    ship.capsule((x * .8, 0, -.25), (x * 1.3, 0, -.5), radius=.05, mass=.05, color="white")


@bb.task(world, control_hz=10, seconds=12)
class Lander:
    choices = {"main": ["off", "on"], "left": ["off", "on"], "right": ["off", "on"]}
    view = 9

    def reset(self, s, rng):
        s.place("pad", np.outer(rng.uniform(-3, 3, s.n), [1, 0, 0]) + [0, 0, -.1])
        s.set("ship_x", rng.uniform(-2, 2, s.n), rng.uniform(-.5, .5, s.n))
        s.set("ship_z", 4)
        s.set("ship_angle", rng.uniform(-.2, .2, s.n))

    def control(self, s):
        ship, zero = s.body("ship"), np.zeros(s.n)
        side = 1.0 * s.chose("left", "on") - 1.0 * s.chose("right", "on")
        thrust = np.stack([side, zero, 4.0 * s.chose("main", "on")], 1)
        # push() takes world axes, so turn the thrust with the ship. Torque is about y.
        s.push("ship", ship.to_world(thrust), torque=np.outer(.15 * side, [0, 1, 0]))

    def offset(self, s):
        return s.body("pad").position[:, 0] - s.angle("ship_x")

    def observe(self, s):
        return [self.offset(s) / 3, s.angle("ship_z") / 3, s.speed("ship_x"), s.speed("ship_z"),
                s.angle("ship_angle") * 2, s.speed("ship_angle")]

    def succeeded(self, s):  # ends the episode as a success; it wins over terminated()
        return (s.touching("ship", "pad") & (s.impact("ship", "pad") < .7)
                & (np.abs(self.offset(s)) < .8) & (np.abs(s.angle("ship_angle")) < .15))

    def terminated(self, s):  # any other touch is a crash
        return (s.body("ship").contact_force.any(1) | (s.angle("ship_z") > 6)
                | (np.abs(s.angle("ship_angle")) > 1.2))

    def reward(self, s):
        far, high = np.abs(self.offset(s)), np.maximum(s.angle("ship_z") - .5, 0)
        sink = -.25 - .4 * high  # slower near the ground
        good = .05 * (np.exp(-np.square(s.speed("ship_z") - sink) * 2) + np.exp(-far)
                      + np.exp(-10 * np.square(s.angle("ship_angle"))) - 3)
        won = self.succeeded(s)
        return good + 10.0 * won - 5.0 * (self.terminated(s) & ~won)

    def metrics(self, s):
        return {"impact": s.impact("ship", "pad")}

    def camera(self, s):
        return (0, 0, 1.8)


if __name__ == "__main__":
    bb.check(Lander)
    print("random:", bb.evaluate(Lander, "random"))
    run = bb.train(Lander, iterations=60, live=True)
    print("trained:", bb.evaluate(Lander, run))
    run.show()
