"""Pong for two: each side has its own policy and three buttons."""
import numpy as np
import bourbon as bb

LONG, WIDE, SPEED = 3.0, 2.0, 6.0  # half length and half width of the table (m), ball speed (m/s)

world = bb.World("pong", gravity=(0, 0, 0), ground=False)  # seen from above, so no gravity
world.fixed.box((2 * LONG + 1, 2 * WIDE + .4, .1), at=(0, 0, -.2), color="black", collide=False)
for y in (-WIDE - .1, WIDE + .1):
    world.fixed.box((2 * LONG + 1, .2, .3), at=(0, y, 0), friction=0, color="gray")
ball = world.body("ball").slide("ball_x", "x").slide("ball_y", "y")
ball.sphere(.12, mass=.1, friction=0, bounce=1, color="white")
for side, x, color in (("left", -LONG, "red"), ("right", LONG, "blue")):
    paddle = world.body(side, at=(x, 0, 0)).slide(side, "y", limits=(-1.6, 1.6))
    paddle.capsule((0, -.3, 0), (0, .3, 0), radius=.12, mass=2, friction=0, color=color)


@bb.task(world, control_hz=20, seconds=20, roles={"left": 1, "right": 1})
class Pong:
    choices = {"left": {"move": ["up", "stay", "down"]}, "right": {"move": ["up", "stay", "down"]}}
    memory = {"hits": 1}
    view = 7

    def reset(self, s, rng):
        angle = rng.uniform(-.8, .8, s.n) + np.pi * rng.integers(0, 2, s.n)
        s.set("ball_x", 0, SPEED * np.cos(angle))
        s.set("ball_y", rng.uniform(-1, 1, s.n), SPEED * np.sin(angle))
        s.hits[:] = 0

    def control(self, s):
        for side in ("left", "right"):
            want = 4.0 * s.chose("move", "up", side)[:, 0] - 4.0 * s.chose("move", "down", side)[:, 0]
            s.push(side, np.outer(40 * (want - s.speed(side)), [0, 1, 0]))
        v = s.body("ball").velocity  # keep the ball at full speed, and never straight up and down
        way = v + np.outer(np.where(v[:, 0] < 0, -1, 1), [1, 0, 0])
        s.push("ball", .5 * (SPEED * way / np.linalg.norm(way, axis=1, keepdims=True) - v))

    def observe(self, s, role, me):
        x = 1 if role == "right" else -1  # both sides see the table from their own end
        other = "left" if role == "right" else "right"
        return [x * s.angle("ball_x") / LONG, s.angle("ball_y") / WIDE, x * s.speed("ball_x") / SPEED,
                s.speed("ball_y") / SPEED, s.angle(role) / WIDE, s.angle(other) / WIDE]

    def returned(self, s, side):
        return s.touching("ball", side)

    def terminated(self, s):  # runs once per step, before reward
        s.hits[:, 0] += self.returned(s, "left") | self.returned(s, "right")
        return np.abs(s.angle("ball_x")) > LONG + .4

    def reward(self, s, role, me):
        x = s.angle("ball_x") * (1 if role == "right" else -1)
        near = np.exp(-np.square(s.angle("ball_y") - s.angle(role)) * 4)
        return .02 * near + .3 * self.returned(s, role) - 2.0 * (x > LONG + .4) + 1.0 * (x < -LONG - .4)

    def metrics(self, s):
        return {"left_wins": s.angle("ball_x") > LONG + .4, "right_wins": s.angle("ball_x") < -LONG - .4,
                "hits": s.hits[:, 0]}

    def camera(self, s):
        return (0, 0, 0)


if __name__ == "__main__":
    bb.check(Pong)
    run = bb.train(Pong, iterations=100, live=True)
    left, right = run.policy["left"], run.policy["right"]
    print("trained left, random right:", bb.evaluate(Pong, {"left": left, "right": "random"}))
    print("random left, trained right:", bb.evaluate(Pong, {"left": "random", "right": right}))
    print("both trained:              ", bb.evaluate(Pong, run))
    run.show(seconds=15)
