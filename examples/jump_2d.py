"""A 2D platform game: run and jump across gaps with left/right and jump buttons."""
import numpy as np
import bourbon as bb

EDGES = [(-2, 3), (4.5, 8), (9.8, 12), (13.2, 17), (19, 40)]  # platforms from x0 to x1

world = bb.World("jump", ground=False)
for a, b in EDGES:
    world.fixed.box((b - a, 2, 1), at=((a + b) / 2, 0, -.5), friction=0, color="green")
player = world.body("player", at=(0, 0, .3)).slide("x", "x").slide("z", "z")
player.capsule((0, 0, 0), (0, 0, .5), radius=.3, mass=1, friction=0, color="red")

STARTS, ENDS = np.array(EDGES).T


@bb.task(world, control_hz=20, seconds=8)
class Jump:
    view = 9
    choices = {"run": ["left", "stay", "right"], "jump": ["no", "yes"]}

    def control(self, s):
        want = 5.0 * s.chose("run", "right") - 5.0 * s.chose("run", "left")
        force = np.zeros((s.n, 3))
        force[:, 0] = 10 * (want - s.speed("x"))
        force[:, 2] = 110 * (s.chose("jump", "yes") & self.standing(s))  # one step: about 5 m/s
        s.push("player", force)

    def standing(self, s):
        return s.body("player").contact_force[:, 2] > 1

    def observe(self, s):
        x = s.angle("x")
        i = np.minimum((x[:, None] > ENDS).sum(1), len(EDGES) - 1)  # platform now or next
        j = np.minimum(i + 1, len(EDGES) - 1)
        gap = np.stack([STARTS[i] - x, ENDS[i] - x, STARTS[j] - x], 1)
        return [np.clip(gap, -5, 5), s.angle("z"), s.v / 5, self.standing(s)]

    def reward(self, s):
        return s.speed("x") / 5 - 5.0 * self.terminated(s)

    def terminated(self, s):
        return s.angle("z") < -1

    def camera(self, s):
        return s.body("player").position


if __name__ == "__main__":
    bb.check(Jump)
    run = bb.train(Jump, iterations=100, live=8080)
    print(bb.evaluate(Jump, run.policy))
    print("open", run.record(seconds=8))
