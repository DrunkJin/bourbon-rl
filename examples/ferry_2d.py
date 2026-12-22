"""A 2D platform game with moving platforms: wait for the ferry, then ride the lift to the top."""
import numpy as np
import bourbon as bb

world = bb.World("ferry", dt=.01, ground=False)
world.fixed.box((4, 2, 1), at=(-2, 0, -.5), color="green")  # from x = -4 to 0
world.fixed.box((4, 2, 1), at=(11, 0, 2.5), color="green")  # from x = 9 to 13, top at z = 3
# Bodies without joints stand still until control() moves them.
world.body("ferry").box((1.6, 2, .3), color="orange")
world.body("lift").box((1.6, 2, .3), color="blue")
player = world.body("player", at=(0, 0, .3)).slide("x", "x").slide("z", "z")
player.capsule((0, 0, 0), (0, 0, .5), radius=.3, mass=1, friction=1, color="red")


@bb.task(world, control_hz=20, seconds=15)
class Ferry:
    view = 13
    choices = {"run": ["left", "stay", "right"], "jump": ["no", "yes"]}
    memory = {"phase": 2}

    def reset(self, s, rng):
        s.set("x", rng.uniform(-3, -1, s.n))
        s.phase[:] = rng.uniform(0, 2 * np.pi, (s.n, 2))
        ferry, lift = self.path(0, s.phase)
        s.place("ferry", ferry)
        s.place("lift", lift)

    def path(self, time, phase):
        """Where both platforms are: the ferry goes left and right, the lift up and down."""
        a, b = np.sin(1.2 * time + phase[:, 0]), np.sin(1.2 * time + phase[:, 1])
        return (np.stack([3.1 + 1.9 * a, 0 * a, 0 * a - .15], 1),
                np.stack([0 * b + 7.8, 0 * b, 1.4 + 1.5 * b], 1))

    def control(self, s):
        ferry, lift = self.path(s.time + s.dt, s.phase)  # where to be at the end of this step
        s.move("ferry", position=ferry)
        s.move("lift", position=lift)
        want = 4.0 * s.chose("run", "right") - 4.0 * s.chose("run", "left") + self.ground_speed(s)
        force = np.zeros((s.n, 3))
        force[:, 0] = 10 * (want - s.speed("x"))
        force[:, 2] = 110 * (s.chose("jump", "yes") & self.standing(s))
        s.push("player", force)

    def ground_speed(self, s):  # "stay" means: stay on what carries you
        return s.touching("player", "ferry") * s.body("ferry").velocity[:, 0]

    def standing(self, s):
        return s.body("player").contact_force[:, 2] > 1

    def observe(self, s):
        p = s.body("player").position
        parts = [s.body("ferry"), s.body("lift")]
        return [p[:, ::2] / 5, s.v / 5, self.standing(s)] + [
            x for b in parts for x in ((b.position - p)[:, ::2] / 3, b.velocity[:, ::2] / 2)]

    def succeeded(self, s):
        return (s.angle("x") > 9.3) & (s.angle("z") > 2.8) & self.standing(s)

    def terminated(self, s):
        return s.angle("z") < -1.5

    def reward(self, s):
        # Too much reward for speed, and it runs into the gap; too little, and it never dares.
        return .05 * s.speed("x") - .01 + 20.0 * self.succeeded(s) - 5.0 * self.terminated(s)

    def camera(self, s):
        return (4.5, 0, 1.5)


if __name__ == "__main__":
    bb.check(Ferry)
    print("random:", bb.evaluate(Ferry, "random"))
    run = bb.train(Ferry, iterations=120, entropy=.01, live=True)
    print("trained:", bb.evaluate(Ferry, run))
    run.show(seconds=15)
