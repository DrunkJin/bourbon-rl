"""Two players push each other out of a ring. One policy learns by playing against itself."""
import numpy as np
import bourbon as bb

RING = 2.0
NAMES = ("red", "blue")

world = bb.World("sumo")
for i in range(32):  # ring markers, only for looks
    a = 2 * np.pi * i / 32
    world.fixed.sphere(.05, at=(RING * np.cos(a), RING * np.sin(a), 0), color="white", collide=False)
for name, x in zip(NAMES, (-1, 1)):
    p = world.body(name, at=(x, 0, .32)).slide(f"{name}_x", "x", damping=2)
    p.slide(f"{name}_y", "y", damping=2)
    p.sphere(.3, mass=1, bounce=.5, color=name)


@bb.task(world, control_hz=20, seconds=10, agents=2)
class Sumo:
    view = 6
    actions = 2  # push along x and y

    def reset(self, s, rng):
        s.q += rng.uniform(-.5, .5, s.q.shape)

    def control(self, s):
        for i, name in enumerate(NAMES):
            force = np.zeros((s.n, 3))
            force[:, :2] = 10 * s.action[:, i]
            s.push(name, force)

    def camera(self, s):
        return (0, 0, 0)

    def distance(self, s, i):
        return np.linalg.norm(s.body(NAMES[i]).position[:, :2], axis=1)

    def observe(self, s, me):
        a, b = s.body(NAMES[me]), s.body(NAMES[1 - me])
        return [a.position[:, :2], a.velocity[:, :2] / 3,
                b.position[:, :2] - a.position[:, :2], b.velocity[:, :2] / 3]

    def reward(self, s, me):
        mine, other = self.distance(s, me), self.distance(s, 1 - me)
        return .05 * (other - mine) + 5.0 * (other > RING) - 5.0 * (mine > RING)

    def terminated(self, s):
        return (self.distance(s, 0) > RING) | (self.distance(s, 1) > RING)


def versus_random(policy, matches=200):
    """Wins and losses of the policy (red) against random pushes (blue)."""
    env, rng = bb.make(Sumo, matches, seed=5), np.random.default_rng(5)
    obs, wins, losses = env.reset(5), 0, 0
    for _ in range(env.max_steps):
        a = policy(obs)
        a[1::2] = rng.uniform(-1, 1, a[1::2].shape)
        obs, reward, term, *_ = env.step(a)
        wins += ((reward[::2] > 2) & term[::2]).sum()
        losses += ((reward[::2] < -2) & term[::2]).sum()
    return int(wins), int(losses)


if __name__ == "__main__":
    bb.check(Sumo)
    run = bb.train(Sumo, iterations=120, live=8080)
    print("against random pushes: %d wins, %d losses" % versus_random(run.policy))
    print("open", run.record(seconds=10))
