"""Tag with two roles: one fast tagger hunts two runners. Each role learns its own policy."""
import numpy as np
import bourbon as bb

SIZE = 4.0  # half width of the arena
PILLARS = [(-1.7, -1.7), (1.7, 1.7), (-1.7, 1.7), (1.7, -1.7)]
WAYS = {"stay": (0, 0), "east": (1, 0), "north": (0, 1), "west": (-1, 0), "south": (0, -1)}
PLAYERS = [("tagger", 0), ("runner", 0), ("runner", 1)]

world = bb.World("tag", dt=0.01)
for x, y, w, d in [(SIZE, 0, .2, 2 * SIZE), (-SIZE, 0, .2, 2 * SIZE),
                   (0, SIZE, 2 * SIZE, .2), (0, -SIZE, 2 * SIZE, .2)]:
    world.fixed.box((w, d, .4), at=(x, y, .2), friction=0, color="gray")
for x, y in PILLARS:
    world.fixed.box((.9, .9, .6), at=(x, y, .3), friction=0, color="green")
for role, i in PLAYERS:
    name = f"{role}{i}"
    p = world.body(name, at=(0, 0, .26)).slide(f"{name}_x", "x", damping=4).slide(f"{name}_y", "y", damping=4)
    p.sphere(.25, mass=1, friction=0, color="red" if role == "tagger" else "blue")


@bb.task(world, control_hz=10, seconds=15, roles={"tagger": 1, "runner": 2})
class Tag:
    actions = {"tagger": 2}                        # push in any direction
    choices = {"runner": {"run": list(WAYS)}}      # pick one of five
    memory = {"caught": 2, "new": 2}
    view = 11

    def reset(self, s, rng):
        s.q[:, :2] = rng.uniform(-.8, .8, (s.n, 2))
        side = rng.choice([-1, 1], (s.n, 2))
        s.q[:, 2::2] = 3.0 * side
        s.q[:, 3::2] = rng.uniform(-3, 3, (s.n, 2))
        s.caught[:] = s.new[:] = 0

    def control(self, s):
        force = np.zeros((s.n, 3))
        a = s.action["tagger"][:, 0]
        force[:, :2] = 14 * a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1)
        s.push("tagger0", force)
        for i in range(2):
            way = sum(np.outer(s.chose("run", k, "runner")[:, i], d) for k, d in WAYS.items())
            force = np.zeros((s.n, 3))
            force[:, :2] = 11 * way * (1 - s.caught[:, i:i + 1])  # the caught stand still
            s.push(f"runner{i}", force)

    def gaps(self, s):
        t = s.body("tagger0").position
        return np.stack([np.linalg.norm(s.body(f"runner{i}").position - t, axis=1)
                         for i in range(2)], 1)

    def terminated(self, s):  # runs once per step, before reward
        s.new[:] = (self.gaps(s) < .6) & (s.caught == 0)
        s.caught[:] = np.maximum(s.caught, s.new)
        return s.caught.all(1)

    def observe(self, s, role, me):
        order = [(role, me)] + [p for p in PLAYERS if p != (role, me)]
        own = s.body(f"{role}{me}").position[:, :2]
        out = [own / SIZE]
        for r, i in order:
            b = s.body(f"{r}{i}")
            out += [(b.position[:, :2] - own) / SIZE, b.velocity[:, :2] / 3]
            if r == "runner":
                out.append(s.caught[:, i])
        return out

    def reward(self, s, role, me):
        if role == "tagger":
            free = np.where(s.caught == 0, self.gaps(s), np.inf).min(1)
            near = np.where(np.isfinite(free), free, 0)
            return 5 * s.new.sum(1) - .02 * near - .05
        return .1 * (s.caught[:, me] == 0) - 3 * s.new[:, me]

    def camera(self, s):
        return (0, 0, 0)


def catches(policy, games=200):
    """Mean number of runners caught per game."""
    env = bb.make(Tag, games, seed=5)
    obs, total, over = env.reset(5), np.zeros(games), np.zeros(games, bool)
    for _ in range(env.max_steps):
        obs, reward, term, trunc, _ = env.step(policy(obs))
        total += (reward["tagger"] > 2) * np.where(reward["tagger"] > 7, 2, 1) * ~over
        over |= term["tagger"] | trunc["tagger"]
    return total.mean()


if __name__ == "__main__":
    bb.check(Tag)
    run = bb.train(Tag, iterations=250, live=8080)
    rng = np.random.default_rng(0)
    lost = {"tagger": lambda o: rng.uniform(-1, 1, (len(o), 2)),
            "runner": lambda o: rng.integers(0, 5, (len(o), 1))}
    for tagger in ("trained", "random"):
        for runner in ("trained", "random"):
            p = bb.Policies(tagger=(run.policy if tagger == "trained" else lost)["tagger"],
                            runner=(run.policy if runner == "trained" else lost)["runner"])
            print(f"{tagger:7} tagger, {runner:7} runners: {catches(p):.2f} of 2 caught")
    print("open", run.record(seconds=15))
