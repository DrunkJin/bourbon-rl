"""Drive a rear-wheel-drive car with front steering to a random goal."""
import numpy as np
import bourbon as bb

world = bb.World("car", dt=0.005)
car = world.body("car", at=(0, 0, .36), free=True)
car.box((1.6, .7, .25), mass=20, color="blue").box((.8, .6, .25), mass=2, at=(-.1, 0, .25), color="white")
for side, y in (("left", .45), ("right", -.45)):
    knuckle = car.body(f"steer_{side}", at=(.55, y, -.1))
    knuckle.hinge(f"steer_{side}", "z", (-.6, .6), damping=1, armature=.05)
    knuckle.sphere(.05, mass=.5, collide=False, color="gray")
    knuckle.body(f"front_{side}").hinge(f"front_{side}", "y").sphere(.25, mass=1, friction=1.2, color="black")
    car.body(f"rear_{side}", at=(-.55, y, -.1)).hinge(f"rear_{side}", "y", damping=.05).sphere(
        .25, mass=1, friction=1.2, color="black")
world.servo("steer_left", 60, force=30, span=.5).servo("steer_right", 60, force=30, span=.5)
world.motor("rear_left", 12).motor("rear_right", 12)


@bb.task(world, control_hz=20, seconds=12)
class Drive:
    view = 7
    actions = 2  # steering, throttle
    memory = {"goal": 3}

    def reset(self, s, rng):
        angle, far = rng.uniform(-np.pi, np.pi, s.n), rng.uniform(4, 10, s.n)
        s.goal[:] = np.stack([far * np.cos(angle), far * np.sin(angle), 0 * far + .3], 1)

    def control(self, s):
        steer, throttle = .5 * s.action[:, 0], s.action[:, 1]
        return np.stack([steer, steer, throttle, throttle], 1)

    def to_goal(self, s):
        return s.goal - s.body("car").position

    def observe(self, s):
        c, d = s.body("car"), self.to_goal(s)
        far = np.linalg.norm(d[:, :2], axis=1, keepdims=True)
        return [c.to_local(d / np.maximum(far, .1)), far / 10, c.to_local(c.velocity) / 5,
                c.to_local(c.angular_velocity), c.up, s.angle("steer_left")]

    def reward(self, s):
        d = self.to_goal(s)[:, :2]
        far = np.linalg.norm(d, axis=1)
        closing = (s.body("car").velocity[:, :2] * d).sum(1) / np.maximum(far, .1)
        return .1 * closing + 1.0 * (far < 1) - .01 * np.square(s.action).sum(1)

    def terminated(self, s):
        return s.body("car").up[:, 2] < .3

    def goal(self, s):
        return s.goal


def arrival_rate(policy, n=200):
    """Share of episodes that get within 1 m of the goal."""
    env = bb.make(Drive, n, seed=7)
    obs, reached = env.reset(7), np.zeros(n, bool)
    for _ in range(env.max_steps - 1):
        obs, *_ = env.step(policy(obs))
        reached |= np.linalg.norm(env.task.to_goal(env.state)[:, :2], axis=1) < 1
    return reached.mean()


if __name__ == "__main__":
    bb.check(Drive)
    run = bb.train(Drive, iterations=200, live=8080)
    print("arrived: %.0f%%" % (100 * arrival_rate(run.policy)))
    print("open", run.record(seconds=12))
