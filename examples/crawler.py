"""A robot from URDF that crawls over bumpy ground, then trains further from its saved run."""
import numpy as np
import bourbon as bb

LEG = """
  <link name="{n}">
    <inertial><origin xyz="0 0 -.07"/><mass value=".15"/>
      <inertia ixx=".0004" iyy=".0004" izz=".0002" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><origin xyz="0 0 -.13"/><geometry><sphere radius=".05"/></geometry></collision>
  </link>
  <joint name="{n}_hip" type="continuous">
    <parent link="base"/><child link="{n}"/><origin xyz="{x} {y} 0"/><axis xyz="0 1 0"/>
    <limit effort=".7" velocity="30"/><dynamics damping=".03"/>
  </joint>"""
URDF = """<robot name="crawler">
  <link name="base">
    <inertial><mass value="1"/>
      <inertia ixx=".005" iyy=".024" izz=".028" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size=".5 .2 .1"/></geometry></collision>
  </link>""" + "".join(LEG.format(n=n, x=x, y=y) for n, x, y in (
    ("front_left", .2, .2), ("front_right", .2, -.2),
    ("rear_left", -.2, .2), ("rear_right", -.2, -.2))) + "\n</robot>"

world = bb.load_urdf(URDF, at=(0, 0, .22))  # or a file: bb.load_urdf("robot.urdf")
for joint, effort in world.efforts.items():  # URDF names no motors, so add them
    world.motor(joint, force=effort)
y, x = np.mgrid[-5:5.1:.1, -30:30.1:.1]  # heights[y, x]; the map is centered on (0, 0)
world.terrain(.02 * np.sin(9 * x) * np.cos(5 * y), cell=.1)
HIPS = list(world.efforts)


@bb.task(world, control_hz=25, seconds=10)
class Crawl:
    view = 3

    def reset(self, s, rng):
        for hip in HIPS:
            s.set(hip, rng.uniform(-.5, .5, s.n))

    def observe(self, s):
        base, hips = s.body("base"), np.stack([s.angle(h) for h in HIPS], 1)
        return [base.position[:, 1:], base.quaternion, base.velocity, base.angular_velocity / 5,
                np.sin(hips), np.cos(hips), np.stack([s.speed(h) for h in HIPS], 1) / 20]

    def reward(self, s):
        v = s.body("base").velocity
        return v[:, 0] - .3 * np.abs(v[:, 1]) - .3 * np.abs(s.body("base").position[:, 1])

    def terminated(self, s):  # upside down
        return s.body("base").up[:, 2] < 0

    def metrics(self, s):  # a number counts as it is at the end of the episode
        return {"meters": s.body("base").position[:, 0]}

    def camera(self, s):
        return s.body("base").position


if __name__ == "__main__":
    bb.check(Crawl)
    print("random:", bb.evaluate(Crawl, "random"))
    first = bb.train(Crawl, iterations=60, num_envs=64, live=True)
    print("trained:", bb.evaluate(Crawl, first))
    more = bb.train(Crawl, iterations=60, num_envs=64, resume=first)  # also: resume="runs/Crawl"
    print("trained further:", bb.evaluate(Crawl, more))
    more.show()
