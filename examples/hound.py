"""A four-legged robot from an MJCF file, the format of MuJoCo, learns to run."""
import numpy as np
import bourbon as bb

LEG = """
      <body name="{n}_thigh" pos="{x} {y} 0">
        <joint name="{n}_hip" class="hip"/>
        <geom fromto="0 0 0 0 0 -.16" size=".022" mass=".4"/>
        <body name="{n}_shin" pos="0 0 -.16">
          <joint name="{n}_knee" class="knee"/>
          <geom fromto="0 0 0 0 0 -.16" size=".014" mass=".1"/>
          <geom class="foot" pos="0 0 -.16"/>
        </body>
      </body>"""
LEGS = {"fl": (.2, .1), "fr": (.2, -.1), "rl": (-.2, .1), "rr": (-.2, -.1)}
MJCF = """<mujoco model="hound">
  <compiler angle="radian"/>
  <option timestep="0.004"/>
  <default>
    <geom type="capsule" rgba=".9 .75 .2 1"/>
    <joint axis="0 1 0" damping=".5" armature=".01" frictionloss=".1"/>
    <position kp="30" forcerange="-15 15"/>
    <default class="hip"><joint range="-.6 1.8"/><position ctrlrange="0 1.4"/></default>
    <default class="knee"><joint range="-2.4 -.3"/><position ctrlrange="-2.1 -.7"/></default>
    <default class="foot"><geom type="sphere" size=".025" mass=".05" friction="1" rgba=".85 .25 .2 1"/></default>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 .1" friction=".8"/>
    <body name="trunk" pos="0 0 .27">
      <freejoint/>
      <geom type="box" size=".24 .07 .05" mass="5"/>""" + "".join(
    LEG.format(n=n, x=x, y=y) for n, (x, y) in LEGS.items()) + """
    </body>
  </worldbody>
  <actuator>""" + "".join(f"""
    <position joint="{n}_hip" class="hip"/><position joint="{n}_knee" class="knee"/>""" for n in LEGS) + """
  </actuator>
  <keyframe><key name="stand" qpos="0 0 .27 1 0 0 0""" + " .7 -1.4" * 4 + '" ctrl="' + ".7 -1.4 " * 4 + """"/></keyframe>
</mujoco>"""

# Or a file: bb.load_mjcf("robot.xml"). Servos and their ranges come from it.
world = bb.load_mjcf(MJCF, keyframe="stand")


@bb.task(world, control_hz=50, seconds=10)
class Run:
    view = 2.5

    def reset(self, s, rng):
        for n in LEGS:
            s.set(f"{n}_hip", .7 + rng.uniform(-.1, .1, s.n))

    def observe(self, s):
        trunk = s.body("trunk")
        return [trunk.position[:, 1:], trunk.up, trunk.to_local(trunk.velocity), trunk.to_local((1, 0, 0)),
                trunk.angular_velocity / 5, s.q[:, 7:], s.v[:, 6:] / 10, s.last_action]

    def reward(self, s):
        trunk = s.body("trunk")
        smooth = np.square(s.action - s.last_action).mean(1)
        return np.minimum(trunk.velocity[:, 0], 2) + .2 - np.abs(trunk.position[:, 1]) - .1 * smooth

    def terminated(self, s):  # fell over
        trunk = s.body("trunk")
        return (trunk.up[:, 2] < .5) | (trunk.position[:, 2] < .13)

    def metrics(self, s):
        return {"meters": s.body("trunk").position[:, 0]}

    def camera(self, s):
        return s.body("trunk").position


if __name__ == "__main__":
    bb.check(Run)
    print("random:", bb.evaluate(Run, "random"))
    run = bb.train(Run, iterations=150, live=True)
    print("trained:", bb.evaluate(Run, run))
    run.show()
