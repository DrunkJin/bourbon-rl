"""MJCF files must mean here what they mean in MuJoCo."""
import warnings
from pathlib import Path

import numpy as np
import pytest

import bourbon as bb
from bourbon.world import FREE

# A robot that uses everything at once: nested classes, frames, angles in every notation, gears,
# springs with an offset, shifted joints, contact masks, and mass from shapes or given.
ROBOT = """<mujoco model="mix">
  <compiler angle="degree" eulerseq="XYz" autolimits="true"/>
  <option timestep="0.004" gravity="0 1 -9"/>
  <default>
    <geom density="700" friction="0.6"/>
    <default class="leg">
      <joint damping="0.3" armature="0.02" range="-60 80"/>
      <geom rgba="1 0 0 1" type="capsule"/>
      <general gaintype="fixed" biastype="affine" gainprm="40" biasprm="0 -40 -2" ctrlrange="-0.8 0.9"/>
      <default class="shin"><joint range="-90 10" stiffness="3" springref="-20" axis="0 1 0"/></default>
    </default>
    <default class="visual"><geom contype="0" conaffinity="0" density="0"/></default>
  </default>
  <asset><material name="blue" rgba="0 0 1 1"/></asset>
  <worldbody>
    <light pos="0 0 3"/>
    <geom name="floor" type="plane" size="5 5 .1" friction="0.9"/>
    <geom type="box" size=".1 .2 .3" pos="2 0 .3" euler="10 20 30" priority="1" friction=".3"/>
    <body name="trunk" pos="0 0 .8" euler="5 10 15" childclass="leg">
      <freejoint/>
      <inertial pos="0 .01 .02" mass="4" fullinertia=".05 .06 .07 .001 .002 .003"/>
      <geom type="box" size=".2 .1 .05" class="visual"/>
      <geom name="belly" type="box" size=".2 .1 .05" material="blue" condim="6"/>
      <frame pos=".2 0 0" axisangle="0 0 1 20">
        <body name="hip" pos="0 .1 0" xyaxes="0 1 0 -1 0 .1">
          <joint name="hip" axis="1 .2 0" pos="0 0 .02"/>
          <geom size=".03 .1" zaxis=".1 .2 -1"/>
          <geom type="ellipsoid" size=".02 .03 .04" class="visual" density="500"/>
          <body name="shin" pos="0 0 -.25">
            <joint name="knee" class="shin" ref="-30"/>
            <joint name="slip" type="slide" axis="0 0 1" range="-.05 .05" ref=".01" armature=".1"/>
            <geom name="shin" fromto="0 0 0 .02 0 -.2" size=".02"/>
            <geom type="box" fromto="0 0 0 .1 .05 -.2" size=".01" mass=".2"/>
            <geom type="cylinder" size=".02 .06" pos="0 0 -.2"/>
          </body>
        </body>
      </frame>
      <body name="tail" pos="-.2 0 0"><geom name="tail" fromto="0 0 0 -.2 0 0" size=".02" condim="1"/></body>
      <body name="arm" pos="0 -.15 0"><joint name="arm" axis="0 0 1"/><geom fromto="0 0 0 0 -.2 0" size=".02"/>
        <body name="hand" pos="0 -.25 0"><joint name="wrist"/><geom size=".02 .03" contype="2" conaffinity="4"/></body>
      </body>
    </body>
  </worldbody>
  <contact><exclude body1="trunk" body2="shin"/><pair geom1="shin" geom2="tail" friction="0.2"/></contact>
  <actuator>
    <general joint="hip" class="leg" gear="2"/>
    <motor joint="knee" gear="-30" ctrlrange="-1 .5"/>
    <position joint="slip" kp="200" kv="5" ctrlrange="-.03 .05"/>
    <velocity joint="arm" kv="3" ctrlrange="-2 2"/>
    <motor joint="wrist" gear="5" ctrlrange="-1 1" forcerange="-.5 .5"/>
  </actuator>
  <keyframe><key name="up" qpos="0 0 1 2 0 0 0 .3 -1 .02 .1 .2" ctrl=".2 .1 0 1 -.9"/></keyframe>
</mujoco>"""


def load(source, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bb.load_mjcf(source, **kw)


def rotation(mujoco, q):
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, np.asarray(q, float))
    return r.reshape(3, 3)


def test_everything_is_the_same_in_mujoco():
    mujoco = pytest.importorskip("mujoco")
    dt = 1e-5  # A tiny step gives the acceleration, with little left of our implicit damping.
    w = load(ROBOT, dt=dt)
    m = mujoco.MjModel.from_xml_string(ROBOT)
    m.opt.timestep, d = dt, mujoco.MjData(m)
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT

    assert w.joint_names() == ["trunk", "hip", "knee", "slip", "arm", "wrist"]
    for b in w.bodies[1:]:
        mass, com, (xx, yy, zz, xy, xz, yz) = b.mass_properties
        r = rotation(mujoco, m.body_iquat[b.index])
        inertia = r @ np.diag(m.body_inertia[b.index]) @ r.T
        assert mass == pytest.approx(m.body_mass[b.index])
        assert com == pytest.approx(m.body_ipos[b.index], abs=1e-9)
        assert np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) == pytest.approx(inertia, abs=1e-9)
    for b in w.bodies:  # In the order of the file.
        ours = [s[2] for s in b.shapes]
        theirs = [m.geom_pos[g] for g in range(m.ngeom) if m.geom_bodyid[g] == b.index]
        assert np.array(ours) == pytest.approx(np.array(theirs).reshape(-1, 3), abs=1e-9)

    # Which shapes may collide, and with how much friction.
    friction = {}
    for a, b, f in w._contacts.pairs(w):
        friction[tuple(sorted((w.bodies[a[0]].name, w.bodies[b[0]].name))) + (a[1], b[1])] = f
    of = lambda a, b: {f for k, f in friction.items() if k[:2] == tuple(sorted((a, b)))}
    assert of("trunk", "shin") == set() and of("trunk", "hip") == set()  # Excluded; parent and child.
    assert of("shin", "tail") == {.2, .6}  # The <pair>, and two shapes without one.
    assert of("world", "trunk") == {.9, .3} and of("world", "tail") == {.9, .3}  # Largest, or by priority.
    assert of("hand", "world") == set()  # Masks.

    rng = np.random.default_rng(0)
    ref = m.qpos0.copy()
    w.self_collision = False
    for b in w.bodies:  # Compare motion without contacts.
        b.shapes = []
    w._contacts = None
    s = bb.Sim(w)
    assert (s.nq, s.nv, s.nu) == (m.nq, m.nv, m.nu)
    for _ in range(10):
        q, v = s.q0.copy(), rng.uniform(-1, 1, s.nv)
        q[3:7] = rng.normal(size=4)
        q[3:7] /= np.linalg.norm(q[3:7])
        q[7:] = [rng.uniform(.8 * j["lo"] + .2 * j["hi"], .2 * j["lo"] + .8 * j["hi"])
                 for b in w.bodies for j in b.joints if j["kind"] != FREE]
        d.qpos[:7], d.qpos[7:] = q[:7], q[7:] + ref[7:]
        r = rotation(mujoco, q[3:7])
        d.qvel[:] = v
        d.qvel[3:6] = r.T @ v[3:6]  # MuJoCo turns free bodies in their own frame.
        lo, hi = m.actuator_ctrlrange.T
        d.ctrl[:] = c = rng.uniform(lo, hi)
        ours = [(40 * c[0]) / (40 * 2), c[1], c[2] - .01, c[3] / 2, c[4]]
        s.write([1], [q], [v])
        mujoco.mj_forward(m, d)
        assert s.read("position")[0] == pytest.approx(d.xpos, abs=1e-9)
        s.step([ours])
        a = d.qacc.copy()
        a[3:6] = r @ a[3:6]
        assert (s.read("v")[0] - v) / dt == pytest.approx(a, abs=2e-3 * np.abs(a).max())


@pytest.mark.parametrize("name", ["ant", "half_cheetah", "hopper", "walker2d_v5", "humanoid"])
def test_gymnasium_robots_are_the_same_in_mujoco(name):
    mujoco = pytest.importorskip("mujoco")
    gymnasium = pytest.importorskip("gymnasium")
    path = str(Path(gymnasium.__file__).parent / "envs" / "mujoco" / "assets" / f"{name}.xml")
    dt = 1e-6
    w, m = load(path, dt=dt), mujoco.MjModel.from_xml_path(path)
    m.opt.timestep, m.opt.integrator, d = dt, mujoco.mjtIntegrator.mjINT_EULER, mujoco.MjData(m)
    assert [b.mass_properties[0] for b in w.bodies[1:]] == pytest.approx(m.body_mass[1:])

    weld, parent, pairs = m.body_weldid, m.body_parentid, 0
    for i in range(m.ngeom):
        for j in range(i):
            a, b = weld[m.geom_bodyid[i]], weld[m.geom_bodyid[j]]
            near = a == b or (a and b and (weld[parent[a]] == b or weld[parent[b]] == a))
            masks = (m.geom_contype[i] & m.geom_conaffinity[j]) | (m.geom_contype[j] & m.geom_conaffinity[i])
            pairs += bool(masks and not near)
    assert len(w._contacts.pairs(w)) == pairs > 0

    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    for b in w.bodies:  # Compare motion without contacts.
        b.shapes = []
    w._contacts = None
    s, rng = bb.Sim(w), np.random.default_rng(0)
    assert (s.nq, s.nv, s.nu) == (m.nq, m.nv, m.nu)
    joints = [j for b in w.bodies for j in b.joints]
    for _ in range(5):
        q, v, c = s.q0.copy(), rng.uniform(-1, 1, s.nv), rng.uniform(-1, 1, s.nu)
        for j in joints:
            if j["lo"] < j["hi"]:
                q[s.q_of[j["name"]]] = rng.uniform(.8 * j["lo"] + .2 * j["hi"], .2 * j["lo"] + .8 * j["hi"])
        free = joints[0]["kind"] == FREE  # Stays upright, so both turn it in the same frame.
        d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, c * m.actuator_ctrlrange[:, 1]
        d.qpos[7 * free:] += m.qpos0[7 * free:]
        mujoco.mj_forward(m, d)
        s.write([1], [q], [v])
        assert s.read("position")[0] == pytest.approx(d.xpos, abs=1e-9)
        s.step([c])
        assert (s.read("v")[0] - v) / dt == pytest.approx(d.qacc, abs=1e-3 * np.abs(d.qacc).max())


def test_keyframes_and_actions():
    w = load(ROBOT, keyframe="up")
    s = bb.Sim(w)
    assert s.q0[:7] == pytest.approx([0, 0, 1, 1, 0, 0, 0])
    assert s.q0[7:] == pytest.approx([.3, -1 + np.radians(30), .01, .1, .2])
    assert w.start["knee"] == s.q0[8] and s.read("q")[0] == pytest.approx(s.q0)
    assert s.home[0] == pytest.approx([.1, .1, -.01, .5, -.9])
    by = {m["joint"]: m for m in w.motors}
    assert by["knee"]["gain"] == -30 and by["knee"]["range"] == pytest.approx((-1, .5))
    # Beyond the range of a motor nothing more happens.
    t = bb.Sim(w)
    s.step([[0, .5, 0, 0, 0]], 20)
    t.step([[0, 9, 0, 0, 0]], 20)
    assert (s.read("q") == t.read("q")).all()
    with pytest.raises(ValueError, match="no keyframe 'down'; the file has 'up'"):
        load(ROBOT, keyframe="down")
    # Without a keyframe: the pose of the file, moved into the limits. Action 0 keeps servos there.
    w = load('<mujoco><worldbody><body><joint name="j" range="30 70"/><geom size=".1"/></body></worldbody>'
             '<actuator><position joint="j" kp="5"/></actuator></mujoco>')
    assert w.start["j"] == pytest.approx(np.radians(30)) == w.motors[0]["home"]


def test_a_task_runs_on_a_loaded_robot(tmp_path):
    robot = load(ROBOT, keyframe=0)

    @bb.task(robot, control_hz=50, seconds=1)
    class Stand:
        def observe(self, s):
            return [s.q, s.v]

        def reward(self, s):
            return s.body("trunk").position[:, 2]

    env = bb.make(Stand, 4)
    assert env.act_dim == 5
    env.reset(seed=0)
    for _ in range(50):
        obs, *_ = env.step(np.ones((4, 5)))
    assert np.isfinite(obs).all()
    bb.train(Stand, iterations=1, num_envs=16, dir=tmp_path)


def test_what_is_not_supported_is_listed_together(tmp_path):
    text = """<mujoco><option viscosity=".1"/><asset><mesh name="m" file="m.stl"/></asset>
      <worldbody><body name="a"><joint name="j" type="ball"/><geom size=".1"/><geom name="shell" type="mesh" mesh="m"/></body>
      <body name="b"><joint name="k"/><inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
        <geom type="mesh" mesh="m" contype="0" conaffinity="0"/></body></worldbody>
      <equality><joint joint1="k"/></equality>
      <actuator><motor joint="j"/><motor name="m" joint="k" gear="2" ctrlrange="-1 1"/><muscle joint="k"/></actuator></mujoco>"""
    with pytest.raises(ValueError) as e:
        bb.load_mjcf(text)
    for part in ("viscosity", "'ball'", "mesh 'm'", "equality", "<muscle>", "strict=False"):
        assert part in str(e.value)
    assert "body 'b'" not in str(e.value)  # Meshes that are only looks do no harm.
    with pytest.warns(UserWarning, match="left out"):
        w = bb.load_mjcf(text, strict=False)
    assert w.joint_names() == ["k"] and [m["gain"] for m in w.motors] == [2]
    with pytest.raises(ValueError, match="'springiness'"):
        bb.load_mjcf('<mujoco><worldbody><body><joint springiness="1"/></body></worldbody></mujoco>')
    with pytest.raises(ValueError, match="use load_urdf"):
        bb.load_mjcf("<robot/>")


def test_included_files(tmp_path):
    (tmp_path / "parts").mkdir()
    (tmp_path / "parts" / "leg.xml").write_text(
        '<mujocoinclude><body name="leg"><joint name="j"/><geom size=".1" class="big"/></body></mujocoinclude>')
    (tmp_path / "robot.xml").write_text(
        '<mujoco><include file="classes.xml"/><worldbody><include file="parts/leg.xml"/></worldbody></mujoco>')
    (tmp_path / "classes.xml").write_text(
        '<mujoco><default><default class="big"><geom mass="3"/></default></default></mujoco>')
    w = bb.load_mjcf(tmp_path / "robot.xml")
    assert w.bodies[1].mass_properties[0] == 3
    with pytest.raises(ValueError, match="text cannot include"):
        bb.load_mjcf('<mujoco><include file="a.xml"/></mujoco>')


def slider(device="cpu", **joint):
    w = bb.World(dt=.002, ground=False, gravity=(0, 0, 0))
    w.body("block").slide("x", **joint).box((.1, .1, .1), mass=2)
    w.body("rod", at=(0, 1, 0)).hinge("turn", friction=.5).box((.2, .2, .2), mass=3)
    w.motor("x", 10)
    return bb.Sim(w, 3, device=device)


def test_dry_friction_holds_and_slows_down():
    s = slider(friction=4)
    # Less than the friction moves nothing; more moves by the difference; and it stops what slides.
    s.write([1, 1, 1], np.zeros((3, 2)), [[0, 0], [0, 0], [1, 3]])
    s.step([[.39], [.6], [0]], 100)
    t, x, v = .2, s.read("q")[:, 0], s.read("v")[:, 0]
    assert abs(x[0]) < 1e-15 and abs(v[0]) < 1e-15  # Nothing but rounding.
    assert v[1] == pytest.approx((6 - 4) / 2 * t)
    assert v[2] == pytest.approx(1 - 4 / 2 * t)
    turning = .5 / (3 * .2 ** 2 / 6)
    assert abs(s.read("v")[2, 1]) < 1e-15 and s.read("q")[2, 1] == pytest.approx(9 / 2 / turning, rel=.02)
    s.step(substeps=400)
    assert abs(s.read("v")[2, 0]) < 1e-15 and s.read("q")[2, 0] == pytest.approx(1 / 4, rel=.01)


def test_springs_pull_to_their_rest():
    s = slider(stiffness=50, damping=20, rest=.3)
    s.step(substeps=5000)
    assert s.read("q")[:, 0] == pytest.approx(.3)


def test_urdf_joints_have_dry_friction():
    w = bb.load_urdf('<robot name="r"><link name="a"/><link name="b"><inertial><mass value="1"/><inertia ixx="1" '
                     'iyy="1" izz="1"/></inertial></link><joint name="j" type="continuous"><parent link="a"/>'
                     '<child link="b"/><dynamics friction=".7" damping=".1"/></joint></robot>', floating=False)
    assert w.bodies[2].joints[0]["friction"] == .7


@pytest.mark.parametrize("motor, command", [
    ('<position joint="j" kp="4500" kv="450" forcerange="-87 87"/>', 1),
    ('<velocity joint="j" kv="50" ctrlrange="-3 3" forcerange="-30 30"/>', 2),
    ('<motor joint="j" gear="5" ctrlrange="-2 2" forcerange="-.2 .2"/>', 1.2)])
def test_limits_cut_the_whole_force_of_a_motor(motor, command):
    mujoco = pytest.importorskip("mujoco")
    text = (f'<mujoco><option timestep="1e-3" integrator="implicitfast"/><worldbody><body pos="0 0 2">'
            f'<joint name="j" axis="0 1 0" armature=".1"/><geom type="capsule" fromto="0 0 0 .4 0 0" size=".04" mass="3"/>'
            f"</body></worldbody><actuator>{motor}</actuator></mujoco>")
    m = mujoco.MjModel.from_xml_string(text.replace("1e-3", "1e-4"))
    d = mujoco.MjData(m)
    d.ctrl[:] = command
    w = load(text)
    s = bb.Sim(w)
    scale = 1 if w.motors[0]["kind"] == "position" else m.actuator_ctrlrange[0, 1]
    for _ in range(5):
        mujoco.mj_step(m, d, 1000)
        s.step([[command / scale]], 100)
        assert s.read("q")[0] == pytest.approx(d.qpos, abs=.01 * (1 + abs(d.qpos[0])))


def test_what_is_left_out_of_a_file_is_said():
    body = '<worldbody><body><joint name="j" actuatorfrcrange="-3 3"/><geom size=".1"/></body></worldbody>'
    with pytest.raises(ValueError, match="actuatorfrcrange over several actuators"):
        bb.load_mjcf(f'<mujoco>{body}<actuator><motor joint="j" gear="5"/><motor joint="j" gear="5"/></actuator></mujoco>')
    with pytest.warns(UserWarning, match="speeds are not taken over"):
        bb.load_mjcf(f'<mujoco>{body}<keyframe><key qpos="1" qvel="3"/></keyframe></mujoco>', keyframe=0)


def test_a_speed_servo_starts_at_a_command_above_its_force_limit():
    w = bb.load_mjcf("""<mujoco><option timestep=".01" gravity="0 0 0"/><worldbody><body name="b"><joint type="slide" name="x"/>
        <geom type="sphere" size=".1" mass="1"/></body></worldbody><actuator><velocity joint="x" kv="1" forcerange="-2 2"/></actuator>
        <keyframe><key ctrl="10"/></keyframe></mujoco>""", keyframe=0)
    s = bb.Sim(w, 1)
    s.write([True], [[0]], [[10]])
    s.step(s.home)
    assert abs(s.read("v")[0, 0] - 10) < 1e-9
