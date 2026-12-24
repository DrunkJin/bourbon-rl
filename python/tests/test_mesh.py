"""Meshes collide as their convex hulls, wherever they come from."""
import os
import struct
import warnings

import numpy as np
import pytest

import bourbon as bb
from bourbon.mesh import load_mesh, solid

CUBE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
SIDES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
FACES = np.array([t for a, b, c, d in SIDES for t in ((a, b, c), (a, c, d))])


def write(path, points, faces):
    """Write a mesh in the format that the name asks for; `x.txt.stl` becomes a text file."""
    p = np.asarray(points, np.float32)
    path = os.fspath(path)
    if path.endswith(".txt.stl"):
        lines = ["solid s"]
        for t in p[faces]:
            lines += ["facet normal 0 0 0", "outer loop", *("vertex %g %g %g" % tuple(x) for x in t),
                      "endloop", "endfacet"]
        data = "\n".join(lines + ["endsolid s"]).encode()
    elif path.endswith(".stl"):
        data = b"solid is what some programs write here".ljust(80) + struct.pack("<I", len(faces))
        data += b"".join(np.zeros(3, np.float32).tobytes() + t.tobytes() + b"\0\0" for t in p[faces])
    elif path.endswith(".obj"):
        data = "\n".join(["# by hand", "o thing", *("v %g %g %g" % tuple(x) for x in p), "vn 0 0 1",
                          *("f %d//1 %d//1 %d//1" % tuple(f + 1) for f in faces)]).encode()
    else:
        data = struct.pack("<4i", len(p), 0, 0, len(faces)) + p.tobytes() + np.int32(faces).tobytes()
    with open(path, "wb") as f:
        f.write(data)
    return path


@pytest.mark.parametrize("name", ["a.stl", "a.txt.stl", "a.OBJ", "a.msh"])
def test_files_of_every_format(name, tmp_path):
    f = write(tmp_path / name.lower(), CUBE * (.1, .2, .3), FACES)
    f = os.rename(f, tmp_path / name) or tmp_path / name
    points, faces = load_mesh(f)
    assert len(faces) == 12
    volume, com, inertia = solid(points, faces)
    assert volume == pytest.approx(8 * .1 * .2 * .3)
    assert com == pytest.approx(np.zeros(3), abs=1e-9)
    assert np.diag(inertia) / volume == pytest.approx([.13 / 3, .1 / 3, .05 / 3], rel=1e-6)

    w = bb.World()  # It lies where the box would, and weighs as much.
    w.body("a", at=(0, 0, .5), free=True).mesh(f, mass=2)
    w.body("b", at=(2, 0, .5), free=True).box((.2, .4, .6), mass=2)
    s = bb.Sim(w)
    for _ in range(400):
        s.step()
    p = s.read("position")[0]
    assert p[1:, 2] == pytest.approx([.3, .3], abs=1e-3)


def test_files_that_cannot_be_read(tmp_path):
    for name, data in (("a.stl", b"solid nothing"), ("b.obj", b"f 1 2 3"), ("c.msh", b"1234"),
                       ("d.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9")):
        (tmp_path / name).write_bytes(data)
        with pytest.raises(ValueError, match=name):
            load_mesh(tmp_path / name)
    with pytest.raises(ValueError, match=".stl, .obj, and .msh"):
        load_mesh("robot.dae")
    w = bb.World()
    w.body("a", free=True).mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], mass=1)
    with pytest.raises(Exception, match="one plane"):
        w.build()
    with pytest.raises(ValueError, match=r"\(n, 3\)"):
        w.body("b").mesh([1, 2, 3])


def test_a_cylinder_stands_on_its_end_and_rolls_on_its_side():
    w = bb.World()
    w.body("can", at=(0, 0, .11), free=True).cylinder((0, 0, -.1), (0, 0, .1), .1, mass=1)
    w.body("wheel", at=(3, 0, .205), free=True).cylinder((0, -.02, 0), (0, .02, 0), .2, mass=1)
    s = bb.Sim(w)
    q, v = s.q0.copy(), np.zeros(s.nv)
    v[6 + 0], v[6 + 4] = 1, 5  # Rolling along x.
    s.write([1], [q], [v])
    for _ in range(200):
        s.step()
    can, wheel = s.read("position")[0][1:]
    assert can == pytest.approx([0, 0, .1], abs=1e-3)
    # Its edges cost it some speed: a perfect wheel would be at 4.
    assert 3.7 < wheel[0] < 4.01 and wheel[2] == pytest.approx(.2, abs=2e-3)


URDF = """<robot name="r"><link name="base"><inertial><mass value="1"/><inertia ixx=".1" iyy=".1" izz=".1"/></inertial>
  <collision><origin xyz="0 0 .1"/><geometry><mesh filename="{file}" scale=".1 .1 .1"/></geometry></collision>
  <collision><geometry><cylinder radius=".2" length=".02"/></geometry></collision></link></robot>"""


def test_urdf_meshes_and_packages(tmp_path):
    (tmp_path / "my_robot" / "urdf").mkdir(parents=True)
    (tmp_path / "my_robot" / "meshes").mkdir()
    write(tmp_path / "my_robot" / "meshes" / "a.stl", CUBE, FACES)
    f = tmp_path / "my_robot" / "urdf" / "r.urdf"
    for name in ("package://my_robot/meshes/a.stl", "package://other_name/meshes/a.stl", "../meshes/a.stl",
                 f"file://{tmp_path}/my_robot/meshes/a.stl"):
        f.write_text(URDF.format(file=name))
        r = bb.load_urdf(f, at=(0, 0, .5))
        r.build()
        assert np.ptp(r.bodies[1].shapes[0][1], axis=0) == pytest.approx([.2, .2, .2])
    f.write_text(URDF.format(file="package://my_robot/meshes/b.stl"))
    with pytest.raises(ValueError, match="link 'base'.*skip_meshes"):
        bb.load_urdf(f)
    with pytest.raises(ValueError, match="instead of its text"):
        bb.load_urdf(URDF.format(file="a.stl"))
    with pytest.warns(UserWarning, match="skipped"):
        assert len(bb.load_urdf(f, skip_meshes=True).bodies[1].shapes) == 1


def lump(rng, rings=3, sides=5):
    """A closed mesh with dents: points on rings between two poles."""
    up, turn = np.pi * np.arange(1, rings + 1) / (rings + 1), 2 * np.pi * np.arange(sides) / sides
    p = [(np.sin(u) * np.cos(t), np.sin(u) * np.sin(t), np.cos(u)) for u in up for t in turn]
    p = np.array([*p, (0, 0, 1), (0, 0, -1)]) * (.12, .1, .07)
    p *= rng.uniform(.75, 1.2, (len(p), 1))
    f = []
    for k in range(sides):
        n = (k + 1) % sides
        f += [(len(p) - 2, k, n), (len(p) - 1, (rings - 1) * sides + n, (rings - 1) * sides + k)]
        for r in range(rings - 1):
            a, b, c, d = r * sides + k, r * sides + n, (r + 1) * sides + k, (r + 1) * sides + n
            f += [(a, c, d), (a, d, b)]
    return p, np.array(f)


@pytest.mark.parametrize("kind", ["legacy", "exact"])
def test_mass_of_dented_and_open_meshes(kind, tmp_path):
    mujoco = pytest.importorskip("mujoco")
    rng = np.random.default_rng(1)
    for k, cut in enumerate((0, 0, 4)):
        p, f = lump(rng)
        assert solid(p, f)[0] > 0
        folder = tmp_path / str(k)  # MuJoCo may remember a file whose contents change too soon.
        folder.mkdir()
        write(folder / "m.stl", p + (.1, 0, .3), f[cut:])
        x = folder / "m.xml"
        x.write_text(f'''<mujoco><asset><mesh file="m.stl" inertia="{kind}"/></asset><worldbody><body><freejoint/>
          <geom type="mesh" mesh="m"/></body></worldbody></mujoco>''')
        check_mass(bb.load_mjcf(x), mujoco.MjModel.from_xml_path(str(x)), mujoco)
    p, f = lump(rng)
    f[:3] = f[:3, ::-1]
    assert solid(p, f, absolute=True)[0] > 0
    with pytest.raises(ValueError, match="counterclockwise"):
        solid(p, f)


def check_mass(w, m, mujoco):
    for b in w.bodies[1:]:
        mass, com, inertia = b.mass_properties
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, m.body_iquat[b.index])
        r = r.reshape(3, 3)
        want = r @ np.diag(m.body_inertia[b.index]) @ r.T
        assert mass == pytest.approx(m.body_mass[b.index], rel=1e-5)
        assert com == pytest.approx(m.body_ipos[b.index], abs=1e-6)
        assert inertia == pytest.approx([want[0, 0], want[1, 1], want[2, 2], want[0, 1], want[0, 2], want[1, 2]],
                                        abs=1e-6 * mass)


def scene(tmp_path, rng, second='type="mesh" mesh="b"'):
    write(tmp_path / "a.stl", *lump(rng))
    write(tmp_path / "b.obj", *lump(rng, 4, 6))
    f = tmp_path / "scene.xml"
    f.write_text(f"""<mujoco><compiler meshdir="."/><option gravity="0 0 0"/>
      <default><mesh scale="1.1 .9 -1"/></default>
      <asset><mesh file="a.stl"/><mesh name="b" file="b.obj" scale="1 1 1" refpos=".01 0 .02" refquat="1 .2 0 .1"/></asset>
      <worldbody><geom name="floor" type="plane" size="1 1 1"/>
        <body name="a"><freejoint/><geom type="mesh" mesh="a" pos=".01 .02 .03" euler="10 20 30"/></body>
        <body name="b"><freejoint/><geom {second} density="500"/></body></worldbody></mujoco>""")
    return f


OTHERS = ['type="mesh" mesh="b"', 'type="box" size=".08 .05 .1"', 'size=".07"', 'type="capsule" size=".04 .08"']


@pytest.mark.parametrize("second", OTHERS)
def test_contacts_are_where_mujoco_has_them(second, tmp_path):
    mujoco = pytest.importorskip("mujoco")
    rng = np.random.default_rng(4)
    checked = 0
    for k in range(6):
        folder = tmp_path / str(k)  # MuJoCo may remember a file whose contents change too soon.
        folder.mkdir()
        f = scene(folder, rng, second)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            w = bb.load_mjcf(f)
        m = mujoco.MjModel.from_xml_path(str(f))
        d = mujoco.MjData(m)
        check_mass(w, m, mujoco)
        # Push the two together in many ways. Where they overlap in MuJoCo they must separate here,
        # and where they do not touch, nothing may move.
        s = bb.Sim(w, 64)
        q = np.tile(s.q0, (64, 1))
        for b in (0, 7):
            q[:, b + 3:b + 7] = rng.normal(size=(64, 4))
            q[:, b + 3:b + 7] /= np.linalg.norm(q[:, b + 3:b + 7], axis=1, keepdims=True)
        q[:, 0:3], q[:, 7:10] = (0, 0, 2), (0, 0, 2) + rng.uniform(-.13, .13, (64, 3))
        s.write(np.ones(64), q, np.zeros((64, s.nv)))
        s.step()
        assert np.abs(s.read("v")).max() < 1e-9  # Moving apart leaves no speed behind.
        moved = np.abs(s.read("q") - q).max(1)
        for k in range(64):
            d.qpos[:] = q[k]
            mujoco.mj_forward(m, d)
            depth = max([-c.dist for c in d.contact[:d.ncon]], default=-1.0)
            if depth > 1.5e-3:
                assert moved[k] > 1e-6, f"{second}: depth {depth} missed"
                checked += 1
            elif depth == -1.0:
                assert moved[k] < 1e-12, f"{second}: a contact out of nothing"
    assert checked > 60


def test_mjcf_meshes_that_cannot_be_used_are_listed(tmp_path):
    head = '<mujoco><asset><mesh name="m" {}/></asset><worldbody><body name="a"><freejoint/>{}</body></worldbody></mujoco>'
    for asset, geom, says in (
            ('file="m.stl"', '<geom type="mesh" mesh="m"/>', "instead"),
            ('vertex="0 0 0 1 0 0 0 1 0 0 0 1"', '<geom type="mesh" mesh="m"/>', "without faces"),
            ('vertex="0 0 0 1 0 0 0 1 0 0 0 1"', '<geom type="box" mesh="m"/>', "fitted")):
        with pytest.raises(ValueError, match=says):
            bb.load_mjcf(head.format(asset, geom))
    with pytest.raises(ValueError, match="unknown mesh"):
        bb.load_mjcf(head.format('vertex="0 0 0"', '<geom type="mesh" mesh="n"/>'))
    w = bb.load_mjcf(head.format('vertex="0 0 0 1 0 0 0 1 0 0 0 1"', '<geom type="mesh" mesh="m" mass="0"/><geom size=".1"/>'))
    assert len(w.bodies[1].shapes) == 2
