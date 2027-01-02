"""Describe a world and everything in it in a few lines, or load a robot from URDF.

MJCF files are read in mjcf.py.
"""
import ctypes as C
import math
import os
import warnings
import xml.etree.ElementTree as ET

import numpy as np

from ._lib import Error, Handle, array, lib, vec
from .mesh import load_mesh

AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1),
        "-x": (-1, 0, 0), "-y": (0, -1, 0), "-z": (0, 0, -1)}
COLORS = {"red": (.85, .25, .2), "green": (.25, .7, .35), "blue": (.2, .45, .85),
          "yellow": (.92, .75, .2), "orange": (.93, .5, .15), "white": (.9, .9, .9),
          "gray": (.5, .52, .55), "black": (.15, .16, .18)}
FREE, HINGE, SLIDE = 0, 1, 2
PLANE, SPHERE, CAPSULE, BOX, HULL = 0, 1, 2, 3, 4
GROUND = (0, -1)  # Stands for the ground or terrain among (body, shape) numbers.


def read_xml(source, text=False):
    """The first element of an XML file, or of the text itself."""
    try:
        return ET.fromstring(source) if text else ET.parse(source).getroot()
    except ET.ParseError as e:
        raise ValueError(f"{'the text' if text else source} is not complete XML: {e}") from None


def _axis(a):
    if isinstance(a, str):
        if a not in AXES:
            raise ValueError(f"axis must be one of {', '.join(AXES)} or three numbers, not {a!r}")
        return AXES[a]
    return a


def _color(c):
    if isinstance(c, str):
        if c not in COLORS:
            raise ValueError(f"unknown color {c!r}; use {', '.join(COLORS)} or three numbers")
        c = COLORS[c]
    if c is not None and (len(c) != 3 or not all(0 <= x <= 1 for x in c)):
        raise ValueError(f"a color is three numbers from 0 to 1, not {c!r}")
    return None if c is None else (C.c_float * 3)(*c)


def euler(roll, pitch, yaw):
    """Quaternion (w, x, y, z) of fixed-axis roll, pitch, yaw in radians."""
    if max(map(abs, (roll, pitch, yaw))) > 4 * math.pi:
        warnings.warn(f"euler({roll:g}, {pitch:g}, {yaw:g}) takes radians; use math.radians() for degrees", stacklevel=2)
    (cr, sr), (cp, sp), (cy, sy) = ((math.cos(a / 2), math.sin(a / 2)) for a in (roll, pitch, yaw))
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def _matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _between(a, b):
    """Center, quaternion, and half length of the segment a-b along local z."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = np.linalg.norm(d)
    if n < 1e-9:
        raise ValueError("the two ends of a capsule or cylinder must differ")
    d /= n
    q = np.array([1 + d[2], -d[1], d[0], 0.0])  # Shortest rotation from z to d.
    q = np.array([0, 1.0, 0, 0]) if np.linalg.norm(q) < 1e-9 else q / np.linalg.norm(q)
    return (a + b) / 2, q, n / 2


def _prism(radius, half):
    """Points of a cylinder along z, which is a prism with 32 sides."""
    a = np.arange(32) * (math.pi / 16)
    ring = np.stack([radius * np.cos(a), radius * np.sin(a), np.full(32, half)], 1)
    return np.concatenate([ring, ring * (1, 1, -1)])


class Body:
    """A rigid part. Shapes and joints return the body, so calls can be chained."""

    def __init__(self, world, index, name, parent, at, rotation):
        self.world, self.index, self.name = world, index, name
        self.parent, self.at, self.rotation = parent, at, rotation
        self.shapes, self.joints, self.mass_properties = [], [], None

    def body(self, name, at=(0, 0, 0), rotation=None):
        """Attach a part at `at`, given in this body's frame."""
        return self.world.body(name, at, rotation, parent=self)

    # Joints -------------------------------------------------------------
    def _joint(self, name, kind, axis=(0, 0, 1), limits=None, damping=0.0, stiffness=0.0,
               armature=0.0, anchor=None, friction=0.0, rest=0.0):
        if self.index == 0:
            raise ValueError("world.fixed cannot move")
        if name in self.world.joint_names():
            raise ValueError(f"there already is a joint named {name!r}")
        if self.joints and FREE in (kind, self.joints[0]["kind"]):
            raise ValueError(f"body {self.name!r} is free, so it moves in every way already; "
                             "give other joints to bodies attached to it")
        axis = _axis(axis)
        if not np.any(axis):
            raise ValueError(f"joint {name!r}: the axis must not be zero")
        if limits is not None and np.shape(limits) != (2,):
            raise ValueError(f"joint {name!r}: limits must be (low, high), got {limits!r}")
        lo, hi = (0, 0) if limits is None else limits
        if limits is not None and not lo < hi:
            raise ValueError(f"joint {name!r}: limits must be (low, high), got {limits}")
        if limits is not None and kind == HINGE and min(abs(lo), abs(hi)) >= 15 and lo == int(lo) and hi == int(hi):
            warnings.warn(f"joint {name!r}: limits {limits} are radians, several turns; use math.radians() for degrees", stacklevel=3)
        self.joints.append(dict(name=name, kind=kind, axis=axis, lo=lo, hi=hi,
                                damping=damping, stiffness=stiffness, armature=armature,
                                anchor=anchor, friction=friction, rest=rest))
        return self

    def hinge(self, name, axis="y", limits=None, damping=0.0, stiffness=0.0, armature=0.0,
              anchor=None, friction=0.0, rest=0.0):
        """Rotate about `axis` (radians).

        `damping` slows it in proportion to its speed, `friction` (N m) by the same torque at any
        speed, and holds it still against less. `stiffness` is a spring that pulls toward `rest`.
        """
        return self._joint(name, HINGE, axis, limits, damping, stiffness, armature, anchor,
                           friction, rest)

    def slide(self, name, axis="x", limits=None, damping=0.0, stiffness=0.0, armature=0.0,
              friction=0.0, rest=0.0):
        """Move along `axis` (meters). The other arguments are those of hinge()."""
        return self._joint(name, SLIDE, axis, limits, damping, stiffness, armature, None,
                           friction, rest)

    def free(self):
        """Move and rotate without constraint."""
        if self.parent.index != 0:
            raise ValueError("only bodies attached to the world can be free")
        return self._joint(self.name, FREE)

    def planar(self):
        """2D motion in the x-z plane: joints <name>_x, <name>_z, and <name>_angle."""
        for suffix, kind, axis in (("x", SLIDE, "x"), ("z", SLIDE, "z"), ("angle", HINGE, "y")):
            self._joint(f"{self.name}_{suffix}", kind, axis)
        return self

    # Shapes -------------------------------------------------------------
    def _sizes(self, what, *sizes):
        if not all(s > 0 for s in sizes):
            raise ValueError(f"body {self.name!r}: {what} must be more than 0, not "
                             f"{', '.join(map(str, sizes))}")

    def _shape(self, shape, size, at, rotation, mass, friction, color, collide,
               bounce=0.0):
        for what, x in (("mass", mass), ("friction", friction)):
            if not x >= 0:
                raise ValueError(f"body {self.name!r}: {what} must be 0 or more, not {x!r}")
        self.shapes.append((shape, size, at, rotation, mass, friction, color, collide, bounce))
        return self

    def box(self, size, mass=0.0, at=(0, 0, 0), rotation=None, friction=0.8, color=None,
            collide=True, bounce=0.0):
        """Box with full edge lengths `size`."""
        if np.shape(size) != (3,):
            raise ValueError(f"body {self.name!r}: a box needs three edge lengths, not {size!r}")
        self._sizes("the edges of a box", *size)
        half = [s / 2 for s in size]
        return self._shape(BOX, half, at, rotation, mass, friction, color, collide,
                           bounce)

    def sphere(self, radius, mass=0.0, at=(0, 0, 0), friction=0.8, color=None, collide=True,
               bounce=0.0):
        """Ball. With `bounce` 1 it comes back as fast as it hit, with 0 it stays."""
        self._sizes("the radius", radius)
        return self._shape(SPHERE, (radius, 0, 0), at, None, mass, friction, color, collide,
                           bounce)

    def capsule(self, start, end, radius, mass=0.0, friction=0.8, color=None, collide=True,
                bounce=0.0):
        """Rounded rod from `start` to `end` in this body's frame."""
        self._sizes("the radius", radius)
        center, q, half = _between(start, end)
        return self._shape(CAPSULE, (radius, half, 0), center, q, mass, friction, color, collide,
                           bounce)

    def cylinder(self, start, end, radius, mass=0.0, friction=0.8, color=None, collide=True,
                 bounce=0.0):
        """Cylinder with flat ends from `start` to `end`. It collides as a prism with 32 sides.

        A capsule is faster, and rolls more smoothly.
        """
        self._sizes("the radius", radius)
        center, q, half = _between(start, end)
        return self._shape(HULL, _prism(radius, half), center, q, mass, friction, color, collide,
                           bounce)

    def mesh(self, source, mass=0.0, at=(0, 0, 0), rotation=None, scale=1.0, friction=0.8,
             color=None, collide=True, bounce=0.0):
        """Convex hull of a mesh: an STL, OBJ, or MSH file, or an array of points (n, 3).

        The hull is what a tight sheet around the mesh would enclose, so holes and hollows are
        filled. Give a hollow thing as several meshes. The hull gets at most 64 corners, and
        leaves out details smaller than 0.2 % of its size. `scale` is one factor or three; use
        0.001 for files in millimeters.
        """
        points = load_mesh(source)[0] if isinstance(source, (str, os.PathLike)) else np.array(source, float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"the points of a mesh must have shape (n, 3), not {points.shape}")
        return self._shape(HULL, points * np.asarray(scale, float), at, rotation, mass, friction, color,
                           collide, bounce)

    def inertial(self, mass, com=(0, 0, 0), inertia=(1e-3, 1e-3, 1e-3, 0, 0, 0)):
        """Set mass properties directly: inertia is (xx, yy, zz, xy, xz, yz) about `com`."""
        if not 0 <= mass < math.inf:
            raise ValueError(f"body {self.name!r}: mass must be 0 or more, not {mass!r}")
        self.mass_properties = (mass, com, inertia)
        return self


class World:
    """A scene: bodies, joints, and motors. Lengths in meters, masses in kilograms, z up."""

    def __init__(self, name="world", dt=0.005, gravity=(0, 0, -9.81), integrator="semi-implicit",
                 solver_iterations=50, self_collision=False, ground=True, ground_friction=0.8, sleep=False):
        if integrator not in ("semi-implicit", "rk4"):
            raise ValueError("integrator must be 'semi-implicit' or 'rk4'")
        if not 1 <= solver_iterations <= 100_000 or solver_iterations != int(solver_iterations):
            raise ValueError(f"solver_iterations must be a whole number from 1 to 100000, not {solver_iterations!r}")
        # Shapes added to `fixed` never move. For still things at a new place in every episode,
        # use a body without joints.
        self.name, self.dt, self.gravity = name, dt, gravity
        self.integrator, self.solver_iterations = integrator, solver_iterations
        # sleep=True: free bodies without joints of their own that lie still for half a second fall asleep, alone or
        # all that touch each other together. They stay exactly where they are and cost far less, until something
        # touches or pushes them, their world is written, or a body of the world is placed or moved. A number is the
        # speed in m/s below which they count as still (True: 0.001). Not on the graphics chip, where nothing sleeps.
        self.sleep = sleep
        self._sleep_speed()
        self.self_collision, self.ground, self.heights = self_collision, ground, None
        self.ground_friction = ground_friction
        self.bodies = [Body(self, 0, "world", None, (0, 0, 0), None)]
        self.fixed = self.bodies[0]
        self.motors = []
        self.start = {}  # Joint name: where it starts, if not at 0 or the home of its servo.
        self._contacts = None  # Rules for which shapes collide, from an MJCF file.

    def body(self, name, at=(0, 0, 0), rotation=None, parent=None, free=False, planar=False):
        """Add a part. `free=True` lets it move in 3D, `planar=True` in the 2D x-z plane.

        Without those and without joints it stands still, and reset() can put it somewhere else
        in every episode: s.place(name, position). control() can move it: s.move(name, ...).
        """
        if name in self.body_names():
            raise ValueError(f"there already is a body named {name!r}")
        if parent is not None and not isinstance(parent, Body):
            raise TypeError(f"parent must be what body() returned, not {parent!r}")
        if rotation is not None and np.size(rotation) == 3:
            raise ValueError(f"body {name!r}: rotation is a quaternion (w, x, y, z); "
                             "from angles use bb.euler(roll, pitch, yaw)")
        b = Body(self, len(self.bodies), name, parent or self.fixed, at, rotation)
        self.bodies.append(b)
        if free:
            b.free()
        if planar:
            b.planar()
        return b

    def terrain(self, heights, cell, origin=None):
        """Replace the flat ground by a height map: heights[y, x] in meters, nodes `cell` apart.

        The map is centered on (0, 0) unless `origin` gives the (x, y) of heights[0, 0]. Beyond
        its edges the ground goes on at the height of the edge.
        """
        h = np.asarray(heights, np.float32)
        if h.ndim != 2:
            raise ValueError("heights must be a 2D array")
        if not cell > 0:
            raise ValueError(f"cell, the distance between two heights, must be more than 0, not {cell!r}")
        ny, nx = h.shape
        self.heights = (h, cell, origin or (-cell * (nx - 1) / 2, -cell * (ny - 1) / 2))
        return self

    def motor(self, joint, force):
        """Action in [-1, 1] becomes a force (N) or torque (N m) up to `force`."""
        return self._motor(joint, dict(kind="force", gain=force, limit=force, home=0.0, span=1.0))

    def servo(self, joint, stiffness, force, home=0.0, span=0.5, damping=0.0):
        """Action in [-1, 1] becomes a target position home +- span, held by a spring.

        `damping` slows the joint down: stiffness * (target - position) - damping * speed, and never more than `force`.
        """
        return self._motor(joint, dict(kind="position", gain=stiffness, limit=force, home=home, span=span,
                                       damping=damping))

    def _motor(self, joint, m):
        kinds = {j["name"]: j["kind"] for b in self.bodies for j in b.joints}
        if joint not in kinds:
            known = ", ".join(kinds) or "none"
            raise ValueError(f"no joint named {joint!r}; joints: {known}")
        if kinds[joint] == FREE:
            raise ValueError(f"{joint!r} is a free body and cannot have a motor")
        self.motors.append(dict(joint=joint, **m))
        return self

    def body_names(self):
        return [b.name for b in self.bodies]

    def joint_names(self):
        """Joints in the order of `q` and `v`."""
        return [j["name"] for b in self.bodies for j in b.joints]

    def _need_mass(self):
        """What a joint moves needs mass: in the body itself or in what hangs on it."""
        mass = [b.mass_properties[0] if b.mass_properties else sum(x[4] for x in b.shapes) for b in self.bodies]
        for b in reversed(self.bodies[1:]):
            mass[b.parent.index] += mass[b.index]
        for b in self.bodies[1:]:
            if mass[b.index] == 0 and any(j["kind"] == FREE or not j["armature"] for j in b.joints):
                raise Error(f"body {b.name!r} moves but has no mass; give it a shape with one, as in .sphere(.1, mass=1), or in a file a geom that "
                            "has a mass, or an <inertial>")

    def _sleep_speed(self):
        sleep = self.sleep
        if isinstance(sleep, (bool, np.bool_)):
            speed = .001 if sleep else 0.0
        elif isinstance(sleep, (int, float, np.integer, np.floating)) and 0 < sleep < float("inf"):
            speed = float(sleep)
        else:
            raise ValueError(f"sleep must be True, False, or a speed in m/s above 0, not {sleep!r}")
        if speed and self.integrator == "rk4":
            raise ValueError("bodies can only sleep with the default integrator: leave out sleep=... or integrator='rk4'")
        return speed

    def build(self):
        """Create the native model."""
        self._need_mass()
        model, i = Handle("model", lib.rl_model_create), C.c_size_t()
        lib.rl_model_options(model, self.dt, vec(self.gravity, 3, "gravity"),
                             int(self.integrator == "rk4"), self.solver_iterations,
                             self.self_collision)
        if self._sleep_speed():
            lib.rl_model_sleep(model, self._sleep_speed(), .5)
        if self.heights:
            h, cell, (x, y) = self.heights
            h = array(h, np.float32, h.shape, "heights")
            lib.rl_model_terrain(model, h.shape[1], h.shape[0], cell, x, y, h.ctypes.data, h.size)
        elif self.ground:
            lib.rl_model_geom(model, 0, PLANE, None, None, None, 0,
                              self.ground_friction, 0,
                              (C.c_float * 3)(.32, .36, .42), 1, C.byref(i))
        pairs = self._contacts.pairs(self) if self._contacts else []
        used = {k for a, b, _ in pairs for k in (a, b)}
        ids, geoms = {}, {GROUND: 0}
        for b in self.bodies:
            if b.index:
                lib.rl_model_body(model, b.parent.index, vec(b.at, 3, "at"),
                                  vec(b.rotation, 4, "rotation"), C.byref(i))
            for j in b.joints:
                lib.rl_model_joint(model, b.index, j["kind"], vec(j["axis"], 3, "axis"),
                                   vec(j["anchor"], 3, "anchor"), j["lo"], j["hi"], j["damping"],
                                   j["stiffness"], j["armature"], C.byref(i))
                ids[j["name"]] = i.value
                if j["friction"] or j["rest"]:
                    lib.rl_model_joint_passive(model, i.value, j["rest"], j["friction"])
            for k, s in enumerate(b.shapes):
                shape, size, at, q, mass, friction, color, collide, bounce = s
                if self._contacts:
                    collide = (b.index, k) in used
                place = vec(at, 3, "at"), vec(q, 4, "rotation")
                rest = mass, friction, bounce, _color(color), collide, C.byref(i)
                if shape == HULL:
                    points = array(size, np.float64, np.shape(size), "points")
                    lib.rl_model_hull(model, b.index, points.ctypes.data, len(points), 0, *place, *rest)
                else:
                    lib.rl_model_geom(model, b.index, shape, vec(size, 3, "size"), *place, *rest)
                geoms[b.index, k] = i.value
            if b.mass_properties:
                mass, com, inertia = b.mass_properties
                lib.rl_model_mass(model, b.index, mass, vec(com, 3, "com"),
                                  vec(inertia, 6, "inertia"))
        for a, b, friction in pairs:
            lib.rl_model_pair(model, geoms[a], geoms[b], friction)
        for m in self.motors:
            lib.rl_model_actuator(model, ids[m["joint"]], int(m["kind"] == "position"),
                                  m["gain"], m["limit"], C.byref(i))
            if m.get("damping"):
                lib.rl_model_actuator_damping(model, i.value, m["damping"])
        return model


def quadruped():
    """The 12-joint robot dog of the built-in task. Bodies: trunk, <leg>_hip/thigh/shin."""
    r = World("quadruped", dt=0.004, solver_iterations=12)
    trunk = r.body("trunk", at=(0, 0, 0.31), free=True)
    trunk.box((.38, .14, .10), mass=6, color="yellow")
    trunk.box((.10, .10, .08), mass=.4, at=(.23, 0, .03), color="black")
    for leg, sx, sy in (("fl", 1, 1), ("fr", 1, -1), ("rl", -1, 1), ("rr", -1, -1)):
        soft = dict(damping=1.0, armature=0.01)
        hip = trunk.body(f"{leg}_hip", at=(.18 * sx, .06 * sy, 0))
        hip.hinge(f"{leg}_abduction", "x", (-.7, .7), **soft)
        hip.sphere(.04, mass=.5, at=(0, .03 * sy, 0), color="black", collide=False)
        thigh = hip.body(f"{leg}_thigh", at=(0, .07 * sy, 0))
        thigh.hinge(f"{leg}_hip", "y", (-.8, 2.4), **soft)
        thigh.capsule((0, 0, 0), (0, 0, -.2), .024, mass=.8, color="yellow")
        shin = thigh.body(f"{leg}_shin", at=(0, 0, -.2))
        shin.hinge(f"{leg}_knee", "y", (-2.6, -.5), **soft)
        shin.capsule((0, 0, 0), (0, 0, -.2), .014, mass=.15, color="black", collide=False)
        shin.sphere(.022, mass=.05, at=(0, 0, -.2), friction=1.0, color="red")
        for joint, home in (("abduction", 0), ("hip", .8), ("knee", -1.5)):
            r.servo(f"{leg}_{joint}", stiffness=35, force=25, home=home, span=.35)
    return r


# URDF -------------------------------------------------------------------------

def _mesh_file(name, folder):
    """Where a mesh of a URDF file is. Packages are looked for in the folders above the file."""
    name = name.removeprefix("file://")
    package = name.startswith("package://")
    if package:
        name = name.removeprefix("package://")
    if os.path.isabs(name):
        return name
    if folder is None:
        raise ValueError(f"the mesh {name!r} is not an absolute path; pass the name of the URDF file "
                         "instead of its text")
    if not package:
        return os.path.join(folder, name)
    up = folder
    while True:
        # The folder of the package may have another name than the package.
        for path in (os.path.join(up, name), os.path.join(up, *name.split("/")[1:])):
            if os.path.isfile(path):
                return path
        if os.path.dirname(up) == up:
            raise ValueError(f"package://{name} is not in the folders above {folder}")
        up = os.path.dirname(up)


def load_urdf(source, floating=True, at=(0, 0, 0), skip_meshes=False, cylinders="capsule", friction=0.8,
              **options):
    """Load links, joints, inertia, and collision shapes.

    `source` is a file, or the XML text itself. URDF names no motors, so add them:

        robot = bb.load_urdf("robot.urdf", at=(0, 0, .5))
        for joint, effort in robot.efforts.items():
            robot.motor(joint, force=effort)        # or servo(...)

    Anything that would silently change the physics raises an error. Meshes (STL, OBJ) collide as
    their convex hulls; `skip_meshes=True` leaves them out. `package://` is looked for around the
    file. Cylinders become capsules of equal length, unless they are wider than long or you ask for
    `cylinders="hull"`: a prism with 32 sides, slower but with flat ends.
    `friction` of the links is one number, or a dict by link name; links that it leaves out get 0.8.
    `robot.efforts` holds the effort limit of each joint that moves and has one, and `robot.speeds`
    the velocity limit, which nothing applies: a motor is as fast as its force makes it. A floating base is a free
    body: s.q starts with its position (3) and quaternion (4), then one value per joint.
    `options` go to World.
    """
    text = str(source).lstrip().startswith("<")
    root = read_xml(source, text)
    if root.tag != "robot":
        raise ValueError(f"{'the text' if text else source} is not URDF")
    if cylinders not in ("capsule", "hull"):
        raise ValueError("cylinders must be 'capsule' or 'hull'")
    folder = None if text else os.path.dirname(os.path.abspath(source))

    def numbers(text, count=3):
        try:
            out = [float(x) for x in text.split()]
        except ValueError:
            out = []
        if len(out) != count or not all(map(math.isfinite, out)):
            what = "a number" if count == 1 else f"{count} numbers"
            raise ValueError(f"{now[0]}: expected {what}, not {text!r}")
        return out

    def number(e, key, default=None):
        """An attribute; `now` tells where, if it is wrong."""
        x = e.get(key) if e is not None else None
        if x is None:
            if default is None:
                raise ValueError(f"{now[0]}: {'<' + e.tag + '>' if e is not None else 'something'} needs {key}=...")
            return default
        return numbers(x, 1)[0]

    now = ["robot"]
    for e in root.iter():
        if isinstance(e.tag, str) and "xacro" in e.tag or any("${" in x or "$(" in x for x in e.attrib.values()):
            raise ValueError(f"{'the text' if text else source} is a xacro file; expand it first: xacro robot.urdf.xacro > robot.urdf")
    for what in ("link", "joint"):
        names = [e.get("name") for e in root.findall(what)]
        for name in names:
            if name is None:
                raise ValueError(f"a <{what}> has no name")
            if names.count(name) > 1:
                raise ValueError(f"there are {names.count(name)} {what}s named {name!r}")
    links = {l.get("name"): l for l in root.findall("link")}
    if any(e.find(k) is not None for e in root.findall("gazebo") for k in ("mu1", "mu2", "mu", "kp", "kd")):
        warnings.warn("friction and stiffness in <gazebo> are not used; give load_urdf(..., friction=...) a number, or a dict by link",
                      stacklevel=2)
    if isinstance(friction, dict) and (unknown := set(friction) - set(links)):
        raise ValueError(f"friction names unknown links: {', '.join(map(str, sorted(unknown)))}")

    def origin(e):
        o = e.find("origin") if e is not None else None
        if o is None:
            return (0, 0, 0), (1, 0, 0, 0)
        return numbers(o.get("xyz", "0 0 0")), euler(*numbers(o.get("rpy", "0 0 0")))

    joints, children = {}, set()
    for j in root.findall("joint"):
        if j.find("mimic") is not None:
            raise ValueError(f"joint {j.get('name')!r}: mimic joints are not supported")
        if j.find("parent") is None or j.find("child") is None:
            raise ValueError(f"joint {j.get('name')!r} needs a <parent> and a <child>")
        parent, child = j.find("parent").get("link"), j.find("child").get("link")
        for name in (parent, child):
            if name not in links:
                raise ValueError(f"joint {j.get('name')!r} uses unknown link {name!r}")
        if child in children:
            raise ValueError(f"link {child!r} has two parents; closed loops are not possible in URDF")
        children.add(child)
        joints.setdefault(parent, []).append((j, child))
    roots = [n for n in links if n not in children]
    if not roots:
        raise ValueError("the joints form a loop, which URDF does not allow" if links else "there are no links")
    if len(roots) != 1:
        raise ValueError(f"expected one root link, found {roots}; join them with joints")
    r = World(root.get("name", "robot"), **options)
    r.efforts, r.speeds = {}, {}

    def add_shapes(b, link):
        now[0] = f"link {b.name!r}"
        grip = friction.get(b.name, .8) if isinstance(friction, dict) else friction
        for c in link.findall("collision"):
            p, q = origin(c)
            g = c.find("geometry")
            if g is None or not len(g):
                raise ValueError(f"{now[0]}: a <collision> has no geometry")
            g = g[0]
            if g.tag == "box":
                b.box(numbers(g.get("size", "")), at=p, rotation=q, friction=grip)
            elif g.tag == "sphere":
                b.sphere(number(g, "radius"), at=p, friction=grip)
            elif g.tag in ("cylinder", "capsule"):
                radius, half = number(g, "radius"), number(g, "length") / 2
                if g.tag == "cylinder" and (cylinders == "hull" or half - radius < 1e-3):
                    b._shape(HULL, _prism(radius, half), p, q, 0.0, grip, None, True)
                    continue
                if g.tag == "cylinder":
                    half -= radius  # Keep the overall length.
                    warnings.warn(f"link {b.name!r}: cylinder approximated by a capsule")
                b._shape(CAPSULE, (radius, half, 0), p, q, 0.0, grip, None, True)
            elif g.tag == "mesh" and skip_meshes:
                warnings.warn(f"link {b.name!r}: collision mesh skipped")
            elif g.tag == "mesh":
                try:
                    path = _mesh_file(g.get("filename"), folder)
                    b.mesh(path, at=p, rotation=q, scale=numbers(g.get("scale", "1 1 1")), friction=grip)
                except (OSError, ValueError) as e:
                    raise ValueError(f"link {b.name!r}: {e}; skip_meshes=True leaves out all meshes") from None
            else:
                raise ValueError(f"link {b.name!r}: collision <{g.tag}> is not supported")
        i = link.find("inertial")
        if i is not None:
            com, q = origin(i)
            t = i.find("inertia")
            if t is None or i.find("mass") is None:
                raise ValueError(f"{now[0]}: <inertial> needs a <mass> and an <inertia>")
            xx, yy, zz, xy, xz, yz = (number(t, k, 0.0) for k in
                                      ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
            rot = _matrix(q)
            m = rot @ np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) @ rot.T
            size = np.linalg.eigvalsh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
            if size[0] < 0 or size[0] + size[1] < size[2] * (1 - 1e-3):
                warnings.warn(f"{now[0]}: no body can have this inertia: the two smaller of its main values, "
                              f"{size[0]:.3g} and {size[1]:.3g}, must add up to at least the largest, {size[2]:.3g}")
            b.inertial(number(i.find("mass"), "value"), com,
                       (m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]))

    base = r.body(roots[0], at=at, free=floating)
    add_shapes(base, links[roots[0]])
    todo = [base]
    while todo:
        parent = todo.pop()
        for j, child in joints.get(parent.name, []):
            now[0] = f"joint {j.get('name')!r}"
            p, q = origin(j)
            b = parent.body(child, at=p, rotation=q)
            kind, name = j.get("type"), j.get("name")
            limit, dynamics, axis = j.find("limit"), j.find("dynamics"), j.find("axis")
            axis = numbers(axis.get("xyz", "1 0 0")) if axis is not None else (1, 0, 0)
            damping, drag = (number(dynamics, k, 0.0) for k in ("damping", "friction"))
            span = None
            if kind in ("revolute", "prismatic"):
                if limit is None:
                    raise ValueError(f"joint {name!r} needs a <limit>")
                span = (number(limit, "lower", 0.0), number(limit, "upper", 0.0))
            if kind != "fixed":
                for key, table in (("effort", r.efforts), ("velocity", r.speeds)):
                    if (x := number(limit, key, 0.0)) > 0:
                        table[name] = x
            if kind in ("revolute", "continuous"):
                b.hinge(name, axis, span, damping, friction=drag)
            elif kind == "prismatic":
                b.slide(name, axis, span, damping, friction=drag)
            elif kind != "fixed":
                raise ValueError(f"joint {name!r}: type {kind!r} is not supported")
            add_shapes(b, links[child])
            todo.append(b)
    if len(r.bodies) - 1 != len(links):
        raise ValueError("the joints form a loop, which URDF does not allow")
    return r
