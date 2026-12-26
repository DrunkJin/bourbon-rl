"""Read a robot or a whole scene from an MJCF file, the format of MuJoCo."""
import copy
import math
import os
import warnings

import numpy as np

from .mesh import load_mesh, solid
from .world import (read_xml, BOX, CAPSULE, COLORS, FREE, GROUND, HINGE, HULL, PLANE, SLIDE, SPHERE, World,
                    _between, _matrix, _prism)

ACTUATORS = ("general", "motor", "position", "velocity", "intvelocity", "damper", "cylinder", "muscle",
             "adhesion", "dcmotor", "plugin")
TURN = {"quat", "axisangle", "xyaxes", "zaxis", "euler"}
PLACE = {"pos"} | TURN
# What is understood, and what does not matter here: names, looks, and how soft contacts are.
KNOWN = {
    "body": PLACE | {"name", "childclass", "mocap", "gravcomp", "user", "sleep"},
    "frame": PLACE | {"name", "childclass"},
    "inertial": PLACE | {"mass", "diaginertia", "fullinertia"},
    "freejoint": {"name", "group", "align"},
    "joint": {"name", "class", "type", "pos", "axis", "limited", "range", "ref", "springref", "stiffness",
              "damping", "frictionloss", "armature", "springdamper", "actuatorfrclimited", "actuatorfrcrange",
              "group", "solreflimit", "solimplimit", "solreffriction", "solimpfriction", "margin", "user",
              "actuatorgravcomp"},
    "geom": PLACE | {"name", "class", "type", "contype", "conaffinity", "condim", "group", "priority", "size",
                     "material", "rgba", "friction", "mass", "density", "shellinertia", "fromto", "mesh",
                     "hfield", "solmix", "solref", "solimp", "margin", "gap", "user", "fluidshape", "fluidcoef"},
    "actuator": {"name", "class", "group", "joint", "jointinparent", "ctrllimited", "forcelimited",
                 "ctrlrange", "forcerange", "gear", "user", "lengthrange"},
    "general": {"gaintype", "biastype", "gainprm", "biasprm", "dyntype", "dynprm"},
    "motor": set(),
    "position": {"kp", "kv", "inheritrange", "dampratio", "timeconst"},
    "velocity": {"kv"},
    "mesh": {"name", "class", "content_type", "file", "vertex", "normal", "texcoord", "face", "refpos",
             "refquat", "scale", "smoothnormal", "maxhullvert", "inertia", "material", "octree_maxdepth"},
    "pair": {"name", "class", "geom1", "geom2", "condim", "friction", "solref", "solreffriction", "solimp",
             "margin", "gap"},
}
IGNORED = {"visual", "statistic", "size", "custom", "sensor", "asset", "compiler", "option", "default",
           "worldbody", "actuator", "contact", "keyframe", "tendon", "equality"}


def load_mjcf(source, keyframe=None, strict=True, self_collision=True, **options):
    """Load bodies, joints, shapes, and motors from an MJCF file, as MuJoCo uses them.

        robot = bb.load_mjcf("robot.xml")

        @bb.task(robot, control_hz=50, seconds=10)
        class Walk: ...

    `source` is a file, or the XML text itself. Files that it includes and default classes work.
    Each joint and body keeps its name; one without a name gets one, see `joint_names()` and
    `body_names()`. A free body is a joint with the name of the body.

    Positions count from the pose in the file (MuJoCo adds the `ref` of a joint). `keyframe`
    starts at one of the poses stored in the file, given by name or number. Without it, joints
    that are outside their limits in the file start at the nearest limit.

    Actions from -1 to 1 cover the control range of each motor, and 0 holds the start pose (servos)
    or the control of the keyframe. In control(), motors take a fraction of their largest control, and
    servos a joint position.

    Anything that would change the physics and cannot be loaded, such as ball joints, tendons, and
    equality constraints, raises an error that lists all of it. `strict=False` leaves those
    things out with a warning. Meshes collide as their convex hulls, as in MuJoCo, with at most 64
    corners. Cylinders collide as capsules of equal length, or as prisms if they are wider than long,
    but keep their mass and inertia. Contacts are rigid: `solref`, `solimp`, and `margin` are not used, and neither is
    torsional or rolling friction. `self_collision=False` turns off contacts between parts of one
    robot, which is faster. `options` go to World; `dt` and `gravity` come from the file otherwise.
    The file decides about the ground: `ground=True` adds one.
    """
    return _Loader(source, self_collision).load(keyframe, strict, options)


class Contacts:
    """MuJoCo's rules for which shapes collide, and how much friction they have."""

    def __init__(self, self_collision):
        self.self_collision, self.parents = self_collision, False
        self.rules = {}  # (body, shape): contype, conaffinity, condim, priority
        self.excluded, self.explicit = set(), {}

    def pairs(self, world):
        """((body, shape), (body, shape), friction) of all shapes that can touch."""
        weld, root = [], []  # Bodies without joints are one piece with what they are attached to.
        for b in world.bodies:
            up = b.parent.index if b.parent else 0
            weld.append(b.index if b.joints else weld[up] if b.index else 0)
            root.append(root[up] if up else b.index)
        above = [weld[world.bodies[w].parent.index] if w else 0 for w in weld]
        # The friction of the ground stays 0.8 for terrain, as Model::add_terrain sets it.
        ground = .8 if world.heights else world.ground_friction
        shapes = [(GROUND, ground, True)] if world.heights or world.ground else []
        shapes += [((b.index, k), s[5], s[7]) for b in world.bodies for k, s in enumerate(b.shapes)]
        out = []
        for n, (a, friction_a, collide_a) in enumerate(shapes):
            for b, friction_b, collide_b in shapes[n + 1:]:
                i, j = a[0], b[0]
                if (a, b) in self.explicit:
                    out.append((a, b, self.explicit[a, b]))
                    continue
                ra, rb = self.rules.get(a), self.rules.get(b)
                (ta, fa, da, pa), (tb, fb, db, pb) = (r or (1, 1, 3, 0) for r in (ra, rb))
                if not (collide_a and collide_b and (ta & fb or tb & fa)) or weld[i] == weld[j]:
                    continue
                if weld[i] and weld[j] and not self.parents and (weld[i] == above[j] or weld[j] == above[i]):
                    continue
                if (min(i, j), max(i, j)) in self.excluded:
                    continue
                if not self.self_collision and i and j and root[i] == root[j]:
                    continue
                if not (ra and rb):  # Something added in Python: friction as everywhere else.
                    friction = math.sqrt(friction_a * friction_b)
                elif pa != pb:
                    friction, da = (friction_a, da) if pa > pb else (friction_b, db)
                    db = da
                else:
                    friction = max(friction_a, friction_b)
                out.append((a, b, friction if max(da, db) > 1 else 0.0))
        return out


def _numbers(text):
    return [float(x) for x in text.split()]


def _times(a, b):
    """Product of two quaternions."""
    (w, x, y, z), (s, t, u, v) = a, b
    return np.array([w * s - x * t - y * u - z * v, w * t + x * s + y * v - z * u,
                     w * u - x * v + y * s + z * t, w * v + x * u - y * t + z * s])


def _about(axis, angle):
    axis = np.asarray(axis, float)
    return np.array([math.cos(angle / 2), *(math.sin(angle / 2) * axis / np.linalg.norm(axis))])


def _from_matrix(m):
    """Quaternion of a rotation matrix."""
    # The columns of this matrix are the quaternion times each of its own numbers.
    k = np.array([[1 + m[0, 0] + m[1, 1] + m[2, 2], m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]],
                  [m[2, 1] - m[1, 2], 1 + m[0, 0] - m[1, 1] - m[2, 2], m[0, 1] + m[1, 0], m[0, 2] + m[2, 0]],
                  [m[0, 2] - m[2, 0], m[0, 1] + m[1, 0], 1 - m[0, 0] + m[1, 1] - m[2, 2], m[1, 2] + m[2, 1]],
                  [m[1, 0] - m[0, 1], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], 1 - m[0, 0] - m[1, 1] + m[2, 2]]])
    q = k[:, np.argmax(np.diag(k))]
    return q / np.linalg.norm(q)


def _solid(kind, size):
    """Volume, and principal moments of inertia per mass, of a shape."""
    if kind == "sphere":
        r = size[0]
        return 4 / 3 * math.pi * r ** 3, np.full(3, .4 * r * r)
    if kind == "ellipsoid":
        a, b, c = (x * x for x in size)
        return 4 / 3 * math.pi * math.prod(size), np.array([b + c, a + c, a + b]) / 5
    if kind == "box":
        a, b, c = (x * x for x in size)
        return 8 * math.prod(size), np.array([b + c, a + c, a + b]) / 3
    r, half = size[:2]
    rod, ball = 2 * math.pi * r * r * half, 4 / 3 * math.pi * r ** 3 if kind == "capsule" else 0.0
    c, s = rod / (rod + ball), ball / (rod + ball)
    side = c * (r * r / 4 + half * half / 3) + s * (.4 * r * r + half * half + .75 * half * r)
    return rod + ball, np.array([side, side, c * r * r / 2 + s * .4 * r * r])


class _Loader:
    def __init__(self, source, self_collision):
        text = str(source).lstrip().startswith("<")
        self.folder = None if text else os.path.dirname(os.path.abspath(source))
        self.root = read_xml(source, text)
        if self.root.tag != "mujoco":
            raise ValueError(f"{'the text' if text else source} is not MJCF; its first element is "
                             f"<{self.root.tag}>" + (", so use load_urdf" if self.root.tag == "robot" else ""))
        self.problems, self.notes = [], []
        self._include(self.root, 0)
        self.contacts = Contacts(self_collision)

    # Reading ------------------------------------------------------------------
    def problem(self, text):
        if text not in self.problems:
            self.problems.append(text)

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def _include(self, element, depth):
        """Put the contents of included files in place of each <include>."""
        if depth > 20:
            raise ValueError("the files include each other in a circle")
        children = []
        for child in list(element):
            if child.tag != "include":
                self._include(child, depth)
                children.append(child)
                continue
            if self.folder is None:
                raise ValueError("text cannot include files; pass the name of the MJCF file instead")
            other = read_xml(os.path.join(self.folder, child.get("file")))
            self._include(other, depth + 1)
            children += list(other)
        element[:] = children

    def _section(self, name):
        """Children of all sections with this name, which may appear several times."""
        return [e for s in self.root.findall(name) for e in s]

    def _options(self, name):
        out = {}
        for e in self.root.findall(name):
            out.update(e.attrib)
        return out

    def _defaults(self):
        """What each class says about each kind of element: {class: {kind: attributes}}."""
        classes = {}

        def read(element, name, parent):
            own = copy.deepcopy(parent)
            nested = []
            for e in element:
                if e.tag == "default":
                    nested.append(e)
                elif e.tag in ACTUATORS:
                    # All kinds of actuators share what they have in common.
                    for k, v in e.attrib.items():
                        own.setdefault("actuator" if k in KNOWN["actuator"] else e.tag, {})[k] = v
                else:
                    own.setdefault(e.tag, {}).update(e.attrib)
            classes[name] = own
            for e in nested:
                read(e, e.get("class"), own)

        for e in self.root.findall("default"):
            read(e, e.get("class", "main"), classes.get("main", {}))
        self.main = next((e.get("class", "main") for e in self.root.findall("default")), "main")
        classes.setdefault(self.main, {})
        return classes

    def _attributes(self, e, kind=None, inherited=None):
        """Attributes of an element, completed by its default class."""
        kind = kind or e.tag
        name = e.get("class") or inherited or self.main
        if name not in self.classes:
            raise ValueError(f"<{e.tag}> uses the unknown default class {name!r}")
        known = KNOWN[kind]
        out = {}
        if kind != "freejoint":
            out.update(self.classes[name].get(kind, {}))
        if e.tag in ACTUATORS:
            out = {**self.classes[name].get("actuator", {}), **self.classes[name].get(e.tag, {})}
            known = known | KNOWN["actuator"]
        out.update(e.attrib)
        for k in out:
            if k not in known:
                self.problem(f"{self._called(e)}: attribute {k!r}")
        return out

    @staticmethod
    def _called(e):
        return f"{e.tag} {e.get('name')!r}" if e.get("name") else f"<{e.tag}>"

    def _angle(self, x):
        return x if self.radians else math.radians(x)

    def _number(self, a, key, default, where):
        """One number. Some attributes accept more, for forces that are not linear."""
        x = _numbers(a.get(key, str(default)))
        if any(x[1:]):
            self.problem(f"{where}: nonlinear {key}")
        return x[0]

    def _limited(self, a, flag, span):
        """The (low, high) of `span`, if it counts."""
        x, on = a.get(span), a.get(flag, "auto")
        if on == "false" or (on == "auto" and (x is None or not self.autolimits)) or x is None:
            return None
        return tuple(_numbers(x))

    def _pose(self, a):
        """Position and quaternion."""
        p, q = np.array(_numbers(a.get("pos", "0 0 0"))), np.array([1.0, 0, 0, 0])
        if "quat" in a:
            q = np.array(_numbers(a["quat"]))
        elif "axisangle" in a:
            *axis, angle = _numbers(a["axisangle"])
            q = _about(axis, self._angle(angle))
        elif "euler" in a:
            for letter, angle in zip(self.sequence, _numbers(a["euler"])):
                turn = _about(np.eye(3)["xyz".index(letter.lower())], self._angle(angle))
                q = _times(q, turn) if letter.islower() else _times(turn, q)
        elif "xyaxes" in a:
            x, y = np.array(_numbers(a["xyaxes"])).reshape(2, 3)
            x = x / np.linalg.norm(x)
            y = y - x * (x @ y)
            y /= np.linalg.norm(y)
            q = _from_matrix(np.stack([x, y, np.cross(x, y)], 1))
        elif "zaxis" in a:
            q = _between((0, 0, 0), _numbers(a["zaxis"]))[1]
        return p, q / np.linalg.norm(q)

    # Building -----------------------------------------------------------------
    def load(self, keyframe, strict, options):
        compiler, option = self._options("compiler"), self._options("option")
        self.radians = compiler.get("angle", "degree") == "radian"
        self.autolimits = compiler.get("autolimits", "true") == "true"
        self.sequence = compiler.get("eulerseq", "xyz")
        self.from_geoms = compiler.get("inertiafromgeom", "auto")
        self.groups = [int(x) for x in _numbers(compiler.get("inertiagrouprange", "0 5"))]
        self.least = float(compiler.get("boundmass", 0)), float(compiler.get("boundinertia", 0))
        if compiler.get("coordinate", "local") != "local":
            self.problem("compiler: global coordinates")
        if compiler.get("balanceinertia", "false") == "true":
            self.problem("compiler: balanceinertia")
        self.classes = self._defaults()
        self.materials = {m.get("name"): self.classes.get(m.get("class") or self.main, {}).get("material", {})
                          | m.attrib for m in self._section("asset") if m.tag == "material"}
        self.meshes = {}
        self.mesh_folder = compiler.get("meshdir", compiler.get("assetdir", ""))
        if compiler.get("strippath", "false") == "true":
            self.problem("compiler: strippath")
        for k in ("density", "viscosity"):
            if float(option.get(k, 0)):
                self.problem(f"option: {k} of the air or water")
        if any(_numbers(option.get("wind", "0"))) and float(option.get("density", 0)):
            self.problem("option: wind")
        off = {k for e in self._section("option") if e.tag == "flag" for k, v in e.attrib.items() if v == "disable"}
        for k in sorted(off & {"constraint", "limit", "passive", "spring", "damper", "frictionloss", "equality",
                               "actuation", "clampctrl"}):
            self.problem(f"option: {k} turned off")
        self.contacts.parents = "filterparent" in off
        self.no_contacts = "contact" in off

        gravity = _numbers(option.get("gravity", "0 0 -9.81"))
        given = {"dt": float(option.get("timestep", .002)), "ground": False,
                 "gravity": (0, 0, 0) if "gravity" in off else tuple(gravity)}
        self.world = w = World(self.root.get("model") or "world", **{**given, **options})
        w._contacts = self.contacts
        self.geoms, self.joints, self.masses = {}, {}, {}
        self.weighed = set()  # Bodies with an <inertial>.
        here = np.zeros(3), np.array([1.0, 0, 0, 0])
        for e in self.root.findall("worldbody"):
            self._contents(e, w.fixed, None, here)
        self._mass(float(compiler.get("settotalmass", -1)))
        self._contact_section()
        self._other_sections()
        self._start(keyframe)
        self._motors()

        if self.problems and strict:
            raise ValueError("this file uses what bourbon does not support:\n  "
                             + "\n  ".join(self.problems)
                             + "\npass strict=False to leave these out")
        for text in self.problems:
            warnings.warn(f"left out: {text}", stacklevel=3)
        for text in self.notes:
            warnings.warn(text, stacklevel=3)
        return w

    def _contents(self, element, body, inherited, at):
        """Everything inside a <body>, <worldbody>, or <frame>; `at` is the pose of the frame."""
        def place(a):
            p, q = self._pose(a)
            return at[0] + _matrix(at[1]) @ p, _times(at[1], q)

        for e in element:
            if e.tag == "body":
                a = self._attributes(e, inherited=inherited)
                name = e.get("name") or f"body{len(self.world.bodies)}"
                if float(a.get("gravcomp", 0)):
                    self.problem(f"body {name!r}: gravity compensation")
                b = self.world.body(name, *place(a), parent=body)
                if any(x.tag == "inertial" for x in self._own(e)):
                    self.weighed.add(b.index)
                self._contents(e, b, a.get("childclass") or inherited, (np.zeros(3), np.array([1.0, 0, 0, 0])))
            elif e.tag == "frame":
                a = self._attributes(e)
                self._contents(e, body, a.get("childclass") or inherited, place(a))
            elif e.tag in ("joint", "freejoint"):
                self._joint(e, body, inherited, at)
            elif e.tag == "geom":
                a = self._attributes(e, inherited=inherited)
                self._geom(e, a, body, at)
            elif e.tag == "inertial":
                a = self._attributes(e)
                p, q = place(a)
                if "fullinertia" in a:
                    xx, yy, zz, xy, xz, yz = _numbers(a["fullinertia"])
                    m = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
                else:
                    m = np.diag(_numbers(a.get("diaginertia", "0 0 0")))
                self.masses.setdefault(body.index, {})["given"] = (
                    float(a["mass"]), p, _matrix(q) @ m @ _matrix(q).T)
            elif e.tag not in ("site", "camera", "light"):
                self.problem(self._called(e))

    def _own(self, body):
        """What belongs to a <body> itself, also inside of frames."""
        for e in body:
            yield from self._own(e) if e.tag == "frame" else (e,)

    def _joint(self, e, body, inherited, at):
        a = self._attributes(e, inherited=inherited)
        kind = "free" if e.tag == "freejoint" else a.get("type", "hinge")
        name = e.get("name") or (f"{body.name}_joint" if not body.joints else f"{body.name}_joint{len(body.joints)}")
        where = f"joint {name!r}"
        get = lambda key: self._number(a, key, 0, where)
        damping, stiffness, armature, friction = map(get, ("damping", "stiffness", "armature", "frictionloss"))
        if any(_numbers(a.get("springdamper", "0"))):
            self.problem(f"{where}: springdamper")
        if kind == "free":
            if stiffness or friction:
                self.problem(f"{where}: spring or dry friction of a free joint")
            body._joint(body.name, FREE, damping=damping, armature=armature)
            self.joints[name] = body.joints[-1], 0.0, None
            return
        if kind not in ("hinge", "slide"):
            self.problem(f"{where}: type {kind!r}")
            return
        turn = self._angle if kind == "hinge" else float
        ref, relaxed = turn(get("ref")), turn(get("springref"))
        limits = self._limited(a, "limited", "range")
        if limits:
            limits = tuple(turn(x) - ref for x in limits)
            if not limits[0] < limits[1]:
                self.problem(f"{where}: empty range")
                limits = None
        frame = _matrix(at[1])
        axis = frame @ _numbers(a.get("axis", "0 0 1"))
        anchor = at[0] + frame @ _numbers(a.get("pos", "0 0 0"))
        body._joint(name, HINGE if kind == "hinge" else SLIDE, tuple(axis), limits, damping, stiffness,
                    armature, tuple(anchor), friction, relaxed - ref if stiffness else 0.0)
        most = self._limited(a, "actuatorfrclimited", "actuatorfrcrange")
        self.joints[name] = body.joints[-1], ref, most

    def _mesh(self, name, where):
        """Points, triangles, and what counts as inside of a mesh; None if it cannot be loaded."""
        if name in self.meshes:
            return self.meshes[name]
        self.meshes[name] = None
        stem = lambda m: os.path.splitext(os.path.basename(m.get("file", "")))[0]
        found = [m for m in self._section("asset") if m.tag == "mesh" and name == (m.get("name") or stem(m))]
        if not found:
            raise ValueError(f"{where} uses the unknown mesh {name!r}")
        a = self._attributes(found[0])
        try:
            if "file" in a:
                if self.folder is None and not os.path.isabs(os.path.join(self.mesh_folder, a["file"])):
                    raise ValueError("text cannot use mesh files; pass the name of the MJCF file instead")
                points, faces = load_mesh(os.path.join(self.folder or "", self.mesh_folder, a["file"]))
            elif "vertex" in a:
                points = np.array(_numbers(a["vertex"])).reshape(-1, 3)
                faces = np.array(_numbers(a["face"]), int).reshape(-1, 3) if "face" in a else None
            else:
                raise ValueError("neither a file nor points")
        except (OSError, ValueError) as e:
            self.problem(f"mesh {name!r}: {e}")
            return None
        if "refpos" in a or "refquat" in a:
            q = np.array(_numbers(a.get("refquat", "1 0 0 0")))
            points = (points - _numbers(a.get("refpos", "0 0 0"))) @ _matrix(q / np.linalg.norm(q))
        scale = np.array(_numbers(a.get("scale", "1 1 1")))
        if faces is not None and scale.prod() < 0:
            faces = faces[:, ::-1]
        self.meshes[name] = points * scale, faces, a.get("inertia", "legacy")
        return self.meshes[name]

    def _geom(self, e, a, body, at):
        kind, where = a.get("type", "sphere"), self._called(e)
        if where == "<geom>":
            where = f"a geom of body {body.name!r}"
        size = _numbers(a.get("size", "0 0 0"))
        if "fromto" in a:
            ends = np.array(_numbers(a["fromto"])).reshape(2, 3)
            p, q, half = _between(ends[1], ends[0])
            size = [size[0], size[0], half] if kind in ("box", "ellipsoid") else [size[0], half]
        else:
            p, q = self._pose(a)
        p, q = at[0] + _matrix(at[1]) @ p, _times(at[1], q)
        contype, conaffinity = (int(a.get(k, 1)) for k in ("contype", "conaffinity"))
        named = e.get("name") and any(e.get("name") in (x.get("geom1"), x.get("geom2"))
                                      for x in self._section("contact") if x.tag == "pair")
        collides = bool(contype or conaffinity or named) and not self.no_contacts
        mesh = None
        if kind == "sdf" or "mesh" in a and kind != "mesh":
            if collides:
                self.problem(f"{where}: {'type ' + repr(kind) if kind == 'sdf' else 'a shape fitted to a mesh'}")
            return

        # Mass.
        group = int(a.get("group", 0))
        if body.index and self.groups[0] <= group <= self.groups[1]:
            weight = float(a["mass"]) if "mass" in a else None
            density = float(a.get("density", 1000))
            has_mass = density != 0 if weight is None else weight != 0
            given = self.from_geoms == "false" or (self.from_geoms == "auto" and body.index in self.weighed)
            has_mass = has_mass and not given
        else:
            has_mass = False
        if kind == "mesh" and (collides or has_mass):
            mesh = self._mesh(a.get("mesh"), where)
            if mesh is None:
                return
        if has_mass:
            if mesh:
                self._mesh_mass(where, body, mesh, weight, density, p, q)
            elif kind != "plane":
                if a.get("shellinertia", "false") == "true":
                    self.problem(f"{where}: mass of a hollow shape")
                volume, inertia = _solid(kind, size)
                r = _matrix(q)
                self.masses.setdefault(body.index, {}).setdefault("geoms", []).append(
                    (volume * density if weight is None else weight, p, r @ np.diag(inertia) @ r.T))

        rgba = a.get("rgba") or self.materials.get(a.get("material"), {}).get("rgba")
        color = tuple(_numbers(rgba)[:3]) if rgba else None
        friction = _numbers(a.get("friction", "1"))[0]
        condim = int(a.get("condim", 3))
        if kind == "mesh" and not collides:
            return  # Only a look.
        if kind == "hfield":
            if collides:
                self.problem(f"{where}: collision with a height field; use World.terrain")
            return
        if kind == "plane":
            shape = PLANE, (0, 0, 0)
            up = _matrix(q)[:, 2]
            if up[2] < 1 - 1e-6 or abs(p[2]) > 1e-6:
                self.note(f"{where}: views draw planes flat at height 0, though they collide as in the file")
            if body.index:
                self.problem(f"{where}: a plane outside of <worldbody>")
                return
            color = COLORS["gray"] if color is None else color
        elif kind == "sphere":
            shape = SPHERE, (size[0], 0, 0)
        elif kind == "box":
            shape = BOX, size[:3]
        elif kind == "mesh":
            shape = HULL, mesh[0]
        elif kind == "ellipsoid":
            # Points spread evenly over a ball.
            z, turn = 1 - (2 * np.arange(64) + 1) / 64, np.arange(64) * math.pi * (3 - math.sqrt(5))
            r = np.sqrt(1 - z * z)
            shape = HULL, np.stack([r * np.cos(turn), r * np.sin(turn), z], 1) * size[:3]
            if collides:
                self.note(f"{where}: this ellipsoid collides as a hull with 64 corners")
        elif kind == "cylinder" and size[1] - size[0] < 1e-3 * size[0]:
            shape = HULL, _prism(*size[:2])
            if collides:
                self.note(f"{where}: this cylinder collides as a prism with 32 sides")
        elif kind in ("capsule", "cylinder"):
            r, half = size[:2]
            if kind == "cylinder":
                half -= r
                if collides:
                    self.note(f"{where}: this cylinder collides as a capsule")
            shape = CAPSULE, (r, half, 0)
        else:
            self.problem(f"{where}: type {kind!r}")
            return
        body._shape(*shape, tuple(p), tuple(q), 0.0, friction, color, collides)
        key = body.index, len(body.shapes) - 1
        self.contacts.rules[key] = contype, conaffinity, condim, int(a.get("priority", 0))
        if collides and condim > 3:
            self.note("torsional and rolling friction (condim 4 and 6) is not used")
        if e.get("name"):
            self.geoms[e.get("name")] = key

    def _mesh_mass(self, where, body, mesh, weight, density, p, q):
        points, faces, kind = mesh
        if faces is None or kind not in ("legacy", "exact"):
            self.problem(f"{where}: mass of a mesh " + ("without faces" if faces is None else f"with inertia={kind!r}"))
            return
        try:
            volume, com, inertia = solid(points, faces, kind == "legacy")
        except ValueError as e:
            self.problem(f"{where}: {e}")
            return
        r = _matrix(q)
        self.masses.setdefault(body.index, {}).setdefault("geoms", []).append(
            (volume * density if weight is None else weight, p + r @ com, r @ (inertia / volume) @ r.T))

    def _mass(self, total):
        """Mass properties of each body, from <inertial> or added up over its shapes."""
        out = {}
        for i, m in self.masses.items():
            if "given" in m and self.from_geoms != "true":
                mass, com, inertia = m["given"]
            elif "geoms" in m:
                mass = sum(x[0] for x in m["geoms"])
                com = sum(x[0] * x[1] for x in m["geoms"]) / mass
                inertia = np.zeros((3, 3))
                for weight, p, unit in m["geoms"]:
                    d = p - com
                    inertia += weight * (unit + d @ d * np.eye(3) - np.outer(d, d))
            else:
                continue
            out[i] = mass, com, inertia
        for b in self.world.bodies[1:]:
            mass, com, inertia = out.get(b.index, (0.0, np.zeros(3), np.zeros((3, 3))))
            if self.least[0] > mass or self.least[1]:
                values, axes = np.linalg.eigh(inertia)
                inertia = axes @ np.diag(np.maximum(values, self.least[1])) @ axes.T
                mass = max(mass, self.least[0])
            out[b.index] = mass, com, inertia
        scale = total / sum(m[0] for m in out.values()) if total > 0 and out else 1.0
        for i, (mass, com, m) in out.items():
            if mass or m.any():
                m = m * scale
                self.world.bodies[i].inertial(mass * scale, tuple(com), (m[0, 0], m[1, 1], m[2, 2],
                                                                         m[0, 1], m[0, 2], m[1, 2]))

    def _contact_section(self):
        bodies = {b.name: b.index for b in self.world.bodies}
        for e in self._section("contact"):
            if e.tag == "exclude":
                names = e.get("body1"), e.get("body2")
                for n in names:
                    if n not in bodies:
                        raise ValueError(f"<exclude> uses the unknown body {n!r}")
                self.contacts.excluded.add(tuple(sorted(bodies[n] for n in names)))
            elif e.tag == "pair":
                a = self._attributes(e)
                names = a["geom1"], a["geom2"]
                if any(n not in self.geoms for n in names):  # A problem was reported where it is a mesh.
                    self.problem(f"contact pair of {names[0]!r} and {names[1]!r}")
                    continue
                x, y = sorted(self.geoms[n] for n in names)
                (_, _, dx, px), (_, _, dy, py) = self.contacts.rules[x], self.contacts.rules[y]
                shape = lambda k: self.world.bodies[k[0]].shapes[k[1]]
                lead = [x, y] if px == py else [x] if px > py else [y]
                friction = max(shape(k)[5] for k in lead)
                condim = max(self.contacts.rules[k][2] for k in lead)
                if "friction" in a:
                    friction = _numbers(a["friction"])[0]
                condim = int(a.get("condim", condim))
                if not self.no_contacts:
                    self.contacts.explicit[x, y] = friction if condim > 1 else 0.0

    def _other_sections(self):
        for e in self.root:
            if e.tag == "equality":
                for c in e:
                    if c.get("active", "true") != "false":
                        self.problem(f"equality constraint {self._called(c)}")
            elif e.tag == "tendon":
                for c in e:
                    # A tendon that does nothing by itself only measures a length.
                    acts = {"stiffness", "damping", "frictionloss", "armature", "range", "actuatorfrcrange"}
                    a = {**self.classes[c.get("class") or self.main].get("tendon", {}), **c.attrib}
                    if any(any(_numbers(a[k])) for k in acts & set(a)) and a.get("limited") != "false":
                        self.problem(f"tendon {self._called(c)}")
            elif e.tag not in IGNORED and len(e):
                self.problem(f"section <{e.tag}>")

    def _start(self, keyframe):
        """Where every joint starts, and the controls that belong to it."""
        w, self.key_ctrl = self.world, None
        order = [(j, ref) for b in w.bodies for j in b.joints
                 for x, ref, _ in self.joints.values() if x is j]
        if keyframe is None:
            for j, _ in order:
                if j["kind"] != FREE:
                    w.start[j["name"]] = min(max(0.0, j["lo"]), j["hi"]) if j["lo"] < j["hi"] else 0.0
            return
        keys = [k for k in self._section("keyframe") if k.tag == "key"]
        names = [k.get("name") for k in keys]
        if keyframe in names:
            key = keys[names.index(keyframe)]
        elif isinstance(keyframe, int) and 0 <= keyframe < len(keys):
            key = keys[keyframe]
        else:
            raise ValueError(f"no keyframe {keyframe!r}; the file has "
                             + (", ".join(repr(n or i) for i, n in enumerate(names)) or "none"))
        width = sum(7 if j["kind"] == FREE else 1 for j, _ in order)
        if key.get("qpos"):
            q, at = _numbers(key.get("qpos")), 0
            if len(q) != width:
                self.problem(f"keyframe {keyframe!r} has {len(q)} positions, but {width} are left")
                return
            for j, ref in order:
                if j["kind"] == FREE:
                    turn = np.array(q[at + 3:at + 7])
                    w.start[j["name"]] = [*q[at:at + 3], *(turn / np.linalg.norm(turn))]
                    at += 7
                else:
                    w.start[j["name"]] = q[at] - ref
                    at += 1
        else:
            w.start.update({j["name"]: 0.0 for j, _ in order if j["kind"] != FREE})
        if any(_numbers(key.get("qvel", "0"))):
            self.note(f"keyframe {keyframe!r}: speeds are not taken over; set s.v in reset()")
        if key.get("ctrl"):
            self.key_ctrl = _numbers(key.get("ctrl"))

    def _motors(self):
        actuators = self._section("actuator")
        ctrl = self.key_ctrl
        if ctrl is not None and len(ctrl) != len(actuators):
            raise ValueError(f"the keyframe has {len(ctrl)} controls for {len(actuators)} actuators")
        for i, e in enumerate(actuators):
            where = f"actuator {e.get('name') or e.get('joint') or i!r}"
            if e.tag not in ("general", "motor", "position", "velocity"):
                self.problem(f"{where}: <{e.tag}>")
                continue
            a = self._attributes(e)
            name = a.get("joint") or a.get("jointinparent")
            if name is None:
                self.problem(f"{where}: moves something other than a joint")
                continue
            if name not in self.joints:
                self.problem(f"{where}: its joint {name!r} is not there")
                continue
            joint, ref, joint_force = self.joints[name]
            if joint["kind"] == FREE:
                self.problem(f"{where}: pushes a free body")
                continue
            if joint_force and joint["name"] in [m["joint"] for m in self.world.motors]:
                self.problem(f"{where}: actuatorfrcrange over several actuators")
            motor = self._motor(e.tag, a, where, joint, ref, joint_force, None if ctrl is None else ctrl[i])
            if motor:
                self.world._motor(joint["name"], motor)

    def _motor(self, tag, a, where, joint, ref, joint_force, held):
        """One motor or servo. Its force is gear (gain ctrl + b0 + b1 length + b2 speed)."""
        gear, *others = _numbers(a.get("gear", "1"))
        if gear == 0:
            self.problem(f"{where}: gear is 0")
            return None
        b0 = b1 = b2 = 0.0
        gain = 1.0
        if tag == "position":
            gain = self._number(a, "kp", 1, where)
            b1, b2 = -gain, -self._number(a, "kv", 0, where)
            for k in ("dampratio", "timeconst"):
                if float(a.get(k, 0)):
                    self.problem(f"{where}: {k}")
        elif tag == "velocity":
            gain = self._number(a, "kv", 1, where)
            b2 = -gain
        elif tag == "general":
            gain = _numbers(a.get("gainprm", "1"))[0]
            bias = a.get("biastype", "none")
            if a.get("gaintype", "fixed") != "fixed" or bias not in ("none", "affine"):
                self.problem(f"{where}: gaintype or biastype")
            if a.get("dyntype", "none") != "none":
                self.problem(f"{where}: dyntype {a['dyntype']!r}")
            if bias == "affine":
                b0, b1, b2 = (_numbers(a.get("biasprm", "0")) + [0.0, 0.0])[:3]
        if b1 > 0 or b2 > 0 or gain == 0 or (b1 == 0 and b0):
            self.problem(f"{where}: gain and bias")
            return None
        control = self._limited(a, "ctrllimited", "ctrlrange")
        force = self._limited(a, "forcelimited", "forcerange")
        if tag == "position" and float(a.get("inheritrange", 0)) and joint["lo"] < joint["hi"]:
            mid, half = (joint["lo"] + joint["hi"]) / 2 + ref, (joint["hi"] - joint["lo"]) / 2
            half *= float(a["inheritrange"])
            control = mid - half, mid + half
        damping = 0.0
        if b2:
            if force or joint_force:
                damping = -b2 * gear * gear  # Within the limit.
            else:
                joint["damping"] -= b2 * gear * gear

        if b1 == 0:  # The command is a fraction of the largest force.
            limits, strongest = [control] if control else [], math.inf
            for f, scale in ((force, gain), (joint_force, gain * gear)):
                if not f:
                    continue
                even = abs(f[0] + f[1]) <= 1e-6 * abs(f[1])
                if damping and not even:
                    self.problem(f"{where}: force limits that differ by direction")
                if even and (control or damping):  # Cuts the force, as in MuJoCo; actions cover the control range.
                    strongest = min(strongest, abs(f[1] / scale * gain * gear))
                elif control:
                    self.note(f"{where}: its force limits differ by direction, so actions cover them and not the control range")
                if not (even and control):
                    limits.append(sorted(x / scale for x in f))
            lo, hi = max((x[0] for x in limits), default=-max(1.0, abs(held or 0))), min((x[1] for x in limits), default=max(1.0, abs(held or 0)))
            if damping and held is not None and not control:  # More than the force at rest: only damping makes that useful.
                lo, hi = min(lo, -abs(held)), max(hi, abs(held))
            most = max(abs(lo), abs(hi))
            if not lo < hi:
                self.problem(f"{where}: empty control range")
                return None
            if not limits:
                self.note(f"{where} has no limits; actions reach a force of {abs(gain * gear) * most:g}")
            home = min(max(held or 0.0, lo), hi) / most
            lo, hi = lo / most, hi / most
            top = gain * gear * most
            return dict(kind="force", gain=top, limit=strongest if damping else min(abs(top), strongest), home=home,
                        span=max(hi - home, home - lo), range=(lo, hi), damping=damping)

        # A servo: the command is a joint position.
        target = lambda c: (gain * c + b0) / (-b1 * gear) - ref
        strongest = 1e9
        for f, scale in ((force, abs(gear)), (joint_force, 1.0)):
            if f:
                if abs(f[0] + f[1]) > 1e-6 * abs(f[1]):
                    self.problem(f"{where}: force limits that differ by direction")
                strongest = min(strongest, scale * min(abs(f[0]), abs(f[1])))
        start = self.world.start.get(joint["name"], 0.0)
        home = start if held is None else target(held)
        limits = tuple(sorted(target(c) for c in control)) if control else None
        if limits:
            home = min(max(home, limits[0]), limits[1])
            lo, hi = limits
        elif joint["lo"] < joint["hi"]:
            lo, hi = joint["lo"], joint["hi"]
        else:
            lo, hi = (home - math.pi, home + math.pi) if joint["kind"] == HINGE else (home - 1, home + 1)
            self.note(f"{where} has no limits; actions reach {'half a turn' if joint['kind'] == HINGE else '1 m'}")
        return dict(kind="position", gain=-b1 * gear * gear, limit=strongest, home=home,
                    span=max(hi - home, home - lo), range=limits, damping=damping)
