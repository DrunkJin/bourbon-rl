"""Read the shape of a mesh from an STL, OBJ, or MSH file."""
import os
import struct

import numpy as np

FORMATS = ".stl, .obj, and .msh"


def load_mesh(path):
    """Points (n, 3) and triangles (m, 3), or None for a file with points alone."""
    kind = os.path.splitext(path)[1].lower()
    if kind not in (".stl", ".obj", ".msh"):
        raise ValueError(f"{path}: meshes of type {kind or 'unknown'!r} cannot be read, only {FORMATS}")
    with open(path, "rb") as f:
        data = f.read()
    try:
        points, faces = {".stl": _stl, ".obj": _obj, ".msh": _msh}[kind](data)
    except (ValueError, IndexError, struct.error) as e:
        raise ValueError(f"{path} is not a {kind[1:].upper()} file that can be read: {e}") from None
    if faces is not None and len(faces) and not (0 <= faces.min() and faces.max() < len(points)):
        raise ValueError(f"{path}: a face uses a point that is not there")
    return points, faces


def _stl(data):
    count = struct.unpack("<I", data[80:84])[0] if len(data) >= 84 else -1
    if len(data) >= 84 + 50 * count and count > 0:
        kind = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")])
        points = np.frombuffer(data, kind, count, 84)["corners"].reshape(-1, 3)
    else:
        words = [line.split() for line in data.decode("ascii", "replace").splitlines()]
        points = np.array([w[1:4] for w in words if w and w[0].lower() == "vertex"], float)
        if not len(points) or len(points) % 3:
            raise ValueError("no triangles")
    return points.astype(float), np.arange(len(points)).reshape(-1, 3)


def _obj(data):
    points, faces = [], []
    for line in data.decode("utf-8", "replace").splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "v":
            points.append([float(x) for x in words[1:4]])
        elif words[0] == "f":
            corners = [int(w.split("/")[0]) for w in words[1:]]
            corners = [c - 1 if c > 0 else len(points) + c for c in corners]
            faces += [(corners[0], *corners[k:k + 2]) for k in range(1, len(corners) - 1)]
    if not points:
        raise ValueError("no points")
    return np.array(points), np.array(faces, int) if faces else None


def _msh(data):
    points, normals, textures, faces = struct.unpack("<4i", data[:16])
    if min(points, normals, textures, faces) < 0 or len(data) != 16 + 12 * (points + normals + faces) + 8 * textures:
        raise ValueError("sizes do not fit")
    p = np.frombuffer(data, "<f4", 3 * points, 16).reshape(-1, 3).astype(float)
    return p, np.frombuffer(data, "<i4", 3 * faces, len(data) - 12 * faces).reshape(-1, 3) if faces else None


def solid(points, faces, absolute=False):
    """Volume, center of mass, and inertia about it at a density of one, of what the triangles enclose.

    It adds up the pyramids between each triangle and a point in the middle. `absolute` counts all
    of them as positive, as MuJoCo does by default. Then the middle matters for dented meshes, and
    is chosen as there: first the center of the surface, then the center of mass.
    """
    if not absolute:
        _, number = np.unique(points, axis=0, return_inverse=True)
        f = number.reshape(-1)[faces]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        sides = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        if len(np.unique(sides, axis=0)) < len(sides):
            raise ValueError("the faces of a mesh must all be counterclockwise from outside")

    def pyramids(middle):
        t = points[faces] - middle
        volume = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6
        volume = np.abs(volume) if absolute else volume
        if not volume.sum() > 1e-12 * np.ptp(points, axis=0).max() ** 3:
            raise ValueError("a mesh that encloses nothing has no mass")
        return t, volume

    t = points[faces]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    middle = area @ t.mean(1) / max(area.sum(), 1e-300)
    t, volume = pyramids(middle)
    com = middle + volume @ t.sum(1) / (4 * volume.sum())
    t, volume = pyramids(com)
    s = t.sum(1)
    second = (np.einsum("i,ikj,ikl->jl", volume, t, t) + np.einsum("i,ij,il->jl", volume, s, s)) / 20
    return volume.sum(), com, np.trace(second) * np.eye(3) - second
