"""ctypes binding of the C interface (crates/capi/include/bourbon.h)."""
import ctypes as C
import operator
import os
import sys
from pathlib import Path

import numpy as np

ABI = 1


class Error(RuntimeError):
    """A problem reported by the simulator."""


def _find(name="bourbon_core", variable="BOURBON_LIBRARY"):
    name = {"darwin": f"lib{name}.dylib", "win32": f"{name}.dll"}.get(sys.platform, f"lib{name}.so")
    here = Path(__file__).resolve().parent
    places = [here / name, here.parents[1] / "target" / "release" / name]
    if os.environ.get(variable):
        places.insert(0, Path(os.environ[variable]))
    for p in places:
        if p.is_file():
            return p
    if "gpu" in name:
        raise Error(f"{name} not found; install without BOURBON_GPU=0, "
                    "or build it with `cargo build --release -p bourbon-gpu`")
    raise ImportError(f"{name} not found; build it with `cargo build --release`")


def _load():
    path = _find()
    lib = C.CDLL(str(path))
    # Wheels for x86 also bring a build for processors since about 2013, which steps many worlds faster.
    fast = path.with_name(path.name.replace("bourbon_core", "bourbon_core_v3"))
    if not os.environ.get("BOURBON_LIBRARY") and fast.is_file() and lib.rl_cpu_is_v3():
        lib = C.CDLL(str(fast))
    return lib


lib = _load()
lib.rl_abi_version.restype = C.c_uint32
if lib.rl_abi_version() != ABI:
    raise ImportError(f"library ABI {lib.rl_abi_version()} does not match this package ({ABI})")


class Config(C.Structure):
    _fields_ = [(n, C.c_size_t) for n in (
        "envs", "horizon", "epochs", "minibatches", "hidden_units", "hidden_layers", "threads")]
    _fields_ += [("seed", C.c_uint64)]
    _fields_ += [(n, C.c_double) for n in (
        "gamma", "lambda_", "clip", "learning_rate", "target_kl", "entropy")]


class Stats(C.Structure):
    _fields_ = [(n, C.c_double) for n in (
        "iteration", "total_steps", "reward_per_step", "episode_return", "episode_length", "kl",
        "learning_rate", "std", "level", "sim_seconds", "learn_seconds")]


class Train(C.Structure):
    _fields_ = [("config", Config), ("iterations", C.c_size_t), ("dir", C.c_char_p),
                ("resume", C.c_char_p), ("live", C.c_char_p), ("record", C.c_char_p),
                ("record_every", C.c_size_t), ("clip_seconds", C.c_double), ("keep", C.c_size_t)]


Report = C.CFUNCTYPE(C.c_int, C.POINTER(Stats), C.c_void_p)

_P, _S, _D, _I, _T = C.c_void_p, C.c_size_t, C.c_double, C.c_int, C.c_char_p
_SIGNATURES = {
    "rl_env_create": [_T, _S, C.c_uint64, _S, _P],
    "rl_env_size": [_P, _P, _P, _P],
    "rl_env_reset": [_P, _P, _P, _S],
    "rl_env_step": [_P, _P, _S, _P, _S, _P, _P, _P, _S, _P, _S],
    "rl_model_create": [_P],
    "rl_model_options": [_P, _D, _P, _I, _S, _I],
    "rl_model_sleep": [_P, _D, _D],
    "rl_model_body": [_P, _S, _P, _P, _P],
    "rl_model_mass": [_P, _S, _D, _P, _P],
    "rl_model_joint": [_P, _S, _I, _P, _P, _D, _D, _D, _D, _D, _P],
    "rl_model_joint_passive": [_P, _S, _D, _D],
    "rl_model_pair": [_P, _S, _S, _D],
    "rl_model_geom": [_P, _S, _I, _P, _P, _P, _D, _D, _D, _P, _I, _P],
    "rl_model_hull": [_P, _S, _P, _S, _S, _P, _P, _D, _D, _D, _P, _I, _P],
    "rl_model_terrain": [_P, _S, _S, _D, _D, _D, _P, _S],
    "rl_model_actuator": [_P, _S, _I, _D, _D, _P],
    "rl_model_actuator_damping": [_P, _S, _D],
    "rl_sim_create": [_P, _S, _S, _P],
    "rl_sim_create_gpu": [_P, _S, _P, _P],
    "rl_sim_step": [_P, _P, _S, _S],
    "rl_sim_read": [_P, _I, _P, _S],
    "rl_rotate": [_P, _S, _P, _S, C.c_int],
    "rl_sim_contact": [_P, _S, _S, _P, _S],
    "rl_sim_impact": [_P, _S, _S, _P, _S],
    "rl_sim_place": [_P, _P, _S, _S, _P, _S],
    "rl_sim_move": [_P, _P, _S],
    "rl_sim_write": [_P, _P, _S, _P, _S, _P, _S],
    "rl_sim_wrench": [_P, _P, _S],
    "rl_learner_create": [_S, _S, _P, _P],
    "rl_learner_create_choices": [_S, _P, _S, _P, _P],
    "rl_learner_size": [_P, _P, _P],
    "rl_learner_act": [_P, _P, _S, _P, _S],
    "rl_learner_record": [_P, _P, _P, _P, _S, _P, _S],
    "rl_learner_update": [_P, _P, _S, _P],
    "rl_learner_use_gpu": [_P, _P],
    "rl_gpu_name": [_P, _P, _S],
    "rl_learner_save": [_P, _T],
    "rl_learner_resume": [_P, _T],
    "rl_learner_policy": [_P, _P],
    "rl_policy_load": [_T, _P],
    "rl_policy_export": [_P, _T],
    "rl_policy_size": [_P, _P, _P],
    "rl_policy_act": [_P, _S, _P, _S, _P, _S],
    "rl_train": [_T, _P, Report, _P, _P, _S],
    "rl_recorder_create": [_P, _D, _T, _D, _P],
    "rl_recorder_create_env": [_P, _T, _P],
    "rl_recorder_look": [_P, _D, _D, _D],
    "rl_recorder_push": [_P, _P, _S, _P, _P],
    "rl_recorder_push_env": [_P, _P, _S],
    "rl_recorder_save_html": [_P, _T],
    "rl_recorder_save_mp4": [_P, _T, _S, _S, _D, _S],
    "rl_live_create": [_T, _T, _T, _P, _P],
    "rl_live_point": [_P, _S, _P, _S],
    "rl_live_clip": [_P, _S, _P],
    "rl_live_done": [_P],
}


def _check(code, _function, _arguments):
    if code != 0:
        raise Error(lib.rl_last_error().decode())
    return code


for _name, _args in _SIGNATURES.items():
    _f = getattr(lib, _name, None)
    if _f is None:
        raise ImportError(f"{lib._name} is older than this package: it has no {_name}. Build it again with "
                          "`cargo build --release`, or unset BOURBON_LIBRARY if that names it")
    _f.argtypes, _f.restype, _f.errcheck = _args, C.c_int, _check
lib.rl_last_error.restype = lib.rl_task_name.restype = C.c_char_p
lib.rl_task_name.argtypes = [_S]
lib.rl_sim_width.argtypes, lib.rl_sim_width.restype = [_P, _I], _S
lib.rl_task_iterations.argtypes, lib.rl_task_iterations.restype = [_T], _S
lib.rl_env_control_dt.argtypes, lib.rl_env_control_dt.restype = [_P], C.c_double
lib.rl_live_wanted.argtypes, lib.rl_live_wanted.restype = [_P, _S], C.c_int


_gpu = None


def _find_nvrtc():
    """NVIDIA's compiler as pip installs it, where the system's loader does not look."""
    if os.environ.get("BOURBON_NVRTC"):
        return
    for place in map(Path, sys.path):
        for pattern in ("libnvrtc.so*", "nvrtc64_*_0.dll"):
            for found in sorted((place / "nvidia").rglob(pattern), reverse=True):
                os.environ["BOURBON_NVRTC"] = str(found)
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(str(found.parent))
                return


def gpu_engine():
    """Functions that run programs on the graphics chip; loaded when first needed."""
    global _gpu
    if _gpu is None:
        _find_nvrtc()
        _gpu = C.CDLL(str(_find("bourbon_gpu", "BOURBON_GPU_LIBRARY")))
        _gpu.rl_gpu_engine.restype = C.c_void_p
    return _gpu.rl_gpu_engine()


def gpu_name():
    """The graphics chip that device="gpu" uses, such as "Apple M1 (Metal)"."""
    out = C.create_string_buffer(256)
    lib.rl_gpu_name(gpu_engine(), out, len(out))
    return out.value.decode()


def check_device(device):
    if device not in ("cpu", "gpu"):
        raise ValueError(f'device must be "cpu" or "gpu", got {device!r}')
    return device


class Handle:
    """Owns one C object and frees it exactly once."""

    def __init__(self, kind, create, *args):
        self._free = getattr(lib, f"rl_{kind}_free")
        self._free.argtypes, self._free.restype = [_P], None
        self.pointer = C.c_void_p()
        create(*args, C.byref(self.pointer))

    @property
    def _as_parameter_(self):
        return self.pointer

    def __del__(self):
        if getattr(self, "pointer", None):
            self._free(self.pointer)
            self.pointer = None


def whole(x, what):
    """A whole number of at least 1, or a readable error."""
    try:
        n = operator.index(x)
    except TypeError:
        n = 0
    if n < 1:
        raise ValueError(f"{what} must be a whole number of at least 1, not {x!r}")
    return n


def array(x, dtype, shape, what):
    """Contiguous array of exactly `shape`, or a readable error."""
    if x is None:
        raise ValueError(f"{what} must have shape {tuple(shape)}, got None")
    a = np.ascontiguousarray(x, dtype=dtype)
    if a.shape != tuple(shape):
        raise ValueError(f"{what} must have shape {tuple(shape)}, got {a.shape}")
    return a


def vec(x, n, what="vector"):
    """Pointer to n doubles; None stays NULL. ctypes keeps the array alive during the call."""
    if x is None:
        return None
    return (C.c_double * n)(*np.asarray(x, dtype=float).reshape(-1)) if np.size(x) == n else _bad(
        f"{what} needs {n} numbers, got {x!r}")


def _bad(message):
    raise ValueError(message)


def encode(x):
    return None if x is None else os.fsencode(x) if isinstance(x, os.PathLike) else str(x).encode()
