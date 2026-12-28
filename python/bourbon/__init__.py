"""bourbon: build a 3D or 2D world and train whatever lives in it.

    import bourbon as bb
    run = bb.train("cartpole", preset="quick", live=True)
    run.show()

Start your own task with `bourbon new my_task.py`.
"""
from ._lib import Error, gpu_name
from .check import check
from .env import Env, Recorder, Role, Sim, make, task, tasks
from .world import Body, World, euler, load_urdf, quadruped
from .gym import actor, to_gym
from .mjcf import load_mjcf
from .show import show
from .train import Learner, Live, Policies, Policy, Run, evaluate, record, train

__version__ = "0.1.10"
__all__ = ["Body", "Env", "Error", "Learner", "Live", "Policies", "Policy", "Recorder", "Role", "Run", "Sim",
           "actor", "check", "euler", "evaluate", "gpu_name", "load_mjcf", "load_urdf", "make", "quadruped", "record", "show",
           "task",
           "tasks", "to_gym", "train", "World"]
