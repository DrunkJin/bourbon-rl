"""Speed, start-up time, and size, against MuJoCo on the same scenes.

    python benchmarks/speed.py            this simulator
    python benchmarks/speed.py --mujoco   MuJoCo as well (pip install mujoco)
    python benchmarks/speed.py --gpu      this simulator on the graphics chip as well, more copies

Every scene runs as 256 separate copies with a 4 ms time step. Motors get the same random commands,
held for 5 steps. Results are physics steps per second summed over all copies: the best of 3 runs.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

COPIES, HOLD, DT = 256, 5, .004

LEG = """<link name="{n}t"><inertial><origin xyz="0 0 -.1"/><mass value=".5"/>
<inertia ixx=".002" iyy=".002" izz=".0002" ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="{n}h" type="revolute"><parent link="base"/><child link="{n}t"/><origin xyz="{x} {y} 0"/>
<axis xyz="0 1 0"/><limit lower="-1.5" upper="1.5" effort="8" velocity="50"/><dynamics damping=".2"/></joint>
<link name="{n}s"><inertial><origin xyz="0 0 -.1"/><mass value=".2"/>
<inertia ixx=".001" iyy=".001" izz=".0001" ixy="0" ixz="0" iyz="0"/></inertial>
<collision><origin xyz="0 0 -.2"/><geometry><sphere radius=".03"/></geometry></collision></link>
<joint name="{n}k" type="revolute"><parent link="{n}t"/><child link="{n}s"/><origin xyz="0 0 -.2"/>
<axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="8" velocity="50"/><dynamics damping=".2"/></joint>"""
WALKER = """<robot name="walker"><link name="base"><inertial><mass value="5"/>
<inertia ixx=".03" iyy=".08" izz=".1" ixy="0" ixz="0" iyz="0"/></inertial>
<collision><geometry><box size=".4 .2 .1"/></geometry></collision></link>""" + "".join(
    LEG.format(n=n, x=x, y=y) for n, x, y in (
        ("a", .2, .12), ("b", .2, -.12), ("c", -.2, .12), ("d", -.2, -.12))) + "</robot>"
ARM = """<robot name="arm"><link name="base"/>""" + "".join(
    f"""<link name="l{i}"><inertial><origin xyz="0 0 .1"/><mass value="1"/>
<inertia ixx=".004" iyy=".004" izz=".001" ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="j{i}" type="continuous"><parent link="{f'l{i - 1}' if i else 'base'}"/><child link="l{i}"/>
<origin xyz="0 0 {.2 if i else 0}"/><axis xyz="{'0 1 0' if i % 2 else '0 0 1'}"/>
<limit effort="5" velocity="50"/><dynamics damping=".5"/></joint>""" for i in range(7)) + "</robot>"


def scenes():
    """name: (URDF or None, height, boxes)"""
    return {"arm, 7 joints, no contact": (ARM, 0, 0),
            "four-legged robot on the ground": (WALKER, .45, 0),
            "five loose boxes in a tower": (None, 0, 5)}


def commands(motors, calls, copies=COPIES):
    return np.random.default_rng(1).uniform(-1, 1, (calls, copies, motors))


def ours(scene, threads, steps, copies=COPIES, device="cpu"):
    import bourbon as bb
    urdf, height, boxes = scene
    options = dict(dt=DT)
    if urdf:
        w = bb.load_urdf(urdf, floating=height > 0, at=(0, 0, height), **options)
        for joint, effort in w.efforts.items():
            w.motor(joint, force=effort)
    else:
        w = bb.World(**options)
        for i in range(boxes):
            w.body(f"b{i}", at=(0, 0, .1 + .2 * i), free=True).box((.2, .2, .2), mass=1)
    sim, calls = bb.Sim(w, copies, threads, device), steps // HOLD
    ctrl = commands(sim.nu, calls, copies)
    start = time.perf_counter()
    for c in ctrl:
        sim.step(c, HOLD)
        sim.read("q")  # As training does; the graphics chip works in the background otherwise.
    seconds = time.perf_counter() - start
    assert np.isfinite(sim.read("q")).all()
    return copies * calls * HOLD / seconds


def mujoco_model(scene):
    import mujoco
    urdf, height, boxes = scene
    spec = mujoco.MjSpec.from_string(urdf) if urdf else mujoco.MjSpec()
    spec.option.timestep = DT
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    if not urdf or height:
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], friction=[.8, 0, 0])
    if height:
        base = spec.worldbody.first_body()
        base.pos = [0, 0, height]
        base.add_freejoint()
    for i in range(boxes):
        b = spec.worldbody.add_body(pos=[0, 0, .1 + .2 * i])
        b.add_freejoint()
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.1] * 3, mass=1, friction=[.8, 0, 0])
    for j in list(spec.joints):
        if j.type == mujoco.mjtJoint.mjJNT_HINGE:
            effort = 5 if urdf is ARM else 8
            spec.add_actuator(target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT, gainprm=[effort] + [0] * 9)
    return spec.compile()


def theirs(scene, threads, steps):
    import mujoco
    from mujoco import rollout
    m = mujoco_model(scene)
    data = [mujoco.MjData(m) for _ in range(threads)]
    state = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
    mujoco.mj_getState(m, data[0], state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    calls = steps // HOLD
    ctrl = np.repeat(commands(m.nu, calls).transpose(1, 0, 2), HOLD, 1)
    # One native call for the whole run: the fastest way to use MuJoCo from Python.
    with rollout.Rollout(nthread=threads if threads > 1 else 0) as r:
        start = time.perf_counter()
        r.rollout([m] * COPIES, data, np.tile(state, (COPIES, 1)), ctrl if m.nu else None,
                  nstep=calls * HOLD)
        return COPIES * calls * HOLD / (time.perf_counter() - start)


def start_up(code):
    """Seconds from starting Python to the first simulated step, minus Python and numpy."""
    def run(c):
        best = 9e9
        for _ in range(5):
            t = time.perf_counter()
            subprocess.run([sys.executable, "-c", "import numpy\n" + c], check=True)
            best = min(best, time.perf_counter() - t)
        return best
    return run(code) - run("")


def folder_size(module):
    folder = Path(module.__file__).parent
    extra = 0
    if module.__name__ == "bourbon" and not list(folder.glob("*bourbon_core*")):
        extra = Path(module._lib.lib._name).stat().st_size  # Running from the source folder.
    return (extra + sum(f.stat().st_size for f in folder.rglob("*")
               if f.is_file() and "__pycache__" not in f.parts)) / 1e6


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mujoco", action="store_true")
    p.add_argument("--gpu", action="store_true")
    a = p.parse_args()
    engines, cores = {"bourbon": ours}, os.cpu_count()
    if a.mujoco:
        engines["MuJoCo"] = theirs
    for threads in (1, cores):
        print(f"\nsteps per second, {threads} thread{'s' * (threads > 1)}")
        for name, scene in scenes().items():
            line = f"  {name:34}"
            for engine, run in engines.items():
                rough = run(scene, threads, 50)  # Size the measured runs to about 1 second.
                steps = max(50, min(2000, int(rough / COPIES) // HOLD * HOLD))
                line += f"{engine} {max(run(scene, threads, steps) for _ in range(3)):12,.0f}   "
            print(line, flush=True)
    if a.gpu:
        # As many steps on both: the robot falls at first, which is easy, and the chip slows down in a long run.
        for copies in (1024, 4096, 16384):
            print(f"\n1,000 steps of {copies} copies, steps per second")
            for name, scene in scenes().items():
                cpu, chip = (max(ours(scene, threads, 1000, copies, device) for _ in range(2))
                             for threads, device in ((cores, "cpu"), (0, "gpu")))
                print(f"  {name:34}{cores} threads {cpu:12,.0f}   graphics chip {chip:12,.0f}", flush=True)
    import bourbon
    print(f"\nstart-up  bourbon {start_up('import bourbon as bb; w = bb.World(); w.body(chr(98), free=True).sphere(.1, mass=1); bb.Sim(w).step()'):.3f} s", end="")
    if a.mujoco:
        import mujoco
        xml = "<mujoco><worldbody><body><freejoint/><geom size='.1'/></body></worldbody></mujoco>"
        code = f'import mujoco; m = mujoco.MjModel.from_xml_string("{xml}"); mujoco.mj_step(m, mujoco.MjData(m))'
        print(f"   MuJoCo {start_up(code):.3f} s", end="")
    print(f"\ninstalled bourbon {folder_size(bourbon):.1f} MB", end="")
    if a.mujoco:
        print(f"   MuJoCo {folder_size(mujoco):.1f} MB", end="")
    print()


if __name__ == "__main__":
    main()
