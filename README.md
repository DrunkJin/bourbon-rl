# Bourbon

[한국어](README.ko.md)

Build a world, train whatever lives in it, and watch it learn in your browser.
Robots, cars, 2D games, and players competing with each other all work the same way.

<p align="center">
  <img src="docs/media/biped.gif" width="24%" alt="A two-legged character walking">
  <img src="docs/media/jump.gif" width="24%" alt="A 2D platform game player jumping across gaps">
  <img src="docs/media/tag.gif" width="24%" alt="A tagger hunting two runners among pillars">
  <img src="docs/media/car.gif" width="24%" alt="A car steering to a goal">
</p>

```python
import bourbon as bb

run = bb.train("cartpole", preset="quick", live=True)   # opens a live 3D view
run.show()                                              # watch the result
```

One package with nothing else to set up: the physics engine, neural networks, PPO, renderer, and
video encoder are written from scratch in Rust. It needs no GPU, and can use one.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DrunkJin/bourbon-rl/blob/main/examples/colab.ipynb) Train your first policy in the browser, with nothing to install.

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/cocoyachi/bourbon-rl-build-train-and-test-a-simulator) A longer tour: a game, a robot that learns to run, tests against MuJoCo, and an NVIDIA GPU.

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/cocoyachi/car-soccer-four-cars-learn-by-self-play) Car soccer, two against two: watch four cars learn the game by playing against themselves.

## Install

For Windows (x86-64), Linux (x86-64 and ARM), and Macs with Apple chips, with Python 3.9 or newer:

```sh
pip install bourbon-rl
bourbon new my_task.py && python my_task.py      # start from a small working task
bourbon new game.py --example pong               # or from any example below
```

## Your own task

A world and a task fit in one file. Every value is a numpy array with one entry per copy of the
world, because many copies run at once.

```python
import numpy as np
import bourbon as bb

world = bb.World("cart", dt=0.01, ground=False)
cart = world.body("cart").slide("x", axis="x", limits=(-2, 2)).box((.3, .2, .1), mass=1)
cart.body("pole").hinge("tilt", axis="y").capsule((0, 0, 0), (0, 0, .8), radius=.03, mass=.1)
world.motor("x", force=20)

@bb.task(world, control_hz=50, seconds=10)
class Balance:
    def reset(self, s, rng):
        s.set("tilt", rng.uniform(-.05, .05, s.n))
    def observe(self, s):
        return [s.q, s.v]
    def reward(self, s):
        return 1 - np.abs(s.angle("tilt"))
    def terminated(self, s):
        return np.abs(s.angle("tilt")) > .4

bb.show(world)                  # look before you train
bb.check(Balance)               # finds common mistakes
run = bb.train(Balance, live=True)

print(bb.evaluate(Balance, "random"))   # compare with random actions
print(bb.evaluate(Balance, run))
run.record("balance.html")              # a 3D replay in one file; .mp4 makes a video
```

### The world

| | |
|---|---|
| Moves freely in 3D | `world.body("ball", at=(0, 0, 1), free=True)` |
| Moves in 2D (x and z) | `world.body("hero", planar=True)`: joints `hero_x`, `hero_z`, `hero_angle` |
| Moves along or around an axis | `.slide("x", axis="x")`, `.hinge("knee", axis="y", limits=(0, 2))`, in m and rad |
| Attached to another body | `arm.body("hand", at=(0, 0, .5))` |
| Shapes | `.box((x, y, z), mass=1)` with full side lengths, `.sphere(r, mass=1)`, `.capsule(start, end, radius=r, mass=1)`, `.cylinder(start, end, radius=r, mass=1)` |
| Mesh | `.mesh("part.stl", mass=1, scale=.001)`: STL, OBJ, or MSH, or an array of points. It collides as its convex hull with up to 64 corners, so hollows are filled; give a hollow thing as several meshes |
| Surface | `friction=0.8`, `bounce=0.8`, `color="red"`, `collide=False` |
| Walls and platforms | `world.fixed.box(...)` |
| Hills | `world.terrain(heights, cell=0.1)`: `heights[y, x]`, centered on (0, 0) |
| Still, but somewhere new in every episode | `world.body("pad").box((2, 1, .2))` without joints, then `s.place("pad", position)` in `reset` |
| Lifts, ferries, turntables | the same body, moved in `control`: `s.move("pad", position=path(s.time + s.dt))` or `velocity=v`. It keeps to its path and carries what lies on it |
| Many things that mostly lie still | `bb.World(sleep=True)`: free bodies without joints of their own that lie still for half a second fall asleep, alone or together with all that they touch. They stay exactly where they are and cost far less, until something touches or pushes them; see [below](#sleeping-bodies) |
| Motors | `world.motor("x", force=20)`, `world.servo("knee", stiffness=50, damping=2, force=30)` |
| Friction and springs in a joint | `.hinge("knee", friction=.1, damping=.5, stiffness=20, rest=.3)`: `friction` holds the joint against less than that torque |
| MuJoCo file | `robot = bb.load_mjcf("robot.xml", keyframe="home")` brings its motors along, see [below](#mujoco-files) |
| URDF file | `robot = bb.load_urdf("robot.urdf")`, then `robot.motor(joint, force=effort)` for each of `robot.efforts.items()`. Meshes work, also with `package://`. Unsupported parts raise an error, and what is left out gives a warning. `robot.speeds` holds the velocity limits, which nothing applies |

### The task

| | |
|---|---|
| Joint position and speed | `s.angle("tilt")`, `s.speed("tilt")`: shape (n,). Positions count from the pose you built: a slide of a body at x = 3 starts at 0 |
| Body position and velocity | `s.body("ball").position`, `.velocity`, `.angular_velocity`, `.quaternion`: rows of 3 or 4 |
| Contact | `s.touching("ball", "hand")`: True or False; `s.contact("ball", "hand")`, `s.body("foot").contact_force`: mean force over the control step, shape (n, 3). The ground is called `"world"` |
| Impact speed | `s.impact("ship", "pad")`: how fast they met, just before the contact slowed them (m/s) |
| Throw or place a body | in `reset`: `s.place("ball", position, velocity=v, rotation=q)` |
| Raw state | `s.q`, `s.v`: joints in the order added. A free body has 7 positions (x, y, z, quaternion w, x, y, z) and 6 speeds (linear, angular) |
| Reach a goal | `succeeded(self, s)` ends the episode as a success and reports `success_rate`; `terminated(self, s)` ends it as a failure |
| Report your own results | `metrics(self, s)` returns `{"hit": ...}`; shown while training and by `bb.evaluate`. True/False counts if it was ever True in the episode, a number counts as it is at the end |
| Body frame | `s.body("car").up`, `.to_local(vectors)`, `.to_world(vectors)`, `.point(offset)` |
| Remember something per episode | `memory = {"goal": 3}` gives `s.goal` with shape (n, 3) |
| Buttons instead of motors | `choices = {"move": ["left", "stay", "right"]}` and `s.chose("move", "left")` |
| Free-form control | `actions = 2`, then `control(self, s)` reads `s.action`, calls `s.push("ball", force, torque)` in world axes, or returns motor commands. A force holds for a whole control step of 1/`control_hz` s, so stiff springs and dampers belong in a servo or joint |
| Players sharing one policy | `@bb.task(world, agents=2)`: `observe(self, s, me)`, `reward(self, s, me)`. `s.action` has shape (n, 2, actions). If one wins what the other loses, training shows the return against random players. `bb.evaluate(Duel, [run, "random"])` lets two policies meet |
| Roles with their own policies | `@bb.task(world, roles={"tagger": 1, "runner": 2})`: `observe(self, s, role, me)`, `reward(self, s, role, me)`. Each role needs `actions = {"tagger": 2, "runner": 2}` or `choices` by role, and `control` turns them into forces, see [tag.py](examples/tag.py). `bb.evaluate(Tag, {"tagger": run, "runner": "random"})` mixes them |
| Camera | `view = 8` (meters), `camera(self, s)` returns the point to look at, `goal(self, s)` a point to mark. `run.record("a.mp4", width=1280, height=720, yaw=0, pitch=.5, distance=4)` sets the picture; worlds that move in 2D are shown from the side |

### MuJoCo files

`bb.load_mjcf("robot.xml")` reads MJCF, with default classes, included files, contact masks, motors, and
keyframes. Masses, poses, joint accelerations, and the pairs of shapes that collide match MuJoCo in our tests,
which include the Ant, Half Cheetah, Hopper, Walker, and Humanoid files of Gymnasium.

- Actions from -1 to 1 cover the control range of each motor. 0 keeps servos at the start pose.
- Meshes collide as their convex hulls, as in MuJoCo, with up to 64 corners. Those that are only looks are not drawn.
- What bourbon does not have, such as tendons, ball joints, and equality constraints, raises one error that lists
  all of it. `strict=False` leaves those things out.
- Contacts are rigid here and soft in MuJoCo, so motion with contacts is similar, not equal, and policies carry over only in part.
  Policies trained here on Gymnasium's tasks scored 52% (Half Cheetah), 18% (Hopper), and 15% (Walker) of their return in MuJoCo; train where
  the policy has to work. Cylinders collide as capsules, or as prisms if they
  are wider than long, and torsional friction is not used.
- A file without a floor gets one with `ground=True`.
- Joint positions count from the pose in the file. MuJoCo adds the `ref` of a joint: `rootz` of its Hopper starts at 1.25
  there and at 0 here. Add it in `observe` if a policy has to run in both.
- The integrator that a file asks for is not taken over. `world.integrator = "rk4"` gives fourth order (CPU only).

### Save, continue, compare

```python
run = bb.train(Balance)                         # saved in runs/Balance, the next one in runs/Balance-2
more = bb.train(Balance, resume=run)            # or resume="runs/Balance"
bb.evaluate(Balance, more, episodes=200, seed=5, threads=2)
bb.evaluate(Balance, "runs/Balance")            # in another program: name the folder
action = bb.Policy("runs/Balance")(obs)         # use the network by hand
bb.train(Balance, minutes=5)                    # stop after a time; or iterations=300
```

`run.path` is the folder of a run, and `dir="runs/name"` chooses it. An earlier run in that folder is kept under
other file names, and an older `run` in your program keeps its own policy. The policy is saved after the first iteration, every
30 seconds, and at the end, also after Ctrl-C or `kill`. `seed` drives `reset` and `"random"`. If `reset` uses no randomness, a trained policy plays the same
episode every time. `threads` works in `train`, `evaluate`, `check`, `show`, and `record`; 0 means all cores.

### When it does not learn

- **It avoids the goal.** If every step earns reward and reaching the goal ends the episode, staying
  alive pays more. Make the final reward larger than what the remaining steps could earn.
- **`terminated` or time limit?** `terminated` means nothing more can be earned. When `seconds` runs
  out, the learner estimates what would have followed, so do not report that as `terminated`.
- **Something is misspelled or has the wrong shape.** `bb.check(Balance)` tries the task and names the line.
- **You cannot tell whether it is any good.** Add `metrics` and compare with `bb.evaluate(task, "random")`.

### Examples

Each was trained three times from different seeds (sumo 13 times). A range covers all of them; a single number held every time.

| | | Trained result |
|---|---|---|
| [jump_2d.py](examples/jump_2d.py) | 2D platform game with buttons | 0 falls in 100 games |
| [pong.py](examples/pong.py) | Pong with buttons, a policy for each side | each side wins 100 of 100 games against random play |
| [throw.py](examples/throw.py) | a robot arm swats a ball thrown at it | hits 100 of 100 balls (random actions: 11) |
| [lander.py](examples/lander.py) | land a craft on a pad with three on/off engines | 100 soft landings in 100 (random actions: 0) |
| [crawler.py](examples/crawler.py) | a URDF robot crawls over bumps, then trains further from its saved run | 0.8 to 1.2 m in 10 s, then 1.8 to 3.1 m |
| [hound.py](examples/hound.py) | a four-legged robot from an MJCF file learns to run | 0 falls in 100 runs, 30 to 35 m in 10 s (random actions: falls 99 times) |
| [ferry_2d.py](examples/ferry_2d.py) | 2D game: ride a ferry and a lift to the top | gets there in 85 to 94 of 100 games (random actions: 0) |
| [sumo.py](examples/sumo.py) | two players push each other out of a ring | wins 92 to 100% of the rounds against random play, all of them in 11 of 13 trainings |
| [tag.py](examples/tag.py) | one tagger and two runners, each role with its own policy | trained tagger catches 1.7 to 2.0 of 2 random runners |
| [car.py](examples/car.py) | steer a car to a goal | arrives in 99 to 100% of 200 drives |
| [hopper_2d.py](examples/hopper_2d.py) | one-legged 2D hopper | 0 falls in 100 episodes |

Built-in tasks: `cartpole`, `arm`, `drone`, `quadruped`, `quadruped-rough`, `biped`, `biped-rough`.

## Watch training on a server

```sh
bourbon train biped --live 8080             # on the server
ssh -L 8080:localhost:8080 my-server      # on your machine, then open http://localhost:8080
```

The server sends only poses; your browser draws them. While nobody watches, no clips are made.
The view is reachable from the same machine only. `--live 0.0.0.0:8080` opens it to the network:
it has no login and no encryption, so use that only on networks you trust.

Files are off by default. `--record replay` keeps small 3D pages (about 0.05 to 0.5 MB each),
`--record video` keeps MP4 files, `--record-every N` sets how often, and `--keep N` keeps only the
newest. Any saved policy can be recorded later: `bourbon record biped runs/biped --out walk.mp4`.

## Other libraries and languages

- **Your Gymnasium environment here**: `run = bb.train(gym.make("CartPole-v1"))`. `bb.evaluate`, `bb.check`, and
  `bb.show(run)`, which opens the window of the environment, take it too. Give a function that makes the environment if it
  cannot be copied, or a `VectorEnv` that restarts in the same step. Observations are flattened, there are no
  convolutions for images, and actions from -1 to 1 cover the action space. `act = bb.actor(env, run)` does the same in
  your own loop: `env.step(act(obs))`. `live` and `record` need a bourbon world.
- **Our tasks in other Gymnasium libraries**: `bb.to_gym(Balance)` or, vectorized, `bb.to_gym(Balance, 64)`.
- **Physics alone**: `sim = bb.Sim(world, 4096)`, then `sim.step(ctrl, substeps=5)` with `ctrl` of shape
  (4096, motors), and `sim.read("q")`, `"v"`, `"position"`, or `"contact"`. `sim.write(mask, q, v)` sets a state.
- **Your own loop**: `bb.Learner(obs_dim, act_dim)` or `bb.Learner(obs_dim, choices=(3,))` is PPO alone.
  `help(bb.Learner)` shows the loop and every array shape.
- **Game engines, browsers, robots**: `run.policy.export("walk.onnx")`, or `bourbon export runs/biped --out walk.onnx`,
  writes an ONNX model. It maps `obs` to `action` as `run.policy(obs)` does, normalization included.
- **C and C++**: [bourbon.h](crates/capi/include/bourbon.h) and [bourbon.hpp](crates/capi/include/bourbon.hpp).

```sh
cargo build --release
cc examples/pendulum.c -Icrates/capi/include -Ltarget/release -lbourbon_core -Wl,-rpath,$PWD/target/release -lm -o pendulum
clang++ -std=c++17 examples/train.cpp -Icrates/capi/include \
    -Ltarget/release -lbourbon_core -Wl,-rpath,$PWD/target/release -o train
```

With Visual C++ on Windows, in a developer command prompt:

```bat
copy target\release\bourbon_core.dll .
cl /EHsc /std:c++17 examples\train.cpp /Icrates\capi\include target\release\bourbon_core.dll.lib
```

## Speed and size

Physics steps per second on an Apple M1, 256 copies of each scene, 4 ms time step:

| | bourbon, 1 thread | MuJoCo 4.2.0, 1 thread | bourbon, 8 threads | MuJoCo, 8 threads |
|---|---|---|---|---|
| Arm with 7 joints | **1,960,000** | 497,000 | **5,900,000** | 2,555,000 |
| Four-legged robot on the ground | **264,000** | 137,000 | **1,108,000** | 648,000 |
| Tower of five loose boxes | **203,000** | 147,000 | **830,000** | 702,000 |

| | bourbon | MuJoCo |
|---|---|---|
| Installed size, without numpy | 7.4 MB (2.7 MB without the GPU part), 4 MB more on x86 | 43.5 MB |
| Start of Python to first step, without Python and numpy | 0.03 s | 0.06 s |

More scenes on one thread, 16 copies: how many times as fast bourbon is. The piles are 12 random models each, with masses
from 0.2 to 5 kg; in brackets the 95 % interval over models.

| | MuJoCo, elliptic cones | MuJoCo, pyramids (its default) |
|---|---|---|
| Robot of [hound.py](examples/hound.py), whose own parts can collide, random commands | 2.0x | 1.8x |
| 3 to 10 boxes on top of each other | 1.29x (1.23 to 1.36) | 1.40x (1.33 to 1.48) |
| 8 boxes, balls, and capsules on the floor | 1.06x (1.02 to 1.09) | 1.06x (1.03 to 1.10) |
| 16 of them between four walls | 1.06x (1.03 to 1.10) | 0.98x (0.94 to 1.02) |

Measure it yourself: `PYTHONPATH=python python benchmarks/speed.py --mujoco` and `benchmarks/piles.py`.

Training on Macs with Apple chips uses their matrix units, through a library of macOS. Whole training runs on an M1, physics
included, in iterations per second:

| | own vector code only | with matrix units | |
|---|---|---|---|
| cartpole | 99 | 126 | 1.27x |
| arm | 24.7 | 33.1 | 1.34x |
| quadruped | 3.55 | 5.43 | 1.46x |
| biped-rough | 2.26 | 3.11 | 1.39x |

`BOURBON_OWN_PRODUCTS=1` in the environment turns them off. The same seed gives the same policy each time, but not the same one
with and without them.

On x86 the wheels bring two builds and load the one for AVX2 where it can run. One thread of an Intel Xeon 8573C
steps the three scenes of the table at 2,403,000, 245,000, and 188,000, and MuJoCo at 413,000, 114,000, and 125,000.

### Sleeping bodies

With `bb.World(sleep=True)`, free bodies without joints of their own stop being computed once they have been slower
than 1 mm/s for half a second, island by island: a heap sleeps as a whole or not at all. Sleepers keep their place to
the bit and still report their contact forces. On an M1, with 16 worlds on one thread, microseconds per step:

| Scene | `sleep=False` | `sleep=True` |
|---|---|---|
| Heap of 16 boxes at rest | 21.6 | **5.4** |
| The same heap while it tumbles | 18.9 | 19.0 |
| Quadruped that walks, 12 boxes and balls at rest 2 m away | 17.0 | **8.7** |
| The quadruped alone | 3.7 | |

- Awake again in the same step: whatever an awake body touches, with all that lie with it, also when a fast one
  arrives from far away within the step; a body under a force from `s.push`; the whole world after it is reset or
  written, or after one of its bodies is placed with `s.place` or moved with `s.move`.
- Bodies with joints never sleep, and nothing that touches them does: nothing would tell a sleeper that a motor pulls.
- It is off by default because results change: sleepers stop completely, where they would creep otherwise, and
  the solver, which works on all contacts of a world at once, gives other bodies of the world slightly different
  numbers. What only just moves is stopped for good: a ball balanced 1 µm off the top of another stays there,
  where it rolls off within 4 s without sleep, and so does one on a slope without friction of 0.005 degrees. Worlds stepped alone and in groups still agree to the bit.
- `sleep=0.01` sets the speed in m/s below which a body counts as still. The speed that turning gives its surface counts too,
  and so does the speed that it would gain in half a second at the rate of the last step: what has just lost its
  support is slow, but does not count as still.
- Where there is gravity, only what rests on something that never moves sleeps, directly or through others that
  sleep with it, with contacts that are closed and press. Nothing sleeps in the air. Nor does anything sleep that
  gains more than a hundredth of the speed of free fall, so that weak gravity or long steps do not make what
  falls or slides count as still; below that hundredth it does count. A sleeper lies where its last step awake
  began, which is where the solver found what holds it, and the force that it reports is the one of that step.
- Prediction, poses, and the broad phase of collisions are still computed for sleepers, which is why a sleeper
  is not free. Not with `integrator="rk4"`, and not on the graphics chip, where the option does nothing.
- MuJoCo and most game engines have the same idea. No speed comparison with them has been made.

### On the graphics chip

```python
bb.train(Walk, num_envs=8192, device="gpu")     # also in make, evaluate, to_gym, and bb.Sim
```

Physics and learning then run on the graphics chip.
`bb.gpu_name()` tells which chip is used and how, or raises `bb.Error` if there is none:

| Chip | Runs through |
|---|---|
| Apple | Metal |
| NVIDIA | CUDA, when `pip install "bourbon-rl[cuda]"` or the CUDA toolkit is there; otherwise Vulkan |
| AMD, Intel | Vulkan, on Windows as well. Direct3D 12, which versions up to 0.1.7 could use, gave wrong numbers in new programs |

Physics steps per second on the same M1, 1,000 steps of 16,384 copies (`benchmarks/speed.py --gpu`), the better of two runs. Earlier versions of
this table came from runs so short that the chip had not slowed down yet, and showed up to 30 million for the arm. In
some runs the chip stays at a lower clock, and the arm then reaches only 8 million:

| | 8 CPU threads | M1 GPU | |
|---|---|---|---|
| Arm with 7 joints | 6,627,000 | **12,639,000** | 1.9x |
| Four-legged robot on the ground | 1,019,000 | **2,203,000** | 2.2x |
| Tower of five loose boxes | 675,000 | **1,464,000** | 2.2x |

On a Kaggle machine with an NVIDIA Tesla T4, the robot of [hound.py](examples/hound.py) holding its start pose (version 0.1.4):

| Copies | 4 CPU threads | T4 (CUDA) | |
|---|---|---|---|
| 1,024 | 84,000 | **1,587,000** | 19x |
| 16,384 | 83,000 | **3,627,000** | 44x |

Seconds per training iteration of [hound.py](examples/hound.py) on the M1 (128 x 128 network):

| Environments | All on the CPU | Only learning on the GPU | All on the GPU |
|---|---|---|---|
| 1,024 | **0.47** | 0.60 | 1.39 |
| 4,096 | **1.92** | 2.28 | 2.56 |
| 8,192 | **4.06** | 4.76 | 4.44 |

- On this Mac, training runs fastest on the CPU alone, which is the default. The graphics chip is for machines whose CPU is
  slow next to it, like the one with the T4, where only physics was timed. `bb.train(bb.make(Walk, 1024), device="gpu")` keeps the physics on the CPU.
- Your task code (`observe`, `reward`, ...) stays on the CPU.
- Numbers have single precision, and hard impacts are solved with fewer passes than on the CPU.
  Fast bodies do not go through thin walls, but what spins fast after a hit overlaps more than on the CPU.
  A step takes 10 passes by default, up to 40 where bodies lie on each other, and up to 160 where light ones carry
  others hundreds of times as heavy. Towers of eight boxes stand;
  for higher ones raise `solver_iterations`. Heaps of 48 boxes run on an M1. If a copy needs more
  memory than the chip allows, an error says so. Large heaps are not what the graphics chip is good at: on an M1 the CPU
  is five times as fast with 512 copies of a heap of 12 boxes, and even with 4,096 copies of 32.
  Learning takes the same steps as on the CPU. Rounding can
  still move a policy by some percent: PPO cuts off samples at a sharp edge, and one may fall on the other side.
- It runs `@bourbon.task` classes with everything they can do, except `integrator="rk4"`. Built-in tasks
  run on the CPU.
- **Tested on an Apple M1 and, through CUDA, on an NVIDIA Tesla T4.** On the T4 only the checks of the
  [Kaggle notebook](https://www.kaggle.com/code/cocoyachi/bourbon-rl-build-train-and-test-a-simulator)
  ran, not the whole test suite. Vulkan passes the tests on Linux and
  Windows with a driver that imitates a chip on the processor, but has not run on a real one. There is no comparison with other GPU simulators yet.
- The virtual chip of a Mac in a virtual machine does not build the program for heaps of many contacts, and an error says so.
  On ARM, Mesa's `llvmpipe` 25.2, which imitates a chip on the processor, can crash; newer versions do not.

## Accuracy

Error against textbook answers with a 4 ms time step:

| | bourbon | bourbon `rk4` | MuJoCo 4.2.0 defaults |
|---|---|---|---|
| Distance slid down a slope | 0.2% | 1e-11% | 0.2% |
| Creep of a box resting on a slope, 10 s | 0 mm | 0 mm | 8.9 mm |
| Ten-box tower, drift in 20 s | 0.0009 mm | 0.0009 mm | 6.1 mm |
| 100 kg box on a 1 kg box | 0.00000002 mm | 0.00000002 mm | 9.9 mm |
| Box spinning freely, change of energy in 10 s | 2e-11% | 2e-7% | 107% |

These answers assume perfectly rigid bodies, while MuJoCo softens contacts on purpose, so the
comparison favors bourbon. Method, all results, and limits: [docs/accuracy.md](docs/accuracy.md).

## Limits

- Tested on Apple M1 macOS. CI runs the tests on Windows (x86-64), Linux (x86-64 and ARM), and macOS, on
  machines without a GPU.
- Meshes collide as convex hulls. No closed joint loops, soft bodies, or learning from camera images.
- PPO is the only algorithm. One policy uses either continuous actions or choices, not both.
- All players of a world finish an episode together, and always face the newest opponent.
- MP4 files use H.264, which may need a patent license depending on country and use. 3D replays do not.

## From source

With [Rust](https://rustup.rs): `pip install ./python`. `BOURBON_GPU=0` in the environment leaves out the GPU part.

## Tests

```sh
cargo test --release --workspace
PYTHONPATH=python python -m pytest python/tests
```

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), as you prefer.
