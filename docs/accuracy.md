# Accuracy

[한국어](accuracy.ko.md)

How closely the simulator follows the laws of mechanics, how that was measured, and where it falls short.

- [Against textbook answers](#against-textbook-answers)
- [Contacts](#contacts)
- [Fast things](#fast-things)
- [Bounces](#bounces)
- [Spinning bodies and chains of joints](#spinning-bodies-and-chains-of-joints)
- [Order of accuracy](#order-of-accuracy)

Unless it says otherwise, numbers are from an Apple M1 with one thread and a time step (`dt`) of 4 ms, and "before" means
version 0.1.7.

## Against textbook answers

Seven scenes with a known answer, computed the same way with this simulator and MuJoCo 4.2.0. All values are errors, except
for the speed at the end: smaller is better.

```sh
pip install mujoco
PYTHONPATH=python python benchmarks/accuracy.py --mujoco
```

- `bourbon` is the default integrator, `bourbon rk4` is `World(integrator="rk4")`.
- `MuJoCo default` has elliptic friction cones and otherwise its default settings. `strict friction` adds `impratio=10` and
  `noslip_iterations=10`.
- **The answers assume perfectly rigid bodies.** MuJoCo softens contacts by design, so this comparison is not in its favor.
  `solref` and `solimp` can make its contacts stiffer. That was not tried here.
- There is no textbook answer for a robot that hits the ground, so no such scene is here. The table promises nothing about them.

```
slide: A box slides 2 s down a 20 degree slope, friction 0.2: relative error of the distance.
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      5.00e-04     1.00e-03     2.00e-03     4.00e-03
bourbon rk4                  5.43e-13     2.14e-12     8.35e-12     3.31e-11
MuJoCo default               5.10e-04     1.03e-03     2.09e-03     4.48e-03
MuJoCo strict friction       5.54e-04     1.02e-03     2.17e-03     4.27e-03

stick: The same slope with friction 0.8 for 10 s: the box must not move (m).
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      3.08e-13     1.23e-12     4.93e-12     1.97e-11
bourbon rk4                  3.08e-13     1.23e-12     4.93e-12     1.97e-11
MuJoCo default               8.80e-03     8.83e-03     8.89e-03     9.01e-03
MuJoCo strict friction       7.00e-05     1.02e-04     1.66e-04     2.93e-04

roll: A ball rolls 2 s down the slope without slipping: relative error of the distance.
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      5.00e-04     1.00e-03     2.00e-03     4.00e-03
bourbon rk4                  1.52e-14     3.34e-15     6.49e-15     9.27e-16
MuJoCo default               1.38e-03     1.89e-03     2.89e-03     4.90e-03
MuJoCo strict friction       1.49e-03     1.99e-03     2.99e-03     5.00e-03

skid: A ball thrown at 5 m/s skids until it rolls at 5/7 of that: relative speed error.
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      1.45e-14     6.71e-15     5.84e-15     2.49e-16
bourbon rk4                  1.45e-14     6.71e-15     5.84e-15     1.24e-16
MuJoCo default               5.93e-04     7.19e-04     1.16e-03     1.16e-03
MuJoCo strict friction       6.19e-04     7.43e-04     1.87e-03     5.99e-03

stack: Ten 20 cm boxes stand for 20 s: largest distance from the exact position (m).
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      3.10e-08     1.43e-07     9.23e-07     1.06e-06
bourbon rk4                  3.09e-08     1.41e-07     8.65e-07     3.69e-05
MuJoCo default               6.10e-03     6.10e-03     6.10e-03     6.10e-03
MuJoCo strict friction       6.10e-03     6.10e-03     6.10e-03     6.10e-03

heavy: A 100 kg box stands on a 1 kg box for 5 s: largest distance from the exact position (m).
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      7.18e-13     2.82e-12     1.88e-11     2.46e-08
bourbon rk4                  7.19e-13     2.82e-12     1.82e-11     4.28e-08
MuJoCo default               9.91e-03     9.91e-03     9.91e-03     9.91e-03
MuJoCo strict friction       9.91e-03     9.91e-03     9.91e-03     9.91e-03

tumble: A 5 x 10 x 40 cm box spins 10 s in weightless space, first at 6 rad/s: relative change of its energy.
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      4.71e-12     2.39e-12     1.18e-12     5.94e-13
bourbon rk4                  2.82e-12     7.03e-11     1.94e-09     5.69e-08
MuJoCo default               1.93e-01     4.29e-01     1.07e+00     3.57e+00
MuJoCo strict friction       1.93e-01     4.29e-01     1.07e+00     3.57e+00

speed: steps per second of the ten-box stack, one thread
bourbon                         92350
bourbon rk4                     74208
MuJoCo default                  89645
MuJoCo strict friction          25621
```

## Contacts

- Contacts and friction are solved with projected Gauss-Seidel sweeps, sped up by nonlinear conjugate gradients
  (Silcowitz et al., 2010). With few contacts the equations are solved directly once the same contacts stick, slide, and
  separate twice in a row, and the result is dropped if the error does not shrink. In piles, Newton steps for all contacts at once
  are mixed in where they help.
- The graphics chip computes with single precision and fewer sweeps.

## Fast things

A fast body can be on the other side of a thin wall at the end of a step. The simulator looks at the way in between.

| What | Went through before | Now |
|---|---|---|
| Ball thrown at 30 m/s against a 2 cm wall, CPU | 41% | 0 |
| Ball, box, capsule against that wall, graphics chip | 41%, 20%, 58% | 0 |
| 4 cm ball at 25 m/s against a 1 cm paddle on an arm | 64% | 0 |
| Baseball at 40 m/s against a 6 cm bat | 54% | 0 |
| Two 60 cm rods on hinges that swing at each other at 30 rad/s | 51% | 0 |
| The same at 60 rad/s | 67-100% | 0 |
| Balls thrown at 30 m/s into hills: sink in up to the center | 46% | 0 (CPU), 0.6% (graphics chip) |

**How.** On the CPU, bodies are looked at again where the step ends. If they overlap by more than 0.1 mm, passed each other, or
met on the way, the contacts found there are added and the step is solved again. If bodies still sink in by more than about 1/8 of
the thinner one, loose ones stop where they first touch and lose a little time, but no speed. The graphics chip instead looks
for the moment of the first touch and makes the contacts there.

**What it costs.** Heaps of round bodies are 4-12% slower, a ball on hills 13%, the arm that throws a ball
([throw.py](../examples/throw.py)) 6%. On the graphics chip a stack of five boxes is 12% slower and the arm 16%.

**What can still go wrong:**

- The parts of one robot are not followed against each other, nor are robots against hills. Two robots, or a robot and a fixed
  thing, are followed only if they are thinner together than the way at 50 m/s in a step (20 cm for 4 ms).
- Thin rods that spin fast pass each other now and then: 27 of 12,000 pairs in 40 ms, approaching at 2-12 m/s and
  spinning at up to 60 rad/s about each axis. With 2 ms none did. Use a smaller `dt` for such things.
- Plates that fly more than a thousand times their thickness in one step may pass.
- On the graphics chip, what spins fast after a hit overlaps more than on the CPU: 42% of capsule pairs that hit at 10 m/s
  overlapped by more than 10 mm (77% before, 0 on the CPU). A few pass each other. Bodies that became fast by a hit in the same step, and moving
  bases, are not followed there.
- Balls, capsules, and robots that start a step within 10 mm of something and leave sideways may be pushed without a touch. Loose boxes and meshes are not.
- Moving bodies apart that overlap already changes the angular momentum a little.

## Bounces

A bounce acts from the moment of touch within the step, and forces count for it only until then. So the height does not
depend on the time step:

| | `dt` | Before | Now | Exact |
|---|---|---|---|---|
| Ball dropped from 1 m, `bounce=0.5`, rises to | 1, 2, 4 ms | 25.3, 25.7, 26.4 cm | 25.0 cm | 25 cm |
| | 10 ms | 28.3 cm | 25.0 cm | 25 cm |
| Ball with `bounce=1`, energy after 20 s | 4 ms | 1.40 times | 1.00 times | 1 |
| | 10 ms | 1.99 times | 0.99 times | 1 |
| 256 tumbling boxes with `bounce=1`, 10 s, median | 10 ms | 1.44 times | 1.03 times | 1 |

These are CPU values. On the graphics chip the last three are now 1.00, 0.99, and 0.99.

- Single boxes still end between 0.4 and 1.2 times their energy: after one corner bounced, another may touch in the same step.
- This holds for a loose body that touches one other thing. It also holds for bodies on joints, such as those in 2D (`planar=True`), when they
  bounce off something that stands still. It does not where a joint turns by more than 0.25 rad in a step or, on the CPU, is at its limit. What touches several things at once
  bounces at the start of the step. On the graphics chip this makes scenes in which bodies on joints bounce slower: by 40% for a single 2D ball,
  by 15-30% for a bouncing leg with two joints.
- A heavy ball that bounces on a light one on the ground loses energy, as both hits fall into one step: with 100 times the mass,
  0.14 times the energy was left after 5 s on the CPU.
- Two loose bodies that hit each other keep their momentum exactly. Their angular momentum is off by 3e-4 to 9e-4 (median, CPU).
- What bounces in several places at once would gain energy if each place bounced as it should. Each group of bodies that touch
  bounces only as much as its energy allows, and not at all where there is no room.

## Spinning bodies and chains of joints

**Loose bodies.** Without contacts they follow Euler's equations by the midpoint rule, which keeps angular momentum and energy up to
rounding (`tumble` above). Contact impulses are added to the angular momentum at the start of the step.

**Chains of joints.** When joints turn fast, centrifugal and Coriolis forces change within a step. Taken from its start, they add energy
until the numbers overflow. If a step would add energy at more than 5% per second, and damping does not take that
away, the motion without forces is followed on its own, with fourth order if need be. Energy of 32 chains of three rods after 2 s without
friction, gravity, or contacts (median, 1 at the start):

| Joint speeds (standard deviation), `dt` | Before | Now | MuJoCo Euler, implicitfast | MuJoCo implicit | MuJoCo RK4 |
|---|---|---|---|---|---|
| 10 rad/s, 4 ms | 1.34 | 1.03 | 1.34 | 0.81 | 1.00 |
| 30 rad/s, 4 ms | overflow | 0.98 | overflow | 0.33 | 1.00 |
| 10 rad/s, 10 ms | 3.95 | 0.98 | 3.95 | 0.64 | 1.00 |
| 30 rad/s, 10 ms | overflow | 1.00 | overflow | 0.11 | 1.00 |

- Chains too fast to follow get the energy they had before. Over 90 kinds of chains (3-8 rods, masses up to 1:100, lengths up to
  1:10) the median after 2 s is 0.99-1.05, and the worst 1.29.
- Smaller gains are left alone and add up without damping: after 60 s the medians were 1.01-1.57.
- **Friction above 1 in corners**: a ball that spins in the corner of a floor and a wall presses on each by the friction of the other. With more friction
  than 1 the solver went in circles there and the ball jumped, by up to 23 mm with a friction of 2. The solver now notices that a pass takes back what the last
  one did, and goes only a part of the way. The slowing of the spin then matches the formula for friction from 1 to 4 on the CPU and on
  the graphics chip.
- **Chains that hit something** must not have more energy at the end of the step than right after the hit. Four ever lighter links that hit the
  ground with `bounce=1` had up to 643 times their energy after 3 s on the CPU and 9,504 times on the graphics chip. Now it is at most 1.3
  times. The price: they lose some, with medians of 0.98 (hanging) and 0.80 (floating) on the graphics chip, and
  0.99 and 0.81 on the CPU.
- In single precision the mass matrix of an arm loses its last digits where a slide carries a light link 100 m or more away. The graphics chip
  then puts a small number in place of what is left, instead of ending in values that are not numbers.
- Of 6,000 random worlds, speeds grew more than 50 times or overflowed in 39. Now they do in 3 (CPU).
- Robots with damped joints mostly take the same steps as before, bit by bit. The checks cost 0-5% on the CPU, and up to 10% of a step or 1.5% of the
  training time on the graphics chip.
- **Joints without damping**: small gains of each step add up there. Pendulums with two links and speeds around 5 rad/s had up to 85 times their
  energy after 60 s with 2 ms on the CPU. Worlds with a joint that has neither damping nor friction now follow the motion more closely: at most 4.2 times, with
  medians of 1.1-1.6, and 0.7-1.2 with four links. That costs up to a third of the speed of such pendulums. For long swings without damping use
  `World(integrator="rk4")` on the CPU: there the median stays within 4% in the same tests, at about a tenth of the speed.
- **Springs in joints** (`stiffness`) used to act with their force at the end of the step. That is stable however stiff they are, but
  damps the motion: a mass that swings at 25 rad/s without damping kept 0.7% of its swing after 5 s with 4 ms. Now a spring acts with its
  force at the start of the step, which damps nothing, and the mass keeps all of its swing up to about 1.7 / `dt` rad/s, and in arms, whose inertia changes with the pose, up to about 1 / `dt`. Stiffer springs, and servos,
  look ahead as far as the inertia in the present pose asks for. They come to rest instead of shaking without end, and fade.
- **Fast chains on stiff springs** could gain energy without end where poses change much within a step: an undamped chain of three
  links with 3000 N m/rad, thrown at 20 rad/s, overflowed with 4 ms, and often with 2 ms. Now each chain gets no more energy than it had, plus
  the work of forces and contacts. Of 128 such throws at 5, 20, and 60 rad/s, none had more than 2.2 times its energy after 4 s, with steps
  from 0.5 to 4 ms, and none more than 1.3 times after 64 s with 3 and 4 ms. The median at 20 rad/s after 4 s is 0.80 with 4 ms, 0.97 with
  2 ms, and 1.06 with 1 ms. With 4 ms it is down to 0.4 after 64 s: steps coarse for the springs lose energy. What exceeds the budget is
  taken from the motion of the springs alone, so that hits keep their momentum and joints without springs their spin. A chain hit from outside takes up what it should with fine enough steps (0.670 of the energy of the ball with 1 ms, 0.673 with
  0.1 ms), and too little with 4 ms (0.29). Chains that hang on a base are not looked after while it moves.
- **Chains that float** (with the default integrator, not `rk4`) keep the momentum that forces and contacts leave them. The same speeds of joints have another momentum in the pose at
  the end of a step, so the velocity of the center of mass is remembered and given back there. Chains of four balls without gravity, with joints at
  30 rad/s, had a momentum off by 4% after 2 s (median, 4 ms), and now by 1e-12 on the CPU and 1e-5 on the graphics chip. A robot with four legs in flight, with joints at 8 rad/s, is
  2.7 mm from where steps of 0.1 ms with `rk4` bring it after 0.4 s, instead of 4.5 mm. This costs a robot
  2% more instructions on the CPU, and 3% of the speed on the graphics chip. Free joints with an armature do without.
- **Springs and contacts together**: chains that tumbled over the ground on springs up to 1000 N m/rad could end with thousands of times their energy. In
  3,500 random worlds, 17 with more than 100 J gained more than they had at the start, the worst 145,000 times. Now 3 do, the worst 2.9 times.
- Bodies that overlap on joints are moved apart by no more than 0.1 rad in each joint per step, and loose bodies as far as it takes. Before, a joint that hardly opened the overlap could turn by many turns.
- Known: a stiff arm that starts inside a wall winds up its springs as it is moved out. With springs up to 1e9 N m/rad, 12 of the same 3,500 worlds gained more
  than they had, the worst 1,170 times. Let arms start free of walls.
- **Several servos at their limit at once** are solved together, so that arms do not shake. None of them gives more than
  its `force`, but for rounding (one part in a million, one in 100,000 on the graphics chip).
- **Damping of servos** (`servo(damping=...)`, `kv` in MJCF) is part of the force that `force` limits. A joint with the numbers of a Panda arm
  follows MuJoCo to within 0.5% with 4 ms.
- **Moving bases** (`s.move`): one of them used to switch all of this off for the whole world, however far away it was, and on the graphics chip
  a base that was only placed did the same. Of 64 free chains at 30 rad/s with 4 ms, 44 (hanging) and 49 (floating) overflowed within 2 s.
  Now a base changes nothing for what it does not touch, on the CPU but for rounding (600 random worlds). Chains that hang on a base keep the energy that they have as seen from it:
  none of 1,728 overflowed (3 to 30 rad/s, 2 to 10 ms, 2 s), on bases that glide at 3 m/s or turn at 1 or 5 rad/s. What the turning of the base adds is still taken from the start of a step, so on
  a base at 5 rad/s that energy drifts, by a median of 1.4 times in 2 s at 30 rad/s with 4 ms.
- **Several robots in one world**: the energy that chains may have after a hit was counted for all of them together on the graphics chip. A chain that hit
  the ground at 30 rad/s with 10 ms changed the speed of another one, 20 m away, by 1 rad/s in the median and by up to 30. Now each has its own share.
  What is left, a median of 0.0004 and at most 0.7 rad/s in 0.3 s, comes from accuracy: next to a chain that needs a closer look all are followed more closely.
- `rk4` follows no chain more closely and keeps no budget for springs.
- On the graphics chip, copies that need it wait for a second program, which takes some seconds to build the first time.
  If you call `step` many times without reading results, each call waits for the chip: use `substeps` instead.

## Order of accuracy

- `rk4` is fourth-order Runge-Kutta while nothing touches. With contacts but no hits, positions are second-order accurate, but the
  spin of a loose body that turns about several axes while torques act is first-order.
- The moment of a hit is first-order with both integrators. If hits matter, use a smaller `dt`.
