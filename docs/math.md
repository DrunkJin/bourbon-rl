# The mathematics behind the speed

Ideas that make Bourbon faster, with the reason why each is right and what it gained. Every entry
says where it stands:

- **Known**: published or in common use elsewhere. We only apply it.
- **Own**: we derived it here and have not looked for it, or not found it, in the literature. That
  is not a claim to be first.

## 1. Solve contacts where the mass matrix is the identity

**Known.** MuJoCo's dual solvers use the same half solve with the factored mass matrix.

The mass matrix is factored as `M = Lᵀ D L`, and `L` is sparse: row `i` has entries only for the
ancestors of coordinate `i`. Contacts were solved on the velocities `v`, which needs two sets of
numbers for each contact, `J` and `M⁻¹Jᵀ`. The second fills up with the whole tree.

With `w = √D L v`,

    J v = (J L⁻¹ D^-½) w = Y w        and        v += M⁻¹Jᵀλ   is   w += Yᵀλ

because `M⁻¹ = L⁻¹ D⁻¹ L⁻ᵀ`. So one set of numbers `Y` does both jobs. `Lᵀx = Jᵀ` only passes
values from a coordinate to its ancestors, so `Y` stays zero outside the path from the contact to
the root: a foot of a four-legged robot touches 9 coordinates instead of 18.

Newton steps gain too: `M + Jᵀ K J` becomes `I + Yᵀ K Y`, and the mass matrix need not be kept.

## 2. The distance between a capsule and a box in six looks

**Known.** We derived it ourselves, but the Open Dynamics Engine has long found the nearest points
of a line and a box in the same way (`dClosestLineBoxPoints`). It walks from kink to kink; we close
in on the zero from both sides, and take the middle where a whole stretch is equally near.

Along the axis of the capsule, `p + t d`, half the squared distance to the box is
`F(t) = ½ Σ eᵢ(t)²`, where `eᵢ` is how far coordinate `i` lies outside. Then

    F'(t) = Σ dᵢ eᵢ(t)

never falls, since every term is nondecreasing, and it is straight except at the at most six values
of `t` where a coordinate enters or leaves the box. Checking the sign at those six, in any order,
leaves one straight stretch, whose zero is one division. This replaced a search in 32 steps with 65
distances. If `F' = 0` on a whole stretch, all its points are equally near.

## 3. The inverse root of a number that is almost one

**Known.** One Newton step.

Quaternions are normalized after every joint, though a product of unit quaternions is off by
rounding only. For `|q|² = 1 + d`, `1/|q| = 1 - d/2 + 3/8 d² - ...`; for `|d| < 1e-8` the third term
is below 4e-17, less than the last bit. A subtraction replaces a square root and a division.

## 4. The ancestors of an ancestor come first

**Known** as the pattern of fill-free elimination on trees (Featherstone 2005).

Row `k` of `L` belongs to the path from the root to `k`. The path of any ancestor is the beginning
of that same path. So with rows stored without their zeros, "row of the ancestor minus `a` times
row `k`" needs no lookup of indices, it is `x[0..n] -= a y[0..n]`.

## 5. Sweep on the speeds of the contacts, not on the velocities

**Known** (the Delassus operator; any dual solver that forms `A`).

A sweep needs only the speed of each contact, `u = Y w`. An impulse `λᵢ` changes all of them by
column `i` of `A = Y Yᵀ`. For up to 48 rows, forming `A` once and sweeping on `u` costs less than
gathering and scattering velocities: the numbers lie next to each other, and a contact whose impulse
does not change costs three subtractions. In the end `w` follows from the sum of the impulses, once.

## 6. Leap when the contacts have made up their minds

**The idea is known, the rules when to leap and when to go back are our own.** Newton's method on
contact conditions goes back to Alart and Curnier (1991). Sweeps that find the active contacts,
followed by a direct solve for those, are the subspace minimization of Silcowitz et al. (2010).

Sweeps find out quickly *what* each contact does (open, stick, or slide) and slowly *how hard* it
pushes. Newton steps are the reverse: exact if the states are right, wild if they are not. So:

1. Sweep, and write down the states as two bits per contact, all in one 128-bit number.
2. When two sweeps in a row give the same number, solve the linear equations that belong to these
   states: rows of `A` for what holds, and for a sliding contact the derivative of
   `λₜ = μ λₙ z/|z|`, `z = λₜ + k (target - u)`, including its share `μ z/|z|` of the normal impulse.
3. Sweep once more. The energy of a sweep, `Σ Aᵢᵢ Δλᵢ²`, comes for free and measures the error. If it
   did not fall, take the impulses from before the leap back.

Without the third rule one of 64 walkers flew apart. With it, all test scenes stay finite.

| sweeps per step | before | after |
|---|---|---|
| dog with 12 joints | 17.1 | 4.3 |
| built-in four-legged robot | 10.3 | 4.1 |

The median error after one step fell from 4e-6 to 3e-10 m/s for the four-legged robot. Contact
problems with friction can have several solutions. In about 2 % of the states of the dog on its
wildest way, the leap ends at another one than sweeps alone.

## 7. Friction needs one scale for both tangents

**Known** as the condition for the projection to agree with Coulomb's law; it was a mistake of ours.

Each tangent used to take its own step size `1/Aᵢᵢ` before the pair was cut to the friction cone. At
the fixed point of such a projection, friction points against `(u₁/A₁₁, u₂/A₂₂)`, not against the
velocity, so it depended on where the tangents happened to point. With one size for both, the
one for the tangent that gives way most, the direction is right.

## 8. Large piles: hard springs, then the best mix with what was there

**The method is known** (augmented Lagrangian with Newton steps and a line search). **The last step
is our own.**

A load on ten boxes passes from contact to contact, one per sweep. For many contacts we let a spring
`k` hold each one at its target speed, on top of its present impulse, and minimize the convex energy
of all springs over the velocities. The matrix `I + Yᵀ K Y` is factored within its envelope.

With springs a million times harder than one body needs, an error of 1e-9 in a speed is an error of
1e-3 in an impulse, and towers exploded. But friction cones are convex, so every mix
`λ + s (λ' - λ)`, `0 ≤ s ≤ 1`, of the old and new impulses is allowed too. The energy that the
impulses minimize is a parabola in `s`,

    E(s) = E(0) + s (w·Δw - Δλ·target) + ½ s² |Δw|²

so the best `s` is one division. The step can then never make this energy worse. The energy leaves
out that friction grows with the normal impulse, so sweeps still have the last word. Ten boxes on each
other: 3.4 times faster than in 0.1.4, with an error of 1e-9 instead of 1e-3 m/s.

What did not work: these steps for a heap of twenty bodies whose contacts change all the time. They
now have a budget of sweeps, and rest for up to 32 time steps when they do not help.

## 9. Four worlds at a time, with the same bits

**Our own arrangement of known parts.** The Rust library Simba and the Tiny Differentiable Simulator
also write code once for single numbers and for several.

The part of a step that goes the same way in each world (poses, masses, their factors) is written
once, for a type of number that is either one or four of them. Every operation on it is rounded as
prescribed by IEEE 754, including sine and cosine, which are our own polynomials. So a world gives
the same bits alone or in a group, and tests compare them. Contacts differ from world to world and
are solved one world at a time.
