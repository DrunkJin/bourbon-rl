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

**Own.** (Exact line search between the kinks of a piecewise quadratic function is a common tool.)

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
