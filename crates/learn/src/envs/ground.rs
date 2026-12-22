//! Procedural training ground: a grid of patches, one terrain kind per column,
//! getting harder with every row.

use crate::rng::Rng;
use physics::{v3, Terrain, V3};
use std::sync::{Arc, OnceLock};

pub const LEVELS: usize = 8;
const KINDS: usize = 5;
const PATCH: f64 = 8.0;
const CELL: f64 = 0.05;
const BORDER: f64 = 4.0;
/// Flat start area at each patch center (half width).
const PLATFORM: f64 = 0.8;

/// The shared terrain. Built once, then used by every environment.
pub fn shared() -> Arc<Terrain> {
    static GROUND: OnceLock<Arc<Terrain>> = OnceLock::new();
    GROUND.get_or_init(|| Arc::new(build())).clone()
}

/// Ground-level start point of a random patch at `level`.
pub fn start(level: usize, rng: &mut Rng) -> V3 {
    let (x, y) = center(rng.below(KINDS), level);
    let (x, y) = (x + rng.range(-0.4, 0.4), y + rng.range(-0.4, 0.4));
    v3(x, y, shared().height(x, y))
}

fn center(kind: usize, level: usize) -> (f64, f64) {
    (
        (kind as f64 + 0.5 - 0.5 * KINDS as f64) * PATCH,
        (level as f64 + 0.5 - 0.5 * LEVELS as f64) * PATCH,
    )
}

fn build() -> Terrain {
    let (w, d) = (KINDS as f64 * PATCH + 2.0 * BORDER, LEVELS as f64 * PATCH + 2.0 * BORDER);
    let (nx, ny) = ((w / CELL).round() as usize + 1, (d / CELL).round() as usize + 1);
    let origin = (-0.5 * w, -0.5 * d);
    let mut h = vec![0.0f32; nx * ny];
    let mut rng = Rng::new(20_261_222);
    for kind in 0..KINDS {
        for level in 0..LEVELS {
            let patch = Patch::new(kind, (level + 1) as f64 / LEVELS as f64, &mut rng);
            let (cx, cy) = center(kind, level);
            let first = |c: f64, o: f64| ((c - 0.5 * PATCH - o) / CELL).round() as usize;
            let n = (PATCH / CELL).round() as usize;
            let (i0, j0) = (first(cx, origin.0), first(cy, origin.1));
            for j in j0..=j0 + n {
                for i in i0..=i0 + n {
                    let x = origin.0 + i as f64 * CELL - cx;
                    let y = origin.1 + j as f64 * CELL - cy;
                    h[j * nx + i] = patch.height(x, y) as f32;
                }
            }
        }
    }
    Terrain::new(nx, ny, CELL, origin, h)
}

enum Patch {
    /// Bumps interpolated between random values on a coarse grid.
    Rough { values: Vec<f64> },
    /// Four-sided hill: rise per meter.
    Hill { slope: f64 },
    /// Four-sided stairs; negative `rise` makes a pit.
    Stairs { rise: f64 },
    /// Random blocks (x, y, half x, half y, height).
    Blocks { blocks: Vec<[f64; 5]> },
}

const BUMP_GRID: f64 = 0.25;

impl Patch {
    /// `t` is the difficulty in (0, 1].
    fn new(kind: usize, t: f64, rng: &mut Rng) -> Patch {
        match kind {
            0 => {
                let n = (PATCH / BUMP_GRID) as usize + 2;
                let amp = 0.01 + 0.06 * t;
                Patch::Rough { values: (0..n * n).map(|_| rng.range(-amp, amp)).collect() }
            }
            1 => Patch::Hill { slope: 0.4 * t },
            2 => Patch::Stairs { rise: 0.02 + 0.10 * t },
            3 => Patch::Stairs { rise: -(0.02 + 0.10 * t) },
            _ => {
                let mut blocks = vec![];
                for _ in 0..45 {
                    let mut c = || rng.range(-0.44 * PATCH, 0.44 * PATCH);
                    let (x, y) = (c(), c());
                    let (a, b) = (rng.range(0.2, 0.6), rng.range(0.2, 0.6));
                    if x.abs() < PLATFORM + a && y.abs() < PLATFORM + b {
                        continue;
                    }
                    blocks.push([x, y, a, b, (0.02 + 0.10 * t) * rng.range(0.5, 1.0)]);
                }
                Patch::Blocks { blocks }
            }
        }
    }

    /// Height at patch-local coordinates; zero along the patch border.
    fn height(&self, x: f64, y: f64) -> f64 {
        let half = 0.5 * PATCH;
        let ring = x.abs().max(y.abs());
        // Distance walked in from a 0.4 m flat border toward the platform.
        let inward = (half - 0.4 - ring.max(PLATFORM)).max(0.0);
        match self {
            Patch::Rough { values } => {
                let n = (PATCH / BUMP_GRID) as usize + 2;
                let (u, v) = ((x + half) / BUMP_GRID, (y + half) / BUMP_GRID);
                let (i, j) = (u.max(0.0) as usize, v.max(0.0) as usize);
                let (i, j) = (i.min(n - 2), j.min(n - 2));
                let (fu, fv) = (u - i as f64, v - j as f64);
                let at = |i: usize, j: usize| values[j * n + i];
                let low = at(i, j) * (1.0 - fu) + at(i + 1, j) * fu;
                let high = at(i, j + 1) * (1.0 - fu) + at(i + 1, j + 1) * fu;
                (low * (1.0 - fv) + high * fv) * ((half - ring) / 0.4).clamp(0.0, 1.0)
            }
            Patch::Hill { slope } => slope * inward,
            // The 1e-6 keeps nodes on a step edge from flickering between steps.
            Patch::Stairs { rise } => rise * ((inward + 1e-6) / 0.35).ceil().min(8.0) * step(inward),
            Patch::Blocks { blocks } => blocks
                .iter()
                .filter(|b| (x - b[0]).abs() <= b[2] && (y - b[1]).abs() <= b[3])
                .map(|b| b[4])
                .fold(0.0, f64::max),
        }
    }
}

fn step(x: f64) -> f64 {
    if x > 1e-9 { 1.0 } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_are_flat_and_levels_get_harder() {
        let t = shared();
        let mut rng = Rng::new(5);
        for level in 0..LEVELS {
            for _ in 0..50 {
                let p = start(level, &mut rng);
                assert!((t.height(p.x, p.y) - p.z).abs() < 1e-9);
            }
        }
        let peak = |level: usize| {
            let (x, y) = center(2, level);
            t.height(x, y)
        };
        assert!(peak(0) > 0.1 && peak(LEVELS - 1) > 2.0 * peak(0), "{} {}", peak(0), peak(7));
    }
}
