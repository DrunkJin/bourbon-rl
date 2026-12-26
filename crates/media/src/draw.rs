//! CPU ray caster for simulator scenes: exact primitives, sun shadows, height fields.

use crate::font;
use crate::recording::{Recording, VideoOptions};
use physics::*;

const SUN: V3 = v3(0.41, -0.33, 0.85);
const SKY: [f64; 3] = [0.50, 0.60, 0.72];
const FOV: f64 = 45.0;

pub struct Scene<'a> {
    rec: &'a Recording,
    has_plane: bool,
    max_height: f64,
    /// Highest point of each `TILE` x `TILE` cell block, to skip empty air.
    peaks: Vec<f64>,
    peaks_nx: usize,
    /// Linear light to sRGB-like bytes.
    gamma: Vec<u8>,
}

/// The items of one frame, plus a sphere around all of them.
struct Items {
    list: Vec<Item>,
    center: V3,
    radius: f64,
}

/// A primitive placed for one frame.
struct Item {
    shape: Shape,
    pose: Pose,
    inv: Quat,
    bound: f64,
    color: [f64; 3],
}

#[derive(Clone, Copy)]
struct Hit {
    t: f64,
    n: V3,
    /// Item index, or `GROUND`.
    id: usize,
}

const TILE: usize = 24;
/// Beyond this distance the ground is fully fogged (m).
const FAR: f64 = 70.0;
const GAMMA_STEPS: usize = 8192;
const GROUND: usize = usize::MAX;
const NOTHING: usize = usize::MAX - 1;

impl<'a> Scene<'a> {
    pub fn new(rec: &'a Recording) -> Scene<'a> {
        let has_plane = rec.model.geoms.iter().any(|g| g.shape == Shape::Plane);
        let max_height = rec
            .model
            .terrain
            .as_ref()
            .map_or(0.0, |t| t.heights.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64);
        let gamma = (0..=GAMMA_STEPS)
            .map(|i| ((i as f64 / GAMMA_STEPS as f64).powf(1.0 / 2.2) * 255.0 + 0.5) as u8)
            .collect();
        let (mut peaks, mut peaks_nx) = (vec![], 0);
        if let Some(t) = &rec.model.terrain {
            peaks_nx = (t.nx - 1).div_ceil(TILE);
            for j in 0..(t.ny - 1).div_ceil(TILE) {
                for i in 0..peaks_nx {
                    let mut top = f64::NEG_INFINITY;
                    for y in j * TILE..=((j + 1) * TILE).min(t.ny - 1) {
                        for x in i * TILE..=((i + 1) * TILE).min(t.nx - 1) {
                            top = top.max(t.heights[y * t.nx + x] as f64);
                        }
                    }
                    peaks.push(top);
                }
            }
        }
        Scene { rec, has_plane, max_height, peaks, peaks_nx, gamma }
    }

    fn items(&self, frame: usize, eye: V3) -> Items {
        let mut items = vec![];
        let mut add = |shape: &Shape, pose: Pose, color: [f32; 3]| {
            items.push(Item {
                shape: shape.clone(),
                pose,
                inv: pose.q.conj(),
                bound: shape.bounding_radius(),
                color: color.map(|c| (c as f64).powf(2.2)),
            })
        };
        for g in &self.rec.model.geoms {
            if !matches!(g.shape, Shape::Plane | Shape::Terrain) {
                add(&g.shape, self.rec.frames[frame][g.body] * g.local, g.color);
            }
        }
        if let Some(p) = self.rec.goals[frame] {
            // Not too small to see from afar.
            let r = (0.01 * (p - eye).norm()).max(0.03);
            add(&Shape::Sphere { r }, Pose { p, q: Quat::IDENTITY }, [0.2, 0.9, 0.35]);
        }
        let n = items.len().max(1) as f64;
        let center = items.iter().fold(V3::ZERO, |s, i| s + i.pose.p) * (1.0 / n);
        let radius =
            items.iter().map(|i| (i.pose.p - center).norm() + i.bound).fold(0.0, f64::max);
        Items { list: items, center, radius }
    }

    /// One frame as packed RGB rows.
    pub fn draw(&self, frame: usize, o: &VideoOptions) -> Vec<u8> {
        let (w, h) = (o.width, o.height);
        let target = self.rec.focus[frame];
        let (sp, cp) = o.pitch.sin_cos();
        let (sy, cy) = o.yaw.sin_cos();
        let mut eye = target + v3(cp * cy, cp * sy, sp) * o.distance;
        eye.z = eye.z.max(self.ground_height(eye) + 0.1);
        let items = self.items(frame, eye);
        let f = (target - eye).unit_or(V3::X);
        let r = f.cross(V3::Z).unit_or(V3::Y);
        let u = r.cross(f);
        let scale = 2.0 * (0.5 * FOV.to_radians()).tan() / h as f64;
        let ray = |x: f64, y: f64| {
            (f + r * ((x - 0.5 * w as f64) * scale) + u * ((0.5 * h as f64 - y) * scale))
                .unit_or(f)
        };

        // Pixel columns each item can cover, per row, from its projected bounding sphere.
        let spans: Vec<[f64; 4]> = items
            .list
            .iter()
            .map(|it| {
                let c = it.pose.p - eye;
                let depth = c.dot(f);
                if depth < 1.5 * it.bound {
                    return [0.0, w as f64, 0.0, h as f64];
                }
                // 1.3 covers perspective stretch at the 45 degree field of view used here.
                let (cx, cy) = (c.dot(r) / depth / scale, c.dot(u) / depth / scale);
                let reach = 1.3 * it.bound / (depth - it.bound) / scale + 2.0;
                let (mx, my) = (0.5 * w as f64 + cx, 0.5 * h as f64 - cy);
                [mx - reach, mx + reach, my - reach, my + reach]
            })
            .collect();
        let near = |x: usize, y: usize, out: &mut Vec<usize>| {
            out.clear();
            let (x, y) = (x as f64, y as f64);
            let hit = |s: &[f64; 4]| x >= s[0] && x <= s[1] && y >= s[2] && y <= s[3];
            out.extend((0..spans.len()).filter(|&i| hit(&spans[i])));
        };
        let mut some = vec![];

        // One ray per pixel, bottom row first: the ground hit below tells where to start.
        let mut hits = vec![Hit { t: f64::INFINITY, n: V3::Z, id: NOTHING }; w * h];
        let mut start = vec![0.0f64; w];
        for y in (0..h).rev() {
            for x in 0..w {
                let d = ray(x as f64 + 0.5, y as f64 + 0.5);
                near(x, y, &mut some);
                let (hit, ground) = self.trace(&items.list, &some, eye, d, start[x]);
                start[x] = if ground.is_finite() { 0.9 * ground } else { start[x] };
                hits[y * w + x] = hit;
            }
        }
        let mut rgb = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let hit = hits[y * w + x];
                let (px, py) = (x as f64, y as f64);
                // Four extra rays only where the image has an edge.
                let edge = [(1, 0), (0, 1), (-1, 0), (0, -1)].into_iter().any(|(dx, dy)| {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        return false;
                    }
                    let o = hits[ny as usize * w + nx as usize];
                    o.id != hit.id || (hit.id < NOTHING && o.n.dot(hit.n) < 0.8)
                });
                let color = if edge {
                    near(x, y, &mut some);
                    let mut sum = [0.0; 3];
                    for (sx, sy) in [(0.375, 0.125), (0.875, 0.375), (0.625, 0.875), (0.125, 0.625)] {
                        let d = ray(px + sx, py + sy);
                        let from = if hit.t.is_finite() { 0.5 * hit.t } else { 0.0 };
                        let from = if hit.id == GROUND { from } else { 0.0 };
                        let h = self.trace(&items.list, &some, eye, d, from).0;
                        let c = self.shade(&items, eye, d, h, scale);
                        (0..3).for_each(|k| sum[k] += 0.25 * c[k]);
                    }
                    sum
                } else {
                    self.shade(&items, eye, ray(px + 0.5, py + 0.5), hit, scale)
                };
                rgb.extend(color.map(|c| self.gamma[(c.clamp(0.0, 1.0) * GAMMA_STEPS as f64) as usize]));
            }
        }
        let size = if h >= 700 { 3 } else { 2 };
        let seconds = frame as f64 / self.rec.fps;
        font::text(&mut rgb, w, 5 * size, 5 * size, size, &self.rec.title);
        font::text(&mut rgb, w, 5 * size, h - 12 * size, size, &format!("{seconds:.1} s"));
        rgb
    }

    fn ground_height(&self, p: V3) -> f64 {
        self.rec.model.terrain.as_ref().map_or(0.0, |t| t.height(p.x, p.y))
    }

    /// Nearest hit, plus the ground distance (infinite when the ray misses the ground).
    fn trace(&self, items: &[Item], some: &[usize], eye: V3, d: V3, ground_from: f64) -> (Hit, f64) {
        let mut best = Hit { t: f64::INFINITY, n: V3::Z, id: NOTHING };
        for &id in some {
            let item = &items[id];
            if let Some((t, n)) = item.intersect(eye, d) {
                if t < best.t {
                    best = Hit { t, n, id };
                }
            }
        }
        let ground = self.ground(eye, d, ground_from, best.t.min(FAR));
        if let Some((t, n)) = ground {
            if t < best.t {
                best = Hit { t, n, id: GROUND };
            }
        }
        (best, ground.map_or(f64::INFINITY, |g| g.0))
    }

    fn ground(&self, eye: V3, d: V3, from: f64, limit: f64) -> Option<(f64, V3)> {
        let Some(terrain) = &self.rec.model.terrain else {
            let t = -eye.z / d.z;
            return (self.has_plane && t > 0.0 && t < 1e4).then_some((t, V3::Z));
        };
        // March with steps that grow with distance, then bisect.
        let above = |t: f64| {
            let p = eye + d * t;
            p.z - terrain.height(p.x, p.y)
        };
        let mut lo = from;
        if d.z >= 0.0 && eye.z + d.z * lo > self.max_height {
            return None;
        }
        if above(lo) < 0.0 {
            lo = 0.0;
        }
        if d.z < 0.0 {
            lo = lo.max((self.max_height - eye.z) / d.z);
        }
        let size = TILE as f64 * terrain.cell;
        let origin = [terrain.origin.0, terrain.origin.1];
        while lo < limit {
            // Leave the current block at once when the ray passes above its peak.
            let p = eye + d * lo;
            let cell = |k: usize| ((p.get(k) - origin[k]) / size).floor();
            let (i, j) = (cell(0), cell(1));
            let ny = self.peaks.len() / self.peaks_nx;
            if i >= 0.0 && j >= 0.0 && (i as usize) < self.peaks_nx && (j as usize) < ny {
                let exit = |k: usize, c: f64| {
                    let edge = origin[k] + size * if d.get(k) > 0.0 { c + 1.0 } else { c };
                    if d.get(k).abs() < 1e-9 { f64::INFINITY } else { (edge - eye.get(k)) / d.get(k) }
                };
                let out = exit(0, i).min(exit(1, j)).max(lo) + 1e-4;
                let low = p.z.min(eye.z + d.z * out);
                if low > self.peaks[j as usize * self.peaks_nx + i as usize] {
                    lo = out;
                    continue;
                }
            }
            let gap = above(lo);
            let mut hi = lo + (0.5 * gap).max(0.02 + 0.015 * lo);
            if above(hi) < 0.0 {
                let mut a = lo;
                for _ in 0..12 {
                    let m = 0.5 * (a + hi);
                    if above(m) < 0.0 {
                        hi = m;
                    } else {
                        a = m;
                    }
                }
                let p = eye + d * hi;
                return Some((hi, terrain.sample(p.x, p.y).1));
            }
            if d.z >= 0.0 && eye.z + d.z * hi > self.max_height {
                return None;
            }
            lo = hi;
        }
        None
    }

    fn shade(&self, items: &Items, eye: V3, d: V3, hit: Hit, pixel: f64) -> [f64; 3] {
        if hit.id == NOTHING {
            return SKY;
        }
        let p = eye + d * hit.t;
        let n = if hit.n.dot(d) > 0.0 { -hit.n } else { hit.n };
        let sun = SUN.unit_or(V3::Z);
        let mut light = n.dot(sun).max(0.0);
        if light > 0.0 {
            let from = p + n * 1e-3;
            let c = items.center - from;
            let along = c.dot(sun);
            let close = c.dot(c) - along * along < items.radius * items.radius;
            let blocked = close && along > -items.radius && items
                .list
                .iter()
                .enumerate()
                .any(|(i, it)| i != hit.id && it.intersect(from, sun).is_some());
            if blocked {
                light = 0.0;
            }
        }
        if hit.id == GROUND {
            let base = tile(p, d, hit.t * pixel);
            let k = 0.42 + 0.58 * light / sun.z;
            let fog = 1.0 - (-hit.t * hit.t * 0.0012).exp();
            return std::array::from_fn(|c| base[c] * k * (1.0 - fog) + SKY[c] * fog);
        }
        let ambient = 0.22 + 0.23 * (0.5 + 0.5 * n.z);
        let half = (sun - d).unit_or(n);
        let shine = if light > 0.0 { n.dot(half).max(0.0).powi(48) * 0.25 * light } else { 0.0 };
        items.list[hit.id].color.map(|c| c * (ambient + 0.85 * light) + shine)
    }
}

/// Half-meter checker, box-filtered over the pixel footprint.
fn tile(p: V3, d: V3, width: f64) -> [f64; 3] {
    let along = (width / d.z.abs().max(0.02)).min(50.0);
    let len = (d.x * d.x + d.y * d.y).sqrt().max(1e-9);
    let axis = |x: f64, dir: f64| {
        let w = (2.0 * (width + (along - width).max(0.0) * dir.abs() / len)).max(1e-4);
        let tri = |q: f64| (0.5 * q - (0.5 * q).floor() - 0.5).abs();
        2.0 * (tri(2.0 * x - 0.5 * w) - tri(2.0 * x + 0.5 * w)) / w
    };
    let c = (0.5 - 0.5 * axis(p.x, d.x) * axis(p.y, d.y)).clamp(0.0, 1.0);
    let (a, b) = ([0.115, 0.135, 0.17], [0.17, 0.195, 0.235]);
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * c)
}

impl Item {
    /// First hit in front of `o` along unit `d`, with the outward normal.
    fn intersect(&self, o: V3, d: V3) -> Option<(f64, V3)> {
        let c = self.pose.p - o;
        let along = c.dot(d);
        let miss2 = c.dot(c) - along * along;
        if miss2 > self.bound * self.bound || along < -self.bound {
            return None;
        }
        match self.shape {
            Shape::Hull(ref h) => {
                let (o, d) = (self.inv.rotate(-c), self.inv.rotate(d));
                hull(o, d, h).map(|(t, n)| (t, self.pose.q.rotate(n)))
            }
            Shape::Sphere { r } => sphere(-c, d, r).map(|(t, n)| (t, n)),
            Shape::Capsule { r, half } => {
                let (o, d) = (self.inv.rotate(-c), self.inv.rotate(d));
                capsule(o, d, r, half).map(|(t, n)| (t, self.pose.q.rotate(n)))
            }
            Shape::Box { half } => {
                let (o, d) = (self.inv.rotate(-c), self.inv.rotate(d));
                cuboid(o, d, half).map(|(t, n)| (t, self.pose.q.rotate(n)))
            }
            Shape::Plane | Shape::Terrain => None,
        }
    }
}

fn sphere(o: V3, d: V3, r: f64) -> Option<(f64, V3)> {
    let b = o.dot(d);
    let disc = b * b - o.dot(o) + r * r;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    (t > 0.0).then(|| (t, (o + d * t) * (1.0 / r)))
}

fn capsule(o: V3, d: V3, r: f64, half: f64) -> Option<(f64, V3)> {
    let a = d.x * d.x + d.y * d.y;
    if a > 1e-12 {
        let b = o.x * d.x + o.y * d.y;
        let disc = b * b - a * (o.x * o.x + o.y * o.y - r * r);
        if disc < 0.0 {
            return None;
        }
        let t = (-b - disc.sqrt()) / a;
        let p = o + d * t;
        if t > 0.0 && p.z.abs() <= half {
            return Some((t, v3(p.x, p.y, 0.0) * (1.0 / r)));
        }
    }
    let ends = [-half, half].map(|z| sphere(o - V3::Z * z, d, r));
    ends.into_iter().flatten().min_by(|a, b| a.0.total_cmp(&b.0))
}

fn hull(o: V3, d: V3, h: &Hull) -> Option<(f64, V3)> {
    let (mut near, mut far, mut normal) = (f64::NEG_INFINITY, f64::INFINITY, V3::Z);
    for &(n, top) in &h.planes {
        let (toward, above) = (n.dot(d), n.dot(o) - top);
        if toward.abs() < 1e-12 {
            if above > 0.0 {
                return None;
            }
            continue;
        }
        let t = -above / toward;
        if toward > 0.0 {
            far = far.min(t);
        } else if t > near {
            (near, normal) = (t, n);
        }
    }
    (near <= far && near > 0.0).then_some((near, normal))
}

fn cuboid(o: V3, d: V3, h: V3) -> Option<(f64, V3)> {
    let (mut near, mut far, mut axis) = (f64::NEG_INFINITY, f64::INFINITY, 0);
    for k in 0..3 {
        let (o, d, h) = (o.get(k), d.get(k), h.get(k));
        if d.abs() < 1e-12 {
            if o.abs() > h {
                return None;
            }
            continue;
        }
        let (a, b) = ((-h - o) / d, (h - o) / d);
        if a.min(b) > near {
            near = a.min(b);
            axis = k;
        }
        far = far.min(a.max(b));
    }
    if near > far || near <= 0.0 {
        return None;
    }
    let mut n = V3::ZERO;
    n.set(axis, -d.get(axis).signum());
    Some((near, n))
}
