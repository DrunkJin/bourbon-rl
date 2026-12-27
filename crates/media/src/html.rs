//! Self-contained 3D replay page: orbit freely, scrub, and change speed offline.

use crate::recording::Recording;
use physics::*;
use std::fmt::Write;

/// Terrain kept around the recorded path (m).
const MARGIN: f64 = 6.0;

/// A page that plays one recording, with everything inside the file.
pub fn page(r: &Recording) -> String {
    include_str!("replay.html").replace("__TITLE__", &title(r)).replace("__DATA__", &data(r))
}

/// A page that keeps asking its server for the newest recording.
pub fn live_page(name: &str) -> String {
    include_str!("replay.html").replace("__TITLE__", &clean(name)).replace("__DATA__", "null")
}

fn title(r: &Recording) -> String {
    clean(&r.title)
}

/// Keep characters that are safe in HTML text and in JSON strings.
fn clean(s: &str) -> String {
    s.chars().map(|c| if c.is_alphanumeric() || " .,:-_()/%+=".contains(c) { c } else { ' ' }).collect()
}

/// The recording as JSON.
pub fn data(r: &Recording) -> String {
    let mut geoms = String::new();
    let mut plane = false;
    for g in &r.model.geoms {
        let mut solid = String::new();
        let (kind, size) = match g.shape {
            Shape::Plane => {
                plane = true;
                continue;
            }
            Shape::Terrain => continue,
            Shape::Sphere { r } => ("sphere", [r, r, r]),
            Shape::Capsule { r, half } => ("capsule", [r, r, half]),
            Shape::Box { half } => ("box", half.array()),
            Shape::Hull(ref h) => {
                let points: Vec<f32> = h.points.iter().flat_map(|p| p.array()).map(|x| x as f32).collect();
                let faces: Vec<&[usize]> = (0..h.planes.len()).map(|f| h.face(f)).collect();
                solid = format!(",\"v\":{points:?},\"f\":{faces:?}");
                ("hull", [1.0; 3])
            }
        };
        let (p, q, c) = (g.local.p, g.local.q, g.color);
        write!(
            geoms,
            "{}{{\"k\":\"{kind}\",\"b\":{},\"s\":{size:?},\"p\":{:?},\"q\":[{},{},{},{}],\"c\":{c:?}{solid}}}",
            if geoms.is_empty() { "" } else { "," }, g.body, p.array(), q.v.x, q.v.y, q.v.z, q.w
        )
        .unwrap();
    }
    let mut poses = vec![];
    for (f, frame) in r.frames.iter().enumerate() {
        let goal = r.goals[f].unwrap_or(v3(0.0, 0.0, -1e3));
        for v in [r.focus[f], goal] {
            poses.extend(v.array().map(|x| x as f32));
        }
        for b in frame {
            let q = b.q;
            poses.extend([b.p.x, b.p.y, b.p.z, q.v.x, q.v.y, q.v.z, q.w].map(|x| x as f32));
        }
    }
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let terrain = r.model.terrain.as_ref().map_or("null".to_string(), |t| {
        let span = |get: fn(&V3) -> f64, origin: f64, n: usize| {
            let lo = r.focus.iter().map(get).fold(f64::INFINITY, f64::min) - MARGIN;
            let hi = r.focus.iter().map(get).fold(f64::NEG_INFINITY, f64::max) + MARGIN;
            let index = |x: f64| ((x - origin) / t.cell).clamp(0.0, (n - 1) as f64) as usize;
            (index(lo).min(n - 2), index(hi).max(1))
        };
        let (i0, i1) = span(|p| p.x, t.origin.0, t.nx);
        let (j0, j1) = span(|p| p.y, t.origin.1, t.ny);
        let (i1, j1) = (i1.max(i0 + 1), j1.max(j0 + 1));
        let h: Vec<f32> =
            (j0..=j1).flat_map(|j| (i0..=i1).map(move |i| t.heights[j * t.nx + i])).collect();
        let o = t.node(i0, j0);
        format!(
            "{{\"nx\":{},\"ny\":{},\"c\":{},\"x\":{},\"y\":{},\"h\":\"{}\"}}",
            i1 - i0 + 1, j1 - j0 + 1, t.cell, o.x, o.y, base64(&bytes(&h))
        )
    });
    format!(
        "{{\"title\":\"{}\",\"fps\":{},\"dist\":{},\"yaw\":{},\"pitch\":{},\"bodies\":{},\"frames\":{},\"plane\":{plane},\"geoms\":[{geoms}],\"terrain\":{terrain},\"poses\":\"{}\"}}",
        title(r), r.fps, r.distance, r.yaw, r.pitch, r.model.bodies.len(), r.frames.len(), base64(&bytes(&poses))
    )
}

fn base64(bytes: &[u8]) -> String {
    const SET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len() / 3 * 4 + 4);
    for c in bytes.chunks(3) {
        let v = (c[0] as usize) << 16
            | (*c.get(1).unwrap_or(&0) as usize) << 8
            | *c.get(2).unwrap_or(&0) as usize;
        for k in 0..4 {
            out.push(if k <= c.len() { SET[v >> (18 - 6 * k) & 63] as char } else { '=' });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_matches_known_values() {
        for (a, b) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foob", "Zm9vYg==")] {
            assert_eq!(super::base64(a.as_bytes()), b);
        }
    }
}
