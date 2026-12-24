// Convex hulls, as in crates/physics/src/convex.rs. Boxes that meet a hull have a table as well.
struct Solid { nv: u32, nf: u32, ne: u32, points: u32, planes: u32, starts: u32, corners: u32, edges: u32 }
fn solid(g: u32) -> Solid {
    let h = ti[HULLS + g];
    return Solid(ti[h], ti[h + 1u], ti[h + 2u], ti[h + 3u], ti[h + 4u], ti[h + 5u], ti[h + 6u], ti[h + 7u]);
}
fn corner(s: Solid, i: u32) -> vec3f {
    let k = s.points + 3u * i;
    return vec3f(tf[k], tf[k + 1u], tf[k + 2u]);
}
fn plane(s: Solid, f: u32) -> vec4f {
    let k = s.planes + 4u * f;
    return vec4f(tf[k], tf[k + 1u], tf[k + 2u], tf[k + 3u]);
}
/// Its two corners, then its two faces.
fn edge(s: Solid, i: u32) -> vec4u {
    let k = s.edges + 4u * i;
    return vec4u(ti[k], ti[k + 1u], ti[k + 2u], ti[k + 3u]);
}
/// Distance from the center to the nearest face.
fn inner(s: Solid) -> f32 { return tf[s.planes - 1u]; }

// Contacts that could be, of which only a few are kept.
var<private> spots: u32;
var<private> spot: array<vec4f, SPOTS>;
var<private> spot_n: array<vec3f, SPOTS>;
var<private> spot_key: array<u32, SPOTS>;
var<private> away: array<f32, SPOTS>;

fn add(p: vec3f, n: vec3f, gap: f32, feature: u32) {
    if gap >= MARGIN || spots >= SPOTS { return; }
    spot[spots] = vec4f(p, gap);
    spot_n[spots] = n;
    spot_key[spots] = feature;
    spots += 1u;
}
/// Those closer than `apart` of the largest distance (squared) say the same twice.
fn keep(apart: f32) {
    if spots == 0u { return; }
    var chosen = 0u;
    var deepest = 1e30; var best = -1e30;
    for (var i = 0u; i < spots; i++) { deepest = min(deepest, spot[i].w); away[i] = 1e30; }
    let t = tangent(spot_n[0]);
    let o = spot[0].xyz;
    for (var i = 0u; i < spots; i++) {
        let x = dot(spot[i].xyz - o, t);
        if spot[i].w < deepest + 1e-4 && x > best + 1e-6 { chosen = i; best = x; }
    }
    var least = 1e-12; var size = 0.0;
    let all = spots <= select(KEPT, 2u, apart > 0.0);
    for (var k = 0u; k < KEPT; k++) {
        if all { chosen = k; }
        let s = spot[chosen];
        hit(s.xyz, spot_n[chosen], s.w, spot_key[chosen]);
        if all {
            if k + 1u == spots { return; }
            continue;
        }
        var far = least;
        let last = chosen;
        for (var i = 0u; i < spots; i++) {
            let v = spot[i].xyz - s.xyz;
            let d = dot(v, v);
            if k == 0u { size = max(size, d); }
            if i == last || s.w <= spot[i].w + 1e-6 { away[i] = min(away[i], d); }
            if away[i] > far * 1.000001 { far = away[i]; chosen = i; }
        }
        if far <= least { return; }
        if k == 0u { least = max(apart * size, least); }
    }
}

fn plane_hull(pp: vec3f, pq: vec4f, b: u32) {
    let n = rot(pq, vec3f(0.0, 0.0, 1.0));
    let s = solid(b);
    let local = unrot(gq[b], n); let d = dot(gp[b] - pp, n);
    spots = 0u;
    for (var i = 0u; i < s.nv; i++) {
        let p = corner(s, i);
        let gap = d + dot(local, p);
        if gap < MARGIN { add(gp[b] + rot(gq[b], p) - n * (0.5 * gap), n, gap, i); }
    }
    keep(0.12);
}

/// Normal toward a point in the frame of a hull, and its signed distance.
fn hull_distance(s: Solid, x: vec3f) -> vec4f {
    var best = vec4f(0.0, 0.0, 1.0, -1e30);
    for (var f = 0u; f < s.nf; f++) {
        let n = plane(s, f);
        let gap = dot(n.xyz, x) - n.w;
        if gap > best.w { best = vec4f(n.xyz, gap); }
        if gap <= 0.0 { continue; }
        let first = ti[s.starts + f]; let end = ti[s.starts + f + 1u];
        var above = true;
        var a = corner(s, ti[s.corners + end - 1u]);
        for (var k = first; k < end; k++) {
            let b = corner(s, ti[s.corners + k]);
            if dot(cross(b - a, x - a), n.xyz) < 0.0 { above = false; break; }
            a = b;
        }
        if above { return vec4f(n.xyz, gap); }
    }
    if best.w <= 0.0 { return best; }
    var near = 1e30; var to = vec3f();
    for (var i = 0u; i < s.ne; i++) {
        let e = edge(s, i);
        let d = x - on_segment(corner(s, e.x), corner(s, e.y), x);
        if dot(d, d) < near { near = dot(d, d); to = d; }
    }
    let dist = sqrt(near);
    if dist < 1e-6 { return best; }
    return vec4f(to / dist, dist);
}
fn ball_hull(c: vec3f, r: f32, b: u32) {
    let s = hull_distance(solid(b), unrot(gq[b], c - gp[b]));
    let n = -rot(gq[b], s.xyz);
    let gap = s.w - r;
    hit(c + n * (r + 0.5 * gap), n, gap, 0u);
}

/// Closest points of two segments: from the first to the other, and how far along the first.
fn between(p1: vec3f, q1: vec3f, p2: vec3f, q2: vec3f) -> vec4f {
    let d1 = q1 - p1; let d2 = q2 - p2; let r = p1 - p2;
    let aa = dot(d1, d1); let ee = dot(d2, d2); let bb = dot(d1, d2);
    let den = aa * ee - bb * bb;
    var s = 0.5;
    if den > 1e-5 * aa * ee { s = clamp((bb * dot(d2, r) - dot(d1, r) * ee) / den, 0.0, 1.0); }
    s = clamp(dot(on_segment(p2, q2, p1 + d1 * s) - p1, d1) / aa, 0.0, 1.0);
    let one = p1 + d1 * s;
    return vec4f(on_segment(p2, q2, one) - one, s);
}

fn capsule_hull(c: vec3f, d: vec3f, r: f32, b: u32) {
    let s = solid(b);
    let p = c - d; let q = c + d;
    let lp = unrot(gq[b], p - gp[b]); let lq = unrot(gq[b], q - gp[b]);
    let line = lq - lp;
    var t0 = 0.0; var t1 = 1.0;
    var best = -1e30; var n = vec3f(0.0, 0.0, 1.0);
    for (var f = 0u; f < s.nf; f++) {
        let m = plane(s, f);
        let x = dot(m.xyz, lp) - m.w; let y = dot(m.xyz, lq) - m.w;
        let gap = min(x, y) - r;
        if gap >= MARGIN { return; }
        if gap > best { best = gap; n = m.xyz; }
        if x > 0.0 && y > 0.0 { t0 = 2.0; }
        else if x > 0.0 { t0 = max(t0, x / (x - y)); }
        else if y > 0.0 { t1 = min(t1, x / (x - y)); }
    }
    spots = 0u;
    if t0 < t1 {
        // The core is inside: one direction for the whole capsule.
        var cut = vec4u(); var is_edge = false;
        for (var i = 0u; i < s.ne; i++) {
            let e = edge(s, i);
            let na = plane(s, e.z).xyz; let nb = plane(s, e.w).xyz;
            let x = dot(na, line); let y = dot(nb, line);
            if x * y >= 0.0 { continue; }
            let m = unit_or(na * abs(y) + nb * abs(x), vec3f(0.0, 0.0, 1.0));
            let gap = dot(m, lp - corner(s, e.x)) - r;
            if gap > best + 1e-3 { best = gap; n = m; cut = e; is_edge = true; }
        }
        let normal = -rot(gq[b], n);
        if is_edge {
            let t = between(lp, lq, corner(s, cut.x), corner(s, cut.y)).w;
            add(mix(p, q, t) + normal * (r + 0.5 * best), normal, best, 3u);
        } else {
            let x = dot(n, lp); let y = dot(n, lq);
            let gx = best + x - min(x, y); let gy = best + y - min(x, y);
            add(p + normal * (r + 0.5 * gx), normal, gx, 0u);
            add(q + normal * (r + 0.5 * gy), normal, gy, 1u);
        }
    } else {
        let a = hull_distance(s, lp); let e = hull_distance(s, lq);
        let na = -rot(gq[b], a.xyz); let ne = -rot(gq[b], e.xyz);
        add(p + na * (r + 0.5 * (a.w - r)), na, a.w - r, 0u);
        add(q + ne * (r + 0.5 * (e.w - r)), ne, e.w - r, 1u);
        var near = 1e30; var to = vec4f();
        for (var i = 0u; i < s.ne; i++) {
            let e = edge(s, i);
            let x = between(lp, lq, corner(s, e.x), corner(s, e.y));
            if dot(x.xyz, x.xyz) < near { near = dot(x.xyz, x.xyz); to = x; }
        }
        let dist = sqrt(near);
        if dist > 1e-6 && dist < min(a.w, e.w) - 1e-4 {
            let m = rot(gq[b], to.xyz / dist);
            add(mix(p, q, to.w) + m * (r + 0.5 * (dist - r)), m, dist - r, 2u);
        }
    }
    keep(0.12);
}

// Corners of each solid in the frame of the other one.
var<private> in_a: array<vec3f, CORNERS>;
var<private> in_b: array<vec3f, CORNERS>;
var<private> cut1: array<vec4f, SPOTS>;
var<private> cut2: array<vec4f, SPOTS>;
var<private> worthy: array<u32, EDGES>;

fn face_gap(n: vec4f, other: u32, first: bool) -> f32 {
    var low = 1e30;
    if first {
        for (var i = 0u; i < other; i++) { low = min(low, dot(n.xyz, in_a[i])); }
    } else {
        for (var i = 0u; i < other; i++) { low = min(low, dot(n.xyz, in_b[i])); }
    }
    return low - n.w;
}
/// Largest gap over the faces of `s`: (gap, face). A gap of 1 stands for no contact. `to` is the
/// center of the other solid, of which a ball of radius `filled` is certainly filled.
fn face_axis(s: Solid, other: u32, first: bool, to: vec3f, filled: f32) -> vec2f {
    var likely = 0u; var most = -1e30;
    for (var f = 0u; f < s.nf; f++) {
        let n = plane(s, f);
        let limit = dot(n.xyz, to) - filled - n.w;
        if limit > most + 1e-6 { most = limit; likely = f; }
    }
    // The likeliest face comes first, in place of number 0, which takes its turn.
    var best = vec2f(-1e30, 0.0);
    for (var k = 0u; k < s.nf; k++) {
        let f = select(select(k, 0u, k == likely), likely, k == 0u);
        let n = plane(s, f);
        if dot(n.xyz, to) - filled - n.w <= best.x + 1e-6 { continue; }
        let gap = face_gap(n, other, first);
        if gap >= MARGIN { return vec2f(1.0, 0.0); }
        if gap > best.x + 1e-6 { best = vec2f(gap, f32(f)); }
    }
    return best;
}
fn worth(at: vec3f, na: vec3f, nb: vec3f, to: vec3f, filled: f32, least: f32) -> bool {
    let x = to - at;
    let a = dot(na, x); let b = dot(nb, x); let c = dot(na, nb);
    var most = max(a, b);
    if a > c * b && b > c * a { most = sqrt(max(a * a + b * b - 2.0 * a * b * c, 0.0) / max(1.0 - c * c, 1e-6)); }
    return most - filled > least - 1e-5;
}

fn hull_hull(ga: u32, gb: u32) {
    let a = solid(ga); let b = solid(gb);
    let ra = matrix(gq[ga]); let rb = matrix(gq[gb]);
    let m = transpose(ra) * rb; let back = transpose(m);
    let to = (gp[gb] - gp[ga]) * ra;    // Center of b seen from a,
    let seen = (gp[ga] - gp[gb]) * rb;  // and of a seen from b.
    for (var i = 0u; i < b.nv; i++) { in_a[i] = m * corner(b, i) + to; }
    let fa = face_axis(a, b.nv, true, to, inner(b));
    if fa.x == 1.0 { return; }
    for (var i = 0u; i < a.nv; i++) { in_b[i] = back * corner(a, i) + seen; }
    let fb = face_axis(b, a.nv, false, seen, inner(a));
    if fb.x == 1.0 { return; }
    let of_a = fb.x <= fa.x + 1e-6;
    let least = select(fb.x, fa.x, of_a);
    let face = u32(select(fb.y, fa.y, of_a));

    // Pairs of edges, in the frame of b.
    var many = 0u;
    for (var k = 0u; k < b.ne; k++) {
        let e = edge(b, k);
        if worth(corner(b, e.x), plane(b, e.z).xyz, plane(b, e.w).xyz, seen, inner(a), least) {
            worthy[many] = k;
            many += 1u;
        }
    }
    var best = -1e30; var bn = vec3f(); var bi = 0u; var bk = 0u;
    for (var i = 0u; i < a.ne; i++) {
        let e = edge(a, i);
        let na = back * plane(a, e.z).xyz; let nb = back * plane(a, e.w).xyz;
        if !worth(in_b[e.x], na, nb, vec3f(), inner(b), least) { continue; }
        let ba = cross(nb, na);
        let u = in_b[e.y] - in_b[e.x];
        for (var j = 0u; j < many; j++) {
            let o = edge(b, worthy[j]);
            let c = -plane(b, o.z).xyz; let d = -plane(b, o.w).xyz;
            let cba = dot(c, ba); let dba = dot(d, ba);
            if cba * dba >= 0.0 { continue; }
            let dc = cross(d, c);
            let adc = dot(na, dc); let bdc = dot(nb, dc);
            if !(adc * bdc < 0.0 && cba * bdc > 0.0) { continue; }
            let v = corner(b, o.y) - corner(b, o.x);
            let x = cross(u, v);
            let l = length(x);
            if l < 1e-3 * length(u) * length(v) { continue; }
            let n = x * (select(1.0, -1.0, dot(x, na + nb) < 0.0) / l);
            let gap = dot(n, corner(b, o.x) - in_b[e.x]);
            if gap > best { best = gap; bn = n; bi = i; bk = worthy[j]; }
        }
    }
    spots = 0u;
    if best <= least + 1e-3 { hull_faces(a, b, m, of_a, face, ga, gb); }
    if spots == 0u && best > -1e29 {
        let e = edge(a, bi); let o = edge(b, bk);
        let x = between(in_b[e.x], in_b[e.y], corner(b, o.x), corner(b, o.y));
        let p = mix(in_b[e.x], in_b[e.y], x.w) + 0.5 * x.xyz;
        add(gp[gb] + rb * p, rb * bn, best, (1u << 19u) | (bi * 192u + bk));
    }
    keep(0.12);
}

/// Cut the facing side of the other solid to the shape of a face, in the frame of its owner.
fn hull_faces(a: Solid, b: Solid, m: mat3x3f, of_a: bool, face: u32, ga: u32, gb: u32) {
    var one = a; var other = b; var turn = m; var g = ga;
    if !of_a { one = b; other = a; turn = transpose(m); g = gb; }
    let n = plane(one, face);
    var lowest = 1e30;
    for (var i = 0u; i < other.nv; i++) {
        let h = dot(n.xyz, select(in_b[i], in_a[i], of_a));
        lowest = min(lowest, h);
        away[i] = h;
    }
    var facing = 1e30; var side = 0u;
    for (var f = 0u; f < other.nf; f++) {
        let d = dot(turn * plane(other, f).xyz, n.xyz);
        if d >= facing - 1e-6 { continue; }
        for (var k = ti[other.starts + f]; k < ti[other.starts + f + 1u]; k++) {
            if away[ti[other.corners + k]] < lowest + 1e-4 { facing = d; side = f; break; }
        }
    }
    let first = ti[other.starts + side];
    var count = ti[other.starts + side + 1u] - first;
    for (var k = 0u; k < count; k++) {
        let v = ti[other.corners + first + k];
        // The last lane names each corner by the edges before and after it.
        cut1[k] = vec4f(select(in_b[v], in_a[v], of_a), f32(((k + count - 1u) % count) * 128u + k));
    }
    let start = ti[one.starts + face]; let rim = ti[one.starts + face + 1u] - start;
    for (var k = 0u; k < rim; k++) {
        let s = corner(one, ti[one.corners + start + k]);
        let e = corner(one, ti[one.corners + start + (k + 1u) % rim]) - s;
        let out = normalize(cross(e, n.xyz));
        let limit = dot(out, s); let slack = 1e-4 * length(e);
        for (var i = 0u; i < count; i++) { cut2[i] = cut1[i]; }
        var kept = 0u;
        for (var i = 0u; i < count; i++) {
            let p = cut2[i]; let q = cut2[select(i + 1u, 0u, i + 1u == count)];
            let dp = dot(out, p.xyz) - limit; let dq = dot(out, q.xyz) - limit;
            let pin = dp <= slack; let qin = dq <= slack;
            if pin && kept < SPOTS { cut1[kept] = p; kept += 1u; }
            if pin != qin && kept < SPOTS {
                let after = u32(p.w) % 128u; let mine = 64u + k;
                let name = select(mine * 128u + after, after * 128u + mine, pin);
                cut1[kept] = vec4f(mix(p.xyz, q.xyz, clamp(dp / (dp - dq), 0.0, 1.0)), f32(name));
                kept += 1u;
            }
        }
        count = kept;
    }
    let normal = rot(gq[g], select(-n.xyz, n.xyz, of_a));
    for (var i = 0u; i < count; i++) {
        let p = cut1[i];
        let gap = dot(n.xyz, p.xyz) - n.w;
        let feature = (u32(p.w) + face * 16411u + select(0u, 7919u, of_a)) & 0x7ffffu;
        add(gp[g] + rot(gq[g], p.xyz - n.xyz * (0.5 * gap)), normal, gap, feature);
    }
}
