// Height field, as in crates/physics/src/terrain.rs.
fn node(i: i32, j: i32) -> vec3f {
    return vec3f(GX + f32(i) * CELL, GY + f32(j) * CELL, ground[clamp(j, 0, TY - 1) * TX + clamp(i, 0, TX - 1)]);
}
/// Does the ground bend down from a node, along any of the edges that pass through it? Only such
/// nodes can touch a face away from its corners.
fn ridge(i: i32, j: i32) -> bool {
    let h = 2.0 * node(i, j).z;
    return h - node(i - 1, j).z - node(i + 1, j).z > 1e-6 || h - node(i, j - 1).z - node(i, j + 1).z > 1e-6
        || h - node(i - 1, j - 1).z - node(i + 1, j + 1).z > 1e-6;
}
/// Height, and height change per cell along x and y.
fn surface(p: vec2f) -> vec3f {
    let size = vec2f(f32(TX - 1), f32(TY - 1));
    let raw = (p - vec2f(GX, GY)) / CELL;
    let t = clamp(raw, vec2f(), size);
    let c = min(vec2i(t), vec2i(TX - 2, TY - 2));
    let u = t - vec2f(c);
    let k = c.y * TX + c.x;
    let a = ground[k]; let b = ground[k + 1]; let e = ground[k + TX]; let d = ground[k + TX + 1];
    let s = select(vec2f(d - e, e - a), vec2f(b - a, d - b), u.x >= u.y);
    return vec3f(a + dot(s, u), select(s, vec2f(), (raw < vec2f()) | (raw > size)));
}
fn up(s: vec3f) -> vec3f { return normalize(vec3f(-s.yz, CELL)); }

fn on_triangle(a: vec3f, b: vec3f, c: vec3f, p: vec3f) -> vec3f {
    let ab = b - a; let ac = c - a; let ap = p - a;
    let d1 = dot(ab, ap); let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 { return a; }
    let bp = p - b;
    let d3 = dot(ab, bp); let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 { return b; }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 { return a + ab * (d1 / (d1 - d3)); }
    let cp = p - c;
    let d5 = dot(ab, cp); let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 { return c; }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 { return a + ac * (d2 / (d2 - d6)); }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 { return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))); }
    return a + (ab * vb + ac * vc) / (va + vb + vc);
}
fn ground_ball(c: vec3f, r: f32, feature: u32) {
    let s = surface(c.xy);
    if c.z <= s.x {
        let n = up(s);
        let gap = (c.z - s.x) * n.z - r;
        hit(c - n * (r + 0.5 * gap), n, gap, feature);
        return;
    }
    let reach = r + margin;
    let lo = vec2i(floor((c.xy - vec2f(GX, GY) - reach) / CELL));
    let hi = vec2i(floor((c.xy - vec2f(GX, GY) + reach) / CELL));
    // The two closest triangles whose normals differ, so creases hold a ball. Unused: far away.
    var b0 = vec4f(0.0, 0.0, 0.0, 1e30); var b1 = b0;
    for (var j = lo.y; j <= hi.y; j++) {
        for (var i = lo.x; i <= hi.x; i++) {
            // Relative to the ball, where numbers are small.
            let a = node(i, j) - c; let b = node(i + 1, j) - c;
            let e = node(i, j + 1) - c; let d = node(i + 1, j + 1) - c;
            if max(max(a.z, b.z), max(e.z, d.z)) + reach < 0.0 { continue; }
            for (var k = 0; k < 2; k++) {
                var diff: vec3f;
                if k == 0 { diff = -on_triangle(a, b, d, vec3f()); } else { diff = -on_triangle(a, d, e, vec3f()); }
                let dist = length(diff);
                if dist >= reach || dist < 1e-7 { continue; }
                let n = diff / dist;
                let next = vec4f(n, dist);
                let same0 = b0.w < 1e29 && dot(b0.xyz, n) > 0.9;
                let same1 = b1.w < 1e29 && dot(b1.xyz, n) > 0.9;
                if dist < b0.w {
                    if !same0 { b1 = b0; }
                    b0 = next;
                    if b1.w < 1e29 && dot(b1.xyz, n) > 0.9 { b1.w = 1e30; }
                } else if !same0 && dist < b1.w {
                    b1 = next;
                }
            }
        }
    }
    if b0.w < 1e29 { let gap = b0.w - r; hit(c - b0.xyz * (r + 0.5 * gap), b0.xyz, gap, feature); }
    if b1.w < 1e29 { let gap = b1.w - r; hit(c - b1.xyz * (r + 0.5 * gap), b1.xyz, gap, feature + 1u); }
}
fn ground_box(p: vec3f, q: vec4f, h: vec3f) {
    let r = matrix(q);
    var lo = p; var hi = p;
    for (var k = 0u; k < 8u; k++) {
        let c = p + r * select(-h, h, (vec3u(k) & vec3u(1u, 2u, 4u)) != vec3u());
        lo = min(lo, c); hi = max(hi, c);
        let s = surface(c.xy);
        let n = up(s);
        let gap = (c.z - s.x) * n.z;
        if gap < margin { hit(c - n * (0.5 * gap), n, gap, k); }
    }
    // Peaks that may touch the downward face between the corners.
    spots = 0u;
    var axis = 0u;
    if abs(r[1].z) > abs(r[0].z) { axis = 1u; }
    if abs(r[2].z) > abs(r[axis].z) { axis = 2u; }
    let top = r[axis] * select(-1.0, 1.0, r[axis].z >= 0.0);
    let u = (axis + 1u) % 3u; let v = (axis + 2u) % 3u;
    let first = max(vec2i(ceil((lo.xy - vec2f(GX, GY)) / CELL)), vec2i());
    let last = min(vec2i(floor((hi.xy - vec2f(GX, GY)) / CELL)), vec2i(TX - 1, TY - 1));
    for (var j = first.y; j <= last.y; j++) {
        for (var i = first.x; i <= last.x; i++) {
            let at = node(i, j);
            if at.z < lo.z - margin { continue; }
            let d = at - p;
            if abs(dot(d, r[u])) > h[u] || abs(dot(d, r[v])) > h[v] { continue; }
            let gap = -h[axis] - dot(d, top);
            if gap < margin && gap > -2.0 * h[axis] && ridge(i, j) {
                peak(at + top * (0.5 * gap), top, gap, 8u + u32(j * TX + i));
            }
        }
    }
    keep();
}
