// The parts of the step that are the same for every model. `shader.rs` puts constants in front,
// and the dynamics of the model behind. One invocation advances one copy of the model.

fn rot(q: vec4f, v: vec3f) -> vec3f {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}
fn unrot(q: vec4f, v: vec3f) -> vec3f { return rot(vec4f(-q.xyz, q.w), v); }
fn qmul(a: vec4f, b: vec4f) -> vec4f {
    return vec4f(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}
// Drivers may be off by up to 8e-4 in sin() and cos(), which adds energy in every step. This is off by 2e-7.
fn turn(axis: vec3f, angle: f32) -> vec4f {
    let quarters = round(angle * 0.31830988);
    let x = ((0.5 * angle - quarters * 1.5703125) - quarters * 4.8375130e-4) - quarters * 7.5497900e-8;
    let z = x * x;
    let s = x + x * z * (-0.16666654 + z * (0.008332161 - z * 0.00019515296));
    let c = 1.0 - 0.5 * z + z * z * (0.041666646 + z * (-0.0013887316 + z * 2.4433157e-5));
    let k = i32(quarters);
    let sc = select(vec2f(s, c), vec2f(c, -s), (k & 1) != 0) * select(1.0, -1.0, (k & 2) != 0);
    return vec4f(axis * sc.x, sc.y);
}
fn rotvec(r: vec3f) -> vec4f {
    let angle = length(r);
    if angle < 1e-6 { return normalize(vec4f(0.5 * r, 1.0)); }
    return turn(r / angle, angle);
}
/// Where a free body is after the step if nothing touches it: see `Tree::fly` of the physics crate.
/// `old` holds its principal axes before the step, and `kick` its angular velocity then, after the forces,
/// `w` the one that contacts see, and `after` the one after the flight.
struct Flight { com: vec3f, q: vec4f, speed: vec3f, w: vec3f, arm: vec3f, old: vec4f, kick: vec3f, after: vec3f }
/// `more` is what the turn adds to the angular velocity, seen from before it. Single precision needs this small
/// change by itself: going to the axes of the body and back adds the same rounding error in each step.
struct Turn { q: vec4f, w: vec3f, more: vec3f, good: bool }
/// Turn by itself for `dt`, about the principal axes: see `Spin::midpoint`.
fn midpoint(w: vec3f, rates: vec3f, dt: f32) -> Turn {
    let square = dot(w, w);
    let y = min(0.25 * dt * dt * square, 0.7);
    let half = 0.5 * dt * (945.0 - y * (105.0 - y)) / (945.0 - y * (420.0 - 15.0 * y));
    let a = rates * half;
    var e = a * w.yzx * w.zxy; // x - w
    var d = vec3f();
    for (var i = 0u; i < 2u; i++) {
        let x = w + e;
        let f = a * x.yzx * x.zxy - e;
        let p = x * a.x; let g = x * a.y; let r = x * a.z;
        let c = vec3f(1.0 - g.x * r.x, g.z + g.x * r.y, g.z * r.x + r.y);
        d = vec3f(
            f.x * c.x + f.y * (p.z + p.y * r.x) + f.z * (p.y + p.z * g.x),
            f.x * c.y + f.y * (1.0 - p.y * r.y) + f.z * (g.x + p.y * g.z),
            f.x * c.z + f.y * (r.x + p.z * r.y) + f.z * (1.0 - p.z * g.z)) / (c.x - p.z * c.y - p.y * c.z);
        e += d;
    }
    let good = y <= 0.36 && dot(d, d) <= 1e-7 * square && dot(e, e) <= 0.25 * square;
    let q = normalize(vec4f((w + e) * half, 1.0));
    let t = 2.0 * cross(q.xyz, w);
    return Turn(q, w + 2.0 * e, 2.0 * e - q.w * t - cross(q.xyz, t), good);
}
fn spin(w: vec3f, rates: vec3f) -> Turn {
    if all(rates == vec3f()) { return Turn(rotvec(DT * w), w, vec3f(), true); }
    var one = midpoint(w, rates, DT);
    for (var parts = 2u; !one.good && parts <= 64u; parts *= 2u) {
        one = Turn(vec4f(0.0, 0.0, 0.0, 1.0), w, vec3f(), true);
        for (var i = 0u; i < parts && one.good; i++) {
            let next = midpoint(one.w, rates, DT / f32(parts));
            one = Turn(normalize(qmul(one.q, next.q)), next.w, one.more + rot(one.q, next.more), next.good);
        }
    }
    if !one.good { return Turn(rotvec(DT * w), w, vec3f(), true); }
    return one;
}
fn fly(k: u32, at: u32, d: u32, axes: vec4f, rates: vec3f, com: vec3f) {
    let kick = vec3f(v[d + 3u], v[d + 4u], v[d + 5u]);
    let pose = normalize(vec4f(q[at + 4u], q[at + 5u], q[at + 6u], q[at + 3u]));
    let old = qmul(pose, axes);
    let turned = spin(unrot(old, kick), rates);
    let now = qmul(old, turned.q);
    // Less of the change where the body turns far: see `Tree::fly`.
    let part = clamp(1.0 - 100.0 * DT * DT * dot(kick, kick), 0.0, 1.0);
    let more = rot(old, turned.more);
    let w = kick + part * more;
    let arm = rot(pose, com);
    let speed = vec3f(v[d], v[d + 1u], v[d + 2u]) + cross(kick, arm);
    let start = vec3f(q[at], q[at + 1u], q[at + 2u]);
    flights[k] = Flight(start + arm + DT * speed, qmul(now, vec4f(-axes.xyz, axes.w)), speed, w, arm, old, kick, kick + more);
    let u = speed - cross(w, arm);
    v[d] = u.x; v[d + 1u] = u.y; v[d + 2u] = u.z; v[d + 3u] = w.x; v[d + 4u] = w.y; v[d + 5u] = w.z;
}
/// The end of the step, with what contacts changed. Impulses act on the angular momentum at the start of it, and the
/// body turns by itself from there.
fn land(k: u32, at: u32, d: u32, axes: vec4f, rates: vec3f, com: vec3f) {
    let f = flights[k];
    var w = vec3f(v[d + 3u], v[d + 4u], v[d + 5u]);
    let speed = vec3f(v[d], v[d + 1u], v[d + 2u]) + cross(w, f.arm);
    var now = f.q;
    if any(w != f.w) {
        let kick = f.kick + (w - f.w);
        let turned = spin(unrot(f.old, kick), rates);
        now = normalize(qmul(qmul(f.old, turned.q), vec4f(-axes.xyz, axes.w)));
        w = kick + rot(f.old, turned.more);
    } else {
        w = f.after;
    }
    let arm = rot(now, com);
    let p = f.com + DT * (speed - f.speed) - arm;
    let u = speed - cross(w, arm);
    q[at] = p.x; q[at + 1u] = p.y; q[at + 2u] = p.z;
    q[at + 3u] = now.w; q[at + 4u] = now.x; q[at + 5u] = now.y; q[at + 6u] = now.z;
    v[d] = u.x; v[d + 1u] = u.y; v[d + 2u] = u.z; v[d + 3u] = w.x; v[d + 4u] = w.y; v[d + 5u] = w.z;
}
fn matrix(q: vec4f) -> mat3x3f {
    let a = 2.0 * q.xyz;
    let x = q.x * a; let y = q.y * a; let w = q.w * a; let zz = q.z * a.z;
    return mat3x3f(
        vec3f(1.0 - y.y - zz, x.y + w.z, x.z - w.y),
        vec3f(x.y - w.z, 1.0 - x.x - zz, y.z + w.x),
        vec3f(x.z + w.y, y.z - w.x, 1.0 - x.x - y.y));
}
/// Inertia of a unit of mass at `c`, times `m`.
fn offset(m: f32, c: vec3f) -> mat3x3f {
    let s = dot(c, c);
    let k = m * c;
    return mat3x3f(
        vec3f(m * s - k.x * c.x, -k.x * c.y, -k.x * c.z),
        vec3f(-k.x * c.y, m * s - k.y * c.y, -k.y * c.z),
        vec3f(-k.x * c.z, -k.y * c.z, m * s - k.z * c.z));
}
fn unit_or(v: vec3f, other: vec3f) -> vec3f {
    let l = length(v);
    if l > 1e-9 { return v / l; }
    return other;
}

// ---- Contacts found in this step, and what is remembered of the last one. shader.rs writes the functions that read and
// write what is seldom needed of a contact, like `cp_of` and `set_cp`: see PARTS there.
var<private> nc: u32;
var<private> lam: array<vec3f, MAXC>;
var<private> old_n: u32;
var<private> old_at: u32;
var<private> now_pair: u32;
var<private> now_flip: f32;
var<private> lost: u32;
/// Across which plane the shapes of this pair are apart, seen from the first one, and how far. See look_ahead().
var<private> between_them: vec4f;
/// Contacts count up to this gap.
var<private> margin: f32;
/// Did any bodies touch only on the way through this step? If not, `late_of` says nothing.
var<private> any_late: bool;

fn hit(p: vec3f, n: vec3f, gap: f32, feature: u32) {
    if gap < between_them.w { between_them = vec4f(n * now_flip, gap); }
    if !(gap < margin) { return; }
    if nc >= MAXC { lost += 1u; return; }
    set_cpair(nc, now_pair);
    set_ckey(nc, (now_pair << 20u) | (feature & 0xfffffu));
    set_cp(nc, p);
    set_cn(nc, n * now_flip);
    set_cgap(nc, gap);
    lam[nc] = vec3f();
    nc += 1u;
}
/// Start the contacts from `head` on with the impulses they had in the last step. Not a part of
/// hit(), which is copied into every collision routine: the compiler of DirectX fails on that.
fn recall(head: u32) {
    for (var c = head; c < nc; c++) {
        for (var i = old_at; i < old_n && (old_key_of(i) >> 20u) == now_pair; i++) {
            if old_key_of(i) == ckey_of(c) { lam[c] = old_lam_of(i); break; }
        }
    }
}

fn plane_point(pp: vec3f, pq: vec4f, c: vec3f, r: f32, feature: u32) {
    let n = rot(pq, vec3f(0.0, 0.0, 1.0));
    let gap = dot(c - pp, n) - r;
    hit(c - n * (r + 0.5 * gap), n, gap, feature);
}
fn points(a: vec3f, ra: f32, b: vec3f, rb: f32, feature: u32) {
    let d = b - a;
    let n = unit_or(d, vec3f(0.0, 0.0, 1.0));
    let gap = length(d) - ra - rb;
    hit(a + n * (ra + 0.5 * gap), n, gap, feature);
}
fn on_segment(p: vec3f, q: vec3f, x: vec3f) -> vec3f {
    let d = q - p;
    let l = dot(d, d);
    if l < 1e-12 { return p; }
    return p + d * clamp(dot(x - p, d) / l, 0.0, 1.0);
}
fn capsule_capsule(a: vec3f, da: vec3f, ra: f32, b: vec3f, db: vec3f, rb: f32) {
    let p1 = a - da; let q1 = a + da;
    let p2 = b - db; let q2 = b + db;
    let d1 = 2.0 * da; let d2 = 2.0 * db;
    if length(cross(d1, d2)) < 1e-3 * length(d1) * length(d2) {
        points(on_segment(p1, q1, p2), ra, p2, rb, 0u);
        points(on_segment(p1, q1, q2), ra, q2, rb, 1u);
        return;
    }
    let r = p1 - p2;
    let aa = dot(d1, d1); let ee = dot(d2, d2); let f = dot(d2, r);
    let c = dot(d1, r); let bb = dot(d1, d2);
    let s = clamp((bb * f - c * ee) / (aa * ee - bb * bb), 0.0, 1.0);
    let c1 = on_segment(p1, q1, on_segment(p2, q2, p1 + d1 * s));
    points(c1, ra, on_segment(p2, q2, c1), rb, 0u);
}
/// Outward normal and signed distance from a local point to a box.
fn box_sdf(l: vec3f, h: vec3f) -> vec4f {
    let d = l - clamp(l, -h, h);
    let dist = length(d);
    if dist > 1e-7 { return vec4f(d / dist, dist); }
    let depth = abs(l) - h;
    let s = select(vec3f(-1.0), vec3f(1.0), l >= vec3f());
    if depth.x >= depth.y && depth.x >= depth.z { return vec4f(s.x, 0.0, 0.0, depth.x); }
    if depth.y >= depth.z { return vec4f(0.0, s.y, 0.0, depth.y); }
    return vec4f(0.0, 0.0, s.z, depth.z);
}
fn point_box(c: vec3f, r: f32, bp: vec3f, bq: vec4f, h: vec3f, feature: u32) {
    let s = box_sdf(unrot(bq, c - bp), h);
    let n = -rot(bq, s.xyz);
    let gap = s.w - r;
    hit(c + n * (r + 0.5 * gap), n, gap, feature);
}
fn capsule_box(a: vec3f, da: vec3f, r: f32, bp: vec3f, bq: vec4f, h: vec3f) {
    let p = a - da; let q = a + da;
    let lp = unrot(bq, p - bp); let lq = unrot(bq, q - bp);
    var lo = 0.0; var hi = 1.0;
    for (var i = 0; i < 24; i++) {
        let m1 = lo + (hi - lo) / 3.0; let m2 = hi - (hi - lo) / 3.0;
        if box_sdf(mix(lp, lq, m1), h).w <= box_sdf(mix(lp, lq, m2), h).w { hi = m2; } else { lo = m1; }
    }
    let t = 0.5 * (lo + hi);
    if box_sdf(mix(lp, lq, t), h).w < 0.0 {
        deep_capsule_box(lp, lq, r, t, bp, bq, h);
        return;
    }
    point_box(p, r, bp, bq, h, 0u);
    point_box(q, r, bp, bq, h, 1u);
    // No use almost at an end that touches as well.
    let ends = min(box_sdf(lp, h).w, box_sdf(lq, h).w);
    if (t > 0.02 && t < 0.98) || box_sdf(mix(lp, lq, t), h).w < ends - 1e-4 { point_box(mix(p, q, t), r, bp, bq, h, 2u); }
}
fn axis_of(i: u32) -> vec3f { return select(vec3f(), vec3f(1.0), vec3u(i) == vec3u(0u, 1u, 2u)); }
fn deep_capsule_box(lp: vec3f, lq: vec3f, r: f32, t: f32, bp: vec3f, bq: vec4f, h: vec3f) {
    var best = -1e30; var n = vec3f(0.0, 0.0, 1.0); var edge = false;
    for (var i = 0u; i < 6u; i++) {
        let k = i / 2u;
        let a = axis_of(k) * select(1.0, -1.0, (i & 1u) == 1u);
        let gap = min(dot(lp, a), dot(lq, a)) - h[k] - r;
        if gap > best { best = gap; n = a; }
    }
    for (var i = 0u; i < 3u; i++) {
        let c = cross(lq - lp, axis_of(i));
        if length(c) < 1e-3 * length(lq - lp) { continue; }
        var m = normalize(c);
        if dot(m, lp) < 0.0 { m = -m; }
        let gap = dot(m, lp) - dot(abs(m), h) - r;
        if gap > best + 1e-3 { best = gap; n = m; edge = true; }
    }
    let normal = -rot(bq, n);
    if edge {
        hit(bp + rot(bq, mix(lp, lq, t)) + normal * (r + 0.5 * best), normal, best, 3u);
        return;
    }
    let extent = dot(abs(n), h) + r;
    // The face holds only the part above it, not what sticks out over its edges.
    let d = lq - lp;
    var from_ = 0.0; var to_ = 1.0;
    for (var i = 0u; i < 3u; i++) {
        if n[i] == 0.0 && d[i] != 0.0 {
            let u = (-h[i] - lp[i]) / d[i]; let v = (h[i] - lp[i]) / d[i];
            from_ = max(from_, min(u, v)); to_ = min(to_, max(u, v));
        }
    }
    if from_ > to_ { from_ = t; to_ = t; }
    let a = lp + d * from_; let b = lp + d * to_;
    let ga = dot(a, n) - extent; let gb = dot(b, n) - extent;
    hit(bp + rot(bq, a) + normal * (r + 0.5 * ga), normal, ga, 0u);
    hit(bp + rot(bq, b) + normal * (r + 0.5 * gb), normal, gb, 1u);
}

var<private> poly: array<vec4f, 12>;
var<private> poly2: array<vec4f, 12>;

fn box_box(pa: vec3f, qa: vec4f, ha: vec3f, pb: vec3f, qb: vec4f, hb: vec3f) {
    let ra = matrix(qa); let rb = matrix(qb);
    let d = pb - pa;
    // Faces: coordinates of the axes of one box in the other.
    let c = transpose(ra) * rb;
    let ac = mat3x3f(abs(c[0]), abs(c[1]), abs(c[2]));
    let sa = abs(d * ra) - ha - ac * hb;
    let sb = abs(d * rb) - hb - ha * ac;
    var face = 0u; var fs = sa.x;
    for (var i = 1u; i < 6u; i++) {
        let s = select(sb[i % 3u], sa[i % 3u], i < 3u);
        if s > fs + 1e-6 { fs = s; face = i; }
    }
    let out = select(rb[face % 3u], ra[face % 3u], face < 3u);
    between_them = vec4f(select(-out, out, dot(out, d) >= 0.0), fs);
    if fs >= margin { return; }
    var es = -1e30; var ei = 0u; var ej = 0u; var en = vec3f();
    for (var i = 0u; i < 3u; i++) {
        for (var j = 0u; j < 3u; j++) {
            let x = cross(ra[i], rb[j]);
            let l = length(x);
            if l < 1e-3 { continue; }
            let n = x / l;
            let s = abs(dot(d, n)) - dot(abs(n * ra), ha) - dot(abs(n * rb), hb);
            if s > es { es = s; ei = i; ej = j; en = n; }
        }
    }
    if es > fs + 1e-3 {
        var n = en;
        if dot(n, d) < 0.0 { n = -n; }
        between_them = vec4f(n, es);
        var a = pa; var b = pb;
        for (var k = 0u; k < 3u; k++) {
            if k != ei { a += ra[k] * ha[k] * select(-1.0, 1.0, dot(ra[k], n) >= 0.0); }
            if k != ej { b -= rb[k] * hb[k] * select(-1.0, 1.0, dot(rb[k], n) >= 0.0); }
        }
        let u = ra[ei]; let v = rb[ej]; let w = a - b;
        let uv = dot(u, v);
        let den = 1.0 - uv * uv;
        let s = (uv * dot(v, w) - dot(u, w)) / den;
        let t = (dot(v, w) - uv * dot(u, w)) / den;
        hit((a + u * s + b + v * t) * 0.5, n, es, 100u + ei * 3u + ej);
        return;
    }
    // Clip the incident face against the reference face. The last lane names each corner by the
    // edges before and after it, as in the CPU version.
    let of_a = face < 3u;
    let axis = face % 3u;
    var rp = pa; var rr = ra; var rh = ha; var ip = pb; var ir = rb; var ih = hb;
    if !of_a { rp = pb; rr = rb; rh = hb; ip = pa; ir = ra; ih = ha; }
    var n = rr[axis];
    if dot(n, ip - rp) < 0.0 { n = -n; }
    let along = abs(n * ir);
    var inc = 0u;
    if along.y > along.x { inc = 1u; }
    if along.z > along[inc] { inc = 2u; }
    // Relative to the reference box, where numbers are small.
    let center = (ip - rp) - ir[inc] * (ih[inc] * sign(dot(ir[inc], n)));
    let iu = (inc + 1u) % 3u; let iv = (inc + 2u) % 3u;
    let eu = ir[iu] * ih[iu]; let ev = ir[iv] * ih[iv];
    poly[0] = vec4f(center + eu + ev, 24.0);
    poly[1] = vec4f(center - eu + ev, 1.0);
    poly[2] = vec4f(center - eu - ev, 10.0);
    poly[3] = vec4f(center + eu - ev, 19.0);
    var count = 4u;
    for (var side = 0u; side < 4u; side++) {
        let k = (axis + 1u + side / 2u) % 3u;
        let pn = rr[k] * select(1.0, -1.0, (side & 1u) == 1u);
        let limit = rh[k]; let slack = 1e-4 * rh[k];
        let cut = 4.0 + f32(side);
        for (var m = 0u; m < count; m++) { poly2[m] = poly[m]; }
        var m2 = 0u;
        for (var m = 0u; m < count; m++) {
            let p = poly2[m]; let q = poly2[select(m + 1u, 0u, m + 1u == count)];
            let dp = dot(pn, p.xyz) - limit; let dq = dot(pn, q.xyz) - limit;
            let pin = dp <= slack; let qin = dq <= slack;
            if pin { poly[m2] = p; m2 += 1u; }
            if pin != qin {
                let out = p.w - 8.0 * floor(p.w / 8.0);
                let name = select(cut * 8.0 + out, out * 8.0 + cut, pin);
                poly[m2] = vec4f(mix(p.xyz, q.xyz, clamp(dp / (dp - dq), 0.0, 1.0)), name);
                m2 += 1u;
            }
        }
        count = m2;
        if count == 0u { return; }
    }
    let normal = select(-n, n, of_a);
    for (var m = 0u; m < count; m++) {
        let gap = dot(n, poly[m].xyz) - rh[axis];
        hit(rp + poly[m].xyz - n * (0.5 * gap), normal, gap, 200u + face * 64u + u32(poly[m].w));
    }
}

// ---- Constraint solver. With M = L' D L, it works on w = sqrt(D) L v, where M is the identity.
// Then one matrix Y = J L^-1 D^-1/2 both reads velocities and applies impulses, and it is only as
// wide as the chain of joints behind the contact. `y_of` reads it, and `set_y` writes it.
/// Bodies of each contact that move, and where the rows of the second one start.
var<private> sides: array<u32, MAXC>;
fn sides_of(c: u32) -> vec3u { return (vec3u(sides[c]) >> vec3u(0u, 12u, 24u)) & vec3u(4095u, 4095u, 255u); }
/// Last change of the impulse. Then the search direction, and the friction.
var<private> change_of: array<vec3f, MAXC>;
var<private> search_w: array<f32, NW>;
var<private> start_w: array<f32, NW>;
/// Do bodies that sank into each other have to be moved apart? See move_apart().
var<private> pushed: bool;
var<private> true_w: array<f32, NW>;

fn tangent(n: vec3f) -> vec3f {
    return unit_or(cross(n, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.x) < 0.57)), vec3f(1.0, 0.0, 0.0));
}
/// Speed at which a gap may close, and at which it has to change in the end: bodies that sank into each
/// other are pushed out gently.
fn goal(gap: f32) -> f32 { return -max(gap, 0.0) / DT; }
fn apart(gap: f32) -> f32 {
    if gap >= 0.0 { return -gap / DT; }
    return min(ERP * max(-gap - SLOP, 0.0) / DT, MAX_PUSH);
}
fn velocity(c: u32) -> vec3f {
    let side = sides_of(c); let at = c * WIDTH;
    var s = speed_of(side.x, rows_at(at));
    if TWO_SIDED && side.y != 0u { s += speed_of(side.y, rows_at(at + side.z)); }
    return s;
}
fn push(c: u32, d: vec3f) {
    let side = sides_of(c); let at = c * WIDTH;
    push_on(side.x, rows_at(at), d);
    if TWO_SIDED && side.y != 0u { push_on(side.y, rows_at(at + side.z), d); }
}
/// Contacts between bodies that no joints connect.
var<private> stacked: u32;
/// How many times as heavy as the other body of its contact is the heaviest one?
var<private> uneven: f32;
/// Does any contact have to bounce?
var<private> bounced: bool;
/// Does this contact have to bounce? Expects set_approach().
fn bounces(c: u32) -> bool {
    let speed = -approach_of(c);
    return tf[PAIRF + 2u * cpair_of(c) + 1u] > 0.0 && cgap_of(c) + speed * DT < 0.0 && speed < -BOUNCE_SPEED;
}
/// Velocities are those in the middle of a step. A body that touches after the part t of it has gained only what forces give
/// until then, and gets the rest after the bounce: as if the wall moved at this speed.
fn lead(c: u32) -> f32 {
    var t = 0.0;
    if LOOKS > 1u && any_late { t = late_of(c); }
    if t == 0.0 { t = clamp(cgap_of(c) / (approach_of(c) * DT), 0.0, 1.0); }
    let kept = w;
    w = gain;
    let more = velocity(c).x;
    w = kept;
    return (0.5 - t) * more;
}
fn build_rows() {
    pushed = false;
    bounced = false;
    stacked = 0u;
    uneven = 1.0;
    for (var c = 0u; c < nc; c++) {
        let pair = PAIRS + 8u * cpair_of(c);
        let a = ti[pair + 2u]; let b = ti[pair + 3u];
        let n = cn_of(c); let t1 = tangent(n);
        let dirs = mat3x3f(n, t1, cross(n, t1));
        let at = c * WIDTH;
        var pa = cp_of(c); var pb = pa;
        if LOOKS > 1u && any_late {
            let both = flown(c);
            pa = seen_from(c, both.x); pb = seen_from(c, both.y);
        }
        let la = side_rows(at, a, pa, dirs, -1.0);
        let lb = side_rows(at + la, b, pb, dirs, 1.0);
        let both = select(vec3u(a, select(b, 0u, lb == 0u), la), vec3u(b, 0u, 0u), la == 0u);
        sides[c] = both.x | both.y << 12u | both.z << 24u;
        let loose = TWO_SIDED && both.y != 0u && tree_of(both.x) != tree_of(both.y);
        if loose { stacked += 1u; }
        // Joints that carry both sides.
        for (var k = 0u; k < ti[pair + 4u]; k++) {
            set_y(at + la + k, y_of(at + la + k) + y_of(at + k));
            set_y(at + k, vec3f());
        }
        var diag = vec3f(); var x = vec2f(); var light = 0.0;
        for (var k = 0u; k < la + lb; k++) {
            let v = y_of(at + k);
            diag += v * v;
            x += v.yz * v.x;
            if k + 1u == la { light = diag.x; }
        }
        if loose {
            let other = diag.x - light;
            uneven = max(uneven, max(light, other) / max(min(light, other), 1e-9 * diag.x + 1e-30));
        }
        let inverse = select(vec3f(), 1.0 / diag, diag > vec3f(1e-12));
        set_across(c, vec4f(inverse.yz, x));
        lam[c] = select(vec3f(), lam[c], inverse > vec3f());  // No sweep would correct it there.
        set_search(c, vec4f(0.0, 0.0, 0.0, tf[PAIRF + 2u * cpair_of(c)]));
        change_of[c] = vec3f();
        let drift = base_drift(a, b, cp_of(c)) * dirs;
        let speed = velocity(c).x + drift.x;
        var aim = vec4f(vec3f(goal(cgap_of(c)), 0.0, 0.0) - drift, inverse.x);
        let open = apart(cgap_of(c));
        set_need(c, open - drift.x);
        pushed |= open > 0.0;
        let bounce = tf[PAIRF + 2u * cpair_of(c) + 1u];
        set_approach(c, -speed);
        if BOUNCY && bounces(c) {
            bounced = true;
            aim.x = max(aim.x, (1.0 + bounce) * lead(c) - bounce * speed - drift.x);
        }
        set_want(c, aim);
    }
}
/// For each tree: work and square of what the impulses changed, then in `x` the part of them to take. And the least number
/// of the trees that hang together with it.
var<private> parts: array<vec2f, NTREE>;
var<private> tied: array<u32, NTREE>;
/// For groups that bounce: do they gain energy, and how much more they may have without bounces (twice).
var<private> gains: array<bool, NTREE>;
var<private> room: array<f32, NTREE>;
fn tree_of(body: u32) -> u32 { return ti[TREE + ti[ti[CHAIN + 2u * body]]]; }
fn first_tied(tree: u32) -> u32 {
    var t = tree;
    while tied[t] != t { t = tied[t]; }
    return t;
}
/// The bodies of a contact hang together.
fn tie(c: u32) {
    let side = sides_of(c);
    if TWO_SIDED && side.y != 0u {
        let one = first_tied(tree_of(side.x)); let other = first_tied(tree_of(side.y));
        tied[max(one, other)] = min(one, other);
    }
}
fn sum_groups() {
    for (var t = 0u; t < NTREE; t++) {
        tied[t] = first_tied(t);
        if tied[t] != t { parts[tied[t]] += parts[t]; }
    }
}
/// Unfinished impulses may do more work than there is to do: then take the part of them that is best. As `weaken` on the CPU.
fn weaken() {
    for (var t = 0u; t < NTREE; t++) { parts[t] = vec2f(); tied[t] = t; }
    gained();
    work_limits();
    for (var c = 0u; c < nc; c++) {
        if lam[c].x == 0.0 { continue; }
        let t = tree_of(sides_of(c).x);
        parts[t].x -= dot(lam[c], want_of(c).xyz);
        tie(c);
    }
    sum_groups();
    var weak = false;
    for (var t = 0u; t < NTREE; t++) {
        if tied[t] != t { parts[t] = parts[tied[t]]; continue; }
        let square = parts[t].y; let linear = parts[t].x;
        let gained = 0.5 * square + linear > 0.0;
        weak |= gained;
        parts[t].x = select(1.0, clamp(-linear / square, 0.0, 1.0), gained);
    }
    if !weak { return; }
    shrink();
    shrink_limits();
    for (var c = 0u; c < nc; c++) { lam[c] *= parts[tree_of(sides_of(c).x)].x; }
}
fn solve_contacts() {
    keep_free();
    for (var c = 0u; c < nc; c++) {
        if lam[c].x != 0.0 { push(c, lam[c]); }
    }
    let limits = find_limits();
    limited = limits;
    if nc == 0u && !limits { return; }
    for (var again = false; ; again = true) {
        if !iterate(limits) { weaken(); }
        if !BOUNCY || !bounced { return; }
        if again { blend(); return; }
        if !gains_energy() { return; }
    }
}
/// Returns whether the contacts are solved.
fn iterate(limits: bool) -> bool {
    start_search();
    var last = 1e30;
    // Nonlinear conjugate gradient step between the sweeps. Each contact takes its part of it when the next
    // sweep comes to it, so that its numbers are read once.
    var beta = 0.0; var keep = 0.0;
    // Part of each pass to take back, and how many got no closer: see `go_slowly` on the CPU.
    var back = 0.0; var circles = 0u;
    // Loads take many passes to get down through a stack, and more if light bodies carry heavy ones.
    var most = u32(f32(ITERATIONS * min(1u + stacked / 4u, STACKED)) * clamp(sqrt(uneven / 50.0), 1.0, 4.0));
    for (var it = 0u; it < most; it++) {
        var energy = 0.0; var change = 0.0; var turn = 0.0;
        if limits {
            let r = sweep_limits();
            energy = r.x; change = r.y;
        }
        for (var c = 0u; c < nc; c++) {
            let side = sides_of(c); let at = c * WIDTH;
            let goal_of = want_of(c); let more = across_of(c); let along = search_of(c);
            let before = change_of[c];
            let jump = beta * along.xyz - back * before;
            let old = lam[c] + jump;
            set_search(c, vec4f(keep * (jump + before), along.w));
            let rows = rows_at(at);
            var speed = speed_of(side.x, rows);
            var rows2: array<vec3f, DEPTH>;
            if TWO_SIDED && side.y != 0u {
                rows2 = rows_at(at + side.z);
                speed += speed_of(side.y, rows2);
            }
            let e = goal_of.xyz - speed;
            var normal = max(old.x + e.x * goal_of.w, 0.0);
            var t = old.yz + (e.yz - more.zw * (normal - old.x)) * more.xy;
            if length(t) > along.w * normal {
                // It slides: friction acts against the velocity, so both tangents need one scale. The
                // smaller, unless that is 0 because nothing moves along one of them.
                let least = min(more.x, more.y);
                let slide = select(max(more.x, more.y), least, least > 0.0);
                t = old.yz + (e.yz - more.zw * (normal - old.x)) * slide;
                var size = length(t);
                // Friction that lifts the contact: solve for the normal impulse together with it, as on the CPU.
                let lift = along.w * dot(more.zw, t) * goal_of.w;
                if lift > 0.5 * size && size > 0.0 {
                    let had = old.x + dot(more.zw, old.yz) * goal_of.w;
                    normal = max((e.x * goal_of.w + had) / (1.0 + lift / size), 0.0);
                    t = old.yz + (e.yz - more.zw * (normal - old.x)) * slide;
                    size = length(t);
                }
                let most = along.w * normal;
                if size > most { t *= most / size; }
            }
            let next = vec3f(normal, t);
            let d = next - old;
            lam[c] = next;
            change_of[c] = d;
            if any(d != vec3f()) {
                push_on(side.x, rows, d);
                if TWO_SIDED && side.y != 0u { push_on(side.y, rows2, d); }
                let inverse = vec3f(goal_of.w, more.xy);
                let s = select(vec3f(), d / inverse, inverse > vec3f());
                energy += dot(d, s);
                turn += dot(before, s);
                change = max(change, max(abs(s.x), max(abs(s.y), abs(s.z))));
            }
        }
        iterations += 1u;
        if change <= TOLERANCE { return true; }
        if it + 1u == most { break; }
        let ratio = energy / last;
        beta = ratio;
        // Did it take back what the last one did? With parts of the way, those can differ in size.
        let turned = (ratio > 0.5 || back > 0.0) && (turn < -0.9 * sqrt(energy * last));
        last = energy;
        if it == 0u || !(beta <= 1.0) { beta = 0.0; }
        keep = f32(it == 0u || beta > 0.0);
        if it > 0u && turned && change > ROUND * TOLERANCE {
            circles += 1u;
            if circles >= CIRCLES || back > 0.0 {
                if back == 0.0 { most += ITERATIONS; }  // Shorter steps need more of them.
                back = 0.5 * (1.0 + back);
            }
        }
        if back > 0.0 { beta = 0.0; keep = 0.0; }
        jump_limits(beta, keep, back);
        leap(beta, keep, back);
    }
    return false;
}

/// Work that moving bases do on the bodies, and walls that only seem to move, twice, taken from the first part of each tree.
/// Or half of how much more it is with bounces.
fn base_work(more: bool) {
    for (var c = 0u; c < nc; c++) {
        let pair = PAIRS + 8u * cpair_of(c);
        let n = cn_of(c); let t1 = tangent(n);
        let drift = base_drift(ti[pair + 2u], ti[pair + 3u], cp_of(c)) * mat3x3f(n, t1, cross(n, t1));
        let by = select(2.0 * lam[c], old_lam_of(c) - lam[c], more);
        parts[tree_of(sides_of(c).x)].x += dot(by, drift);
        // The own motion of what whirls is no force that gives energy.
        if bounces(c) && !whirls(c) { parts[tree_of(sides_of(c).x)].x -= by.x * lead(c); }
    }
}
/// Bodies that bounce in several places at once, each as fast as it should, may gain energy. Then prepare to solve
/// them once more without bounces, for `blend`. As `tame_bounces` on the CPU.
fn gains_energy() -> bool {
    for (var t = 0u; t < NTREE; t++) { parts[t] = vec2f(); tied[t] = t; }
    more_energy();
    base_work(false);
    for (var c = 0u; c < nc; c++) { tie(c); }
    sum_groups();
    var any_gains = false;
    for (var t = 0u; t < NTREE; t++) {
        if tied[t] != t { continue; }
        gains[t] = parts[t].x > 1e-5 * parts[t].y;
        any_gains |= gains[t];
    }
    if !any_gains { return false; }
    keep_bounced();
    for (var c = 0u; c < nc; c++) {
        set_old_lam(c, lam[c]);
        let pair = PAIRS + 8u * cpair_of(c);
        let aim = goal(cgap_of(c)) - dot(base_drift(ti[pair + 2u], ti[pair + 3u], cp_of(c)), cn_of(c));
        set_want(c, vec4f(aim, want_of(c).yzw));
    }
    return true;
}
/// `w` holds the velocities without bounces, and `aside` those with them: go as far towards them as the energy allows.
fn blend() {
    for (var t = 0u; t < NTREE; t++) { parts[t] = vec2f(); tied[t] = t; }
    more_energy();
    base_work(false);
    for (var c = 0u; c < nc; c++) { tie(c); }  // `weaken` leaves out contacts without impulses.
    sum_groups();
    for (var t = 0u; t < NTREE; t++) { room[t] = max(-parts[t].x, 0.0); parts[t] = vec2f(); }
    to_bounced();
    base_work(true);
    sum_groups();
    for (var t = 0u; t < NTREE; t++) {
        if tied[t] != t { parts[t] = parts[tied[t]]; continue; }
        let across = parts[t].x; let square = parts[t].y;
        // The root without the difference of two large numbers.
        let root = sqrt(across * across + square * room[t]);
        let share = select((root - across) / square, room[t] / (root + across), across > 0.0);
        parts[t].x = select(1.0, select(0.0, clamp(share, 0.0, 1.0), square > 0.0 && share >= 0.0), gains[t]);
    }
    mix_bounced();
    for (var c = 0u; c < nc; c++) { lam[c] += parts[tree_of(sides_of(c).x)].x * (old_lam_of(c) - lam[c]); }
}

/// Find how bodies that sank into each other move apart: the smallest motion that opens each contact and
/// joint limit at some speed if this time step does not do so already, and closes none further than its
/// gap. There is no friction in it, and `finish` changes only positions by it: as velocities it would be
/// energy from nowhere. It is left in `w`, and the velocities in `true_w`.
fn move_apart() {
    var largest = need_limits();
    // What `change_of` holds here: the impulse, its last change, and the search direction.
    for (var c = 0u; c < nc; c++) {
        set_need(c, need_of(c) - velocity(c).x);
        largest = max(largest, need_of(c));
        change_of[c] = vec3f();
    }
    let tolerance = max(PUSH_ERROR * largest, PUSH_LEAST / DT);
    pushed = largest > tolerance;
    if !pushed { return; }
    set_aside();
    start_search();
    var last = 1e30;
    for (var it = 0u; it < PUSH_ITERATIONS; it++) {
        let r = part_limits();
        var energy = r.x; var change = r.y;
        for (var c = 0u; c < nc; c++) {
            let old = change_of[c].x;
            let next = max(old + (need_of(c) - velocity(c).x) * want_of(c).w, 0.0);
            let d = next - old;
            change_of[c].x = next; change_of[c].y = d;
            if d != 0.0 {
                push(c, vec3f(d, 0.0, 0.0));
                energy += d * d / want_of(c).w;
                change = max(change, abs(d / want_of(c).w));
            }
        }
        if change <= tolerance || it + 1u == PUSH_ITERATIONS { break; }
        var beta = energy / last;
        last = energy;
        if it == 0u || !(beta <= 1.0) { beta = 0.0; }
        let keep = f32(it == 0u || beta > 0.0);
        for (var c = 0u; c < nc; c++) {
            let jump = beta * change_of[c].z;
            change_of[c].x += jump;
            change_of[c].z = keep * (jump + change_of[c].y);
        }
        jump_limits(beta, keep, 0.0);
        leap(beta, keep, 0.0);
    }
    if CHAINED { rein(largest); }
}

/// How a geom goes on in this step if nothing touches it: the center of mass of its body, and how far turning takes any of
/// its points beyond that. `loose` is the number of its flight plus one, or 0 for what stands still. Behind the NSPIN loose
/// bodies come those on joints.
fn going(g: u32, loose: u32, ball: bool) -> vec4f {
    if loose == 0u { return vec4f(); }
    let f = flights[loose - 1u];
    let arm = length(gp[g] - f.com + DT * f.speed);
    var turned = arm + select(tf[GEOMS + 4u * g + 3u], 0.0, ball);
    if loose > NSPIN { turned += DT * length(f.speed); }
    return vec4f(DT * f.speed, DT * length(f.w) * turned);
}
fn go_on(g: u32, loose: u32, p: vec3f, r: vec4f, t: f32) {
    if loose == 0u { return; }
    let f = flights[loose - 1u];
    let com = f.com - DT * f.speed;
    let turned = rotvec(t * DT * f.w);
    var way = t * DT * f.speed;
    // Joints lead it along an arc.
    if loose > NSPIN { way += 0.5 * t * DT * cross(f.w, way); }
    gp[g] = com + way + rot(turned, p - com);
    gq[g] = qmul(turned, r);
}
/// Contacts of one pair. What is fast may be past a thin thing at the end of the step, or deep in a thick one. So fast
/// pairs without contacts now go on, never further than they may without touching, until they touch. Those contacts act
/// from then on: see take_back().
fn look_ahead(i: u32, a: u32, b: u32, go: vec4f, both: vec2u) {
    let head = nc; let missed = lost;
    let pa = gp[a]; let qa = gq[a]; let pb = gp[b]; let qb = gq[b];
    let far = length(go.xyz) + go.w;
    // What bounces would rise too high if it did so from the start of the step, also where it is slow.
    let springy = BOUNCY && far > TOUCH && (ti[PAIRS + 8u * i + 7u] & (1u << 26u)) == 0u && tf[PAIRF + 2u * i + 1u] > 0.0;
    let fast = far > MARGIN || springy;
    var t = 0.0;
    margin = MARGIN;
    // Without `continue` and `break`: the compiler of Direct3D 12 refuses this loop with them, or gets it wrong.
    var on = true;
    for (var look = 0u; look < LOOKS && on; look++) {
        nc = head; lost = missed;
        between_them = vec4f(0.0, 0.0, 0.0, 1e30);
        collide(ti[PAIRS + 8u * i + 5u], a, b);
        let gap = between_them.w;
        var go_there = false;
        if !fast || margin > MARGIN {
            on = false;
        } else if HILLS && (ti[PAIRS + 8u * i + 7u] & (1u << 26u)) != 0u {
            // The ground has no other side: how deep a body is in it at the end tells about when it got there.
            if (look == 0u && nc > head) || (t > 0.0 && t < 1.0 && gap >= 0.0 && gap < TOUCH) {
                margin = max((1.0 - t) * far, 1.001 * MARGIN);
            } else if t == 1.0 && !(gap < 0.0) {
                nc = head; lost = missed; t = 0.0; on = false;
            } else if look > 6u {
                on = false;
            } else {
                if look == 0u { t = 1.0; } else { t = clamp(t - (gap - 0.5 * TOUCH) / min(dot(between_them.xyz, go.xyz), -1e-9), 0.0, 1.0); }
                go_there = true;
            }
        } else if nc > head && ((look == 0u && !springy) || gap < TOUCH) {
            // Other corners may get there in the rest of the step.
            margin = max((1.0 - t) * far, 1.001 * MARGIN);
        } else {
            let closer = go.w - dot(between_them.xyz, go.xyz);
            let next = t + max(gap, TOUCH) / max(closer, 1e-9);
            if next < 1.0 {
                t = next;
                go_there = true;
            } else {
                if look > 0u { nc = head; lost = missed; }
                on = false;
            }
        }
        if go_there {
            go_on(a, both.x, pa, qa, t);
            go_on(b, both.y, pb, qb, t);
        }
    }
    if t > 0.0 { gp[a] = pa; gq[a] = qa; gp[b] = pb; gq[b] = qb; }
    if !any_late {
        if t == 0.0 || nc == head { return; }
        any_late = true;
        for (var c = 0u; c < head; c++) { set_late(c, 0.0); }
    }
    for (var c = head; c < nc; c++) {
        set_late(c, t);
        // What is not there yet has only the rest of the step to come.
        if t > 0.0 && cgap_of(c) > 0.0 { set_cgap(c, cgap_of(c) / max(1.0 - t, 1e-3)); }
    }
}
/// Is this a contact of a robot with joints that turn so far in this step that ways do not add up any more?
fn whirls(c: u32) -> bool {
    if !COASTS || !hurried { return false; }
    let both = flown(c);
    return max(both.x, both.y) > NSPIN && (both.x == 0u || both.x > NSPIN) && (both.y == 0u || both.y > NSPIN);
}
fn flown(c: u32) -> vec2u { let k = ti[PAIRS + 8u * cpair_of(c) + 7u]; return vec2u(k, k >> 12u) & vec2u(4095u); }
/// Velocity of what is at `p` after the part `t` of the step.
fn going_at(p: vec3f, loose: u32, t: f32) -> vec3f {
    if loose == 0u { return vec3f(); }
    let f = flights[loose - 1u];
    return f.speed + cross(f.w, p - f.com + (1.0 - t) * DT * f.speed);
}
/// Are two bodies the same, or joined?
fn tied_to(a: u32, b: u32) -> bool {
    return a == b || (ti[CHAIN + 2u * a + 1u] != 0u && ti[CHAIN + 2u * b + 1u] != 0u && tree_of(a) == tree_of(b));
}
/// Only two that touch nothing else can take their impulse from the moment on that they touch. What is caught between
/// others gets large ones that cancel out, and would jump if they acted at different times. For those the gap is what it
/// has to be now for them to touch at the end of the step.
fn part_company() {
    for (var c = 0u; c < nc; c++) {
        let t = late_of(c);
        if t == 0.0 { continue; }
        let mine = flown(c);
        var alone = !(BOUNCY && tf[PAIRF + 2u * cpair_of(c) + 1u] > 0.0 && whirls(c));
        for (var d = 0u; d < nc && alone; d++) {
            if cpair_of(d) == cpair_of(c) { continue; }
            let pair = PAIRS + 8u * cpair_of(d);
            let own = PAIRS + 8u * cpair_of(c);
            // Bodies by their number: the other pair may be one that is never looked at on the way.
            alone = !((mine.x != 0u && (tied_to(ti[pair + 2u], ti[own + 2u]) || tied_to(ti[pair + 3u], ti[own + 2u])))
                || (mine.y != 0u && (tied_to(ti[pair + 2u], ti[own + 3u]) || tied_to(ti[pair + 3u], ti[own + 3u]))));
        }
        if alone { continue; }
        let p = cp_of(c);
        var gap = cgap_of(c);
        if gap > 0.0 { gap *= max(1.0 - t, 1e-3); }
        set_cgap(c, gap - t * DT * dot(cn_of(c), going_at(p, mine.y, t) - going_at(p, mine.x, t)));
        var back = vec3f();
        if mine.x > NSPIN { back += going_at(p, mine.x, t); } else if mine.x != 0u { back += flights[mine.x - 1u].speed; }
        if mine.y > NSPIN { back += going_at(p, mine.y, t); } else if mine.y != 0u { back += flights[mine.y - 1u].speed; }
        if mine.x != 0u && mine.y != 0u { back *= 0.5; }
        set_cp(c, p - t * DT * back);
        set_late(c, 0.0);
    }
}
/// Where a contact is, seen from a body as it is now: until they touched, the body went on without turning much. One on
/// joints turned about them instead, and they hardly moved.
fn seen_from(c: u32, loose: u32) -> vec3f {
    if loose == 0u || loose > NSPIN { return cp_of(c); }
    return cp_of(c) - late_of(c) * DT * flights[loose - 1u].speed;
}
/// Angular velocity of a body that is turned by `by` and keeps the direction of its angular momentum, and its energy. `q` is how it lies
/// before, `inertia` and `inverse` are in its own axes.
fn turned_spin(q: vec4f, by: vec4f, w: vec3f, inertia: mat3x3f, inverse: mat3x3f) -> vec3f {
    let momentum = rot(q, inertia * unrot(q, w));
    let now = qmul(by, q);
    let next = rot(now, inverse * unrot(now, momentum));
    let had = dot(momentum, w); let has = dot(momentum, next);
    return next * sqrt(had / max(has, 1e-30));
}
/// Did any body touch another one on the way?
var<private> taken: bool;
/// Impulses of bodies that touched on the way act from then on only.
fn take_back() {
    var first = true;
    for (var t = 0u; t < NTREE; t++) { parts[t] = vec2f(); }
    for (var c = 0u; c < nc; c++) {
        let late = late_of(c);
        if late == 0.0 || all(lam[c] == vec3f()) { continue; }
        if first && !pushed { set_aside(); }
        first = false;
        taken = true;
        pushed = true;
        push(c, -late * lam[c]);
        let both = flown(c); let pair = PAIRS + 8u * cpair_of(c);
        if both.x > NSPIN { parts[tree_of(ti[pair + 2u])].x = late; }
        if both.y > NSPIN { parts[tree_of(ti[pair + 3u])].x = late; }
    }
    if taken { take_back_limits(); }
}

/// The rest of a step after dynamics(). `coasting`: coast() was needed.
fn advance(coasting: bool) {
    var fastest = 0.0;
    if LOOKS > 1u { for (var k = 0u; k < NFLIGHT; k++) { fastest = max(fastest, length(flights[k].speed) + SPAN * length(flights[k].w)); } }
    old_n = nc;
    for (var c = 0u; c < nc; c++) { set_old_key(c, ckey_of(c)); set_old_lam(c, lam[c]); }
    nc = 0u; old_at = 0u; any_late = false;
    for (var i = 0u; i < NPAIRS; i++) {
        let a = ti[PAIRS + 8u * i]; let b = ti[PAIRS + 8u * i + 1u];
        let loose = ti[PAIRS + 8u * i + 7u];
        let both = vec2u(loose, loose >> 12u) & vec2u(4095u);
        var go = vec4f();
        if loose != 0u && (BOUNCY || 2.0 * DT * fastest > MARGIN) {
            let ga = going(a, both.x, (loose & (1u << 24u)) != 0u); let gb = going(b, both.y, (loose & (1u << 25u)) != 0u);
            go = vec4f(gb.xyz - ga.xyz, ga.w + gb.w);
        }
        let reach = tf[GEOMS + 4u * a + 3u] + tf[GEOMS + 4u * b + 3u] + max(MARGIN, length(go.xyz) + go.w);
        let d = gp[a] - gp[b];
        if dot(d, d) > reach * reach { continue; }
        while old_at < old_n && (old_key_of(old_at) >> 20u) < i { old_at += 1u; }
        now_pair = i;
        now_flip = 1.0;
        let head = nc;
        look_ahead(i, a, b, go, both);
        recall(head);
    }
    if LOOKS > 1u && any_late { part_company(); }
    build_rows();
    solve_contacts();
    if LOOKS > 1u && any_late { keep_limits(); }
    if pushed { move_apart(); }
    if LOOKS > 1u { taken = false; if any_late { take_back(); } }
    for (var c = 0u; c < nc; c++) {
        if lam[c].x > 0.0 {
            let n = cn_of(c); let t1 = tangent(n);
            let k = ti[PAIRS + 8u * cpair_of(c) + 6u];
            let sum = touch[k];
            touch[k] = vec4f(sum.xyz + mat3x3f(n, t1, cross(n, t1)) * lam[c], max(sum.w, approach_of(c)));
        }
    }
    finish(coasting);
}

/// Go on with the sums of an earlier part of the control step.
fn recall_sums() {
    for (var k = 0u; k < NTOUCH; k++) {
        let at = (TOUCHES + 4u * k) * par.n + env;
        touch[k] = vec4f(outp[at], outp[at + par.n], outp[at + 2u * par.n], outp[at + 3u * par.n]);
    }
    lost = u32(outp[(TOUCHES + 4u * NTOUCH) * par.n + env]);
    iterations = u32(outp[(TOUCHES + 4u * NTOUCH + 1u) * par.n + env]);
}

@compute @workgroup_size(64)
fn main_step(@builtin(global_invocation_id) id: vec3u) {
    env = id.x;
    if env >= par.n { return; }
    load();
    if par.more == 1u { recall_sums(); }
    var left = par.steps;
    for (; left > 0u; left--) {
        // A step that needs coast(), and the ones after it, are left to main_coast. That code would slow down this program by
        // a fifth on Apple M1 even where it never runs.
        if COASTS {
            let before = v;
            dynamics(false);
            if hasty { v = before; break; }
            if WATCHED { if look_out() { v = before; break; } }
        } else { dynamics(false); }
        advance(false);
        if COASTS && (struck > 0.0 || flies) { left -= 1u; break; }
        if COASTS && NFLOAT > 0u { settle_flight(); }
    }
    store();
    outputs();
    // Half a step more stands for chains that were struck, or fly with fast joints.
    let hit = COASTS && (struck > 0.0 || flies);
    if hit { for (var k = 0u; k < 3u * NFLOAT; k++) { outp[(FLIGHTS + k) * par.n + env] = flight[k / 3u][k % 3u]; } }
    outp[STRUCK * par.n + env] = select(0.0, struck, hit);
    outp[LEFT * par.n + env] = f32(left) + select(0.0, 0.5, hit);
}

/// Overwrite the copies whose first input is not zero: q, v, then poses and velocities of bases.
@compute @workgroup_size(64)
fn main_write(@builtin(global_invocation_id) id: vec3u) {
    env = id.x;
    if env >= par.n { return; }
    if inp[env] == 0.0 { return; }
    for (var k = 0u; k < NQ + NV; k++) { state[k * par.n + env] = inp[(k + 1u) * par.n + env]; }
    for (var k = 0u; k < NBASE; k++) { state[(BASES + k) * par.n + env] = inp[(k + 1u + NQ + NV) * par.n + env]; }
    state[COUNT * par.n + env] = 0.0;
    load();
    outputs();
}
