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
fn turn(axis: vec3f, angle: f32) -> vec4f { return vec4f(axis * sin(0.5 * angle), cos(0.5 * angle)); }
fn rotvec(r: vec3f) -> vec4f {
    let angle = length(r);
    if angle < 1e-6 { return normalize(vec4f(0.5 * r, 1.0)); }
    return turn(r / angle, angle);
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

// ---- Contacts found in this step, and what is remembered of the last one.
var<private> nc: u32;
var<private> cpair: array<u32, MAXC>;
var<private> ckey: array<u32, MAXC>;
var<private> cp: array<vec3f, MAXC>;
var<private> cn: array<vec3f, MAXC>;
var<private> cgap: array<f32, MAXC>;
var<private> lam: array<vec3f, MAXC>;
var<private> old_n: u32;
var<private> old_key: array<u32, MAXC>;
var<private> old_lam: array<vec3f, MAXC>;
var<private> old_at: u32;
var<private> now_pair: u32;
var<private> now_flip: f32;
var<private> lost: u32;

fn hit(p: vec3f, n: vec3f, gap: f32, feature: u32) {
    if !(gap < MARGIN) { return; }
    if nc >= MAXC { lost += 1u; return; }
    cpair[nc] = now_pair;
    ckey[nc] = (now_pair << 20u) | (feature & 0xfffffu);
    cp[nc] = p;
    cn[nc] = n * now_flip;
    cgap[nc] = gap;
    lam[nc] = vec3f();
    nc += 1u;
}
/// Start the contacts from `head` on with the impulses they had in the last step. Not a part of
/// hit(), which is copied into every collision routine: the compiler of DirectX fails on that.
fn recall(head: u32) {
    for (var c = head; c < nc; c++) {
        for (var i = old_at; i < old_n && (old_key[i] >> 20u) == now_pair; i++) {
            if old_key[i] == ckey[c] { lam[c] = old_lam[i]; break; }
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
    if fs >= MARGIN { return; }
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
// wide as the chain of joints behind the contact.
var<private> y: array<vec3f, YSIZE>;
var<private> len_a: array<u32, MAXC>;
var<private> inv: array<vec3f, MAXC>;
var<private> want: array<vec3f, MAXC>;
var<private> cross_nt: array<vec2f, MAXC>;
var<private> approach: array<f32, MAXC>;
var<private> before: array<vec3f, MAXC>;
var<private> search: array<vec3f, MAXC>;
var<private> search_w: array<f32, NW>;
var<private> start_w: array<f32, NW>;
/// Do bodies that sank into each other have to be moved apart? See move_apart().
var<private> pushed: bool;
var<private> need: array<f32, MAXC>;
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
/// Rows of one side of a contact: J, then J L^-1 D^-1/2, over the chain of `body`.
fn side_rows(at: u32, body: u32, p: vec3f, dirs: mat3x3f, sign: f32) -> u32 {
    let len = ti[CHAIN + 2u * body + 1u];
    let first = ti[CHAIN + 2u * body];
    let r = p - org[body];
    for (var k = 0u; k < len; k++) {
        let d = ti[first + k];
        y[at + k] = (sl[d] + cross(sa[d], r)) * dirs * sign;
    }
    for (var k = len; k > 0u; k--) {
        let d = ti[first + k - 1u];
        let x = y[at + k - 1u];
        let row = ti[LROW + d];
        for (var i = 0u; i + 1u < k; i++) { y[at + i] -= low[row + i] * x; }
        y[at + k - 1u] = x * dinv[d];
    }
    return len;
}
fn velocity(c: u32) -> vec3f {
    let pair = PAIRS + 8u * cpair[c];
    let la = len_a[c]; let at = c * WIDTH;
    var s = vec3f();
    let fa = ti[CHAIN + 2u * ti[pair + 2u]];
    for (var k = 0u; k < la; k++) { s += y[at + k] * w[ti[fa + k]]; }
    let fb = ti[CHAIN + 2u * ti[pair + 3u]]; let lb = ti[CHAIN + 2u * ti[pair + 3u] + 1u];
    for (var k = 0u; k < lb; k++) { s += y[at + la + k] * w[ti[fb + k]]; }
    return s;
}
fn push(c: u32, d: vec3f) {
    let pair = PAIRS + 8u * cpair[c];
    let la = len_a[c]; let at = c * WIDTH;
    let fa = ti[CHAIN + 2u * ti[pair + 2u]];
    for (var k = 0u; k < la; k++) { w[ti[fa + k]] += dot(y[at + k], d); }
    let fb = ti[CHAIN + 2u * ti[pair + 3u]]; let lb = ti[CHAIN + 2u * ti[pair + 3u] + 1u];
    for (var k = 0u; k < lb; k++) { w[ti[fb + k]] += dot(y[at + la + k], d); }
}
fn normal_speed(c: u32) -> f32 {
    let pair = PAIRS + 8u * cpair[c];
    let la = len_a[c]; let at = c * WIDTH;
    var s = 0.0;
    let fa = ti[CHAIN + 2u * ti[pair + 2u]];
    for (var k = 0u; k < la; k++) { s += y[at + k].x * w[ti[fa + k]]; }
    let fb = ti[CHAIN + 2u * ti[pair + 3u]]; let lb = ti[CHAIN + 2u * ti[pair + 3u] + 1u];
    for (var k = 0u; k < lb; k++) { s += y[at + la + k].x * w[ti[fb + k]]; }
    return s;
}
fn build_rows() {
    pushed = false;
    for (var c = 0u; c < nc; c++) {
        let pair = PAIRS + 8u * cpair[c];
        let a = ti[pair + 2u]; let b = ti[pair + 3u];
        let n = cn[c]; let t1 = tangent(n);
        let dirs = mat3x3f(n, t1, cross(n, t1));
        let at = c * WIDTH;
        let la = side_rows(at, a, cp[c], dirs, -1.0);
        let lb = side_rows(at + la, b, cp[c], dirs, 1.0);
        len_a[c] = la;
        // Joints that carry both sides.
        for (var k = 0u; k < ti[pair + 4u]; k++) {
            y[at + la + k] += y[at + k];
            y[at + k] = vec3f();
        }
        var diag = vec3f(); var x = vec2f();
        for (var k = 0u; k < la + lb; k++) {
            let v = y[at + k];
            diag += v * v;
            x += v.yz * v.x;
        }
        inv[c] = select(vec3f(), 1.0 / diag, diag > vec3f(1e-12));
        cross_nt[c] = x;
        let drift = base_drift(a, b, cp[c]) * dirs;
        let speed = velocity(c).x + drift.x;
        want[c] = vec3f(goal(cgap[c]), 0.0, 0.0) - drift;
        let open = apart(cgap[c]);
        need[c] = open - drift.x;
        pushed |= open > 0.0;
        let bounce = tf[PAIRF + 2u * cpair[c] + 1u];
        if bounce > 0.0 && cgap[c] + speed * DT < 0.0 && speed < -BOUNCE_SPEED {
            want[c].x = max(want[c].x, -bounce * speed - drift.x);
        }
        approach[c] = -speed;
    }
}
fn solve_contacts() {
    for (var c = 0u; c < nc; c++) {
        search[c] = vec3f();
        if lam[c].x != 0.0 { push(c, lam[c]); }
    }
    let limits = find_limits();
    if nc == 0u && !limits { return; }
    for (var i = 0u; i < NV; i++) { search_w[i] = 0.0; start_w[i] = w[i]; }
    var last = 1e30;
    for (var it = 0u; it < ITERATIONS; it++) {
        var energy = 0.0; var change = 0.0;
        if limits {
            let r = sweep_limits();
            energy = r.x; change = r.y;
        }
        for (var c = 0u; c < nc; c++) {
            let friction = tf[PAIRF + 2u * cpair[c]];
            let old = lam[c];
            before[c] = old;
            let e = want[c] - velocity(c);
            let normal = max(old.x + e.x * inv[c].x, 0.0);
            var t = old.yz + (e.yz - cross_nt[c] * (normal - old.x)) * inv[c].yz;
            let most = friction * normal;
            if length(t) > most {
                // It slides: friction acts against the velocity, so both tangents need one scale. The
                // smaller, unless that is 0 because nothing moves along one of them.
                let slide = select(max(inv[c].y, inv[c].z), min(inv[c].y, inv[c].z), min(inv[c].y, inv[c].z) > 0.0);
                t = old.yz + (e.yz - cross_nt[c] * (normal - old.x)) * slide;
                let size = length(t);
                if size > most { t *= most / size; }
            }
            let next = vec3f(normal, t);
            let d = next - old;
            lam[c] = next;
            if any(d != vec3f()) {
                push(c, d);
                let s = select(vec3f(), d / inv[c], inv[c] > vec3f());
                energy += dot(d, s);
                change = max(change, max(abs(s.x), max(abs(s.y), abs(s.z))));
            }
        }
        iterations += 1u;
        if change <= TOLERANCE || it + 1u == ITERATIONS { break; }
        // Nonlinear conjugate gradient step between the sweeps.
        var beta = energy / last;
        last = energy;
        if it == 0u || !(beta <= 1.0) { beta = 0.0; }
        let keep = f32(it == 0u || beta > 0.0);
        for (var c = 0u; c < nc; c++) {
            let jump = beta * search[c];
            let step = lam[c] - before[c];
            lam[c] += jump;
            search[c] = keep * (jump + step);
        }
        jump_limits(beta, keep);
        for (var i = 0u; i < NV; i++) {
            let jump = beta * search_w[i];
            let step = w[i] - start_w[i];
            w[i] += jump;
            search_w[i] = keep * (jump + step);
            start_w[i] = w[i];
        }
    }
}

/// Find how bodies that sank into each other move apart: the smallest motion that opens each contact and
/// joint limit at some speed if this time step does not do so already, and closes none further than its
/// gap. There is no friction in it, and `finish` changes only positions by it: as velocities it would be
/// energy from nowhere. It is left in `w`, and the velocities in `true_w`.
fn move_apart() {
    var largest = need_limits();
    // What `before` holds here: the impulse, its last change, and the search direction.
    for (var c = 0u; c < nc; c++) {
        need[c] -= normal_speed(c);
        largest = max(largest, need[c]);
        before[c] = vec3f();
    }
    let tolerance = max(PUSH_ERROR * largest, PUSH_LEAST / DT);
    pushed = largest > tolerance;
    if !pushed { return; }
    for (var i = 0u; i < NV; i++) { true_w[i] = w[i]; w[i] = 0.0; search_w[i] = 0.0; start_w[i] = 0.0; }
    var last = 1e30;
    for (var it = 0u; it < PUSH_ITERATIONS; it++) {
        let r = part_limits();
        var energy = r.x; var change = r.y;
        for (var c = 0u; c < nc; c++) {
            let old = before[c].x;
            let next = max(old + (need[c] - normal_speed(c)) * inv[c].x, 0.0);
            let d = next - old;
            before[c].x = next; before[c].y = d;
            if d != 0.0 {
                push(c, vec3f(d, 0.0, 0.0));
                energy += d * d / inv[c].x;
                change = max(change, abs(d / inv[c].x));
            }
        }
        if change <= tolerance || it + 1u == PUSH_ITERATIONS { break; }
        var beta = energy / last;
        last = energy;
        if it == 0u || !(beta <= 1.0) { beta = 0.0; }
        let keep = f32(it == 0u || beta > 0.0);
        for (var c = 0u; c < nc; c++) {
            let jump = beta * before[c].z;
            before[c].x += jump;
            before[c].z = keep * (jump + before[c].y);
        }
        jump_limits(beta, keep);
        for (var i = 0u; i < NV; i++) {
            let jump = beta * search_w[i];
            let step = w[i] - start_w[i];
            w[i] += jump;
            search_w[i] = keep * (jump + step);
            start_w[i] = w[i];
        }
    }
}

fn advance() {
    dynamics();
    old_n = nc;
    for (var c = 0u; c < nc; c++) { old_key[c] = ckey[c]; old_lam[c] = lam[c]; }
    nc = 0u; old_at = 0u;
    for (var i = 0u; i < NPAIRS; i++) {
        let a = ti[PAIRS + 8u * i]; let b = ti[PAIRS + 8u * i + 1u];
        let reach = tf[GEOMS + 4u * a + 3u] + tf[GEOMS + 4u * b + 3u] + MARGIN;
        let d = gp[a] - gp[b];
        if dot(d, d) > reach * reach { continue; }
        while old_at < old_n && (old_key[old_at] >> 20u) < i { old_at += 1u; }
        now_pair = i;
        now_flip = 1.0;
        let head = nc;
        collide(ti[PAIRS + 8u * i + 5u], a, b);
        recall(head);
    }
    build_rows();
    solve_contacts();
    if pushed { move_apart(); }
    for (var c = 0u; c < nc; c++) {
        if lam[c].x > 0.0 {
            let n = cn[c]; let t1 = tangent(n);
            let k = ti[PAIRS + 8u * cpair[c] + 6u];
            let sum = touch[k];
            touch[k] = vec4f(sum.xyz + mat3x3f(n, t1, cross(n, t1)) * lam[c], max(sum.w, approach[c]));
        }
    }
    finish();
}

@compute @workgroup_size(64)
fn main_step(@builtin(global_invocation_id) id: vec3u) {
    env = id.x;
    if env >= par.n { return; }
    load();
    if par.more == 1u { // The control step goes on: keep adding up its contacts.
        for (var k = 0u; k < NTOUCH; k++) {
            let at = (TOUCHES + 4u * k) * par.n + env;
            touch[k] = vec4f(outp[at], outp[at + par.n], outp[at + 2u * par.n], outp[at + 3u * par.n]);
        }
        lost = u32(outp[(TOUCHES + 4u * NTOUCH) * par.n + env]);
        iterations = u32(outp[(TOUCHES + 4u * NTOUCH + 1u) * par.n + env]);
    }
    for (var i = 0u; i < par.steps; i++) { advance(); }
    store();
    outputs();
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
