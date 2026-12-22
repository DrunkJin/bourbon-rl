// One PPO update. All numbers come in groups of four; networks are padded to that with zeros,
// which stay zero. `learn.rs` puts constants in front.
//
// Weights of a layer: rows of inputs, columns of outputs, and one more row of four for the bias.
// A minibatch is cut into pieces that fit into the caches. Within a piece, CHUNK samples at a time
// are added into one partial gradient, and `main_reduce` adds the partial ones.

struct Slot {
    ni: u32, no: u32, w: u32, x: u32,      // layer: sizes, its weights, where its input ...
    y: u32, hidden: u32,                   // ... and output are, and whether tanh follows
    start: u32, count: u32,                // samples of this piece in `order`
    total: u32, first: u32, chunks: u32,   // samples and partial gradients of the minibatch
    a: u32, b: u32, c: u32, d: u32, e: u32,
}
@group(0) @binding(0) var<uniform> s: Slot;
@group(0) @binding(1) var<storage, read> data: array<vec4f>;
@group(0) @binding(2) var<storage, read> order: array<u32>;
@group(0) @binding(3) var<storage, read_write> net: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> act: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> back: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> part: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> sums: array<vec4f>; // gradient, m, v, squares
@group(0) @binding(8) var<storage, read_write> one: array<f32>;    // see learn.rs

fn squash(x: vec4f) -> vec4f { // As in crates/learn/src/nn.rs.
    let t = clamp(x, vec4f(-4.97), vec4f(4.97));
    let q = t * t;
    return t * (135135.0 + q * (17325.0 + q * (378.0 + q))) / (135135.0 + q * (62370.0 + q * (3150.0 + q * 28.0)));
}

/// Drivers may round exp and log generously, and learning amplifies such errors: with an error of
/// one in 100000 the policies differ by several percent. These two are right to the last digits.
fn exact_exp(x: f32) -> f32 {
    let k = floor(clamp(x, -87.0, 88.0) * 1.442695 + 0.5);
    let r = (clamp(x, -87.0, 88.0) - k * 0.693359375) + k * 2.1219444e-4;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * (0.041666667 + r * (0.008333333 + r * 0.0013888889)))));
    return p * bitcast<f32>(u32(i32(k) + 127) << 23u);
}
fn exact_log(x: f32) -> f32 {
    let y = log(x);
    return y + (x * exact_exp(-y) - 1.0);
}

@compute @workgroup_size(8, 8)
fn main_gather(@builtin(global_invocation_id) id: vec3u) {
    if id.y >= OBS || id.x >= 4u * ((s.count + 3u) / 4u) { return; }
    let row = order[s.start + min(id.x, s.count - 1u)];
    act[id.x * OBS + id.y] = data[row * ROW + id.y];
}

/// Four outputs of four samples.
@compute @workgroup_size(8, 8)
fn main_forward(@builtin(global_invocation_id) id: vec3u) {
    let k = id.y;
    if k >= s.no || 4u * id.x >= s.count { return; }
    let bias = net[s.w + 4u * s.ni * s.no + k];
    var y0 = bias; var y1 = bias; var y2 = bias; var y3 = bias;
    let x = s.x + 4u * id.x * s.ni;
    for (var j = 0u; j < s.ni; j++) {
        let w = s.w + 4u * j * s.no + k;
        let m = mat4x4f(net[w], net[w + s.no], net[w + 2u * s.no], net[w + 3u * s.no]);
        y0 += m * act[x + j];
        y1 += m * act[x + s.ni + j];
        y2 += m * act[x + 2u * s.ni + j];
        y3 += m * act[x + 3u * s.ni + j];
    }
    if s.hidden == 1u { y0 = squash(y0); y1 = squash(y1); y2 = squash(y2); y3 = squash(y3); }
    let to = s.y + 4u * id.x * s.no + k;
    act[to] = y0; act[to + s.no] = y1; act[to + 2u * s.no] = y2; act[to + 3u * s.no] = y3;
}

/// Gradient of four inputs of four samples, before their tanh.
@compute @workgroup_size(8, 8)
fn main_backward(@builtin(global_invocation_id) id: vec3u) {
    let i = id.y;
    if i >= s.ni || 4u * id.x >= s.count { return; }
    var g0 = vec4f(); var g1 = vec4f(); var g2 = vec4f(); var g3 = vec4f();
    let y = s.y + 4u * id.x * s.no;
    for (var k = 0u; k < s.no; k++) {
        let w = s.w + 4u * i * s.no + k;
        let m = mat4x4f(net[w], net[w + s.no], net[w + 2u * s.no], net[w + 3u * s.no]);
        g0 += back[y + k] * m;
        g1 += back[y + s.no + k] * m;
        g2 += back[y + 2u * s.no + k] * m;
        g3 += back[y + 3u * s.no + k] * m;
    }
    let x = s.x + 4u * id.x * s.ni + i;
    let x0 = act[x]; let x1 = act[x + s.ni]; let x2 = act[x + 2u * s.ni]; let x3 = act[x + 3u * s.ni];
    back[x] = g0 * (1.0 - x0 * x0);
    back[x + s.ni] = g1 * (1.0 - x1 * x1);
    back[x + 2u * s.ni] = g2 * (1.0 - x2 * x2);
    back[x + 3u * s.ni] = g3 * (1.0 - x3 * x3);
}

fn add(at: u32, x: vec4f) {
    if s.first == 1u { part[at] = x; } else { part[at] += x; }
}

/// Gradient of 4 x 4 weights from one chunk of samples. The last row is the bias.
@compute @workgroup_size(64)
fn main_weights(@builtin(global_invocation_id) id: vec3u) {
    let k = id.x % s.no; let i = id.x / s.no; let head = id.y * CHUNK;
    if i > s.ni || (head >= s.count && s.first == 0u) { return; }
    let end = min(head + CHUNK, s.count);
    var g0 = vec4f(); var g1 = vec4f(); var g2 = vec4f(); var g3 = vec4f();
    if i < s.ni {
        for (var n = head; n < end; n++) {
            let x = act[s.x + n * s.ni + i];
            let g = back[s.y + n * s.no + k];
            g0 += x.x * g; g1 += x.y * g; g2 += x.z * g; g3 += x.w * g;
        }
    } else {
        for (var n = head; n < end; n++) { g0 += back[s.y + n * s.no + k]; }
    }
    let at = id.y * PARTS + s.w + 4u * i * s.no + k;
    add(at, g0); add(at + s.no, g1); add(at + 2u * s.no, g2); add(at + 3u * s.no, g3);
}

var<private> out: array<f32, 4u * OUTS>;
var<private> d_out: array<f32, 4u * OUTS>;
var<private> done: array<f32, 4u * ACTS>;
var<private> d_std: array<f32, 4u * ACTS>;

/// Gradient of the loss at the outputs of both networks, for one chunk of samples.
@compute @workgroup_size(1)
fn main_loss(@builtin(global_invocation_id) id: vec3u) {
    let scale = 1.0 / f32(s.total);
    let bonus = ENTROPY * scale;
    var kl = 0.0;
    for (var k = 0u; k < 4u * ACTS; k++) { d_std[k] = 0.0; }
    let head = id.x * CHUNK;
    for (var n = head; n < min(head + CHUNK, 4u * ((s.count + 3u) / 4u)); n++) {
        for (var k = 0u; k < 4u * OUTS; k++) { d_out[k] = 0.0; }
        var g_value = 0.0;
        if n < s.count {
            let row = order[s.start + n] * ROW;
            for (var k = 0u; k < OUTS; k++) {
                let x = act[OUT_AT + n * OUTS + k];
                out[4u * k] = x.x; out[4u * k + 1u] = x.y; out[4u * k + 2u] = x.z; out[4u * k + 3u] = x.w;
            }
            for (var k = 0u; k < ACTS; k++) {
                let x = data[row + OBS + k];
                done[4u * k] = x.x; done[4u * k + 1u] = x.y; done[4u * k + 2u] = x.z; done[4u * k + 3u] = x.w;
            }
            let rest = data[row + OBS + ACTS]; // log-probability, advantage, return
            let log_ratio = log_prob() - rest.x;
            let ratio = exact_exp(log_ratio);
            kl += (ratio - 1.0 - log_ratio) * scale;
            let clipped = (ratio > 1.0 + CLIP && rest.y > 0.0) || (ratio < 1.0 - CLIP && rest.y < 0.0);
            slope(select(-rest.y * ratio * scale, 0.0, clipped), bonus);
            g_value = (act[VALUE_AT + n].x - rest.z) * scale;
        }
        for (var k = 0u; k < OUTS; k++) {
            back[OUT_AT + n * OUTS + k] = vec4f(d_out[4u * k], d_out[4u * k + 1u], d_out[4u * k + 2u], d_out[4u * k + 3u]);
        }
        back[VALUE_AT + n] = vec4f(g_value, 0.0, 0.0, 0.0);
    }
    let at = id.x * PARTS;
    for (var k = 0u; k < STDS; k++) {
        add(at + STD_AT + k, vec4f(d_std[4u * k], d_std[4u * k + 1u], d_std[4u * k + 2u], d_std[4u * k + 3u]));
    }
    add(at + PARTS - 1u, vec4f(kl, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(64)
fn main_reduce(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= PARTS { return; }
    var g = vec4f();
    for (var c = 0u; c < s.chunks; c++) { g += part[c * PARTS + id.x]; }
    sums[id.x] = g;
}

@compute @workgroup_size(8)
fn main_squares(@builtin(global_invocation_id) id: vec3u) {
    if id.x * 64u >= PARTS { return; }
    var t = 0.0;
    for (var i = id.x * 64u; i < min(id.x * 64u + 64u, PARTS - 1u); i++) { t += dot(sums[i], sums[i]); }
    sums[3u * PARTS + id.x] = vec4f(t, 0.0, 0.0, 0.0);
}

/// Learning rate and length of the step, from the KL divergence and the size of the gradient.
@compute @workgroup_size(1)
fn main_decide() {
    let kl = sums[PARTS - 1u].x;
    one[KL] = kl;
    if kl > 2.0 * TARGET_KL { one[RATE] = max(one[RATE] / 1.5, 1e-5); }
    else if kl < 0.5 * TARGET_KL { one[RATE] = min(one[RATE] * 1.5, 3e-3); }
    var t = 0.0;
    for (var i = 0u; i * 64u < PARTS; i++) { t += sums[3u * PARTS + i].x; }
    // Infinite or not a number: skip this minibatch. Compared as bits, since drivers may assume
    // that such numbers never occur.
    let good = (bitcast<u32>(t) & 0x7f800000u) != 0x7f800000u;
    one[GOOD] = f32(good);
    if !good { return; }
    one[STEPS] += 1.0;
    one[DECAY1] *= 0.9;
    one[DECAY2] *= 0.999;
    one[SCALE] = 1.0 / max(sqrt(t), 1.0);
    one[ALPHA] = one[RATE] * sqrt(1.0 - one[DECAY2]) / (1.0 - one[DECAY1]);
}

@compute @workgroup_size(64)
fn main_adam(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= PARTS - 1u || one[GOOD] == 0.0 { return; }
    let g = sums[i] * one[SCALE];
    let m = 0.9 * sums[PARTS + i] + 0.1 * g;
    let v = 0.999 * sums[2u * PARTS + i] + 0.001 * g * g;
    sums[PARTS + i] = m;
    sums[2u * PARTS + i] = v;
    var p = net[i] - one[ALPHA] * m / (sqrt(v) + 1e-8);
    if i >= STD_AT { p = clamp(p, vec4f(-3.0), vec4f(0.5)); }
    net[i] = p;
}
