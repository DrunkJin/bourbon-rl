// Contacts that could be, of which only a few are kept.
var<private> spots: u32;
var<private> spot: array<vec4f, SPOTS>;
var<private> spot_n: array<vec3f, SPOTS>;
var<private> spot_key: array<u32, SPOTS>;
var<private> away: array<f32, SPOTS>;

fn add(p: vec3f, n: vec3f, gap: f32, feature: u32) {
    if gap < between_them.w { between_them = vec4f(n * now_flip, gap); }
    if gap >= margin || spots >= SPOTS { return; }
    spot[spots] = vec4f(p, gap);
    spot_n[spots] = n;
    spot_key[spots] = feature;
    spots += 1u;
}
/// The deepest one and those far from each other, if there are too many. As in convex.rs.
fn keep() {
    if spots == 0u { return; }
    var chosen = 0u;
    var deepest = 1e30; var best = -1e30;
    for (var i = 0u; i < spots; i++) { deepest = min(deepest, spot[i].w); away[i] = 1e30; }
    let t = tangent(spot_n[0]);
    let o = spot[0].xyz;
    for (var i = 0u; i < spots; i++) {
        let x = dot(spot[i].xyz - o, t);
        if spot[i].w < deepest + 1e-6 && x > best + 1e-6 { chosen = i; best = x; }
    }
    let all = spots <= KEPT;
    for (var k = 0u; k < min(KEPT, spots); k++) {
        if all { chosen = k; }
        let s = spot[chosen];
        hit(s.xyz, spot_n[chosen], s.w, spot_key[chosen]);
        if all { continue; }
        var far = 0.0;
        for (var i = 0u; i < spots; i++) {
            let d = spot[i].xyz - s.xyz;
            away[i] = min(away[i], dot(d, d));
            // What is higher touches later.
            let high = 1.0 + (spot[i].w - deepest) / 3e-4;
            let worth = away[i] / (high * high);
            if worth > far * 1.000001 { far = worth; chosen = i; }
        }
    }
}
/// A node of the ground that may touch a face. The lowest ones stay if there are too many.
fn peak(p: vec3f, n: vec3f, gap: f32, feature: u32) {
    var at = spots;
    if spots < PEAKS { spots += 1u; } else {
        at = 0u;
        for (var i = 1u; i < PEAKS; i++) { if spot[i].w > spot[at].w { at = i; } }
        if gap >= spot[at].w { return; }
    }
    spot[at] = vec4f(p, gap);
    spot_n[at] = n;
    spot_key[at] = feature;
}
