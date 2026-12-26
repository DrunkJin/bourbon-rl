// The motion of chains of joints by itself, without forces: see `Tree::coast` of the physics crate. Only few steps need it.
var<private> begin: array<f32, NQ>;
var<private> origin: array<f32, NQ>;

/// How far the joints of a stage of coast() are from its start, as rates times time.
var<private> ahead: array<f32, NW>;

/// Follow that motion through the step: with a look at the middle, or with fourth order in more and more parts where the
/// energy does not stay. Expects dynamics(), and `v` as at the start. Afterwards `gone` holds how the velocities change by
/// that, and `arc` how much further it leads than they do at the end. Then comes dynamics(true).
fn coast() {
    origin = q;
    let first = v;
    var had = 0.0;
    let much = hurried || DT * DT * work > MUCH * energy;
    var way: array<f32, NW>; var change: array<f32, NW>; var start: array<f32, NW>;
    var good = false;
    // Zero parts stand for the look at the middle.
    var parts = 0u;
    // Without `break` and `continue`: see look_ahead().
    for (var trying = true; trying; ) {
        let dt = DT / f32(max(parts, 1u));
        let looks = select(4u * parts, 2u, parts == 0u);
        q = origin; v = first; begin = q; start = v;
        var on = true;
        for (var i = 0u; i <= looks && on; i++) {
            own_motion();
            if i == looks {
                good = abs(energy - had) <= CLOSE * DT * had;
            } else if parts == 0u && i == 0u {
                had = energy;
                move_on(0.5 * DT);
                for (var d = 0u; d < NV; d++) { v[d] = first[d] + 0.5 * DT * gone[d]; }
            } else if parts == 0u {
                way = v;
                move_on(DT);
                for (var d = 0u; d < NV; d++) { change[d] = DT * gone[d]; v[d] = first[d] + change[d]; }
                if !much { good = true; on = false; }
            } else {
                let stage = i & 3u;
                if stage == 0u { way = array<f32, NW>(); change = way; ahead = way; }
                let weight = select(1.0, 2.0, stage == 1u || stage == 2u) / 6.0;
                let next = select(0.5, 1.0, stage == 2u) * dt;
                straighten();
                for (var d = 0u; d < NV; d++) { way[d] += weight * v[d]; change[d] += weight * dt * gone[d]; ahead[d] = next * v[d]; }
                if stage < 3u {
                    move_on(next);
                    for (var d = 0u; d < NV; d++) { v[d] = start[d] + next * gone[d]; }
                } else {
                    v = way;
                    move_on(dt);
                    for (var d = 0u; d < NV; d++) { v[d] = start[d] + change[d]; }
                    begin = q; start = v;
                }
            }
        }
        if good || parts == 16u { trying = false; } else { parts = max(4u * parts, 1u); }
    }
    // What cannot be followed at all goes on with the velocities of its joints, scaled to the energy from before: in another
    // pose they have another one.
    if !good {
        q = origin; v = first; begin = q;
        move_on(DT);
        own_motion();
        let less = 1.0 - sqrt(had / energy);
        for (var d = 0u; d < NV; d++) { arc[d] = less * first[d]; gone[d] = -arc[d]; }
        q = origin;
        return;
    }
    if parts == 0u { arc = way; } else { went(); }
    for (var d = 0u; d < NV; d++) { gone[d] = v[d] - first[d]; arc[d] -= v[d]; }
    v = first;
    q = origin;
}

/// Steps that main_step left.
@compute @workgroup_size(64)
fn main_coast(@builtin(global_invocation_id) id: vec3u) {
    env = id.x;
    if env >= par.n { return; }
    let rest = outp[LEFT * par.n + env];
    if rest == 0.0 { return; }
    let left = u32(rest);
    load();
    recall_sums();
    struck = outp[STRUCK * par.n + env];
    flies = NFLOAT > 0u && rest != f32(left);
    for (var k = 0u; k < NFLOAT; k++) { flight[k] = vec3f(outp[(FLIGHTS + 3u * k) * par.n + env], outp[(FLIGHTS + 3u * k + 1u) * par.n + env], outp[(FLIGHTS + 3u * k + 2u) * par.n + env]); }
    if struck > 0.0 || flies { ease(); }
    for (var i = 0u; i < left; i++) {
        let before = v;
        if WATCHED { watch(); }
        dynamics(false);
        let coasting = hasty;
        if coasting {
            v = before;
            coast();
            dynamics(true);
        }
        if WATCHED { let any_fast = look_out(); unhit(); }
        advance(coasting);
        if struck > 0.0 || flies { ease(); } else if NFLOAT > 0u { settle_flight(); }
        if WATCHED { limit(); }
    }
    store();
    outputs();
    outp[LEFT * par.n + env] = 0.0;
}
