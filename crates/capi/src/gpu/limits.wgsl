// Single rows: one for each end of the range of a joint with limits, then one for each joint with
// dry friction.
const ENDS = 2u * NLIMIT;
const ROWS = ENDS + NDRY;
fn table_of(l: u32) -> u32 { return LIMITS + 4u * select(l / 2u, l - NLIMIT, l >= ENDS); }
var<private> ylim: array<f32, ROWS * LWIDTH>;
var<private> lsign: array<f32, ROWS>;
var<private> linv: array<f32, ROWS>;
var<private> lwant: array<f32, ROWS>;
var<private> llam: array<f32, ROWS>;
var<private> lbefore: array<f32, ROWS>;
var<private> lsearch: array<f32, ROWS>;
var<private> lneed: array<f32, ROWS>;

fn find_limits() -> bool {
    var found = false;
    velocities();
    for (var l = 0u; l < ROWS; l++) {
        let t = table_of(l);
        let first = ti[t]; let len = ti[t + 1u]; let dof = ti[t + 2u];
        let x = q[ti[t + 3u]];
        let dry = l >= ENDS;
        let sign = select(1.0, -1.0, !dry && (l & 1u) == 1u);
        let gap = sign * (x - tf[LIMITF + l]);
        lsign[l] = 0.0; llam[l] = 0.0; lsearch[l] = 0.0; lbefore[l] = 0.0;
        // Only rows that could act in this step.
        if !dry && gap + sign * v[dof] * DT >= 0.05 { continue; }
        found = true;
        lsign[l] = sign;
        let at = l * LWIDTH;
        for (var k = 0u; k + 1u < len; k++) { ylim[at + k] = 0.0; }
        ylim[at + len - 1u] = sign;
        var diag = 0.0;
        for (var k = len; k > 0u; k--) {
            let d = ti[first + k - 1u];
            let y = ylim[at + k - 1u];
            let row = ti[LROW + d];
            for (var i = 0u; i + 1u < k; i++) { ylim[at + i] -= low[row + i] * y; }
            let z = y * dinv[d];
            ylim[at + k - 1u] = z;
            diag += z * z;
        }
        linv[l] = 1.0 / diag;
        lwant[l] = select(goal(gap), 0.0, dry);
        // Dry friction does not hold back what moves a joint into its range.
        lneed[l] = select(apart(gap), -1e30, dry);
        pushed |= lneed[l] > 0.0;
    }
    return found;
}
fn limit_speed(l: u32) -> f32 {
    let t = table_of(l);
    let first = ti[t]; let len = ti[t + 1u]; let at = l * LWIDTH;
    var speed = 0.0;
    for (var k = 0u; k < len; k++) { speed += ylim[at + k] * w[ti[first + k]]; }
    return speed;
}
fn push_limit(l: u32, d: f32) {
    let t = table_of(l);
    let first = ti[t]; let len = ti[t + 1u]; let at = l * LWIDTH;
    for (var k = 0u; k < len; k++) { w[ti[first + k]] += ylim[at + k] * d; }
}
/// Returns the energy and the largest speed that this pass changed.
fn sweep_limits() -> vec2f {
    var out = vec2f();
    for (var l = 0u; l < ROWS; l++) {
        if lsign[l] == 0.0 { continue; }
        let speed = limit_speed(l);
        lbefore[l] = llam[l];
        let wanted = llam[l] + (lwant[l] - speed) * linv[l];
        // Limits only push; friction acts either way, up to its strength.
        var next = max(wanted, 0.0);
        if l >= ENDS { next = clamp(wanted, -tf[LIMITF + l], tf[LIMITF + l]); }
        let d = next - llam[l];
        llam[l] = next;
        if d != 0.0 {
            push_limit(l, d);
            out = vec2f(out.x + d * d / linv[l], max(out.y, abs(d / linv[l])));
        }
    }
    return out;
}
/// The same for move_apart(). First how fast each limit still has to open, and the largest such speed.
fn need_limits() -> f32 {
    var largest = 0.0;
    for (var l = 0u; l < ENDS; l++) {
        if lsign[l] == 0.0 { continue; }
        lneed[l] -= limit_speed(l);
        largest = max(largest, lneed[l]);
    }
    for (var l = 0u; l < ROWS; l++) { llam[l] = 0.0; lbefore[l] = 0.0; lsearch[l] = 0.0; }
    return largest;
}
fn part_limits() -> vec2f {
    var out = vec2f();
    for (var l = 0u; l < ENDS; l++) {
        if lsign[l] == 0.0 { continue; }
        lbefore[l] = llam[l];
        llam[l] = max(llam[l] + (lneed[l] - limit_speed(l)) * linv[l], 0.0);
        let d = llam[l] - lbefore[l];
        if d != 0.0 {
            push_limit(l, d);
            out = vec2f(out.x + d * d / linv[l], max(out.y, abs(d / linv[l])));
        }
    }
    return out;
}
fn jump_limits(beta: f32, keep: f32) {
    for (var l = 0u; l < ROWS; l++) {
        let jump = beta * lsearch[l];
        let step = llam[l] - lbefore[l];
        llam[l] += jump;
        lsearch[l] = keep * (jump + step);
    }
}
