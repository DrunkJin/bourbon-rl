// Joint limits: single rows, one for each end of a joint's range.
const ROWS = 2u * NLIMIT;
var<private> ylim: array<f32, ROWS * LWIDTH>;
var<private> lsign: array<f32, ROWS>;
var<private> linv: array<f32, ROWS>;
var<private> lwant: array<f32, ROWS>;
var<private> llam: array<f32, ROWS>;
var<private> lbefore: array<f32, ROWS>;
var<private> lsearch: array<f32, ROWS>;

fn find_limits() -> bool {
    var found = false;
    velocities();
    for (var l = 0u; l < ROWS; l++) {
        let t = LIMITS + 4u * (l / 2u);
        let first = ti[t]; let len = ti[t + 1u]; let dof = ti[t + 2u];
        let x = q[ti[t + 3u]];
        let sign = select(1.0, -1.0, (l & 1u) == 1u);
        let gap = sign * (x - tf[LIMITF + l]);
        lsign[l] = 0.0; llam[l] = 0.0; lsearch[l] = 0.0; lbefore[l] = 0.0;
        // Only rows that could act in this step.
        if gap + sign * v[dof] * DT >= 0.05 { continue; }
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
        lwant[l] = goal(gap);
    }
    return found;
}
/// Returns the energy and the largest speed that this pass changed.
fn sweep_limits() -> vec2f {
    var out = vec2f();
    for (var l = 0u; l < ROWS; l++) {
        if lsign[l] == 0.0 { continue; }
        let t = LIMITS + 4u * (l / 2u);
        let first = ti[t]; let len = ti[t + 1u]; let at = l * LWIDTH;
        var speed = 0.0;
        for (var k = 0u; k < len; k++) { speed += ylim[at + k] * w[ti[first + k]]; }
        lbefore[l] = llam[l];
        let next = max(llam[l] + (lwant[l] - speed) * linv[l], 0.0);
        let d = next - llam[l];
        llam[l] = next;
        if d != 0.0 {
            for (var k = 0u; k < len; k++) { w[ti[first + k]] += ylim[at + k] * d; }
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
