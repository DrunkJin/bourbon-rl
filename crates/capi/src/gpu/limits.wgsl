// Single rows: one for each end of the range of a joint with limits, then one for each joint with
// dry friction. Only those that could act in this step are kept, packed at the front of the arrays:
// memory of a thread that is read by a running index is slow.
const ENDS = 2u * NLIMIT;
const ROWS = ENDS + NDRY;
var<private> nl: u32;
var<private> ylim: array<f32, ROWS * LWIDTH + LWIDTH>;
var<private> linv: array<f32, ROWS>;
var<private> lwant: array<f32, ROWS>;
/// Dry friction acts either way, up to this strength. 0 for the end of a range, which only pushes.
var<private> ldry: array<f32, ROWS>;
var<private> lneed: array<f32, ROWS>;
/// Joint of each row.
var<private> ljoint: array<u32, ROWS>;
/// Impulse, its value before the sweep, and the search direction.
var<private> llam: array<vec3f, ROWS>;

fn find_limits() -> bool {
    nl = 0u;
    velocities();
    for (var l = 0u; l < ROWS; l++) {
        let dry = l >= ENDS;
        let joint = select(l / 2u, l - NLIMIT, dry);
        let t = LIMITS + 4u * joint;
        let dof = ti[t + 2u];
        let sign = select(1.0, -1.0, !dry && (l & 1u) == 1u);
        let gap = sign * (q[ti[t + 3u]] - tf[LIMITF + l]);
        // Only rows that could act in this step.
        if !dry && gap + sign * v[dof] * DT >= 0.05 { continue; }
        let first = ti[t]; let len = ti[t + 1u];
        let at = nl * LWIDTH;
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
        linv[nl] = 1.0 / diag;
        lwant[nl] = select(goal(gap), 0.0, dry);
        ldry[nl] = select(0.0, tf[LIMITF + l], dry);
        // Dry friction does not hold back what moves a joint into its range.
        let need = select(apart(gap), -1e30, dry);
        lneed[nl] = need;
        pushed |= need > 0.0;
        ljoint[nl] = joint;
        llam[nl] = vec3f();
        nl += 1u;
    }
    return nl > 0u;
}
fn limit_speed(l: u32) -> f32 { return joint_speed(ljoint[l], limit_row(l * LWIDTH)); }
fn push_limit(l: u32, d: f32) { push_joint(ljoint[l], limit_row(l * LWIDTH), d); }
/// Returns the energy and the largest speed that this pass changed.
fn sweep_limits() -> vec2f {
    var out = vec2f();
    for (var l = 0u; l < nl; l++) {
        let old = llam[l].x; let inverse = linv[l]; let dry = ldry[l];
        let joint = ljoint[l]; let row = limit_row(l * LWIDTH);
        let next = clamp(old + (lwant[l] - joint_speed(joint, row)) * inverse, -dry, select(1e30, dry, dry > 0.0));
        llam[l] = vec3f(next, old, llam[l].z);
        let d = next - old;
        if d != 0.0 {
            push_joint(joint, row, d);
            out = vec2f(out.x + d * d / inverse, max(out.y, abs(d / inverse)));
        }
    }
    return out;
}
fn work_limits() {
    for (var l = 0u; l < nl; l++) {
        parts[ti[TREE + ti[LIMITS + 4u * ljoint[l] + 2u]]].x -= llam[l].x * lwant[l];
    }
}
fn find_hits_of_limits() {
    for (var l = 0u; l < nl; l++) {
        if llam[l].x != 0.0 { hit_tree[ti[TREE + ti[LIMITS + 4u * ljoint[l] + 2u]]] = true; }
    }
}
fn shrink_limits() {
    for (var l = 0u; l < nl; l++) { llam[l].x *= parts[ti[TREE + ti[LIMITS + 4u * ljoint[l] + 2u]]].x; }
}
/// The impulses of the step, for take_back_limits(): move_apart() needs their place.
var<private> lkept: array<f32, ROWS>;
fn keep_limits() { for (var l = 0u; l < nl; l++) { lkept[l] = llam[l].x; } }
/// What holds a joint answers a hit when it comes: see take_back(). `parts` has the time of that for each tree.
fn take_back_limits() {
    for (var l = 0u; l < nl; l++) {
        let late = parts[ti[TREE + ti[LIMITS + 4u * ljoint[l] + 2u]]].x;
        if late != 0.0 && lkept[l] != 0.0 { push_limit(l, -late * lkept[l]); }
    }
}
/// The same for move_apart(). First how fast each limit still has to open, and the largest such speed.
fn need_limits() -> f32 {
    var largest = 0.0;
    for (var l = 0u; l < nl; l++) {
        let need = lneed[l] - limit_speed(l);
        lneed[l] = need;
        largest = max(largest, need);
        llam[l] = vec3f();
    }
    return largest;
}
fn part_limits() -> vec2f {
    var out = vec2f();
    for (var l = 0u; l < nl; l++) {
        let old = llam[l].x; let inverse = linv[l];
        let next = max(old + (lneed[l] - limit_speed(l)) * inverse, 0.0);
        llam[l] = vec3f(next, old, llam[l].z);
        let d = next - old;
        if d != 0.0 {
            push_limit(l, d);
            out = vec2f(out.x + d * d / inverse, max(out.y, abs(d / inverse)));
        }
    }
    return out;
}
fn jump_limits(beta: f32, keep: f32, back: f32) {
    for (var l = 0u; l < nl; l++) {
        let x = llam[l];
        let jump = beta * x.z - back * (x.x - x.y);
        llam[l] = vec3f(x.x + jump, x.y, keep * (jump + x.x - x.y));
    }
}
