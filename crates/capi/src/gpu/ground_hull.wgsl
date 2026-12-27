// A hull on the height field, as Terrain::hull on the CPU.
fn ground_hull(g: u32) {
    let s = solid(g);
    let p = gp[g]; let r = matrix(gq[g]);
    var lo = p; var hi = p;
    spots = 0u;
    for (var k = 0u; k < s.nv; k++) {
        let c = p + r * corner(s, k);
        lo = min(lo, c); hi = max(hi, c);
        let h = surface(c.xy);
        let n = up(h);
        let gap = (c.z - h.x) * n.z;
        if gap < margin { add(c - n * (0.5 * gap), n, gap, k); }
    }
    keep();
    // Peaks that may touch a downward face between the corners.
    spots = 0u;
    let above = vec3f(r[0].z, r[1].z, r[2].z);
    let first = max(vec2i(ceil((lo.xy - vec2f(GX, GY)) / CELL)), vec2i());
    let last = min(vec2i(floor((hi.xy - vec2f(GX, GY)) / CELL)), vec2i(TX - 1, TY - 1));
    for (var j = first.y; j <= last.y; j++) {
        for (var i = first.x; i <= last.x; i++) {
            let at = node(i, j);
            if at.z < lo.z - margin { continue; }
            let x = (at - p) * r;
            var below = vec4f(0.0, 0.0, 1.0, -1e30); var inside = true;
            for (var f = 0u; f < s.nf; f++) {
                let n = plane(s, f);
                let gap = dot(n.xyz, x) - n.w;
                if dot(n.xyz, above) < -0.5 {
                    if gap > below.w { below = vec4f(n.xyz, gap); }
                } else if gap > 0.0 { inside = false; break; }
            }
            if inside && below.w > -1e29 && below.w < margin && ridge(i, j) {
                let n = -(r * below.xyz);
                peak(at + n * (0.5 * below.w), n, below.w, 64u + u32(j * TX + i));
            }
        }
    }
    keep();
}
