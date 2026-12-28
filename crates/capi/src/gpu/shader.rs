//! Writes the compute shader of one model. Kinematics, mass matrix, and factorization are written
//! out joint by joint, so the graphics chip runs straight-line code without lookups.

use physics::*;
use std::fmt::Write;

/// Shader source, its tables, and the layout of its buffers.
pub struct Shader {
    pub source: String,
    pub ints: Vec<u32>,
    pub floats: Vec<f32>,
    /// Numbers per simulation in the state, and where the moving bases start in it.
    pub state: usize,
    pub outputs: usize,
    pub inputs: usize,
    pub contacts: usize,
    /// More contacts than this can never happen.
    pub possible: usize,
    /// Pairs of bodies whose contact is reported.
    pub touches: Vec<(usize, usize)>,
    /// Bodies that can be placed and moved.
    pub still: Vec<usize>,
    /// Does `main_step` stop where chains of joints turn fast? Then the last row of the outputs has the steps still to do,
    /// for `main_coast`.
    pub coasts: bool,
}

/// Parts that cost time in every step, so they are written only once they are used.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Extras {
    pub wrench: bool,
    pub bases: bool,
    /// Keep `PARTS` of the contacts in the state: the memory of a thread then has room for more contacts.
    pub roomy: bool,
    /// Write `main_coast`: it takes longer to build than all the rest, and most worlds never need it.
    pub coast: bool,
}

/// What the shader keeps of each contact and can keep elsewhere. `want` is the wanted velocity, then the inverse of what
/// the contact feels of its own impulse along the normal; `across` that inverse for both tangents, and what they feel of
/// the normal impulse; `search` the search direction, and the friction; `y` the rows of the solver.
const PARTS: [(&str, &str); 14] = [
    ("cpair", "u32"), ("ckey", "u32"), ("cp", "vec3f"), ("cn", "vec3f"), ("cgap", "f32"), ("late", "f32"), ("old_key", "u32"), ("old_lam", "vec3f"),
    ("need", "f32"), ("approach", "f32"), ("want", "vec4f"), ("across", "vec4f"), ("search", "vec4f"), ("y", "vec3f"),
];
/// How often a pair of fast bodies may be looked at on its way through a step.
const LOOKS: usize = 16;
/// Marks pairs with the height map there.
const HILLY: u32 = 1 << 26;
fn numbers(kind: &str) -> usize {
    match kind {
        "vec4f" => 4,
        "vec3f" => 3,
        _ => 1,
    }
}

fn f(x: f64) -> String {
    let x = x as f32;
    if x < 0.0 { format!("({x:?}f)") } else { format!("{x:?}f") }
}
fn v3s(v: V3) -> String {
    format!("vec3f({}, {}, {})", f(v.x), f(v.y), f(v.z))
}
fn quat(q: Quat) -> String {
    format!("vec4f({}, {}, {}, {})", f(q.v.x), f(q.v.y), f(q.v.z), f(q.w))
}
fn is_zero(v: V3) -> bool {
    v.dot(v) == 0.0
}

/// Moving coordinates from the root to each body.
fn chain(m: &Model, body: usize) -> Vec<usize> {
    let mut out = vec![];
    let mut d = m.body_last_dof[body];
    while let Some(i) = d {
        out.push(i);
        d = m.dof_parent[i];
    }
    out.reverse();
    out
}

fn kind(s: &Shape) -> u32 {
    match s {
        Shape::Plane => 0,
        Shape::Terrain => 1,
        Shape::Sphere { .. } => 2,
        Shape::Capsule { .. } => 3,
        Shape::Box { .. } => 4,
        Shape::Hull(_) => 5,
    }
}

/// Contacts of two flat sides that are kept, as on the CPU.
const KEPT: usize = physics::KEPT;
const PEAKS: usize = physics::PEAKS;

/// Most contacts one pair of shapes can have.
fn most_contacts(a: &Shape, b: &Shape) -> usize {
    match (kind(a).min(kind(b)), kind(a).max(kind(b))) {
        (0, 4) => 8,
        (0, 3) => 2,
        (1, 2) => 2,
        (1, 3) => 6,
        (1, 4) => 8 + KEPT,
        (3, 3) => 2,
        (3, 4) => 3,
        (4, 4) => 8,
        (1, 5) => 2 * KEPT,
        (3, 5) => 3,
        (0 | 4 | 5, 5) => KEPT,
        _ => 1,
    }
}

pub fn write(m: &Model, extras: Extras, contacts: Option<usize>) -> Result<Shader, String> {
    if m.integrator == Integrator::Rk4 {
        return Err("integrator \"rk4\" runs on the CPU only; use the default for the GPU".into());
    }
    if m.pairs.len() >= 4096 {
        return Err(format!("the GPU handles up to 4095 pairs of shapes, this world has {}", m.pairs.len()));
    }
    let (nb, nv) = (m.bodies.len(), m.nv);
    let still: Vec<usize> = (1..nb).filter(|&b| m.stands_still(b)).collect();
    let chains: Vec<Vec<usize>> = (0..nb).map(|b| chain(m, b)).collect();

    // Tables: chains of bodies, rows of the factor, pairs of shapes, joint limits.
    let mut ints: Vec<u32> = vec![0; 2 * nb];
    for (b, c) in chains.iter().enumerate() {
        (ints[2 * b], ints[2 * b + 1]) = (ints.len() as u32, c.len() as u32);
        ints.extend(c.iter().map(|d| *d as u32));
    }
    let depth = |d: usize| {
        let (mut n, mut p) = (0, m.dof_parent[d]);
        while let Some(i) = p {
            n += 1;
            p = m.dof_parent[i];
        }
        n
    };
    let lrow = ints.len();
    let mut nonzero = 0;
    let mut rows = vec![0; nv];
    for (d, row) in rows.iter_mut().enumerate() {
        *row = nonzero;
        ints.push(nonzero as u32);
        nonzero += depth(d);
    }
    // `sides` in the shader packs these numbers.
    if nb > 4096 || chains.iter().any(|c| c.len() > 255) {
        return Err("at most 4,096 bodies, with 255 coordinates between a body and the world".into());
    }
    let mut geoms: Vec<usize> = m.pairs.iter().flat_map(|p| [p.0, p.1]).collect();
    geoms.sort_unstable();
    geoms.dedup();
    let local = |g: usize| geoms.binary_search(&g).unwrap() as u32;
    let mut touches: Vec<(usize, usize)> = vec![];
    let mut kinds: Vec<(u32, u32)> = vec![];
    let pairs = ints.len();
    let mut floats: Vec<f32> = vec![];
    // Bodies on joints that a loose body, one of another robot, or something fixed may meet. They get flights as well, behind those of the loose bodies.
    let spin_of = |b: usize| m.spins.iter().position(|s| m.joints[s.joint].body == b);
    let jointed = |b: usize| !chains[b].is_empty() && spin_of(b).is_none();
    let mut links: Vec<usize> = m.pairs.iter().flat_map(|&(a, b)| [(a, b), (b, a)])
        .filter(|&(a, b)| jointed(m.geoms[a].body) && (spin_of(m.geoms[b].body).is_some() || m.robots_may_pass(a, b) || m.robot_bounces_off(b, a)))
        .map(|(a, _)| m.geoms[a].body)
        .collect();
    links.sort_unstable();
    links.dedup();
    // Which of these the shapes of a pair belong to, whether they are balls around the center of mass, and whether one is
    // the height map, if the pair is one for `look_ahead`: 0 for all others.
    let loose = |a: usize, b: usize| {
        let mut both = 0;
        if [a, b].iter().all(|g| spin_of(m.geoms[*g].body).is_none()) && !m.robots_may_pass(a, b)
            && !m.robot_bounces_off(a, b) && !m.robot_bounces_off(b, a) {
            return 0;
        }
        for (i, g) in [a, b].into_iter().enumerate() {
            let g = &m.geoms[g];
            match spin_of(g.body) {
                _ if matches!(g.shape, Shape::Terrain) => {
                    both |= HILLY;
                    continue;
                }
                Some(k) => both |= (k as u32 + 1) << (12 * i),
                None if jointed(g.body) => {
                    both |= ((m.spins.len() + links.binary_search(&g.body).unwrap()) as u32 + 1) << (12 * i);
                    continue;
                }
                None if g.body == WORLD || !extras.bases && m.stands_still(g.body) => {}
                None => return 0,
            }
            both |= (matches!(g.shape, Shape::Sphere { .. }) as u32) << (24 + i);
        }
        both
    };
    let (mut width, mut possible) = (1, 0);
    for (&(a, b), friction) in m.pairs.iter().zip(&m.pair_friction) {
        let (ga, gb) = (&m.geoms[a], &m.geoms[b]);
        let key = (kind(&ga.shape), kind(&gb.shape));
        let case = kinds.iter().position(|k| *k == key).unwrap_or_else(|| {
            kinds.push(key);
            kinds.len() - 1
        });
        let bodies = (ga.body, gb.body);
        let touch = touches.iter().position(|t| *t == bodies).unwrap_or_else(|| {
            touches.push(bodies);
            touches.len() - 1
        });
        let (ca, cb) = (&chains[ga.body], &chains[gb.body]);
        let shared = ca.iter().zip(cb).take_while(|(a, b)| a == b).count();
        width = width.max(ca.len() + cb.len());
        possible += most_contacts(&ga.shape, &gb.shape);
        ints.extend([
            local(a), local(b), ga.body as u32, gb.body as u32, shared as u32, case as u32, touch as u32, loose(a, b),
        ]);
        floats.extend([*friction as f32, ga.bounce.max(gb.bounce) as f32]);
    }
    // Not every shape touches every other one at once.
    let shapes = geoms.iter().filter(|g| m.geoms[**g].body != WORLD).count();
    let most = contacts.unwrap_or_else(|| possible.min(8 + 4 * shapes)).min(possible).max(1);
    let geom_at = floats.len();
    for g in &geoms {
        let s = &m.geoms[*g].shape;
        let size = match *s {
            Shape::Plane | Shape::Terrain => [0.0; 3],
            Shape::Sphere { r } => [r, 0.0, 0.0],
            Shape::Capsule { r, half } => [r, half, 0.0],
            Shape::Box { half } => [half.x, half.y, half.z],
            Shape::Hull(_) => [0.0; 3],
        };
        floats.extend(size.map(|x| x as f32));
        floats.push(s.bounding_radius().min(1e15) as f32);
    }
    // Hulls, and boxes that meet one: where the table of each shape starts.
    let hulls = ints.len();
    let is_hull = |g: usize| matches!(m.geoms[g].shape, Shape::Hull(_));
    let (mut corners, mut edges, mut spots) = (0, 0, 0);
    if geoms.iter().any(|g| is_hull(*g)) {
        ints.extend(geoms.iter().map(|_| 0));
        for (i, &g) in geoms.iter().enumerate() {
            let boxed;
            let h: &Hull = match &m.geoms[g].shape {
                Shape::Hull(h) => h,
                Shape::Box { half }
                    if m.pairs.iter().any(|p| (p.0 == g && is_hull(p.1)) || (p.1 == g && is_hull(p.0))) =>
                {
                    boxed = Hull::cuboid(*half);
                    &boxed
                }
                _ => continue,
            };
            let longest = (0..h.planes.len()).map(|f| h.face(f).len()).max().unwrap_or(0);
            corners = corners.max(h.points.len());
            edges = edges.max(h.edges.len());
            spots = spots.max(2 * longest).max(h.points.len());
            let head = ints.len();
            ints[hulls + i] = head as u32;
            let starts = head + 8;
            let loops = starts + h.starts.len();
            let sides = loops + h.corners.len();
            let points = floats.len();
            floats.extend(h.points.iter().flat_map(|p| p.array()).map(|x| x as f32));
            floats.push(h.inner as f32);
            let planes = floats.len();
            floats.extend(h.planes.iter().flat_map(|(n, d)| [n.x, n.y, n.z, *d]).map(|x| x as f32));
            ints.extend([h.points.len(), h.planes.len(), h.edges.len(), points, planes, starts, loops, sides].map(|x| x as u32));
            ints.extend(h.starts.iter().chain(&h.corners).map(|x| *x as u32));
            ints.extend(h.edges.iter().flat_map(|e| [e.a, e.b, e.left, e.right]).map(|x| x as u32));
        }
    }
    let limited: Vec<&Joint> =
        m.joints.iter().filter(|j| j.limit.is_some() && j.kind != JointKind::Free).collect();
    // Behind them the joints with dry friction, which share the table.
    let dry: Vec<&Joint> =
        m.joints.iter().filter(|j| j.friction > 0.0 && j.kind != JointKind::Free).collect();
    let limit_at = ints.len();
    let limit_f = floats.len();
    let mut limit_width = 1;
    for j in limited.iter().chain(&dry) {
        let len = depth(j.vadr) + 1;
        limit_width = limit_width.max(len);
        ints.extend([ints[2 * j.body], len as u32, j.vadr as u32, j.qadr as u32]);
    }
    for (lo, hi) in limited.iter().filter_map(|j| j.limit) {
        floats.extend([lo as f32, hi as f32]);
    }
    floats.extend(dry.iter().map(|j| (j.friction * m.dt) as f32));
    let trees = trees(m);
    let tree_at = ints.len();
    ints.extend(trees.iter().map(|t| *t as u32));
    let deepest = chains.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let (count_at, key_at) = (m.nq + nv, m.nq + nv + 1);
    let bases_at = key_at + 4 * most;
    let parts_at = bases_at + 13 * still.len();
    let y_size = most * width + deepest;
    let sizes = PARTS.iter().map(|(name, kind)| numbers(kind) * if *name == "y" { y_size } else { most });
    let state = parts_at + if extras.roomy { sizes.sum() } else { 0 };
    let nu = m.actuators.len();
    let wrench_at = nu;
    let move_at = nu + if extras.wrench { 6 * nb } else { 0 };
    let inputs = move_at + if extras.bases { 6 * still.len() } else { 0 };
    let struck_at = 13 * nb + 4 * touches.len() + 2 + m.nq + nv;
    let flight_at = struck_at + chained_trees(m).len().max(1);
    let afloat = floating(m).len();
    let left_at = flight_at + 3 * afloat;
    let outputs = left_at + 1;

    let two = m.pairs.iter().any(|p| [p.0, p.1].iter().all(|g| !chains[m.geoms[*g].body].is_empty()));
    let mut s = String::from("struct Par { n: u32, steps: u32, more: u32, unused: u32 }\n");
    for (i, (space, name, of)) in [
        ("uniform", "par", "Par"),
        ("storage, read_write", "state", "array<f32>"),
        ("storage, read", "inp", "array<f32>"),
        ("storage, read_write", "outp", "array<f32>"),
        ("storage, read", "ti", "array<u32>"),
        ("storage, read", "tf", "array<f32>"),
        ("storage, read", "ground", "array<f32>"),
    ].into_iter().enumerate() {
        writeln!(s, "@group(0) @binding({i}) var<{space}> {name}: {of};").unwrap();
    }
    let hills = (0..m.pairs.len()).any(|i| ints[pairs + 8 * i + 7] & HILLY != 0);
    writeln!(s, "const TWO_SIDED = {two};\nconst BOUNCY = {};\nconst HILLS = {hills};", bouncy(m)).unwrap();
    let g = m.gravity.norm();
    // No point of a body that has a flight is further from its center of mass.
    let span = m.spins.iter().map(|s| (m.joints[s.joint].body, s.com)).chain(links.iter().map(|&b| (b, m.bodies[b].com))).flat_map(|(body, com)| {
        m.geoms.iter().filter(move |g| g.body == body).map(move |g| (g.local.p - com).norm() + g.shape.bounding_radius())
    }).fold(0.0, f64::max);
    let looks = if (0..m.pairs.len()).any(|i| ints[pairs + 8 * i + 7] != 0) { LOOKS } else { 1 };
    for (name, x) in [
        ("DT", m.dt), ("ERP", 0.2), ("SLOP", 5e-4), ("MAX_PUSH", 1.0), ("BOUNCE_SPEED", 0.2), ("ROUND", 100.0), ("MARGIN", 0.01),
        ("TOUCH", 1e-3), ("SPAN", span), ("SLOW", physics::SLOW), ("HURRY", physics::HURRY), ("COAST", m.coast), ("CLOSE", physics::CLOSE), ("MUCH", physics::MUCH), ("PUSH_ERROR", physics::PUSH_ERROR), ("PUSH_LEAST", physics::PUSH_LEAST), ("PUSH_TURN", physics::PUSH_TURN), ("PUSH_SLIDE", physics::PUSH_SLIDE),
        ("TOLERANCE", TOLERANCE * (g * m.dt).max(1e-3)),
    ] {
        writeln!(s, "const {name} = {};", f(x)).unwrap();
    }
    for (name, x) in [
        ("NQ", m.nq), ("NV", nv), ("NW", nv.max(1)), ("NPAIRS", m.pairs.len()), ("MAXC", most), ("WIDTH", width),
        ("DEPTH", deepest), ("NBASE", 13 * still.len()), ("NTOUCH", touches.len()), ("CHAIN", 0),
        ("LROW", lrow), ("PAIRS", pairs), ("PAIRF", 0), ("GEOMS", geom_at), ("COUNT", count_at),
        ("KEYS", key_at), ("BASES", bases_at), ("LEFT", left_at), ("STRUCK", struck_at), ("FLIGHTS", flight_at), ("NFLOAT", afloat), ("NCHAIN", chained_trees(m).len().max(1)), ("ITERATIONS", m.solver_iterations.div_ceil(PASSES).max(1)), ("TOUCHES", 13 * nb), ("STACKED", STACKED),
        ("PUSH_ITERATIONS", m.solver_iterations.div_ceil(4 * PASSES).max(1)),
        ("NLIMIT", limited.len()), ("NDRY", dry.len()), ("LIMITS", limit_at), ("LIMITF", limit_f), ("LWIDTH", limit_width),
        ("TREE", tree_at), ("LOOKS", looks), ("CIRCLES", 1), ("NSPIN", m.spins.len()), ("NFLIGHT", m.spins.len() + links.len()), ("NTREE", trees.iter().max().map_or(1, |t| t + 1)),
    ] {
        writeln!(s, "const {name} = {x}u;").unwrap();
    }
    write!(
        s,
        "var<private> env: u32;\nvar<private> iterations: u32;\nvar<private> q: array<f32, {}>;\n\
         var<private> v: array<f32, NW>;\nvar<private> w: array<f32, NW>;\n\
         var<private> sa: array<vec3f, NW>;\nvar<private> sl: array<vec3f, NW>;\n\
         var<private> low: array<f32, {}>;\nvar<private> dinv: array<f32, NW>;\n\
         var<private> org: array<vec3f, {nb}>;\n\
         var<private> gp: array<vec3f, {}>;\nvar<private> gq: array<vec4f, {}>;\n\
         var<private> touch: array<vec4f, {}>;\n\
         var<private> gone: array<f32, NW>;\nvar<private> arc: array<f32, NW>;\nvar<private> energy: f32;\nvar<private> enough: f32;\nvar<private> work: f32;\nvar<private> hasty: bool;\nvar<private> hurried: bool;\nvar<private> limited: bool;\nvar<private> struck: array<f32, NCHAIN>;\nvar<private> credit: array<f32, NCHAIN>;\nvar<private> unspent: array<f32, NCHAIN>;\nvar<private> energy_of: array<f32, NCHAIN>;\nvar<private> hit_tree: array<bool, NTREE>;\n\
         var<private> gain: array<f32, NW>;\nvar<private> aside: array<f32, NW>;\nvar<private> shift: array<f32, {}>;\nvar<private> flights: array<Flight, {}>;\n\
         var<private> base: array<f32, {}>;\n",
        m.nq.max(1), nonzero.max(1), geoms.len().max(1), geoms.len().max(1), touches.len().max(1), if bouncy(m) { nv.max(1) } else { 1 }, (m.spins.len() + links.len()).max(1),
        (13 * still.len()).max(1),
    ).unwrap();
    writeln!(s, "var<private> flies: bool;\nvar<private> flight: array<vec3f, {0}>;\nvar<private> drift: array<vec3f, {0}>;\nvar<private> lag: array<vec3f, {0}>;", afloat.max(1)).unwrap();
    for i in m.shaky.iter().map(|s| s.joint) {
        writeln!(s, "var<private> held{i}: f32;\nvar<private> look{i}: f32;").unwrap();
    }
    let mut at = parts_at;
    for (name, kind) in PARTS {
        let size = if name == "y" { y_size } else { most };
        match (extras.roomy, kind) {
            (false, _) => writeln!(s, "var<private> {name}: array<{kind}, {size}>;\nfn {name}_of(i: u32) -> {kind} {{ return {name}[i]; }}\nfn set_{name}(i: u32, x: {kind}) {{ {name}[i] = x; }}"),
            (true, "vec3f" | "vec4f") => {
                let k = numbers(kind);
                let read = (0..k).map(|i| format!("state[at + {i}u * n]")).collect::<Vec<_>>().join(", ");
                let write = (0..k).map(|i| format!(" state[at + {i}u * n] = x[{i}];")).collect::<String>();
                let at = format!("let n = par.n; let at = ({at}u + {k}u * i) * n + env;");
                writeln!(s, "fn {name}_of(i: u32) -> {kind} {{ {at} return {kind}({read}); }}\nfn set_{name}(i: u32, x: {kind}) {{ {at}{write} }}")
            }
            (true, _) => writeln!(
                s,
                "fn {name}_of(i: u32) -> {kind} {{ return bitcast<{kind}>(state[({at}u + i) * par.n + env]); }}\n\
                 fn set_{name}(i: u32, x: {kind}) {{ state[({at}u + i) * par.n + env] = bitcast<f32>(x); }}"
            ),
        }
        .unwrap();
        at += numbers(kind) * size;
    }
    s.push_str(include_str!("step.wgsl"));
    if m.terrain.is_some() || corners > 0 {
        let spots = if m.terrain.is_some() { spots.max(PEAKS) } else { spots.max(1) };
        writeln!(s, "const SPOTS = {spots}u;\nconst KEPT = {KEPT}u;\nconst PEAKS = {}u;", PEAKS.min(spots)).unwrap();
        s.push_str(include_str!("keep.wgsl"));
    }
    if m.terrain.is_some() {
        let t = m.terrain.as_ref().unwrap();
        writeln!(
            s,
            "const CELL = {};\nconst GX = {};\nconst GY = {};\nconst TX = {};\nconst TY = {};",
            f(t.cell), f(t.origin.0), f(t.origin.1), t.nx, t.ny
        ).unwrap();
        s.push_str(include_str!("terrain.wgsl"));
    }
    if corners > 0 {
        writeln!(
            s,
            "const HULLS = {hulls}u;\nconst CORNERS = {corners}u;\nconst EDGES = {edges}u;"
        ).unwrap();
        s.push_str(include_str!("hull.wgsl"));
        if m.terrain.is_some() {
            s.push_str(include_str!("ground_hull.wgsl"));
        }
    }

    let w = Writer { m, extras, still: &still, rows: &rows, chains: &chains };
    // Load and store.
    s.push_str(
        "fn load() {\n    let n = par.n;\n    for (var k = 0u; k < NQ; k++) { q[k] = state[k * n + env]; }\n\
         \x20   for (var k = 0u; k < NV; k++) { v[k] = state[(NQ + k) * n + env]; }\n\
         \x20   nc = u32(state[COUNT * n + env]);\n\
         \x20   for (var c = 0u; c < nc; c++) {\n\
         \x20       let at = (KEYS + 4u * c) * n + env;\n\
         \x20       set_ckey(c, bitcast<u32>(state[at]));\n\
         \x20       lam[c] = vec3f(state[at + n], state[at + 2u * n], state[at + 3u * n]);\n    }\n\
         \x20   for (var k = 0u; k < NBASE; k++) { base[k] = state[(BASES + k) * n + env]; }\n}\n\
         fn store() {\n    let n = par.n;\n    for (var k = 0u; k < NQ; k++) { state[k * n + env] = q[k]; }\n\
         \x20   for (var k = 0u; k < NV; k++) { state[(NQ + k) * n + env] = v[k]; }\n\
         \x20   state[COUNT * n + env] = f32(nc);\n\
         \x20   for (var c = 0u; c < nc; c++) {\n\
         \x20       let at = (KEYS + 4u * c) * n + env;\n\
         \x20       state[at] = bitcast<f32>(ckey_of(c));\n\
         \x20       state[at + n] = lam[c].x; state[at + 2u * n] = lam[c].y; state[at + 3u * n] = lam[c].z;\n    }\n",
    );
    if extras.bases {
        s.push_str("    for (var k = 0u; k < NBASE; k++) { state[(BASES + k) * n + env] = base[k]; }\n");
    }
    s.push_str("}\n");
    w.own_motion(&mut s);
    w.watch(&mut s);
    w.dynamics(&mut s, &geoms, &links, wrench_at, move_at);
    w.finish(&mut s);
    w.outputs(&mut s, touches.len());
    w.drift(&mut s);
    let rows: Vec<&Joint> = limited.iter().chain(&dry).copied().collect();
    w.solver(&mut s, &rows, limit_width);
    collisions(&mut s, &kinds);
    s.push_str(if limited.is_empty() && dry.is_empty() { NO_LIMITS } else { include_str!("limits.wgsl") });
    let coasts = w.coasts();
    // Buffers and the terrain table may not be empty.
    ints.push(0);
    floats.push(0.0);
    Ok(Shader { source: s, ints, floats, state, outputs, inputs, contacts: most, possible: possible.max(1), touches, still, coasts })
}

/// Trees of several bodies on a free one: the tree, the first coordinate of that body, and the mass.
fn floating(m: &Model) -> Vec<(usize, usize, f64)> {
    m.joints.iter().filter(|j| j.kind == JointKind::Free && !m.spinning[j.body] && j.armature == 0.0).map(|j| {
        let t = m.tree_of(j.vadr);
        let mass = (1..m.bodies.len()).filter(|&b| m.body_last_dof[b].is_some_and(|d| m.tree_of(d) == t)).map(|b| m.bodies[b].mass).sum();
        (t, j.vadr, mass)
    }).collect()
}

/// Trees of bodies on joints, without loose bodies.
fn chained_trees(m: &Model) -> Vec<usize> {
    let mut trees: Vec<usize> = (0..m.nv).filter(|&d| !m.spinning[m.dof_body[d]]).map(|d| m.tree_of(d)).collect();
    trees.sort_unstable();
    trees.dedup();
    trees
}

/// Can anything bounce?
fn bouncy(m: &Model) -> bool {
    m.geoms.iter().any(|g| g.bounce > 0.0)
}

/// For each degree of freedom, the number of its tree: those of bodies that joints connect.
fn trees(m: &Model) -> Vec<usize> {
    let mut out: Vec<usize> = vec![];
    for d in 0..m.nv {
        out.push(m.dof_parent[d].map_or(out.iter().max().map_or(0, |t| t + 1), |p| out[p]));
    }
    out
}

/// All copies in a group wait for the slowest one, so each step does a fifth of the passes the CPU
/// may do: 10 by default, and up to 4 times as many where bodies lie on each other. The next steps continue where it stopped. Moving bodies apart gets a quarter of
/// them: few copies need it at a time, but all in the group wait.
const PASSES: usize = 5;
/// From this many loose bodies on, the solver looks up their coordinates. On an M1 that makes
/// disordered heaps of 8, 12, 20, and 32 boxes 1.4, 1.9, 2.8, and 3.4 times as fast. Where all copies look alike, it is
/// slower with few bodies: 0.81 times as fast with 4, 0.96 with 8, 1.09 with 20.
const LOOSE: usize = 8;
const STACKED: usize = 4;
/// Contacts are solved once a pass changes no contact speed by more than this part of what gravity
/// adds in a step. Single precision allows no more.
const TOLERANCE: f64 = 1e-3;

const NO_LIMITS: &str = "fn find_limits() -> bool { return false; }
fn sweep_limits() -> vec2f { return vec2f(); }
fn work_limits() {}
fn shrink_limits() {}
fn jump_limits(beta: f32, keep: f32, back: f32) {}
fn need_limits() -> f32 { return 0.0; }
fn part_limits() -> vec2f { return vec2f(); }
fn keep_limits() {}
fn take_back_limits() {}
fn find_hits_of_limits() {}
";

/// Pick the collision routine of a pair of shapes; the normal points from the first to the second.
fn collisions(s: &mut String, kinds: &[(u32, u32)]) {
    s.push_str("fn size(g: u32) -> vec3f { let i = GEOMS + 4u * g; return vec3f(tf[i], tf[i + 1u], tf[i + 2u]); }\n");
    s.push_str("fn along(g: u32) -> vec3f { return rot(gq[g], vec3f(0.0, 0.0, tf[GEOMS + 4u * g + 1u])); }\n");
    s.push_str("fn collide(kind: u32, first: u32, second: u32) {\n    switch kind {\n");
    for (i, &(a, b)) in kinds.iter().enumerate() {
        let flip = a > b;
        let (x, y) = if flip { ("second", "first") } else { ("first", "second") };
        let call = match (a.min(b), a.max(b)) {
            (0, 2) => "plane_point(gp[a], gq[a], gp[b], size(b).x, 0u);",
            (0, 3) => "let d = along(b); let r = size(b).x; plane_point(gp[a], gq[a], gp[b] - d, r, 0u); plane_point(gp[a], gq[a], gp[b] + d, r, 1u);",
            (0, 4) => "let h = size(b); for (var i = 0u; i < 8u; i++) { let c = select(-h, h, (vec3u(i) & vec3u(1u, 2u, 4u)) != vec3u()); plane_point(gp[a], gq[a], gp[b] + rot(gq[b], c), 0.0, i); }",
            (1, 2) => "ground_ball(gp[b], size(b).x, 0u);",
            (1, 3) => "let d = along(b); let r = size(b).x; ground_ball(gp[b] - d, r, 0u); ground_ball(gp[b] + d, r, 2u); ground_ball(gp[b], r, 4u);",
            (1, 4) => "ground_box(gp[b], gq[b], size(b));",
            (2, 2) => "points(gp[a], size(a).x, gp[b], size(b).x, 0u);",
            (2, 3) => "let d = along(b); points(gp[a], size(a).x, on_segment(gp[b] - d, gp[b] + d, gp[a]), size(b).x, 0u);",
            (2, 4) => "point_box(gp[a], size(a).x, gp[b], gq[b], size(b), 0u);",
            (3, 3) => "capsule_capsule(gp[a], along(a), size(a).x, gp[b], along(b), size(b).x);",
            (3, 4) => "capsule_box(gp[a], along(a), size(a).x, gp[b], gq[b], size(b));",
            (4, 4) => "box_box(gp[a], gq[a], size(a), gp[b], gq[b], size(b));",
            (0, 5) => "plane_hull(gp[a], gq[a], b);",
            (1, 5) => "ground_hull(b);",
            (2, 5) => "ball_hull(gp[a], size(a).x, b);",
            (3, 5) => "capsule_hull(gp[a], along(a), size(a).x, b);",
            (4 | 5, 5) => "hull_hull(a, b);",
            _ => "",
        };
        let sign = if flip { "now_flip = -1.0; " } else { "" };
        writeln!(s, "        case {i}u: {{ let a = {x}; let b = {y}; {sign}{call} }}").unwrap();
    }
    s.push_str("        default: {}\n    }\n}\n");
}

struct Writer<'a> {
    m: &'a Model,
    extras: Extras,
    still: &'a [usize],
    rows: &'a [usize],
    chains: &'a [Vec<usize>],
}

impl Writer<'_> {
    /// Poses and velocities of all bodies. Vectors are relative to where the root of each tree
    /// is now, which keeps numbers small far away from the world's origin. Without `glide` bases stand still where they are:
    /// that is the motion that joints see.
    fn kinematics(&self, s: &mut String, accelerate: bool, glide: bool) {
        let m = self.m;
        for b in 1..m.bodies.len() {
            let body = &m.bodies[b];
            let up = body.parent;
            let joints = &m.joints[m.body_joints[b].clone()];
            let free = joints.first().is_some_and(|j| j.kind == JointKind::Free);
            let moving = self.extras.bases && self.still.contains(&b);
            if up == WORLD {
                if free {
                    let a = joints[0].qadr;
                    writeln!(s, "    org[{b}] = vec3f(q[{a}], q[{}], q[{}]);", a + 1, a + 2).unwrap();
                    writeln!(s, "    var q{b} = vec4f(q[{}], q[{}], q[{}], q[{}]);", a + 4, a + 5, a + 6, a + 3).unwrap();
                } else if moving {
                    let a = 13 * self.still.iter().position(|x| *x == b).unwrap();
                    writeln!(s, "    org[{b}] = vec3f(base[{a}], base[{}], base[{}]);", a + 1, a + 2).unwrap();
                    writeln!(s, "    var q{b} = vec4f(base[{}], base[{}], base[{}], base[{}]);", a + 4, a + 5, a + 6, a + 3).unwrap();
                } else {
                    writeln!(s, "    org[{b}] = {};", v3s(body.local.p)).unwrap();
                    writeln!(s, "    var q{b} = {};", quat(body.local.q)).unwrap();
                }
                writeln!(s, "    var p{b} = vec3f();").unwrap();
                if moving && glide {
                    let a = 13 * self.still.iter().position(|x| *x == b).unwrap() + 7;
                    writeln!(s, "    var va{b} = vec3f(base[{}], base[{}], base[{}]);", a + 3, a + 4, a + 5).unwrap();
                    writeln!(s, "    var vl{b} = vec3f(base[{a}], base[{}], base[{}]);", a + 1, a + 2).unwrap();
                    if accelerate {
                        writeln!(s, "    var aa{b} = surge_a{b};\n    var al{b} = surge_l{b} + cross(vl{b}, va{b});").unwrap();
                    }
                } else {
                    writeln!(s, "    var va{b} = vec3f();\n    var vl{b} = vec3f();").unwrap();
                    if accelerate {
                        writeln!(s, "    var aa{b} = vec3f();\n    var al{b} = vec3f();").unwrap();
                    }
                }
            } else {
                writeln!(s, "    org[{b}] = org[{up}];").unwrap();
                let l = &body.local;
                let at = if is_zero(l.p) { format!("p{up}") } else { format!("p{up} + rot(q{up}, {})", v3s(l.p)) };
                writeln!(s, "    var p{b} = {at};").unwrap();
                let q = if is_zero(l.q.v) { format!("q{up}") } else { format!("qmul(q{up}, {})", quat(l.q)) };
                writeln!(s, "    var q{b} = {q};").unwrap();
                writeln!(s, "    var va{b} = va{up};\n    var vl{b} = vl{up};").unwrap();
                if accelerate {
                    writeln!(s, "    var aa{b} = aa{up};\n    var al{b} = al{up};").unwrap();
                }
            }
            for j in joints {
                let (qa, d) = (j.qadr, j.vadr);
                match j.kind {
                    JointKind::Free => {
                        for (k, e) in [V3::X, V3::Y, V3::Z].into_iter().enumerate() {
                            if accelerate {
                                writeln!(s, "    sa[{}] = vec3f(); sl[{}] = {};", d + k, d + k, v3s(e)).unwrap();
                                writeln!(s, "    sa[{}] = {}; sl[{}] = vec3f();", d + 3 + k, v3s(e), d + 3 + k).unwrap();
                            }
                        }
                        writeln!(s, "    va{b} = vec3f(v[{}], v[{}], v[{}]);", d + 3, d + 4, d + 5).unwrap();
                        writeln!(s, "    vl{b} = vec3f(v[{d}], v[{}], v[{}]);", d + 1, d + 2).unwrap();
                        if accelerate {
                            writeln!(s, "    al{b} += cross(vl{b}, va{b});").unwrap();
                        }
                    }
                    JointKind::Hinge => {
                        let off = !is_zero(j.anchor);
                        let anchor = if off { format!("p{b} + rot(q{b}, {})", v3s(j.anchor)) } else { format!("p{b}") };
                        writeln!(s, "    let c{d} = {anchor};").unwrap();
                        writeln!(s, "    let a{d} = rot(q{b}, {});", v3s(j.axis)).unwrap();
                        writeln!(s, "    q{b} = normalize(qmul(q{b}, turn({}, q[{qa}])));", v3s(j.axis)).unwrap();
                        if off {
                            writeln!(s, "    p{b} = c{d} - rot(q{b}, {});", v3s(j.anchor)).unwrap();
                        }
                        writeln!(s, "    let l{d} = cross(c{d}, a{d});").unwrap();
                        self.moved(s, b, d, accelerate);
                    }
                    JointKind::Slide => {
                        writeln!(s, "    let l{d} = rot(q{b}, {});\n    let a{d} = vec3f();", v3s(j.axis)).unwrap();
                        writeln!(s, "    p{b} += l{d} * q[{qa}];").unwrap();
                        self.moved(s, b, d, accelerate);
                    }
                }
            }
        }
    }

    /// Add the motion of joint coordinate `d`, whose axis is (a, l), to body `b`.
    fn moved(&self, s: &mut String, b: usize, d: usize, accelerate: bool) {
        if accelerate {
            writeln!(s, "    sa[{d}] = a{d}; sl[{d}] = l{d};").unwrap();
            writeln!(s, "    aa{b} += cross(va{b}, a{d}) * v[{d}];").unwrap();
            writeln!(s, "    al{b} += (cross(va{b}, l{d}) + cross(vl{b}, a{d})) * v[{d}];").unwrap();
        }
        writeln!(s, "    va{b} += a{d} * v[{d}];\n    vl{b} += l{d} * v[{d}];").unwrap();
    }

    /// Unconstrained new velocity as `w`, and what the contacts need: axes, factor, shape poses.
    fn dynamics(&self, s: &mut String, geoms: &[usize], links: &[usize], wrench_at: usize, move_at: usize) {
        let m = self.m;
        let (nb, dt) = (m.bodies.len(), m.dt);
        // `coasting`: what the motion of chains does to itself is already in `gone`.
        let riders = self.riders();
        let trees = self.watched();
        s.push_str("fn dynamics(coasting: bool) {\n");
        if self.extras.bases && self.coasts() {
            for i in 0..self.still.len() {
                for k in 0..6 {
                    writeln!(s, "    base_then[{}] = base[{}];", 6 * i + k, 13 * i + 7 + k).unwrap();
                }
            }
            for (n, t) in trees.iter().enumerate() {
                if let Some(i) = riders.iter().find(|&&b| m.tree_of(self.chains[b][0]) == *t).and_then(|&b| self.still.iter().position(|x| *x == m.root_of(b))) {
                    let moves = (0..6).map(|k| format!("base[{}] != 0.0 || inp[{}u * par.n + env] != 0.0", 13 * i + 7 + k, move_at + 6 * i + k)).collect::<Vec<_>>().join(" || ");
                    writeln!(s, "    carried[{n}] = {moves};").unwrap();
                }
            }
        }
        if self.extras.bases {
            for (i, b) in self.still.iter().enumerate() {
                for (k, name) in ["surge_l", "surge_a"].into_iter().enumerate() {
                    let at = |k2: usize| format!("inp[{}u * par.n + env]", move_at + 6 * i + 3 * k + k2);
                    let now = |k2: usize| 13 * i + 7 + 3 * k + k2;
                    writeln!(s, "    let {name}{b} = (vec3f({}, {}, {}) - vec3f(base[{}], base[{}], base[{}])) / DT;",
                        at(0), at(1), at(2), now(0), now(1), now(2)).unwrap();
                }
            }
        }
        if self.coasts() {
            s.push_str("    let own = select(1.0, 0.0, coasting); energy = 0.0; work = 0.0; credit = array<f32, NCHAIN>(); unspent = credit;\n");
        }
        self.kinematics(s, true, true);
        for (i, g) in geoms.iter().enumerate() {
            let g = &m.geoms[*g];
            if g.body == WORLD {
                writeln!(s, "    gp[{i}] = {}; gq[{i}] = {};", v3s(g.local.p), quat(g.local.q)).unwrap();
            } else {
                let b = g.body;
                writeln!(s, "    gp[{i}] = org[{b}] + p{b} + rot(q{b}, {}); gq[{i}] = qmul(q{b}, {});", v3s(g.local.p), quat(g.local.q)).unwrap();
            }
        }
        // The motion that joints see, and what its changes need.
        for &b in &riders {
            let up = m.bodies[b].parent;
            let of = |x: &str| if riders.contains(&up) { format!("{x}{up}") } else { "vec3f()".into() };
            writeln!(s, "    var ra{b} = {};\n    var rl{b} = {};\n    var ca{b} = {};\n    var cl{b} = {};", of("ra"), of("rl"), of("ca"), of("cl")).unwrap();
            for d in m.joints[m.body_joints[b].clone()].iter().map(|j| j.vadr) {
                writeln!(s, "    ca{b} += cross(ra{b}, a{d}) * v[{d}];\n    cl{b} += (cross(ra{b}, l{d}) + cross(rl{b}, a{d})) * v[{d}];").unwrap();
                writeln!(s, "    ra{b} += a{d} * v[{d}];\n    rl{b} += l{d} * v[{d}];").unwrap();
            }
        }
        // Inertia about the root, and the force each body needs for its motion.
        for b in 1..nb {
            if self.chains[b].is_empty() {
                continue;
            }
            let body = &m.bodies[b];
            let i = body.inertia.c;
            writeln!(s, "    let com{b} = p{b} + rot(q{b}, {});", v3s(body.com)).unwrap();
            writeln!(s, "    var h{b} = {} * com{b};\n    var m{b} = {};", f(body.mass), f(body.mass)).unwrap();
            let round = i[0].x == i[1].y && i[1].y == i[2].z && i[0].y == 0.0 && i[0].z == 0.0 && i[1].z == 0.0;
            if round {
                let x = f(i[0].x);
                writeln!(s, "    var i{b} = offset(m{b}, com{b}) + mat3x3f({x}, 0.0, 0.0, 0.0, {x}, 0.0, 0.0, 0.0, {x});").unwrap();
            } else {
                writeln!(s, "    let r{b} = matrix(q{b});").unwrap();
                writeln!(s, "    var i{b} = offset(m{b}, com{b}) + r{b} * mat3x3f({}, {}, {}) * transpose(r{b});", v3s(i[0]), v3s(i[1]), v3s(i[2])).unwrap();
            }
            // Free bodies turn by themselves in `drift`.
            let still = m.spinning[b];
            // Gravity joins for whole branches below: the work of the rest is needed by itself.
            if !still {
                writeln!(s, "    let na{b} = i{b} * va{b} + cross(h{b}, vl{b});").unwrap();
                writeln!(s, "    let nl{b} = m{b} * vl{b} + cross(va{b}, h{b});").unwrap();
                writeln!(s, "    var fa{b} = i{b} * aa{b} + cross(h{b}, al{b}) + cross(va{b}, na{b}) + cross(vl{b}, nl{b});").unwrap();
                writeln!(s, "    var fl{b} = m{b} * al{b} + cross(aa{b}, h{b}) + cross(va{b}, nl{b});").unwrap();
                if riders.contains(&b) {
                    writeln!(s, "    let ma{b} = i{b} * ra{b} + cross(h{b}, rl{b});\n    let ml{b} = m{b} * rl{b} + cross(ra{b}, h{b});").unwrap();
                    writeln!(s, "    var ga{b} = i{b} * ca{b} + cross(h{b}, cl{b}) + cross(ra{b}, ma{b}) + cross(rl{b}, ml{b});").unwrap();
                    writeln!(s, "    var gl{b} = m{b} * cl{b} + cross(ca{b}, h{b}) + cross(ra{b}, ml{b});").unwrap();
                    writeln!(s, "    energy += dot(ra{b}, ma{b}) + dot(rl{b}, ml{b});").unwrap();
                } else if self.coasts() {
                    writeln!(s, "    energy += dot(va{b}, na{b}) + dot(vl{b}, nl{b});").unwrap();
                }
            }
            if self.extras.wrench {
                let at = |k: usize| format!("inp[{}u * par.n + env]", wrench_at + 6 * b + k);
                writeln!(s, "    let xf{b} = vec3f({}, {}, {});", at(0), at(1), at(2)).unwrap();
                writeln!(s, "    var xa{b} = vec3f({}, {}, {}) + cross(com{b}, xf{b});\n    var xl{b} = xf{b};", at(3), at(4), at(5)).unwrap();
            }
        }
        // Children first: forces and inertias add up toward the root.
        for b in (1..nb).rev() {
            let up = m.bodies[b].parent;
            if up != WORLD && !self.chains[up].is_empty() {
                writeln!(s, "    fa{up} += fa{b}; fl{up} += fl{b}; h{up} += h{b}; m{up} += m{b}; i{up} += i{b};").unwrap();
                if riders.contains(&b) {
                    writeln!(s, "    ga{up} += ga{b}; gl{up} += gl{b};").unwrap();
                }
                if self.extras.wrench {
                    writeln!(s, "    xa{up} += xa{b}; xl{up} += xl{b};").unwrap();
                }
            }
        }
        let gravity = v3s(m.gravity);
        let mut after = String::new();
        for j in &m.joints {
            let still = m.spinning[j.body];
            for d in j.vadr..j.vadr + j.nv() {
                let b = m.dof_body[d];
                writeln!(s, "    let fn{d} = i{b} * sa[{d}] + cross(h{b}, sl[{d}]);\n    let ff{d} = m{b} * sl[{d}] + cross(sa[{d}], h{b});").unwrap();
                let mut k = Some(d);
                while let Some(i) = k {
                    writeln!(s, "    var m{d}_{i} = dot(sa[{i}], fn{d}) + dot(sl[{i}], ff{d});").unwrap();
                    k = m.dof_parent[i];
                }
                let damp = dt * j.damping;
                writeln!(s, "    m{d}_{d} += {};", f(j.armature + damp)).unwrap();
                let rides = riders.contains(&b);
                if rides {
                    // What the motion of the base does to it counts as a force.
                    writeln!(s, "    var o{d} = -(dot(sa[{d}], ga{b}) + dot(sl[{d}], gl{b}));").unwrap();
                    writeln!(s, "    let carry{d} = -(dot(sa[{d}], fa{b} - ga{b}) + dot(sl[{d}], fl{b} - gl{b}));").unwrap();
                } else if !still {
                    writeln!(s, "    var o{d} = -(dot(sa[{d}], fa{b}) + dot(sl[{d}], fl{b}));").unwrap();
                }
                let own = if still { "" } else if rides { "own * o{d} + carry{d} + " } else if self.coasts() { "own * o{d} + " } else { "o{d} + " }.replace("{d}", &d.to_string());
                write!(s, "    var x{d} = DT * ({own}dot(sa[{d}], cross(h{b}, {gravity})) + dot(sl[{d}], m{b} * {gravity})").unwrap();
                if self.extras.wrench {
                    write!(s, " + dot(sa[{d}], xa{b}) + dot(sl[{d}], xl{b})").unwrap();
                }
                s.push(')');
                if self.watches(d) {
                    let push = if self.extras.wrench { format!("dot(sa[{d}], xa{b}) + dot(sl[{d}], xl{b})") } else { "0.0".into() };
                    after.push_str(&format!("    thrust[{d}] = {push};\n    weight[{d}] = dot(sa[{d}], cross(h{b}, {gravity})) + dot(sl[{d}], m{b} * {gravity});\n"));
                }
                if damp != 0.0 {
                    write!(s, " - {} * v[{d}]", f(damp)).unwrap();
                }
                if j.kind != JointKind::Free && j.stiffness != 0.0 {
                    write!(s, " - {} * (q[{}] - {})", f(dt * j.stiffness), j.qadr, f(j.rest)).unwrap();
                }
                s.push_str(";\n");
            }
        }
        s.push_str(&after);
        if self.coasts() {
            for (n, (_, d, _)) in floating(m).iter().enumerate() {
                writeln!(s, "    lag[{n}] = vec3f(o{d}, o{}, o{});", d + 1, d + 2).unwrap();
            }
        }
        for (i, a) in m.actuators.iter().enumerate() {
            let j = &m.joints[a.joint];
            let ctrl = format!("inp[{i}u * par.n + env]");
            let force = match a.drive {
                Drive::Force { gear } => format!("{} * {ctrl}", f(gear)),
                Drive::Position { kp } => format!("{} * ({ctrl} - q[{}])", f(kp), j.qadr),
            };
            let (most, d) = (f(a.max_force.min(1e30)), j.vadr);
            if self.watches(d) && matches!(a.drive, Drive::Force { .. }) {
                writeln!(s, "    thrust[{d}] += clamp({force}, -{most}, {most});").unwrap();
            }
            let force = if a.damping > 0.0 { format!("{force} - {} * v[{d}]", f(a.damping)) } else { force };
            writeln!(s, "    x{d} += DT * clamp({force}, -{most}, {most});").unwrap();
        }
        self.hold(s);
        // M = L' D L, and x = L^-T tau on the way.
        (0..m.nv).for_each(|k| self.remember(s, k));
        for k in (0..m.nv).rev() {
            self.keep_positive(s, k);
            writeln!(s, "    let inv{k} = 1.0 / m{k}_{k};").unwrap();
            let up: Vec<usize> = std::iter::successors(m.dof_parent[k], |i| m.dof_parent[*i]).collect();
            for (n, i) in up.iter().enumerate() {
                writeln!(s, "    let e{k}_{i} = m{k}_{i} * inv{k};").unwrap();
                for j in &up[n..] {
                    writeln!(s, "    m{i}_{j} -= e{k}_{i} * m{k}_{j};").unwrap();
                }
                writeln!(s, "    x{i} -= e{k}_{i} * x{k};").unwrap();
                if self.coasts() && !m.spinning[m.dof_body[k]] {
                    writeln!(s, "    o{i} -= e{k}_{i} * o{k};").unwrap();
                }
                writeln!(s, "    low[{}] = e{k}_{i};", self.rows[k] + up.len() - 1 - n).unwrap();
            }
            writeln!(s, "    let di{k} = sqrt(inv{k});\n    dinv[{k}] = di{k};").unwrap();
            let coasts = self.coasts() && !m.spinning[m.dof_body[k]];
            if coasts {
                writeln!(s, "    work += o{k} * o{k} * inv{k};").unwrap();
            }
            // How the solver sees velocities.
            let seen = |of: &str| {
                let more: String = up.iter().map(|i| format!(" + e{k}_{i} * {of}[{i}]")).collect();
                format!("({of}[{k}]{more}) * m{k}_{k} * di{k}")
            };
            writeln!(s, "    let g{k} = x{k} * di{k}{};", if coasts && self.extras.coast { format!(" + select(0.0, {}, coasting)", seen("gone")) } else { String::new() }).unwrap();
            if bouncy(m) {
                writeln!(s, "    gain[{k}] = g{k};").unwrap();
            }
            writeln!(s, "    w[{k}] = g{k} + {};", seen("v")).unwrap();
            if coasts && self.extras.coast {
                // What the motion by itself changes is no change of the energy.
                writeln!(s, "    if coasting {{ let own{k} = {}; credit[{}] += own{k} * (own{k} - 2.0 * w[{k}]); }}", seen("gone"), self.chain_tree(k)).unwrap();
                if !m.spinning[m.dof_body[k]] {
                    writeln!(s, "    if coasting {{ let still{k} = {} - w[{k}]; unspent[{}] += still{k} * still{k}; }}", seen("gone"), self.chain_tree(k)).unwrap();
                }
            }
        }
        if self.coasts() {
            self.hasty(s);
        }
        // A base that starts or stops does so at once, not as forces do it that act through the step.
        if bouncy(m) && self.extras.bases {
            for (i, b) in self.still.iter().enumerate() {
                let dofs: Vec<usize> = (0..m.nv).filter(|&d| m.root_of(m.dof_body[d]) == *b).collect();
                if dofs.is_empty() {
                    continue;
                }
                let turns = (0..6).map(|k| format!("base[{}] != inp[{}u * par.n + env]", 13 * i + 7 + k, move_at + 6 * i + k)).collect::<Vec<_>>().join(" || ");
                writeln!(s, "    if {turns} {{").unwrap();
                dofs.iter().for_each(|d| writeln!(s, "        gain[{d}] = 0.0;").unwrap());
                s.push_str("    }\n");
            }
        }
        // Free bodies turn by themselves. Contacts start from the velocities that they have in the end.
        for (n, spin) in m.spins.iter().enumerate() {
            let j = &m.joints[spin.joint];
            let (a, d) = (j.qadr, j.vadr);
            for k in d..d + 6 {
                self.velocity(s, k);
            }
            writeln!(s, "    fly({n}u, {a}u, {d}u, {}, {}, {});", quat(spin.axes), v3s(spin.rates), v3s(spin.com)).unwrap();
            for k in d..d + 6 {
                let sum: String = (d..k).rev().map(|i| format!(" + e{k}_{i} * v[{i}]")).collect();
                if bouncy(self.m) {
                    writeln!(s, "    shift[{k}] = w[{k}];").unwrap();
                }
                writeln!(s, "    w[{k}] = (v[{k}]{sum}) * m{k}_{k} * di{k};").unwrap();
                if bouncy(self.m) {
                    writeln!(s, "    shift[{k}] -= w[{k}];").unwrap();
                }
            }
        }
        // How the bodies on joints go on that loose ones may meet.
        let mut dofs: Vec<usize> = links.iter().flat_map(|&b| self.chains[b].iter().copied()).collect();
        dofs.sort_unstable();
        dofs.dedup();
        for &d in &dofs {
            self.velocity(s, d);
        }
        for (n, &b) in links.iter().enumerate() {
            let sum = |axis: &str| self.chains[b].iter().map(|d| format!("{axis}[{d}] * v{d}")).collect::<Vec<_>>().join(" + ");
            let (mut ta, mut tl) = (sum("sa"), sum("sl"));
            if let Some(i) = self.still.iter().position(|x| self.extras.bases && *x == m.root_of(b)) {
                // The new velocity of its base.
                let at = |k: usize| format!("inp[{}u * par.n + env]", move_at + 6 * i + k);
                ta = format!("{ta} + vec3f({}, {}, {})", at(3), at(4), at(5));
                tl = format!("{tl} + vec3f({}, {}, {})", at(0), at(1), at(2));
            }
            writeln!(s, "    let ta{b} = {ta};\n    let tl{b} = {tl} + cross(ta{b}, com{b});").unwrap();
            writeln!(s, "    flights[{}] = Flight(org[{b}] + com{b} + DT * tl{b}, vec4f(), tl{b}, ta{b}, vec3f(), vec4f(), vec3f(), vec3f());", m.spins.len() + n).unwrap();
        }
        if self.extras.bases {
            for i in 0..self.still.len() {
                for k in 0..6 {
                    writeln!(s, "    base[{}] = inp[{}u * par.n + env];", 13 * i + 7 + k, move_at + 6 * i + k).unwrap();
                }
            }
        }
        s.push_str("}\n");
    }

    /// Pivots of the mass matrix become differences of large numbers where a slide carries a light link far away, some 100 m.
    /// In single precision that can leave nothing, or less. So `keep_positive` puts a small part of what was there first in
    /// place of what is only rounding. Only coordinates that carry others change at all.
    fn remember(&self, s: &mut String, k: usize) {
        if self.m.dof_parent.contains(&Some(k)) {
            writeln!(s, "    let big{k} = m{k}_{k};").unwrap();
        }
    }

    fn keep_positive(&self, s: &mut String, k: usize) {
        if self.m.dof_parent.contains(&Some(k)) {
            writeln!(s, "    if !(m{k}_{k} > 1e-7 * big{k}) {{ m{k}_{k} = 1e-5 * big{k}; }}").unwrap();
        }
    }

    /// Is there anything whose own motion may need a closer look? See `Tree::coast` of the physics crate.
    fn coasts(&self) -> bool {
        self.m.chained
    }

    /// The place of the tree of this coordinate among `chained_trees`.
    fn chain_tree(&self, d: usize) -> usize {
        chained_trees(self.m).binary_search(&self.m.tree_of(d)).unwrap()
    }

    /// Bodies on joints that hang on a base that may move, parents first.
    fn riders(&self) -> Vec<usize> {
        let hangs = |b: &usize| self.coasts() && self.extras.bases && !self.chains[*b].is_empty() && self.still.contains(&self.m.root_of(*b));
        (1..self.m.bodies.len()).filter(hangs).collect()
    }

    /// Trees with springs or servos that may be too stiff: `Tree::limit` of the physics crate looks after their energy.
    fn watched(&self) -> Vec<usize> {
        let mut trees: Vec<usize> = self.m.shaky.iter().filter(|k| k.pull > 0.0 && self.coasts()).map(|k| k.tree).collect();
        trees.sort();
        trees.dedup();
        trees
    }

    /// Whether main_coast looks after the energy of the tree of this coordinate.
    fn watches(&self, d: usize) -> bool {
        self.extras.coast && self.watched().contains(&self.m.tree_of(d))
    }

    /// Chains with stiff springs gain no energy but by the work of forces and impulses: see `Tree::limit`.
    fn watch(&self, s: &mut String) {
        let (m, trees) = (self.m, self.watched());
        let n = trees.len();
        writeln!(s, "const WATCHED = {0};\nvar<private> wary: array<bool, {1}>;\nvar<private> soon: array<bool, {1}>;\nvar<private> carried: array<bool, {1}>;", n > 0, n.max(1)).unwrap();
        if n == 0 {
            s.push_str("fn look_out() -> bool { return false; }\nfn watch() {}\nfn unhit() {}\nfn limit() {}\n");
            return;
        }
        let of = |d: usize| trees.iter().position(|&t| t == m.tree_of(d));
        // Whether any of these trees is fast, or gets fast in this step without impulses. Comes after dynamics().
        writeln!(s, "fn fast_now() -> array<bool, {n}> {{\n    var fast: array<bool, {n}>;").unwrap();
        let sprung = m.shaky.iter().filter(|k| k.pull > 0.0).map(|k| m.joints[k.joint].vadr);
        for d in m.turning.iter().copied().chain(sprung) {
            if let Some(t) = of(d) {
                writeln!(s, "    fast[{t}] = fast[{t}] || (abs(v[{d}]) * DT > SLOW);").unwrap();
            }
        }
        writeln!(s, "    return fast;\n}}\nfn look_out() -> bool {{\n    wary = fast_now();\n    let now = v;\n    velocities();\n    soon = fast_now();\n    v = now;\n    var any_fast = false;").unwrap();
        if self.extras.bases {
            // The motion of a base does work on what hangs on it, which nothing here counts.
            writeln!(s, "    for (var t = 0u; t < {n}u; t++) {{ wary[t] = wary[t] && !carried[t]; soon[t] = soon[t] && !carried[t]; }}").unwrap();
        }
        s.push_str("    for (var t = 0u; t < ");
        writeln!(s, "{n}u; t++) {{ any_fast = any_fast || wary[t] || soon[t]; }}\n    return any_fast;\n}}").unwrap();
        if !self.extras.coast {
            return;
        }
        writeln!(s, "var<private> thrust: array<f32, NW>;\nvar<private> weight: array<f32, NW>;\nvar<private> lean: array<f32, NW>;\n").unwrap();
        writeln!(s, "var<private> drawn: array<f32, NW>;\nvar<private> budget: array<f32, {n}>;").unwrap();
        s.push_str("var<private> drew: array<f32, NW>;\nvar<private> q_then: array<f32, NQ>;\nvar<private> v_then: array<f32, NW>;\nvar<private> v_free: array<f32, NW>;\nvar<private> w_free: array<f32, NW>;\n");
        // The same for springs and servos alone.
        writeln!(s, "fn springs() -> array<f32, {n}> {{\n    var sum: array<f32, {n}>;").unwrap();
        for k in &m.shaky {
            let j = &m.joints[k.joint];
            let (Some(t), d) = (of(j.vadr), j.vadr) else { continue };
            writeln!(s, "    let x{d} = q[{}] - {};\n    drawn[{d}] = {} * x{d};\n    sum[{t}] += {} * x{d} * x{d};", j.qadr, f(j.rest), f(j.stiffness), f(j.stiffness)).unwrap();
        }
        for (i, a) in m.actuators.iter().enumerate() {
            let j = &m.joints[a.joint];
            if let (Drive::Position { kp }, Some(t)) = (a.drive, of(j.vadr)) {
                if kp > 0.0 {
                    let reach = f((a.max_force / kp).min(1e30));
                    writeln!(s, "    let far{i} = q[{}] - inp[{i}u * par.n + env];\n    let near{i} = clamp(far{i}, -{reach}, {reach});", j.qadr).unwrap();
                    writeln!(s, "    sum[{t}] += {0} * near{i} * (2.0 * far{i} - near{i});\n    drawn[{1}] += {0} * near{i};", f(kp), j.vadr).unwrap();
                }
            }
        }
        s.push_str("    return sum;\n}\n");
        // Looks at what `hold` found in this step.
        s.push_str("fn draw(at: array<f32, NW>) -> array<f32, NW> {\n    var slack: array<f32, NW>;\n");
        let springs: Vec<(usize, usize, usize)> = m.shaky.iter().filter_map(|k| {
            let d = m.joints[k.joint].vadr;
            of(d).map(|t| (k.joint, d, t))
        }).collect();
        springs.iter().for_each(|(j, d, _)| writeln!(s, "    slack[{d}] = DT * (1.0 - look{j}) * at[{d}];").unwrap());
        s.push_str("    return slack;\n}\n");
        s.push_str("fn watch() {\n    let e = measure(false);\n    drew = drawn;\n    q_then = q;\n    v_then = v;\n");
        (0..n).for_each(|t| writeln!(s, "    budget[{t}] = e.kinetic[{t}] + e.stored[{t}];").unwrap());
        // Velocities without impulses.
        s.push_str("}\nfn unhit() {\n    let now = v;\n    velocities();\n    v_free = v;\n    v = now;\n    w_free = w;\n    lean_on();\n}\n");
        self.rods(s, &trees);
        // How far a spring looks ahead at what leans on it.
        let ahead = |d: usize| springs.iter().find(|x| x.1 == d).map_or(String::new(), |x| format!(" + DT * look{} * lean[{d}]", x.0));
        // What a tree has, what `part` has of it, and half of what the latter changes in a step.
        writeln!(s, "var<private> cross_of: array<f32, {n}>;\nvar<private> over_of: array<f32, {n}>;\nvar<private> left_of: array<f32, {n}>;\nvar<private> half_of: array<f32, {n}>;").unwrap();
        s.push_str("fn weigh(level: u32) {\n    let e = measure(level > 0u);\n    let pull = draw(drawn);\n    rods();\n");
        self.about_centers(s, &trees);
        for t in 0..n {
            writeln!(s, "    cross_of[{t}] = -DT * e.falls[{t}]; half_of[{t}] = 0.0;").unwrap();
        }
        for d in 0..m.nv {
            if let Some(t) = of(d) {
                writeln!(s, "    {{ let g = pull[{d}] - DT * thrust[{d}]{};", ahead(d)).unwrap();
                writeln!(s, "    cross_of[{t}] += g * v[{d}]; half_of[{t}] += 0.5 * (g - DT * weight[{d}]) * part[{d}]; }}").unwrap();
            }
        }
        for t in 0..n {
            writeln!(s, "    left_of[{t}] = budget[{t}] - e.stored[{t}] - (e.kinetic[{t}] - own_of[{t}]) + (cross_of[{t}] - 2.0 * half_of[{t}]);\n    over_of[{t}] = e.kinetic[{t}] + e.stored[{t}] - cross_of[{t}] - budget[{t}];").unwrap();
        }
        // What springs hold, less the weights that lean on them.
        writeln!(s, "}}\nfn loaded() -> array<f32, {n}> {{\n    var sum = springs();").unwrap();
        for k in m.shaky.iter().filter(|k| k.pull > 0.0) {
            let j = &m.joints[k.joint];
            if let Some(t) = of(j.vadr) {
                writeln!(s, "    sum[{t}] -= 2.0 * weight[{}] * q[{}];", j.vadr, j.qadr).unwrap();
            }
        }
        s.push_str("    return sum;\n}\n");
        s.push_str("fn limit() {\n    let first = draw(drew);\n    let fast = fast_now();\n");
        // What moved bodies out of each other may load springs.
        s.push_str("    if pushed {\n        let at = q;\n        let now = springs();\n");
        springs.iter().for_each(|(j, d, _)| writeln!(s, "        q[{}] -= DT * aside[{d}];", m.joints[*j].qadr).unwrap());
        writeln!(s, "        var gain = springs();\n        for (var t = 0u; t < {n}u; t++) {{ gain[t] = now[t] - gain[t]; }}\n        q = at;").unwrap();
        for d in 0..m.nv {
            if let Some(t) = of(d) {
                writeln!(s, "        gain[{t}] -= 2.0 * DT * weight[{d}] * aside[{d}];").unwrap();
            }
        }
        writeln!(s, "        for (var t = 0u; t < {n}u; t++) {{ budget[t] += max(gain[t], 0.0); }}\n    }}").unwrap();
        (0..n).for_each(|t| writeln!(s, "    wary[{t}] = wary[{t}] || (soon[{t}] && fast[{t}]);").unwrap());
        for d in 0..m.nv {
            if let Some(t) = of(d) {
                writeln!(s, "    {{ let hit = (w[{d}] - w_free[{d}]) * (w[{d}] + w_free[{d}]);").unwrap();
                writeln!(s, "    let pulls = first[{d}] - DT * (thrust[{d}] + weight[{d}]){};", ahead(d)).unwrap();
                writeln!(s, "    budget[{t}] += hit + pulls * (v[{d}] - v_free[{d}] - v_then[{d}]) + 2.0 * DT * thrust[{d}] * v[{d}]; }}").unwrap();
            }
        }
        let each = |s: &mut String, of: &str| (0..n).for_each(|t| s.push_str(&of.replace("[t]", &format!("[{t}]"))));
        s.push_str("    weigh(0u);\n    var over = false;\n");
        each(s, "    wary[t] = wary[t] && over_of[t] > 0.0;\n    over = over || wary[t];\n");
        s.push_str("    if !over { return; }\n");
        // Other velocities cannot take back what is in the springs by now. Along the way from the old pose their energy is convex.
        s.push_str("    let q_now = q;\n");
        let to_then = |s: &mut String, by: &dyn Fn(usize) -> String| {
            for k in m.shaky.iter().filter(|k| k.pull > 0.0) {
                if let Some(t) = trees.iter().position(|&t| t == k.tree) {
                    writeln!(s, "    q[{0}] += {1} * (q_then[{0}] - q[{0}]);", m.joints[k.joint].qadr, by(t)).unwrap();
                }
            }
        };
        to_then(s, &|_| "1.0".into());
        writeln!(s, "    let old = loaded();\n    q = q_now;\n    for (var again = 0u; again < 3u; again++) {{\n    let now = loaded();\n    var back: array<f32, {n}>;\n    var moved = false;").unwrap();
        each(s, "    {\n        let over = -left_of[t] - half_of[t] * half_of[t] / max(own_of[t], 1e-30);\n        let gain = now[t] - old[t];\n\
                        if wary[t] && over > 1e-6 * abs(budget[t]) && gain > 0.0 {\n            let x = select(min(over / gain, 1.0), 1.0, again == 2u);\n\
                            back[t] = x * (1.0 + (1.0 - x) * own_of[t] / (gain + own_of[t]));\n            moved = true;\n        }\n    }\n");
        s.push_str("    if !moved { break; }\n");
        to_then(s, &|t| format!("back[{t}]"));
        s.push_str("    if NFLOAT > 0u { settle_flight(); }\n    weigh(0u);\n    }\n");
        // The largest share that keeps to the energy. Where even none of it is not enough, all joints give.
        writeln!(s, "    for (var level = 0u; level < 3u; level++) {{\n    var share: array<f32, {n}>;\n    var short = false;").unwrap();
        each(s, "    share[t] = 1.0;\n    if wary[t] {\n        let k = own_of[t]; let c = half_of[t];\n        if k > 0.0 && k - 2.0 * c > left_of[t] {\n\
                            share[t] = clamp((c + sqrt(max(c * c + k * left_of[t], 0.0))) / k, -1.0, 1.0);\n        }\n\
                        wary[t] = left_of[t] + c * c / max(k, 1e-30) < -1e-5 * abs(budget[t]);\n        short = short || wary[t];\n    }\n");
        for d in 0..m.nv {
            if let Some(t) = of(d) {
                writeln!(s, "    v[{d}] -= (1.0 - share[{t}]) * part[{d}];").unwrap();
            }
        }
        s.push_str("    if !short || level == 2u { break; }\n    weigh(level + 1u);\n    }\n");
        s.push_str("}\n");
    }

    /// The last level of weigh(): `part` is what trees do about their center of mass. See `Tree::part_about_center`.
    fn about_centers(&self, s: &mut String, trees: &[usize]) {
        let (m, floats) = (self.m, floating(self.m));
        s.push_str("    if level == 2u {\n");
        for (n, t) in trees.iter().enumerate() {
            let dofs: Vec<usize> = (0..m.nv).filter(|&d| m.tree_of(d) == *t).collect();
            dofs.iter().for_each(|d| writeln!(s, "        part[{d}] = v[{d}];").unwrap());
            writeln!(s, "        own_of[{n}] = e.kinetic[{n}];").unwrap();
            if let Some((_, root, mass)) = floats.iter().find(|x| x.0 == *t) {
                for d in *root..root + 3 {
                    write!(s, "        let p{d} = heavy[{d}] * v[{d}]").unwrap();
                    let mut at = 0;
                    for k in (0..m.nv).filter(|&k| trees.contains(&m.tree_of(k))) {
                        for i in std::iter::successors(m.dof_parent[k], |i| m.dof_parent[*i]) {
                            if k == d {
                                write!(s, " + both[{at}] * v[{i}]").unwrap();
                            } else if i == d {
                                write!(s, " + both[{at}] * v[{k}]").unwrap();
                            }
                            at += 1;
                        }
                    }
                    writeln!(s, ";\n        part[{d}] -= {0} * p{d}; own_of[{n}] -= {0} * p{d} * p{d};", f(1.0 / mass)).unwrap();
                }
            }
        }
        s.push_str("    }\n");
    }

    /// Bodies on joints move apart by no more than what holds for their joints: see `Sim::bound_shift` of the physics crate.
    fn rein(&self, s: &mut String) {
        let m = self.m;
        let joints: Vec<_> = m.joints.iter().filter(|j| !m.spinning[j.body]).collect();
        writeln!(s, "const CHAINED = {};\nfn rein(largest: f32) {{", !joints.is_empty()).unwrap();
        if !joints.is_empty() {
            s.push_str("    velocities();\n");
            for t in 0..joints.iter().map(|j| m.tree_of(j.vadr) + 1).max().unwrap() {
                let own: Vec<_> = joints.iter().filter(|j| m.tree_of(j.vadr) == t).collect();
                if own.is_empty() {
                    continue;
                }
                s.push_str("    {\n        var most = 1.0;\n");
                for j in own {
                    match j.kind {
                        JointKind::Hinge => writeln!(s, "        most = max(most, abs(v[{}]) * (DT / PUSH_TURN));", j.vadr).unwrap(),
                        JointKind::Slide => writeln!(s, "        most = max(most, abs(v[{}]) / (PUSH_SLIDE * largest));", j.vadr).unwrap(),
                        JointKind::Free => writeln!(s, "        most = max(most, length(vec3f(v[{}], v[{}], v[{}])) * (DT / PUSH_TURN));", j.vadr + 3, j.vadr + 4, j.vadr + 5).unwrap(),
                    }
                }
                s.push_str("        if most > 1.0 {\n");
                (0..m.nv).filter(|&d| m.tree_of(d) == t).for_each(|d| writeln!(s, "            w[{d}] /= most;").unwrap());
                s.push_str("        }\n    }\n");
            }
        }
        s.push_str("}\n");
    }

    /// Splits the motion of trees as `Tree::part_of_joints` of the physics crate does, in rods(), and finds what leans on springs
    /// as `Tree::load` does, in lean_on(). Both go on from measure(). Joints that are locked have no inverse in the factors of the mass matrix.
    fn rods(&self, s: &mut String, trees: &[usize]) {
        let (m, n) = (self.m, trees.len());
        let of = |d: usize| trees.iter().position(|&t| t == m.tree_of(d));
        let dofs: Vec<usize> = (0..m.nv).filter(|&d| of(d).is_some()).collect();
        let above = |k: usize| std::iter::successors(m.dof_parent[k], |i| m.dof_parent[*i]).collect::<Vec<usize>>();
        let at: Vec<(usize, usize)> = dofs.iter().flat_map(|&k| above(k).into_iter().map(move |i| (k, i))).collect();
        let place = |k: usize, i: usize| at.iter().position(|&x| x == (k, i)).unwrap();
        writeln!(s, "var<private> part: array<f32, NW>;\nvar<private> own_of: array<f32, {n}>;\nvar<private> locked: array<bool, NW>;").unwrap();
        writeln!(s, "var<private> heavy: array<f32, NW>;\nvar<private> both: array<f32, {0}>;\nvar<private> factor: array<f32, {0}>;\nvar<private> inverse: array<f32, NW>;", at.len().max(1)).unwrap();
        writeln!(s, "struct Energy {{ kinetic: array<f32, {n}>, stored: array<f32, {n}>, falls: array<f32, {n}> }}").unwrap();
        // Twice the kinetic and the potential energy of each tree, the pull of springs, and the mass matrix with its factors.
        s.push_str("fn measure(all: bool) -> Energy {\n    let of_springs = springs();\n");
        (0..n).for_each(|t| writeln!(s, "    var moving{t} = 0.0;\n    var falling{t} = 0.0;\n    var high{t} = 0.0;").unwrap());
        for &d in &dofs {
            let j = m.joints.iter().find(|j| (j.vadr..j.vadr + j.nv()).contains(&d)).unwrap();
            let sprung = m.shaky.iter().any(|k| k.pull > 0.0 && m.joints[k.joint].vadr == d);
            writeln!(s, "    locked[{d}] = {};", if sprung { "true" } else if j.kind == JointKind::Free { "false" } else { "all" }).unwrap();
        }
        self.kinematics(s, true, false);
        let bodies: Vec<usize> = (1..m.bodies.len()).filter(|&b| self.chains[b].first().is_some_and(|&d| of(d).is_some())).collect();
        for &b in &bodies {
            let body = &m.bodies[b];
            let i = body.inertia.c;
            writeln!(s, "    let com{b} = p{b} + rot(q{b}, {});\n    var h{b} = {} * com{b};\n    var m{b} = {};", v3s(body.com), f(body.mass), f(body.mass)).unwrap();
            writeln!(s, "    let r{b} = matrix(q{b});").unwrap();
            writeln!(s, "    var i{b} = offset(m{b}, com{b}) + r{b} * mat3x3f({}, {}, {}) * transpose(r{b});", v3s(i[0]), v3s(i[1]), v3s(i[2])).unwrap();
            let t = of(self.chains[b][0]).unwrap();
            writeln!(s, "    falling{t} += {} * dot({}, vl{b} + cross(va{b}, com{b}));", f(body.mass), v3s(m.gravity)).unwrap();
            writeln!(s, "    high{t} -= {} * dot({}, org[{b}] + com{b});", f(2.0 * body.mass), v3s(m.gravity)).unwrap();
        }
        for &b in bodies.iter().rev() {
            let up = m.bodies[b].parent;
            if bodies.contains(&up) {
                writeln!(s, "    h{up} += h{b}; m{up} += m{b}; i{up} += i{b};").unwrap();
            }
        }
        for &d in &dofs {
            let b = m.dof_body[d];
            let armature = m.joints.iter().find(|j| (j.vadr..j.vadr + j.nv()).contains(&d)).map_or(0.0, |j| j.armature);
            writeln!(s, "    let fn{d} = i{b} * sa[{d}] + cross(h{b}, sl[{d}]);\n    let ff{d} = m{b} * sl[{d}] + cross(sa[{d}], h{b});").unwrap();
            writeln!(s, "    var m{d}_{d} = dot(sa[{d}], fn{d}) + dot(sl[{d}], ff{d}) + {};\n    heavy[{d}] = m{d}_{d};", f(armature)).unwrap();
            for i in above(d) {
                writeln!(s, "    var m{d}_{i} = dot(sa[{i}], fn{d}) + dot(sl[{i}], ff{d});\n    both[{}] = m{d}_{i};", place(d, i)).unwrap();
            }
        }
        dofs.iter().for_each(|&d| writeln!(s, "    moving{} += m{d}_{d} * v[{d}] * v[{d}];", of(d).unwrap()).unwrap());
        for &(k, i) in &at {
            writeln!(s, "    moving{} += 2.0 * m{k}_{i} * v[{k}] * v[{i}];", of(k).unwrap()).unwrap();
        }
        s.push_str("    var e: Energy;\n");
        (0..n).for_each(|t| writeln!(s, "    e.kinetic[{t}] = moving{t};\n    e.falls[{t}] = falling{t};\n    e.stored[{t}] = of_springs[{t}] + high{t};").unwrap());
        dofs.iter().for_each(|&k| self.remember(s, k));
        for &k in dofs.iter().rev() {
            self.keep_positive(s, k);
            writeln!(s, "    let inv{k} = select(1.0 / m{k}_{k}, 0.0, locked[{k}]);\n    inverse[{k}] = inv{k};").unwrap();
            let up = above(k);
            for (n, i) in up.iter().enumerate() {
                writeln!(s, "    let e{k}_{i} = m{k}_{i} * inv{k};\n    factor[{}] = e{k}_{i};", place(k, *i)).unwrap();
                up[n..].iter().for_each(|j| writeln!(s, "    m{i}_{j} -= e{k}_{i} * m{k}_{j};").unwrap());
            }
        }
        // Turns impulses on the joints that are not locked into velocities.
        s.push_str("    return e;\n}\nfn give() {\n");
        for &k in dofs.iter().rev() {
            above(k).iter().for_each(|&i| writeln!(s, "    part[{i}] -= factor[{}] * part[{k}];", place(k, i)).unwrap());
        }
        for &k in &dofs {
            let less: String = above(k).iter().map(|&i| format!(" - factor[{}] * part[{i}]", place(k, i))).collect();
            writeln!(s, "    part[{k}] = select(part[{k}] * inverse[{k}]{less}, 0.0, locked[{k}]);").unwrap();
        }
        s.push_str("}\nfn rods() {\n");
        dofs.iter().for_each(|d| writeln!(s, "    part[{d}] = 0.0;").unwrap());
        for (n, (k, i)) in at.iter().enumerate() {
            writeln!(s, "    if locked[{k}] && !locked[{i}] {{ part[{i}] -= both[{n}] * v[{k}]; }}\n    if locked[{i}] && !locked[{k}] {{ part[{k}] -= both[{n}] * v[{i}]; }}").unwrap();
        }
        s.push_str("    give();\n");
        dofs.iter().for_each(|d| writeln!(s, "    if locked[{d}] {{ part[{d}] = v[{d}]; }}").unwrap());
        (0..n).for_each(|t| writeln!(s, "    own_of[{t}] = 0.0;").unwrap());
        dofs.iter().for_each(|&d| writeln!(s, "    own_of[{}] += heavy[{d}] * part[{d}] * part[{d}];", of(d).unwrap()).unwrap());
        for (n, &(k, i)) in at.iter().enumerate() {
            writeln!(s, "    own_of[{}] += 2.0 * both[{n}] * part[{k}] * part[{i}];", of(k).unwrap()).unwrap();
        }
        s.push_str("}\nfn lean_on() {\n");
        dofs.iter().for_each(|d| writeln!(s, "    lean[{d}] = thrust[{d}] + weight[{d}];\n    part[{d}] = select(lean[{d}], 0.0, locked[{d}]);").unwrap());
        s.push_str("    give();\n");
        for (n, (k, i)) in at.iter().enumerate() {
            writeln!(s, "    if locked[{k}] && !locked[{i}] {{ lean[{k}] -= both[{n}] * part[{i}]; }}\n    if locked[{i}] && !locked[{k}] {{ lean[{i}] -= both[{n}] * part[{k}]; }}").unwrap();
        }
        s.push_str("}\n");
    }

    /// Whether this step needs coast(), as in `Tree::coast`.
    fn hasty(&self, s: &mut String) {
        let m = self.m;
        let own = |j: &&Joint| !m.spinning[j.body];
        for j in m.joints.iter().filter(own).filter(|j| j.armature != 0.0) {
            for d in j.vadr..j.vadr + j.nv() {
                writeln!(s, "    energy += {} * v[{d}] * v[{d}];", f(j.armature)).unwrap();
            }
        }
        s.push_str("    enough = COAST * DT * energy;\n");
        for j in m.joints.iter().filter(own).filter(|j| j.damping != 0.0 && j.kind != JointKind::Free) {
            writeln!(s, "    enough += {} * v[{1}] * v[{1}];", f(2.0 * m.dt * j.damping), j.vadr).unwrap();
        }
        s.push_str("    var most = 0.0;\n");
        for d in &m.turning {
            writeln!(s, "    most = max(most, abs(v[{d}]));").unwrap();
        }
        s.push_str("    hurried = most * DT > HURRY;\n    hasty = hurried || (most * DT > SLOW && DT * DT * work > enough);\n");
    }

    /// Acceleration of what is on joints by its own motion, without forces, in `gone`. Also twice its energy, and in `work`
    /// the square of the acceleration as the masses weigh it.
    fn own_motion(&self, s: &mut String) {
        let m = self.m;
        if !self.coasts() {
            s.push_str("const COASTS = false;\nfn rewind() {}\n");
            return;
        }
        s.push_str("const COASTS = true;\n");
        // dynamics() gives bases their new velocities. Whoever wants to call it again for the same step has to take that back.
        let moves = if self.extras.bases { self.still.len() } else { 0 };
        writeln!(s, "var<private> base_then: array<f32, {}>;\nfn rewind() {{", (6 * moves).max(1)).unwrap();
        for i in 0..moves {
            (0..6).for_each(|k| writeln!(s, "    base[{}] = base_then[{}];", 13 * i + 7 + k, 6 * i + k).unwrap());
        }
        s.push_str("}\n");
        if !self.extras.coast {
            return;
        }
        s.push_str("fn own_motion() {\n    energy_of = array<f32, NCHAIN>(); work = 0.0;\n");
        self.kinematics(s, true, false);
        let floats = floating(m);
        (0..floats.len()).for_each(|n| writeln!(s, "    drift[{n}] = vec3f();").unwrap());
        let bodies: Vec<usize> = (1..m.bodies.len()).filter(|&b| !self.chains[b].is_empty() && !m.spinning[b]).collect();
        for &b in &bodies {
            let body = &m.bodies[b];
            let i = body.inertia.c;
            writeln!(s, "    let com{b} = p{b} + rot(q{b}, {});\n    var h{b} = {} * com{b};\n    var m{b} = {};", v3s(body.com), f(body.mass), f(body.mass)).unwrap();
            writeln!(s, "    let r{b} = matrix(q{b});").unwrap();
            writeln!(s, "    var i{b} = offset(m{b}, com{b}) + r{b} * mat3x3f({}, {}, {}) * transpose(r{b});", v3s(i[0]), v3s(i[1]), v3s(i[2])).unwrap();
            writeln!(s, "    let na{b} = i{b} * va{b} + cross(h{b}, vl{b});\n    let nl{b} = m{b} * vl{b} + cross(va{b}, h{b});").unwrap();
            writeln!(s, "    energy_of[{}] += dot(va{b}, na{b}) + dot(vl{b}, nl{b});", self.chain_tree(self.chains[b][0])).unwrap();
            if let Some(n) = floats.iter().position(|x| x.0 == m.tree_of(self.chains[b][0])) {
                writeln!(s, "    drift[{n}] += {} * nl{b};", f(1.0 / floats[n].2)).unwrap();
            }
            writeln!(s, "    var fa{b} = i{b} * aa{b} + cross(h{b}, al{b}) + cross(va{b}, na{b}) + cross(vl{b}, nl{b});").unwrap();
            writeln!(s, "    var fl{b} = m{b} * al{b} + cross(aa{b}, h{b}) + cross(va{b}, nl{b});").unwrap();
        }
        for &b in bodies.iter().rev() {
            let up = m.bodies[b].parent;
            if up != WORLD && !self.chains[up].is_empty() {
                writeln!(s, "    fa{up} += fa{b}; fl{up} += fl{b}; h{up} += h{b}; m{up} += m{b}; i{up} += i{b};").unwrap();
            }
        }
        let dofs: Vec<usize> = (0..m.nv).filter(|&d| !m.spinning[m.dof_body[d]]).collect();
        let above = |k: usize| std::iter::successors(m.dof_parent[k], |i| m.dof_parent[*i]).collect::<Vec<usize>>();
        let armature = |d: usize| m.joints.iter().find(|j| (j.vadr..j.vadr + j.nv()).contains(&d)).map_or(0.0, |j| j.armature);
        for &d in &dofs {
            let b = m.dof_body[d];
            writeln!(s, "    let fn{d} = i{b} * sa[{d}] + cross(h{b}, sl[{d}]);\n    let ff{d} = m{b} * sl[{d}] + cross(sa[{d}], h{b});").unwrap();
            writeln!(s, "    var m{d}_{d} = dot(sa[{d}], fn{d}) + dot(sl[{d}], ff{d}) + {};", f(armature(d))).unwrap();
            for i in above(d) {
                writeln!(s, "    var m{d}_{i} = dot(sa[{i}], fn{d}) + dot(sl[{i}], ff{d});").unwrap();
            }
            if armature(d) != 0.0 {
                writeln!(s, "    energy_of[{}] += {} * v[{d}] * v[{d}];", self.chain_tree(d), f(armature(d))).unwrap();
            }
            writeln!(s, "    var x{d} = -(dot(sa[{d}], fa{b}) + dot(sl[{d}], fl{b}));").unwrap();
        }
        let sum = (0..chained_trees(m).len()).map(|t| format!("energy_of[{t}]")).collect::<Vec<_>>().join(" + ");
        writeln!(s, "    energy = {sum};").unwrap();
        // M = L' D L.
        dofs.iter().for_each(|&k| self.remember(s, k));
        for &k in dofs.iter().rev() {
            self.keep_positive(s, k);
            writeln!(s, "    let inv{k} = 1.0 / m{k}_{k}; work += x{k} * x{k} * inv{k};").unwrap();
            let up = above(k);
            for (n, i) in up.iter().enumerate() {
                writeln!(s, "    let e{k}_{i} = m{k}_{i} * inv{k};").unwrap();
                for j in &up[n..] {
                    writeln!(s, "    m{i}_{j} -= e{k}_{i} * m{k}_{j};").unwrap();
                }
                writeln!(s, "    x{i} -= e{k}_{i} * x{k};").unwrap();
            }
        }
        for &k in &dofs {
            let less: String = above(k).iter().map(|i| format!(" - e{k}_{i} * y{i}")).collect();
            writeln!(s, "    let y{k} = x{k} * inv{k}{less}; gone[{k}] = y{k};").unwrap();
        }
        // Joints from `begin` on along `v` for `dt`.
        s.push_str("}\nfn move_on(dt: f32) {\n");
        for j in m.joints.iter().filter(|j| !m.spinning[j.body]) {
            let (a, d) = (j.qadr, j.vadr);
            if j.kind == JointKind::Free {
                for k in 0..3 {
                    writeln!(s, "    q[{0}] = begin[{0}] + dt * v[{1}];", a + k, d + k).unwrap();
                }
                writeln!(s, "    let t{d} = normalize(qmul(rotvec(dt * vec3f(v[{}], v[{}], v[{}])), vec4f(begin[{}], begin[{}], begin[{}], begin[{}])));",
                    d + 3, d + 4, d + 5, a + 4, a + 5, a + 6, a + 3).unwrap();
                writeln!(s, "    q[{}] = t{d}.w; q[{}] = t{d}.x; q[{}] = t{d}.y; q[{}] = t{d}.z;", a + 3, a + 4, a + 5, a + 6).unwrap();
            } else {
                writeln!(s, "    q[{a}] = begin[{a}] + dt * v[{d}];").unwrap();
            }
        }
        // Rates of the turn since `begin`, whose steps do not commute: see `Sim::step_rk4`.
        s.push_str("}\nfn straighten() {\n");
        for j in m.joints.iter().filter(|j| !m.spinning[j.body] && j.kind == JointKind::Free) {
            let d = j.vadr + 3;
            writeln!(s, "    {{ let w = vec3f(v[{d}], v[{}], v[{}]); let c = cross(vec3f(ahead[{d}], ahead[{}], ahead[{}]), w);", d + 1, d + 2, d + 1, d + 2).unwrap();
            writeln!(s, "    let x = w - 0.5 * c + cross(vec3f(ahead[{d}], ahead[{}], ahead[{}]), c) / 12.0; v[{d}] = x.x; v[{}] = x.y; v[{}] = x.z; }}", d + 1, d + 2, d + 1, d + 2).unwrap();
        }
        // How far each joint went from `origin` to `q`, over the time.
        s.push_str("}\nfn went() {\n");
        for j in m.joints.iter().filter(|j| !m.spinning[j.body]) {
            let (a, d) = (j.qadr, j.vadr);
            if j.kind == JointKind::Free {
                for k in 0..3 {
                    writeln!(s, "    arc[{}] = (q[{1}] - origin[{1}]) / DT;", d + k, a + k).unwrap();
                }
                writeln!(s, "    var t{d} = qmul(vec4f(q[{0}], q[{1}], q[{2}], q[{3}]), vec4f(-origin[{0}], -origin[{1}], -origin[{2}], origin[{3}]));", a + 4, a + 5, a + 6, a + 3).unwrap();
                writeln!(s, "    if t{d}.w < 0.0 {{ t{d} = -t{d}; }}\n    let s{d} = length(t{d}.xyz);").unwrap();
                writeln!(s, "    let o{d} = t{d}.xyz * select(2.0, 2.0 * atan2(s{d}, t{d}.w) / s{d}, s{d} > 1e-4) / DT;").unwrap();
                writeln!(s, "    arc[{}] = o{d}.x; arc[{}] = o{d}.y; arc[{}] = o{d}.z;", d + 3, d + 4, d + 5).unwrap();
            } else {
                writeln!(s, "    arc[{d}] = (q[{a}] - origin[{a}]) / DT;").unwrap();
            }
        }
        s.push_str("}\n");
        // Its loops over the coordinates are written out: a place in `q` or `v` that is only known while running keeps the
        // driver from holding them in registers, in all of the program.
        for line in include_str!("coast.wgsl").lines() {
            match line.trim_start().strip_prefix("for (var d = 0u; d < NV; d++) { ") {
                Some(rest) => (0..m.nv).for_each(|d| {
                    s.push_str(&rest.strip_suffix(" }").unwrap().replace("[d]", &format!("[{d}]")));
                    s.push('\n');
                }),
                None => {
                    s.push_str(line);
                    s.push('\n');
                }
            }
        }
    }

    /// What the contact solver does with the coordinates behind a body. Written out for each body, because
    /// then the velocities stay in registers. Indexed by a table they would lie in the memory of the thread,
    /// and waiting for that takes far longer than the sums.
    fn solver(&self, s: &mut String, limits: &[&Joint], limit_width: usize) {
        let deepest = self.chains.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let list = (0..deepest).map(|k| format!("y_of(at + {k}u)")).collect::<Vec<_>>().join(", ");
        writeln!(s, "fn rows_at(at: u32) -> array<vec3f, DEPTH> {{ return array<vec3f, DEPTH>({list}); }}").unwrap();
        // Bodies that move with the same coordinates share a case. What all bodies of a tree have in common, like the base
        // of a robot, stands outside: copies that differ in the body take turns in the cases.
        let tree_of = trees(self.m);
        let count = tree_of.iter().max().map_or(0, |t| t + 1);
        let mut kinds: Vec<Vec<(&[usize], Vec<String>)>> = vec![vec![]; count];
        for (b, c) in self.chains.iter().enumerate().filter(|(_, c)| !c.is_empty()) {
            let kinds = &mut kinds[tree_of[c[0]]];
            match kinds.iter_mut().find(|(k, _)| *k == c.as_slice()) {
                Some((_, bodies)) => bodies.push(format!("{b}u")),
                None => kinds.push((c, vec![format!("{b}u")])),
            }
        }
        kinds.retain(|k| !k.is_empty());
        // Copies that differ in the body take turns in the cases. So loose bodies share one that looks up its coordinates,
        // if there are enough of them: that takes the memory of the thread.
        let single = |tree: &[(&[usize], Vec<String>)]| tree.len() == 1 && tree[0].0.len() == 6 && tree[0].0[5] == tree[0].0[0] + 5;
        let loose: Vec<&str> = kinds.iter().filter(|t| single(t)).flat_map(|t| t[0].1.iter().map(String::as_str)).collect();
        let loose = if loose.len() < LOOSE { String::new() } else { loose.join(", ") };
        // With a single tree, `body` has to be one that moves. `before` and `after` get what the chains of a tree share, `line` a chain and how much of it that is.
        // `alike` stands in the case of the loose bodies; if it is empty, each has its own.
        type Text<'a> = &'a dyn Fn(&[usize], usize) -> String;
        let mut cases = |head: &str, before: Text, line: Text, after: Text, end: &str, alike: &str| {
            writeln!(s, "{head} {{").unwrap();
            if kinds.len() > 1 {
                s.push_str("    switch body {\n");
            }
            let together = !alike.is_empty() && !loose.is_empty();
            if together {
                writeln!(s, "    case {loose}: {{ let at = ti[ti[CHAIN + 2u * body]];{alike} }}").unwrap();
            }
            for tree in kinds.iter().filter(|t| !(together && single(t))) {
                let first = tree[0].0;
                let shared = (0..first.len()).take_while(|k| tree.iter().all(|(c, _)| c.get(*k) == Some(&first[*k]))).count();
                if kinds.len() > 1 {
                    let bodies: Vec<&str> = tree.iter().flat_map(|(_, b)| b.iter().map(String::as_str)).collect();
                    writeln!(s, "    case {}: {{", bodies.join(", ")).unwrap();
                }
                writeln!(s, "        {}", before(first, shared)).unwrap();
                if tree.len() > 1 {
                    s.push_str("        switch body {\n");
                    for (c, bodies) in tree {
                        writeln!(s, "        case {}: {{ {} }}", bodies.join(", "), line(c, shared)).unwrap();
                    }
                    s.push_str("        default: {}\n        }\n");
                }
                writeln!(s, "        {}", after(first, shared)).unwrap();
                if kinds.len() > 1 {
                    s.push_str("    }\n");
                }
            }
            match kinds.len() {
                0 => writeln!(s, "    {end}\n}}").unwrap(),
                1 => s.push_str("}\n"),
                _ => writeln!(s, "    default: {{ {end} }}\n    }}\n}}").unwrap(),
            }
        };
        // Rows of one side of a contact: J L^-1 D^-1/2 over the chain of the body. Without loops: numbers at a running
        // index in the memory of a thread are slow.
        let row = |c: &[usize], i: usize, shared: usize| {
            let d = c[i];
            let mut out = format!("\n            let x{i} = (sl[{d}] + cross(sa[{d}], r)) * dirs * sign");
            if i < shared {
                write!(out, " - s{i}").unwrap();
            }
            for k in i + 1..if i < shared { shared } else { c.len() } {
                write!(out, " - low[{}] * x{k}", self.rows[c[k]] + i).unwrap();
            }
            write!(out, "; set_y(at + {i}u, x{i} * dinv[{d}]);").unwrap();
            out
        };
        cases(
            "fn side_rows(at: u32, body: u32, p: vec3f, dirs: mat3x3f, sign: f32) -> u32",
            &|_, shared| {
                let sums = (0..shared).map(|i| format!(" var s{i} = vec3f();")).collect::<String>();
                format!("if ti[CHAIN + 2u * body + 1u] == 0u {{ return 0u; }}\n        let r = p - org[body]; var len = {shared}u;{sums}")
            },
            &|c, shared| {
                let mut out: String = (shared..c.len()).rev().map(|i| row(c, i, shared)).collect();
                for i in 0..shared {
                    for k in shared..c.len() {
                        write!(out, " s{i} += low[{}] * x{k};", self.rows[c[k]] + i).unwrap();
                    }
                }
                write!(out, " len = {}u;", c.len()).unwrap();
                out
            },
            &|c, shared| (0..shared).rev().map(|i| row(c, i, shared)).collect::<String>() + " return len;",
            "return 0u;",
            "",
        );
        let speed = |c: &[usize], from: usize, to: usize| -> String {
            (from..to).map(|k| format!(" + r[{k}] * w[{}]", c[k])).collect()
        };
        cases(
            "fn speed_of(body: u32, r: array<vec3f, DEPTH>) -> vec3f",
            &|c, shared| format!("var s = vec3f(){};", speed(c, 0, shared)),
            &|c, shared| if c.len() > shared { format!("s = s{};", speed(c, shared, c.len())) } else { String::new() },
            &|_, _| "return s;".into(),
            "return vec3f();",
            &format!(" return{};", (0..6).map(|k| format!(" + r[{k}] * w[at + {k}u]")).collect::<String>().trim_start_matches(" +")),
        );
        let push = |c: &[usize], from: usize, to: usize| -> String {
            (from..to).map(|k| format!("w[{}] += dot(r[{k}], d); ", c[k])).collect()
        };
        cases(
            "fn push_on(body: u32, r: array<vec3f, DEPTH>, d: vec3f)",
            &|c, shared| push(c, 0, shared),
            &|c, shared| push(c, shared, c.len()),
            &|_, _| String::new(),
            "",
            &(0..6).map(|k| format!(" w[at + {k}u] += dot(r[{k}], d);")).collect::<String>(),
        );
        if !limits.is_empty() {
            let list = (0..limit_width).map(|k| format!("ylim[at + {k}u]")).collect::<Vec<_>>().join(", ");
            writeln!(s, "fn limit_row(at: u32) -> array<f32, LWIDTH> {{ return array<f32, LWIDTH>({list}); }}").unwrap();
            let chain = |j: &Joint| -> Vec<usize> {
                self.chains[j.body].iter().copied().take_while(|d| *d <= j.vadr).collect()
            };
            s.push_str("fn joint_speed(joint: u32, r: array<f32, LWIDTH>) -> f32 {\n    switch joint {\n");
            for (i, j) in limits.iter().enumerate() {
                let sum: Vec<String> = chain(j).iter().enumerate().map(|(k, d)| format!("r[{k}] * w[{d}]")).collect();
                writeln!(s, "        case {i}u: {{ return {}; }}", sum.join(" + ")).unwrap();
            }
            s.push_str("        default: { return 0.0; }\n    }\n}\n");
            s.push_str("fn push_joint(joint: u32, r: array<f32, LWIDTH>, d: f32) {\n    switch joint {\n");
            for (i, j) in limits.iter().enumerate() {
                let sum: Vec<String> = chain(j).iter().enumerate().map(|(k, d)| format!("w[{d}] += r[{k}] * d;")).collect();
                writeln!(s, "        case {i}u: {{ {} }}", sum.join(" ")).unwrap();
            }
            s.push_str("        default: {}\n    }\n}\n");
        }
        let mut each = |head: &str, line: &dyn Fn(usize) -> String| {
            writeln!(s, "fn {head} {{").unwrap();
            (0..self.m.nv).for_each(|i| writeln!(s, "    {}", line(i)).unwrap());
            s.push_str("}\n");
        };
        each("start_search()", &|i| format!("search_w[{i}] = 0.0; start_w[{i}] = w[{i}];"));
        let trees = trees(self.m);
        each("keep_free()", &|i| format!("true_w[{i}] = w[{i}];"));
        each("gained()", &|i| format!("let g{i} = w[{i}] - true_w[{i}]; parts[{}] += vec2f(true_w[{i}], g{i}) * g{i};", trees[i]));
        each("shrink()", &|i| format!(
            "if parts[{0}].x != 1.0 {{ w[{i}] = true_w[{i}] + parts[{0}].x * (w[{i}] - true_w[{i}]); }}", trees[i]
        ));
        // For bounces. The energy is that before the bodies turn by themselves, `shift` from what contacts see.
        let spins = bouncy(self.m) && !self.m.spins.is_empty();
        let shift = |i: usize| if spins { format!(" + 2.0 * shift[{i}]") } else { String::new() };
        let half = |i: usize| if spins { format!(" + shift[{i}]") } else { String::new() };
        each("more_energy()", &|i| format!(
            "let f{i} = true_w[{i}]{1}; parts[{0}] += vec2f((w[{i}] - true_w[{i}]) * (w[{i}] + true_w[{i}]{2}), f{i} * f{i});", trees[i], half(i), shift(i)
        ));
        each("keep_bounced()", &|i| format!("aside[{i}] = w[{i}];"));
        each("to_bounced()", &|i| format!("let b{i} = aside[{i}] - w[{i}]; parts[{}] += vec2f(w[{i}]{}, b{i}) * b{i};", trees[i], half(i)));
        each("mix_bounced()", &|i| format!("w[{i}] += parts[{}].x * (aside[{i}] - w[{i}]);", trees[i]));
        each("set_aside()", &|i| format!("true_w[{i}] = w[{i}]; w[{i}] = 0.0;"));
        each("leap(beta: f32, keep: f32, back: f32)", &|i| format!(
            "let j{i} = beta * search_w[{i}] - back * (w[{i}] - start_w[{i}]); search_w[{i}] = keep * (j{i} + w[{i}] - start_w[{i}]); w[{i}] += j{i}; start_w[{i}] = w[{i}];"
        ));
    }

    /// Velocity `k` from `w` and those before it in its chain.
    fn velocity(&self, s: &mut String, k: usize) {
        write!(s, "    let v{k} = w[{k}] * dinv[{k}]").unwrap();
        let up: Vec<usize> = std::iter::successors(self.m.dof_parent[k], |i| self.m.dof_parent[*i]).collect();
        for (n, i) in up.iter().enumerate() {
            write!(s, " - low[{}] * v{i}", self.rows[k] + up.len() - 1 - n).unwrap();
        }
        writeln!(s, ";\n    v[{k}] = v{k};").unwrap();
    }

    /// Stiff springs and servos look ahead, and motors with damping keep to their limits: see `Tree::hold` of the physics crate.
    fn hold(&self, s: &mut String) {
        let (m, dt) = (self.m, self.m.dt);
        if m.shaky.is_empty() {
            return;
        }
        let up = |k: usize| std::iter::successors(m.dof_parent[k], |i| m.dof_parent[*i]).collect::<Vec<usize>>();
        let dofs: Vec<usize> = (0..m.nv).filter(|&d| m.shaky.iter().any(|k| k.tree == m.tree_of(d))).collect();
        // The mass matrix as t, with te and ti of its factors. `add` goes to the diagonal.
        let factor = |s: &mut String, add: &dyn Fn(usize) -> String| {
            for &d in &dofs {
                writeln!(s, "    var t{d}_{d} = m{d}_{d}{};", add(d)).unwrap();
                up(d).iter().for_each(|i| writeln!(s, "    var t{d}_{i} = m{d}_{i};").unwrap());
            }
            for &k in dofs.iter().rev() {
                writeln!(s, "    let ti{k} = 1.0 / t{k}_{k};").unwrap();
                let up = up(k);
                for (n, i) in up.iter().enumerate() {
                    writeln!(s, "    let te{k}_{i} = t{k}_{i} * ti{k};").unwrap();
                    up[n..].iter().for_each(|j| writeln!(s, "    t{i}_{j} -= te{k}_{i} * t{k}_{j};").unwrap());
                }
            }
        };
        m.shaky.iter().for_each(|k| writeln!(s, "    look{} = 0.0;", k.joint).unwrap());
        if m.shaky.iter().any(|k| k.pull > 0.0) {
            s.push_str("    {\n");
            factor(s, &|d| {
                let damping = m.joints.iter().find(|j| (j.vadr..j.vadr + j.nv()).contains(&d)).map_or(0.0, |j| j.damping);
                format!(" - {}", f(0.5 * dt * damping))
            });
            for k in m.shaky.iter().filter(|k| k.pull > 0.0) {
                let (n, d) = (k.joint, m.joints[k.joint].vadr);
                let mut chain = vec![d];
                chain.extend(up(d));
                writeln!(s, "    var give{n} = 0.0;").unwrap();
                for (at, i) in chain.iter().enumerate() {
                    let sum: Vec<String> = chain[..at].iter().map(|l| format!("te{l}_{i} * y{n}_{l}")).collect();
                    writeln!(s, "    let y{n}_{i} = {};", if at == 0 { "1.0".into() } else { format!("-({})", sum.join(" + ")) }).unwrap();
                    writeln!(s, "    give{n} += y{n}_{i} * y{n}_{i} * ti{i};").unwrap();
                }
                writeln!(s, "    if !(give{n} > 0.0 && give{n} < 1e30) {{ give{n} = 1e30; }}").unwrap();
            }
            let mut trees: Vec<usize> = m.shaky.iter().filter(|k| k.pull > 0.0).map(|k| k.tree).collect();
            trees.sort();
            trees.dedup();
            for t in trees {
                let all = || m.shaky.iter().filter(|k| k.tree == t && k.pull > 0.0);
                let sum: Vec<String> = all().map(|k| format!("{} * give{}", f(k.pull), k.joint)).collect();
                writeln!(s, "    let need{t} = clamp(2.0 * ({} - {}), 0.0, 1.0);", sum.join(" + "), f(all().next().unwrap().most)).unwrap();
                all().for_each(|k| writeln!(s, "    look{0} = need{t} * max(1.0 - {1} / ({2} * give{0}), 0.0);", k.joint, f(k.share), f(k.pull)).unwrap());
            }
            s.push_str("    }\n");
        }
        for k in &m.shaky {
            let (n, j) = (k.joint, &m.joints[k.joint]);
            writeln!(s, "    held{n} = look{n} * {};\n    x{1} -= held{n} * v[{1}];", f(dt * dt * j.stiffness), j.vadr).unwrap();
        }
        // Motors that act through this, with the slope of their force over the speed.
        let mut motors = vec![];
        for (i, a) in m.actuators.iter().enumerate().filter(|(_, a)| m.shaky.iter().any(|k| k.joint == a.joint)) {
            let (j, ctrl) = (&m.joints[a.joint], format!("inp[{i}u * par.n + env]"));
            let (kp, own) = match a.drive {
                Drive::Position { kp } => (kp, format!("{} * ({ctrl} - q[{}])", f(kp), j.qadr)),
                Drive::Force { gear } => (0.0, format!("{} * {ctrl}", f(gear))),
            };
            if kp <= 0.0 && a.damping == 0.0 {
                continue;
            }
            let (n, d, most) = (a.joint, j.vadr, f(a.max_force.min(1e30)));
            let start = if a.damping > 0.0 { format!("own{i} - {} * v[{d}]", f(a.damping)) } else { format!("own{i}") };
            writeln!(s, "    let own{i} = {own};\n    x{d} -= DT * clamp({start}, -{most}, {most});").unwrap();
            writeln!(s, "    let slows{i} = look{n} * {} + {};\n    let ahead{i} = own{i} - slows{i} * v[{d}];", f(dt * kp), f(a.damping)).unwrap();
            writeln!(s, "    var full{i} = false;\n    var most{i} = 0.0;").unwrap();
            motors.push((i, n, d, most));
        }
        let add = |s: &mut String, to: &str| {
            for (i, n, d, _) in &motors {
                writeln!(s, "    if full{i} {{ {to}{d} += DT * most{i}; }} else {{ {to}{d} += DT * ahead{i}; held{n} += DT * slows{i}; }}").unwrap();
            }
        };
        if !motors.is_empty() {
            let spring = |s: &mut String| m.shaky.iter().for_each(|k| writeln!(s, "    held{0} = look{0} * {1};", k.joint, f(dt * dt * m.joints[k.joint].stiffness)).unwrap());
            let held = |d: usize| m.shaky.iter().find(|k| m.joints[k.joint].vadr == d).map_or(String::new(), |k| format!(" + held{}", k.joint));
            // Turns the impulses {z} into changes of the velocities, with te and ti.
            let solve = |s: &mut String, z: &str| {
                for &k in dofs.iter().rev() {
                    up(k).iter().for_each(|i| writeln!(s, "    {z}{i} -= te{k}_{i} * {z}{k};").unwrap());
                }
                for &k in &dofs {
                    writeln!(s, "    {z}{k} *= ti{k};").unwrap();
                    up(k).iter().for_each(|i| writeln!(s, "    {z}{k} -= te{k}_{i} * {z}{i};").unwrap());
                }
            };
            // All of them as they need; then with those at their limit that the search finds; and if some still need more, as the
            // search left them, within their limits.
            s.push_str("    for (var again = 0u; again < 3u; again++) {\n");
            spring(s);
            dofs.iter().for_each(|d| writeln!(s, "    var z{d} = x{d};").unwrap());
            add(s, "z");
            s.push_str("    {\n");
            factor(s, &held);
            solve(s, "z");
            s.push_str("    }\n    if again == 2u { break; }\n    var over = false;\n");
            for (i, _, d, most) in &motors {
                writeln!(s, "    over = over || (!full{i} && abs(own{i} - slows{i} * (v[{d}] + z{d})) > {most} * 1.00001);").unwrap();
            }
            s.push_str("    if !over { break; }\n    if again == 1u {\n");
            motors.iter().for_each(|(i, ..)| writeln!(s, "    full{i} = true;").unwrap());
            s.push_str("    continue;\n    }\n");
            // One motor after the other gives what it needs against all others, within its limit.
            spring(s);
            dofs.iter().for_each(|d| writeln!(s, "    z{d} = x{d};").unwrap());
            factor(s, &held);
            solve(s, "z");
            let same = |a: usize, b: usize| m.tree_of(a) == m.tree_of(b);
            for (a, _, d, _) in &motors {
                let tree: Vec<usize> = dofs.iter().copied().filter(|&k| same(k, *d)).collect();
                motors.iter().filter(|b| same(b.2, *d)).for_each(|(b, ..)| writeln!(s, "    var pull{a}_{b} = 0.0;").unwrap());
                s.push_str("    {\n");
                tree.iter().for_each(|k| writeln!(s, "    var y{k} = {};", if k == d { "DT" } else { "0.0" }).unwrap());
                for &k in tree.iter().rev() {
                    up(k).iter().for_each(|i| writeln!(s, "    y{i} -= te{k}_{i} * y{k};").unwrap());
                }
                for &k in &tree {
                    writeln!(s, "    y{k} *= ti{k};").unwrap();
                    up(k).iter().for_each(|i| writeln!(s, "    y{k} -= te{k}_{i} * y{i};").unwrap());
                }
                motors.iter().filter(|b| same(b.2, *d)).for_each(|(b, _, e, _)| writeln!(s, "    pull{a}_{b} = y{e};").unwrap());
                s.push_str("    }\n");
            }
            motors.iter().for_each(|(i, _, d, _)| writeln!(s, "    var speed{i} = v[{d}] + z{d};\n    var gives{i} = 0.0;").unwrap());
            writeln!(s, "    var same = 0u;\n    for (var turn = 0u; turn < {LIMITED}u; turn++) {{\n    var differs = false; var change_of = 0.0; var most_of = 0.0;").unwrap();
            for (a, _, d, most) in &motors {
                writeln!(s, "    {{\n    let need = (own{a} - slows{a} * (speed{a} - pull{a}_{a} * gives{a})) / (1.0 + slows{a} * pull{a}_{a});").unwrap();
                writeln!(s, "    let new_force = clamp(need, -{most}, {most});\n    let now = abs(need) > {most};").unwrap();
                writeln!(s, "    differs = differs || (now != full{a});\n    full{a} = now;\n    most{a} = new_force;").unwrap();
                writeln!(s, "    let change = new_force - gives{a};\n    gives{a} = new_force;\n    change_of = max(change_of, abs(change)); most_of = max(most_of, abs(new_force));").unwrap();
                motors.iter().filter(|b| same(b.2, *d)).for_each(|(b, ..)| writeln!(s, "    speed{b} += pull{a}_{b} * change;").unwrap());
                s.push_str("    }\n");
            }
            s.push_str("    same = select(same + 1u, 0u, differs);\n    if same >= 8u && change_of <= 1e-4 * most_of { break; }\n    }\n    }\n");
            spring(s);
            add(s, "x");
        }
        for k in &m.shaky {
            writeln!(s, "    m{0}_{0} += held{1};", m.joints[k.joint].vadr, k.joint).unwrap();
        }
    }

    /// Twice the energy that chains have when something struck them, in `struck`, if that made a joint fast; otherwise 0. They
    /// must not have more of it in the pose at the end of the step: see `Sim::keep_struck` of the physics crate.
    fn strike(&self, s: &mut String) {
        let m = self.m;
        let trees = chained_trees(m);
        let any = (0..trees.len()).map(|t| format!("struck[{t}] > 0.0")).collect::<Vec<_>>().join(" || ");
        writeln!(s, "fn any_struck() -> bool {{ return {}; }}", if any.is_empty() { "false" } else { &any }).unwrap();
        // One after the other: a running index would keep the numbers out of registers.
        s.push_str("fn load_struck() {\n");
        (0..trees.len()).for_each(|t| writeln!(s, "    struck[{t}] = outp[(STRUCK + {t}u) * par.n + env];").unwrap());
        s.push_str("}\nfn store_struck(hit: bool) {\n");
        (0..trees.len()).for_each(|t| writeln!(s, "    outp[(STRUCK + {t}u) * par.n + env] = select(0.0, struck[{t}], hit);").unwrap());
        s.push_str("}\nfn strike(coasting: bool) {\n    struck = array<f32, NCHAIN>(); flies = false;\n");
        if self.coasts() {
            let floats = floating(m);
            if floats.is_empty() {
                s.push_str("    if nc == 0u && !limited { return; }\n");
            }
            let of = |d: usize| self.chain_tree(d);
            for (t, tree) in trees.iter().enumerate() {
                writeln!(s, "    var most{t} = 0.0;").unwrap();
                for d in m.turning.iter().filter(|&&d| m.tree_of(d) == *tree) {
                    writeln!(s, "    most{t} = max(most{t}, abs(v[{d}]));").unwrap();
                }
            }
            if !floats.is_empty() {
                self.remember_flight(s, &floats);
            }
            let quick = (0..trees.len()).map(|t| format!("most{t}")).reduce(|a, b| format!("max({a}, {b})")).unwrap();
            writeln!(s, "    if !({quick} * DT > HURRY) {{ return; }}").unwrap();
            if !floats.is_empty() {
                s.push_str("    flies = true;\n    if nc == 0u && !limited { return; }\n");
            }
            let own: Vec<usize> = (0..m.nv).filter(|&d| !m.spinning[m.dof_body[d]]).collect();
            // One robot must not slow down another: only those that are fast and that something pushed keep to an energy.
            s.push_str("    find_hits();\n    struck = credit;\n");
            own.iter().for_each(|&d| writeln!(s, "    struck[{}] += w[{d}] * w[{d}];", of(d)).unwrap());
            for j in m.joints.iter().filter(|j| !m.spinning[j.body]) {
                // The solver counts damping as mass.
                let drag = m.dt * j.damping;
                if drag != 0.0 {
                    (j.vadr..j.vadr + j.nv()).for_each(|d| writeln!(s, "    struck[{}] -= {} * v[{d}] * v[{d}];", of(d), f(drag)).unwrap());
                }
            }
            for (i, d) in m.shaky.iter().filter(|s| !m.spinning[m.joints[s.joint].body]).map(|s| (s.joint, m.joints[s.joint].vadr)) {
                writeln!(s, "    struck[{}] -= held{i} * v[{d}] * v[{d}];", of(d)).unwrap();
            }
            for (t, tree) in trees.iter().enumerate() {
                if self.extras.coast {
                    // Less than nothing left: then no more than without impulses.
                    writeln!(s, "    if struck[{t}] <= 0.0 {{ struck[{t}] = unspent[{t}]; }}").unwrap();
                }
                writeln!(s, "    if !(most{t} * DT > HURRY && hit_tree[{tree}]) {{ struck[{t}] = 0.0; }}").unwrap();
            }
            if self.extras.coast {
                s.push_str("}\nfn ease() {\n    own_motion();\n");
                // What the flight of the centers of mass holds stays.
                let mut flown = vec!["0.0".to_string(); trees.len()];
                for (n, (tree, root, mass)) in floats.iter().enumerate() {
                    let t = trees.binary_search(tree).unwrap();
                    writeln!(s, "    let lacks{n} = flight[{n}] - drift[{n}];\n    v[{root}] += lacks{n}.x; v[{}] += lacks{n}.y; v[{}] += lacks{n}.z;", root + 1, root + 2).unwrap();
                    writeln!(s, "    energy_of[{t}] += {} * dot(lacks{n}, flight[{n}] + drift[{n}]);", f(*mass)).unwrap();
                    flown[t] = format!("{} * dot(flight[{n}], flight[{n}])", f(*mass));
                }
                for (t, tree) in trees.iter().enumerate() {
                    writeln!(s, "    if struck[{t}] > 0.0 && energy_of[{t}] > struck[{t}] {{\n    let flown = {};", flown[t]).unwrap();
                    writeln!(s, "    let less = 1.0 - sqrt(max(struck[{t}] - flown, 0.0) / max(energy_of[{t}] - flown, 1e-30));").unwrap();
                    for d in own.iter().filter(|&&d| m.tree_of(d) == *tree) {
                        let center = floats.iter().enumerate().find(|(_, x)| (x.1..x.1 + 3).contains(d));
                        let center = center.map_or(String::new(), |(n, x)| format!(" - flight[{n}].{}", ["x", "y", "z"][d - x.1]));
                        writeln!(s, "    v[{d}] -= less * (v[{d}]{center});").unwrap();
                    }
                    s.push_str("    }\n");
                }
            }
        }
        s.push_str("}\n");
    }

    /// Velocity of the center of mass of trees that float, in the pose where all forces acted: see `Tree::remember_flight`.
    fn remember_flight(&self, s: &mut String, floats: &[(usize, usize, f64)]) {
        let m = self.m;
        for (n, &(t, root, mass)) in floats.iter().enumerate() {
            s.push_str("    {\n        var sum = vec3f();\n");
            let dofs: Vec<usize> = (0..m.nv).filter(|&d| m.tree_of(d) == t).collect();
            for d in &dofs {
                if self.extras.coast {
                    writeln!(s, "        let u{d} = v[{d}] - select(0.0, gone[{d}], coasting);").unwrap();
                } else {
                    writeln!(s, "        let u{d} = v[{d}];").unwrap();
                }
            }
            for &d in &dofs {
                let up: Vec<usize> = std::iter::successors(m.dof_parent[d], |i| m.dof_parent[*i]).collect();
                let low = |n: usize| self.rows[d] + up.len() - 1 - n;
                let more: String = up.iter().enumerate().map(|(n, i)| format!(" + low[{}] * u{i}", low(n))).collect();
                writeln!(s, "        let y{d} = (u{d}{more}) / (dinv[{d}] * dinv[{d}]);").unwrap();
                for k in 0..3 {
                    let axis = ["x", "y", "z"][k];
                    if d == root + k {
                        writeln!(s, "        sum.{axis} += y{d};").unwrap();
                    } else if let Some(n) = up.iter().position(|&i| i == root + k) {
                        writeln!(s, "        sum.{axis} += low[{}] * y{d};", low(n)).unwrap();
                    }
                }
            }
            // What damping of the free body adds to its rows is no momentum.
            let drag = m.dt * m.joints.iter().find(|j| j.vadr == root).unwrap().damping;
            if drag != 0.0 {
                writeln!(s, "        sum -= {} * vec3f(v[{root}], v[{}], v[{}]);", f(drag), root + 1, root + 2).unwrap();
            }
            writeln!(s, "        flight[{n}] = {} * (sum - {} * lag[{n}]);\n    }}", f(1.0 / mass), if self.extras.coast { "select(DT, 0.0, coasting)" } else { "DT" }).unwrap();
        }
    }

    /// Gives it back in the pose at the end of the step. Where ease() follows, that does it.
    fn settle_flight(&self, s: &mut String) {
        let (m, floats) = (self.m, floating(self.m));
        s.push_str("fn settle_flight() {\n");
        if self.coasts() && !floats.is_empty() {
            self.kinematics(s, false, true);
            for (n, (t, root, mass)) in floats.iter().enumerate() {
                writeln!(s, "    var lacks{n} = flight[{n}];").unwrap();
                for b in (1..m.bodies.len()).filter(|&b| self.chains[b].first().is_some_and(|&d| m.tree_of(d) == *t)) {
                    let body = &m.bodies[b];
                    writeln!(s, "    lacks{n} -= {} * (vl{b} + cross(va{b}, p{b} + rot(q{b}, {})));", f(body.mass / mass), v3s(body.com)).unwrap();
                }
                writeln!(s, "    v[{root}] += lacks{n}.x; v[{}] += lacks{n}.y; v[{}] += lacks{n}.z;", root + 1, root + 2).unwrap();
            }
        }
        s.push_str("}\n");
    }

    /// Velocities from `w`, then positions.
    fn finish(&self, s: &mut String) {
        self.strike(s);
        self.settle_flight(s);
        self.rein(s);
        let m = self.m;
        s.push_str("fn velocities() {\n");
        (0..m.nv).for_each(|k| self.velocity(s, k));
        s.push_str("}\nfn move_joints(land_free: bool, coasting: bool) {\n");
        for (i, j) in m.joints.iter().enumerate() {
            let (a, d) = (j.qadr, j.vadr);
            let spin = m.spins.iter().position(|s| s.joint == i);
            if let Some(n) = spin {
                writeln!(s, "    if land_free {{ land({n}u, {a}u, {d}u, {}, {}, {}); }} else {{", quat(m.spins[n].axes), v3s(m.spins[n].rates), v3s(m.spins[n].com)).unwrap();
            }
            // What coast() found goes on top.
            let v = |d: usize| if self.coasts() && spin.is_none() { format!("(v[{d}] + select(0.0, arc[{d}], land_free && coasting))") } else { format!("v[{d}]") };
            if j.kind == JointKind::Free {
                for k in 0..3 {
                    writeln!(s, "    q[{}] += DT * {};", a + k, v(d + k)).unwrap();
                }
                writeln!(s, "    let t{d} = normalize(qmul(rotvec(DT * vec3f({}, {}, {})), vec4f(q[{}], q[{}], q[{}], q[{}])));",
                    v(d + 3), v(d + 4), v(d + 5), a + 4, a + 5, a + 6, a + 3).unwrap();
                writeln!(s, "    q[{}] = t{d}.w; q[{}] = t{d}.x; q[{}] = t{d}.y; q[{}] = t{d}.z;", a + 3, a + 4, a + 5, a + 6).unwrap();
                if spin.is_some() {
                    s.push_str("    }\n");
                }
            } else {
                writeln!(s, "    q[{a}] += DT * {};", v(d)).unwrap();
            }
        }
        s.push_str("}\nfn finish(coasting: bool) {\n    if pushed { velocities(); aside = v; w = true_w; }\n");
        s.push_str("    velocities();\n    if COASTS { strike(coasting); }\n    move_joints(true, coasting);\n    if pushed {\n");
        // A loose body keeps the velocity of its center of mass while it is moved out of another, and its
        // spin turns with it: then neither its momentum nor its energy changes.
        for (&i, com) in m.loose.iter().zip(&m.loose_com) {
            let (a, d) = (m.joints[i].qadr, m.joints[i].vadr);
            writeln!(s, "        let turn{i} = rotvec(DT * vec3f(aside[{}], aside[{}], aside[{}]));", d + 3, d + 4, d + 5).unwrap();
            writeln!(s, "        let spin{i} = vec3f(v[{}], v[{}], v[{}]);", d + 3, d + 4, d + 5).unwrap();
            writeln!(s, "        let pose{i} = vec4f(q[{}], q[{}], q[{}], q[{}]);", a + 4, a + 5, a + 6, a + 3).unwrap();
            writeln!(s, "        let arm{i} = rot(pose{i}, {});\n        var new{i} = rot(turn{i}, spin{i});", v3s(*com)).unwrap();
            // Hits on the way turn it so much that its angular momentum would turn as well.
            let body = m.joints[i].body;
            if m.spins.iter().any(|s| s.joint == i) {
                let (axes, moments) = m.bodies[body].inertia.principal();
                let table = |x: V3| {
                    let i = M3::diag(x).rotated(axes.matrix()).c;
                    format!("mat3x3f({}, {}, {})", v3s(i[0]), v3s(i[1]), v3s(i[2]))
                };
                let one = v3(1.0 / moments.x, 1.0 / moments.y, 1.0 / moments.z);
                writeln!(s, "        if LOOKS > 1u && taken {{ new{i} = turned_spin(pose{i}, turn{i}, spin{i}, {}, {}); }}", table(moments), table(one)).unwrap();
            }
            writeln!(s, "        let lag{i} = cross(spin{i}, arm{i}) - cross(new{i}, rot(turn{i}, arm{i}));").unwrap();
            for (k, x) in ["x", "y", "z"].iter().enumerate() {
                writeln!(s, "        v[{}] += lag{i}.{x}; v[{}] = new{i}.{x};", d + k, d + 3 + k).unwrap();
            }
        }
        s.push_str("        let kept = v;\n        v = aside;\n        move_joints(false, false);\n        v = kept;\n    }\n");
        if self.extras.bases {
            s.push_str(
                "    for (var i = 0u; i < NBASE; i += 13u) {\n\
                 \x20       for (var k = 0u; k < 3u; k++) { base[i + k] += DT * base[i + 7u + k]; }\n\
                 \x20       let turned = normalize(qmul(rotvec(DT * vec3f(base[i + 10u], base[i + 11u], base[i + 12u])), vec4f(base[i + 4u], base[i + 5u], base[i + 6u], base[i + 3u])));\n\
                 \x20       base[i + 3u] = turned.w; base[i + 4u] = turned.x; base[i + 5u] = turned.y; base[i + 6u] = turned.z;\n    }\n");
        }
        s.push_str("}\n");
    }

    fn outputs(&self, s: &mut String, touches: usize) {
        let nb = self.m.bodies.len();
        s.push_str("fn put(k: u32, x: f32) { outp[k * par.n + env] = x; }\n");
        s.push_str("fn put3(k: u32, x: vec3f) { put(k, x.x); put(k + 1u, x.y); put(k + 2u, x.z); }\n");
        s.push_str("fn outputs() {\n");
        self.kinematics(s, false, true);
        writeln!(s, "    put3(0u, vec3f()); put({}u, 1.0); put3({}u, vec3f());", 3 * nb, 3 * nb + 1).unwrap();
        writeln!(s, "    put3({}u, vec3f()); put3({}u, vec3f());", 7 * nb, 10 * nb).unwrap();
        for b in 1..nb {
            writeln!(s, "    put3({}u, org[{b}] + p{b});", 3 * b).unwrap();
            writeln!(s, "    put({}u, q{b}.w); put3({}u, q{b}.xyz);", 3 * nb + 4 * b, 3 * nb + 4 * b + 1).unwrap();
            writeln!(s, "    put3({}u, vl{b} + cross(va{b}, p{b}));", 7 * nb + 3 * b).unwrap();
            writeln!(s, "    put3({}u, va{b});", 10 * nb + 3 * b).unwrap();
        }
        let at = 13 * nb;
        writeln!(s, "    for (var k = 0u; k < NTOUCH; k++) {{ put3({at}u + 4u * k, touch[k].xyz); put({}u + 4u * k, touch[k].w); }}", at + 3).unwrap();
        let at = at + 4 * touches;
        writeln!(s, "    put({at}u, f32(lost)); put({}u, f32(iterations));", at + 1).unwrap();
        writeln!(s, "    for (var k = 0u; k < NQ; k++) {{ put({}u + k, q[k]); }}", at + 2).unwrap();
        writeln!(s, "    for (var k = 0u; k < NV; k++) {{ put({}u + k, v[k]); }}\n}}", at + 2 + self.m.nq).unwrap();
    }

    /// Velocity of the second body's moving base against the first one's, at a point.
    fn drift(&self, s: &mut String) {
        if !self.extras.bases {
            s.push_str("fn base_drift(a: u32, b: u32, p: vec3f) -> vec3f { return vec3f(); }\n");
            return;
        }
        s.push_str("fn base_speed(body: u32, p: vec3f) -> vec3f {\n    var i = 0u;\n    switch body {\n");
        for b in 1..self.m.bodies.len() {
            if let Some(i) = self.still.iter().position(|x| *x == self.m.root_of(b)) {
                writeln!(s, "        case {b}u: {{ i = {}u; }}", 13 * i).unwrap();
            }
        }
        s.push_str(
            "        default: { return vec3f(); }\n    }\n\
             \x20   let lin = vec3f(base[i + 7u], base[i + 8u], base[i + 9u]);\n\
             \x20   let ang = vec3f(base[i + 10u], base[i + 11u], base[i + 12u]);\n\
             \x20   if all(ang == vec3f()) { return lin; }\n\
             \x20   let r = p - org[body];\n\
             \x20   return lin + (rot(rotvec(ang * DT), r) - r) / DT;\n}\n\
             fn base_drift(a: u32, b: u32, p: vec3f) -> vec3f { return base_speed(b, p) - base_speed(a, p); }\n");
    }
}
