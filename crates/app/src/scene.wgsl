struct Globals {
    view_proj: mat4x4<f32>,
    sun_proj: mat4x4<f32>,
    eye: vec4<f32>,
}
@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var shadow_map: texture_depth_2d;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;

const SUN = vec3<f32>(0.41, -0.33, 0.85);
const SKY = vec3<f32>(0.50, 0.60, 0.72);

struct In {
    @location(0) p: vec3<f32>,
    @location(1) n: vec3<f32>,
    @location(2) mx: vec3<f32>,
    @location(3) my: vec3<f32>,
    @location(4) mz: vec3<f32>,
    @location(5) mt: vec3<f32>,
    @location(6) color: vec3<f32>,
}

struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
}

fn place(v: In) -> vec3<f32> {
    return v.mx * v.p.x + v.my * v.p.y + v.mz * v.p.z + v.mt;
}

// 1 in sunlight, 0 in shadow, with a 3x3 soft edge.
fn sunlight(world: vec3<f32>, normal: vec3<f32>) -> f32 {
    let p = g.sun_proj * vec4(world + normal * 0.006, 1.0);
    let uv = vec2(0.5 + 0.5 * p.x, 0.5 - 0.5 * p.y);
    var sum = 0.0;
    for (var i = -1; i <= 1; i++) {
        for (var j = -1; j <= 1; j++) {
            let at = uv + vec2(f32(i), f32(j)) / 2048.0;
            sum += textureSampleCompareLevel(shadow_map, shadow_sampler, at, p.z - 0.0002);
        }
    }
    let inside = all(uv > vec2(0.0)) && all(uv < vec2(1.0));
    return select(1.0, sum / 9.0, inside);
}

@vertex
fn object_vs(v: In) -> Out {
    var o: Out;
    o.world = place(v);
    // Inverse-transpose of a rotation with per-axis scale.
    o.normal = v.mx * (v.n.x / dot(v.mx, v.mx))
        + v.my * (v.n.y / dot(v.my, v.my))
        + v.mz * (v.n.z / dot(v.mz, v.mz));
    o.color = v.color;
    o.clip = g.view_proj * vec4(o.world, 1.0);
    return o;
}

@fragment
fn object_fs(v: Out) -> @location(0) vec4<f32> {
    let n = normalize(v.normal);
    let sun = normalize(SUN);
    let eye = normalize(g.eye.xyz - v.world);
    let diffuse = max(dot(n, sun), 0.0) * sunlight(v.world, n);
    let ambient = mix(0.22, 0.45, 0.5 + 0.5 * n.z);
    let shine = pow(max(dot(n, normalize(sun + eye)), 0.0), 48.0) * 0.25;
    let base = pow(v.color, vec3(2.2));
    return vec4(base * (ambient + 0.85 * diffuse) + shine * diffuse, 1.0);
}

@vertex
fn shadow_vs(v: In) -> @builtin(position) vec4<f32> {
    return g.sun_proj * vec4(place(v), 1.0);
}

fn tile(p: vec2<f32>) -> vec3<f32> {
    // Checker of 0.5 m tiles, filtered with the pixel footprint to avoid moire.
    let q = p * 2.0;
    let w = max(fwidth(q), vec2(1e-4));
    let tri = 2.0 * (abs(fract((q - 0.5 * w) * 0.5) - 0.5) - abs(fract((q + 0.5 * w) * 0.5) - 0.5)) / w;
    let c = clamp(0.5 - 0.5 * tri.x * tri.y, 0.0, 1.0);
    return mix(vec3(0.115, 0.135, 0.17), vec3(0.17, 0.195, 0.235), c);
}

fn fog(color: vec3<f32>, world: vec3<f32>) -> vec4<f32> {
    let d = distance(world, g.eye.xyz);
    return vec4(mix(color, SKY, 1.0 - exp(-d * d * 0.0012)), 1.0);
}

@vertex
fn ground_vs(@builtin(vertex_index) i: u32) -> Out {
    var corners = array<vec2<f32>, 6>(
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0),
    );
    var o: Out;
    o.world = vec3(corners[i] * 120.0 + g.eye.xy, 0.0);
    o.normal = vec3(0.0, 0.0, 1.0);
    o.color = vec3(0.0);
    o.clip = g.view_proj * vec4(o.world, 1.0);
    return o;
}

@vertex
fn terrain_vs(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>) -> Out {
    var o: Out;
    o.world = p;
    o.normal = n;
    o.color = vec3(0.0);
    o.clip = g.view_proj * vec4(p, 1.0);
    return o;
}

// Flat ground and terrain. Light is relative to level ground, so flat areas match.
@fragment
fn ground_fs(v: Out) -> @location(0) vec4<f32> {
    let n = normalize(v.normal);
    let sun = normalize(SUN);
    let lit = max(dot(n, sun), 0.0) / sun.z * sunlight(v.world, n);
    return fog(tile(v.world.xy) * (0.42 + 0.58 * lit), v.world);
}
