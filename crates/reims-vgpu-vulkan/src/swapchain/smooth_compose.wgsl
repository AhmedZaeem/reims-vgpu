// The window's smooth motion (`smooth_pass.rs`): the frame one refresh shows, at the guest frame's
// size, from the two latest real frames and the optical flow between them, with the guest's
// cursor over it. The warp is `reims-vgpu-window`'s `smooth` module's, pixel for pixel:
// `flow_at`, `consistent`, `interpolation` and `extrapolation`.

struct Params {
    // The frame's size, in pixels.
    size: vec2<u32>,
    // The flow's cells across and down.
    grid: vec2<u32>,
    // The cursor glyph's top left, in the frame's pixels.
    cursor_at: vec2<i32>,
    // The glyph's size; zero draws no cursor.
    cursor_size: vec2<u32>,
    // What the frame is: 0 the previous real frame, 1 between it and the latest at `phase`,
    // 2 the latest carried on by `phase` present intervals.
    kind: u32,
    // `t` between, `s` beyond.
    phase: f32,
    // A flow cell's side, in the frame's pixels.
    cell: f32,
    // A flow vector's pixel, in the frame's pixels: the frame's size over the flow input's.
    scale: f32,
}

var<push_constant> params: Params;
@group(0) @binding(0) var frame_sampler: sampler;
@group(0) @binding(1) var previous: texture_2d<f32>;
@group(0) @binding(2) var latest: texture_2d<f32>;
// The forward flow (previous to latest) and the backward flow (latest to previous), a vector a
// cell, row-major: x in the low 16 bits, y in the high, each S10.5 (1/32 of a flow pixel).
@group(0) @binding(3) var<storage, read> forward: array<u32>;
@group(0) @binding(4) var<storage, read> backward: array<u32>;
// The guest's cursor glyph, RGBA, its alpha straight.
@group(0) @binding(5) var cursor: texture_2d<f32>;
@group(0) @binding(6) var composed: texture_storage_2d<rgba8unorm, write>;
// Per cell, the largest change of its luma between the two frames (`smooth_luma.wgsl`): a cell
// at 0 is still, its vectors zero whatever the accelerator wrote.
@group(0) @binding(7) var<storage, read> changes: array<u32>;

// The largest disagreement between a forward vector and the backward vector where it lands, in
// flow pixels, for the flow to hold up (`smooth::CONSISTENCY_PIXELS`).
const CONSISTENCY: f32 = 1.0;
// How far extrapolation carries the latest frame, in present intervals
// (`smooth::MAX_EXTRAPOLATION`).
const MAX_EXTRAPOLATION: f32 = 1.0;

// One cell's vector in the frame's pixels: forward where `which` is 0, else backward; zero for a
// still cell.
fn cell_vector(which: u32, column: u32, row: u32) -> vec2<f32> {
    let i = row * params.grid.x + column;
    if (changes[i] == 0u) {
        return vec2<f32>(0.0);
    }
    var word: u32;
    if (which == 0u) {
        word = forward[i];
    } else {
        word = backward[i];
    }
    let x = bitcast<i32>(word << 16u) >> 16u;
    let y = bitcast<i32>(word) >> 16u;
    return vec2<f32>(f32(x), f32(y)) / 32.0 * params.scale;
}

// The flow at frame position `p`: bilinear between the four nearest cells' vectors, each at its
// cell's centre, a position past the outer centres taking the nearest edge's (`smooth::flow_at`).
fn flow_at(which: u32, p: vec2<f32>) -> vec2<f32> {
    let last = vec2<f32>(params.grid) - 1.0;
    let g = clamp(p / params.cell - 0.5, vec2<f32>(0.0), max(last, vec2<f32>(0.0)));
    let c0 = vec2<u32>(floor(g));
    let c1 = min(c0 + 1u, params.grid - 1u);
    let f = g - floor(g);
    let top = mix(cell_vector(which, c0.x, c0.y), cell_vector(which, c1.x, c0.y), f.x);
    let bottom = mix(cell_vector(which, c0.x, c1.y), cell_vector(which, c1.x, c1.y), f.x);
    return mix(top, bottom, f.y);
}

// Whether a vector `v` and the opposite flow's vector where it lands agree (`smooth::consistent`).
fn sure(v: vec2<f32>, opposite: vec2<f32>) -> bool {
    return length(v + opposite) <= CONSISTENCY * params.scale;
}

fn sample(frame: texture_2d<f32>, p: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(frame, frame_sampler, p / vec2<f32>(params.size), 0.0).rgb;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= params.size)) {
        return;
    }
    let x = vec2<f32>(id.xy) + 0.5;
    var colour: vec3<f32>;
    if (params.kind == 0u) {
        colour = sample(previous, x);
    } else if (params.kind == 1u) {
        // `smooth::interpolation`: each side sampled along its flow, weighted by the phase; a
        // side whose flow does not hold up drops out, and with both out the nearer real frame,
        // unwarped, has it all.
        let t = clamp(params.phase, 0.0, 1.0);
        let f = flow_at(0u, x);
        let b = flow_at(1u, x);
        let f_sure = sure(f, flow_at(1u, x + f));
        let b_sure = sure(b, flow_at(0u, x + b));
        var p0 = x - t * f;
        var p1 = x - (1.0 - t) * b;
        var w0 = 1.0 - t;
        if (f_sure && !b_sure) {
            w0 = 1.0;
        } else if (!f_sure && b_sure) {
            w0 = 0.0;
        } else if (!f_sure && !b_sure) {
            p0 = x;
            p1 = x;
            w0 = select(0.0, 1.0, t < 0.5);
        }
        colour = sample(previous, p0) * w0 + sample(latest, p1) * (1.0 - w0);
    } else {
        // `smooth::extrapolation`: the latest frame carried on along the last pair's motion; its
        // own pixel where that flow does not hold up.
        let f = flow_at(0u, x);
        let s = clamp(params.phase, 0.0, MAX_EXTRAPOLATION);
        let p = select(x, x - s * f, sure(f, flow_at(1u, x + f)));
        colour = sample(latest, p);
    }
    let at = vec2<i32>(id.xy) - params.cursor_at;
    if (all(at >= vec2<i32>(0)) && all(vec2<u32>(at) < params.cursor_size)) {
        let glyph = textureLoad(cursor, at, 0);
        colour = mix(colour, glyph.rgb, glyph.a);
    }
    textureStore(composed, vec2<i32>(id.xy), vec4<f32>(colour, 1.0));
}
