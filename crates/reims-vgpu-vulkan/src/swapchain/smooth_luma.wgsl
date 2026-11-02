// The window's smooth motion (`smooth_pass.rs`): a real frame's luma, the optical flow's input,
// at the flow's size. Each invocation writes one luma texel from the frame sampled bilinearly at
// its centre: at half the frame's size, the mean of the 2x2 frame pixels under it. Where `compare`
// is set, it also raises its flow cell's word in `changes` to how far that luma moved from the
// previous real frame's at the same place, in 1/255 steps: a cell left at 0 holds the same
// picture in both frames, whatever vector the accelerator writes for it (it writes arbitrary
// ones where the picture has no texture).

struct Params {
    // The luma image's size, in texels.
    size: vec2<u32>,
    // The flow's cells across.
    columns: u32,
    // Nonzero where `previous` is the real frame before `frame`, whose changes are written.
    compare: u32,
}

// A flow cell's side, in luma texels: the session's 4x4 grid (`smooth_pass.rs`'s `GRID`).
const CELL: u32 = 4u;

var<push_constant> params: Params;
@group(0) @binding(0) var frame_sampler: sampler;
@group(0) @binding(1) var frame: texture_2d<f32>;
@group(0) @binding(2) var luma: texture_storage_2d<r8unorm, write>;
@group(0) @binding(3) var previous: texture_2d<f32>;
// Per flow cell, row-major, the largest change of its luma texels; zero before the pass.
@group(0) @binding(4) var<storage, read_write> changes: array<atomic<u32>>;

fn luma_of(texture: texture_2d<f32>, at: vec2<f32>) -> f32 {
    let colour = textureSampleLevel(texture, frame_sampler, at, 0.0).rgb;
    return dot(colour, vec3<f32>(0.299, 0.587, 0.114));
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= params.size)) {
        return;
    }
    let at = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(params.size);
    let y = luma_of(frame, at);
    textureStore(luma, vec2<i32>(id.xy), vec4<f32>(y, 0.0, 0.0, 1.0));
    if (params.compare != 0u) {
        let change = u32(round(abs(y - luma_of(previous, at)) * 255.0));
        if (change != 0u) {
            atomicMax(&changes[(id.y / CELL) * params.columns + id.x / CELL], change);
        }
    }
}
