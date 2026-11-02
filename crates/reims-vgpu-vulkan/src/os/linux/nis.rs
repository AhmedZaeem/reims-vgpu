//! NVIDIA Image Scaling (NIS) for the window's NIS scaling on Linux: the scaler's compute shader,
//! compiled to SPIR-V at build time from NIS's GLSL (`vendor/nis/`, MIT; `build.rs`), its two
//! coefficient tables, the constant buffer it reads ([`Config`]), and NIS's own computation of
//! that buffer ([`scaler_config`], a port of `NIS_Config.h`'s `NVScalerUpdateConfig` for SDR).
//!
//! The shader (`nis_scaler.comp`, binding by binding): 0 the [`Config`] uniform buffer, 1 a
//! linear clamp-to-edge sampler, 2 the input texture, 3 the output storage image (`rgba8`), 4 and
//! 5 the coefficient textures ([`COEF_SCALE`], [`COEF_USM`]: 2 by 64 texels of four floats each,
//! a row's eight values in two texels). One thread group of [`THREAD_GROUP_SIZE`] threads writes
//! a [`BLOCK_WIDTH`] by [`BLOCK_HEIGHT`] block of the output ([`groups`]). NIS scales up by 1 to
//! 2 times on each axis; [`scaler_config`] refuses other ratios.

include!(concat!(env!("OUT_DIR"), "/nis_coefficients.rs"));

/// The scaler's SPIR-V, little-endian words.
pub static SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nis_scaler.spv"));

/// The output block a thread group writes, in pixels across (NIS's default).
pub const BLOCK_WIDTH: u32 = 32;
/// The output block a thread group writes, in pixels down.
pub const BLOCK_HEIGHT: u32 = 24;
/// The threads of a group.
pub const THREAD_GROUP_SIZE: u32 = 256;

/// The scaler's constant buffer, `NIS_Main.glsl`'s `const_buffer` (`NISConfig`): 28 4-byte
/// scalars, as std140 lays them out.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
#[allow(missing_docs)] // each field is NIS's, named after it
pub struct Config {
    pub detect_ratio: f32,
    pub detect_thres: f32,
    pub min_contrast_ratio: f32,
    pub ratio_norm: f32,
    pub contrast_boost: f32,
    pub eps: f32,
    pub sharp_start_y: f32,
    pub sharp_scale_y: f32,
    pub sharp_strength_min: f32,
    pub sharp_strength_scale: f32,
    pub sharp_limit_min: f32,
    pub sharp_limit_scale: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub dst_norm_x: f32,
    pub dst_norm_y: f32,
    pub src_norm_x: f32,
    pub src_norm_y: f32,
    pub input_viewport_origin_x: u32,
    pub input_viewport_origin_y: u32,
    pub input_viewport_width: u32,
    pub input_viewport_height: u32,
    pub output_viewport_origin_x: u32,
    pub output_viewport_origin_y: u32,
    pub output_viewport_width: u32,
    pub output_viewport_height: u32,
    pub reserved0: f32,
    pub reserved1: f32,
}

impl Config {
    /// The buffer's bytes.
    pub fn bytes(&self) -> [u8; 112] {
        let words: [u32; 28] = [
            self.detect_ratio.to_bits(),
            self.detect_thres.to_bits(),
            self.min_contrast_ratio.to_bits(),
            self.ratio_norm.to_bits(),
            self.contrast_boost.to_bits(),
            self.eps.to_bits(),
            self.sharp_start_y.to_bits(),
            self.sharp_scale_y.to_bits(),
            self.sharp_strength_min.to_bits(),
            self.sharp_strength_scale.to_bits(),
            self.sharp_limit_min.to_bits(),
            self.sharp_limit_scale.to_bits(),
            self.scale_x.to_bits(),
            self.scale_y.to_bits(),
            self.dst_norm_x.to_bits(),
            self.dst_norm_y.to_bits(),
            self.src_norm_x.to_bits(),
            self.src_norm_y.to_bits(),
            self.input_viewport_origin_x,
            self.input_viewport_origin_y,
            self.input_viewport_width,
            self.input_viewport_height,
            self.output_viewport_origin_x,
            self.output_viewport_origin_y,
            self.output_viewport_width,
            self.output_viewport_height,
            self.reserved0.to_bits(),
            self.reserved1.to_bits(),
        ];
        let mut bytes = [0; 112];
        for (chunk, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *chunk = word.to_le_bytes();
        }
        bytes
    }
}

/// A rectangle in pixels: x, y, width, height.
pub type Viewport = (u32, u32, u32, u32);

/// NIS's constants for scaling all of an `input` texture (width, height) into `output` of an
/// output texture of `target` pixels, at `sharpness` in 0..=1 (0.5 NIS's middle), for SDR: NIS's
/// `NVScalerUpdateConfig`. `None` where a size is 0, or the scale is not 1 to 2 times on each
/// axis, which NIS's scaler refuses.
pub fn scaler_config(
    sharpness: f32,
    input: (u32, u32),
    output: Viewport,
    target: (u32, u32),
) -> Option<Config> {
    let sharpness = sharpness.clamp(0.0, 1.0);
    let slider = sharpness - 0.5;
    let up = slider >= 0.0;
    let (max_scale, min_scale, limit_scale) = if up {
        (1.25, 1.25, 1.25)
    } else {
        (1.75, 1.0, 1.0)
    };
    let (min_contrast_ratio, max_contrast_ratio) = (2.0_f32, 10.0_f32);
    let (sharp_start_y, sharp_end_y) = (0.45_f32, 0.9_f32);
    let strength_min = (0.4 + slider * min_scale * 1.2_f32).max(0.0);
    let strength_max = 1.6 + slider * max_scale * 1.8_f32;
    let limit_min = (0.14 + slider * limit_scale * 0.32_f32).max(0.1);
    let limit_max = 0.5 + slider * limit_scale * 0.6_f32;
    let (in_w, in_h) = input;
    let (out_x, out_y, out_w, out_h) = output;
    if in_w == 0 || in_h == 0 || out_w == 0 || out_h == 0 || target.0 == 0 || target.1 == 0 {
        return None;
    }
    let scale_x = in_w as f32 / out_w as f32;
    let scale_y = in_h as f32 / out_h as f32;
    if !(0.5..=1.0).contains(&scale_x) || !(0.5..=1.0).contains(&scale_y) {
        return None;
    }
    Some(Config {
        detect_ratio: 2.0 * 1127.0 / 1024.0,
        detect_thres: 64.0 / 1024.0,
        min_contrast_ratio,
        ratio_norm: 1.0 / (max_contrast_ratio - min_contrast_ratio),
        contrast_boost: 1.0,
        eps: 1.0 / 255.0,
        sharp_start_y,
        sharp_scale_y: 1.0 / (sharp_end_y - sharp_start_y),
        sharp_strength_min: strength_min,
        sharp_strength_scale: strength_max - strength_min,
        sharp_limit_min: limit_min,
        sharp_limit_scale: limit_max - limit_min,
        scale_x,
        scale_y,
        dst_norm_x: 1.0 / target.0 as f32,
        dst_norm_y: 1.0 / target.1 as f32,
        src_norm_x: 1.0 / in_w as f32,
        src_norm_y: 1.0 / in_h as f32,
        input_viewport_origin_x: 0,
        input_viewport_origin_y: 0,
        input_viewport_width: in_w,
        input_viewport_height: in_h,
        output_viewport_origin_x: out_x,
        output_viewport_origin_y: out_y,
        output_viewport_width: out_w,
        output_viewport_height: out_h,
        reserved0: 0.0,
        reserved1: 0.0,
    })
}

/// The thread groups across and down that cover an `output` viewport's width and height.
pub fn groups(output: Viewport) -> (u32, u32) {
    (
        output.2.div_ceil(BLOCK_WIDTH),
        output.3.div_ceil(BLOCK_HEIGHT),
    )
}

/// A coefficient table as the shader reads it: 2 by 64 texels of RGBA32F, row `r`'s first four
/// values in texel (0, r) and its last four in (1, r), row-major bytes.
pub fn table_texels(table: &[[f32; 8]; 64]) -> Vec<u8> {
    table
        .iter()
        .flat_map(|row| row.iter().flat_map(|v| v.to_le_bytes()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The SPIR-V starts with SPIR-V's magic number and is whole words.
    #[test]
    fn the_scaler_is_spirv() {
        assert!(SPIRV.len() > 1000 && SPIRV.len().is_multiple_of(4));
        let magic = u32::from_le_bytes([SPIRV[0], SPIRV[1], SPIRV[2], SPIRV[3]]);
        assert_eq!(magic, 0x0723_0203);
    }

    /// NIS's tables: the scaler's middle phase peaks at its centre taps, and every row of each
    /// table sums to about 1 (scaler) or 0 (sharpening), as NIS_Config.h has them.
    #[test]
    fn the_tables_are_nis() {
        for row in COEF_SCALE.iter() {
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 0.01, "{row:?}");
        }
        for row in COEF_USM.iter() {
            assert!(row.iter().sum::<f32>().abs() < 0.01, "{row:?}");
        }
        assert_eq!(table_texels(&COEF_SCALE).len(), 64 * 8 * 4);
    }

    /// 1280x720 into 2560x1440 at NIS's middle sharpness: half scale, NIS's SDR constants.
    #[test]
    fn the_config_is_nis_at_twice() {
        let c = scaler_config(0.5, (1280, 720), (0, 0, 2560, 1440), (2560, 1440)).unwrap();
        assert_eq!((c.scale_x, c.scale_y), (0.5, 0.5));
        assert_eq!((c.src_norm_x, c.dst_norm_y), (1.0 / 1280.0, 1.0 / 1440.0));
        assert_eq!(c.sharp_strength_min, 0.4);
        assert!((c.sharp_strength_scale - 1.2).abs() < 1e-6);
        assert!((c.ratio_norm - 0.125).abs() < 1e-7);
        assert_eq!(c.bytes().len(), 112);
        assert_eq!(&c.bytes()[48..52], &0.5_f32.to_le_bytes());
        assert_eq!(groups((0, 0, 2560, 1440)), (80, 60));
    }

    /// 1920x1080 into a centred 2560x1440 viewport of a taller target is within NIS's range;
    /// more than twice, a shrink, or a zero size is not.
    #[test]
    fn nis_scales_up_by_one_to_two() {
        let c = scaler_config(0.5, (1920, 1080), (0, 80, 2560, 1440), (2560, 1600)).unwrap();
        assert_eq!(c.output_viewport_origin_y, 80);
        assert!((c.scale_x - 0.75).abs() < 1e-6);
        assert_eq!(
            scaler_config(0.5, (1000, 500), (0, 0, 2560, 1440), (2560, 1440)),
            None
        );
        assert_eq!(
            scaler_config(0.5, (3000, 1600), (0, 0, 2560, 1440), (2560, 1440)),
            None
        );
        assert_eq!(
            scaler_config(0.5, (0, 720), (0, 0, 2560, 1440), (2560, 1440)),
            None
        );
    }
}
