//! The window's smooth motion in the swapchain's post stage, on Linux (`REIMS_VGPU_WINDOW_SMOOTH`,
//! `reims-vgpu-window`'s `smooth` module, which decides what each refresh shows): the guest's
//! real frames kept, the optical flow between the last two, and the frames made from them.
//!
//! - **History.** Each real frame is drawn, without the guest's cursor, into the next of
//!   [`HISTORY`] textures of the runtime's ([`Swapchain::staging_texture`](super::Swapchain)),
//!   whose command buffer signals the texture's binary semaphore.
//! - **Measure.** On the presenting queue, waiting for that semaphore: the frame's luma
//!   (`smooth_luma.wgsl`) at the flow's size (half the frame's each way above 1920x1080), copied
//!   into the optical-flow session's reference image after the reference before it moved to the
//!   input image, and per flow cell the largest change of that luma from the previous real
//!   frame's, into a host-visible buffer, two pairs' worth: a cell that did not change is still
//!   for the gate and the compose, since the accelerator writes arbitrary vectors where the
//!   picture has no texture, between identical frames too (measured on an RTX A5000 Laptop, at
//!   each performance level: a blank pair's cells read 49 to 61 pixels on average, 0.1% of them
//!   consistent). Then on the device's optical-flow queue
//!   ([`rt::Device::with_optical_flow_queue`]): `VK_NV_optical_flow`'s execute, both directions, on
//!   a 4x4 grid at its fastest, and both flows copied into host-visible buffers, two pairs' worth,
//!   which the compose pass reads and the CPU reads for the gate ([`SmoothPass::flow`]).
//! - **Compose** (`smooth_compose.wgsl`): the frame one refresh shows at the guest frame's size,
//!   the previous real frame, or one between it and the latest, or the latest carried on, with
//!   the guest's cursor drawn last, into an image of the post-stage slot's own, which the post
//!   stage then blits or scales by NIS into the swapchain's image.
//!
//! The steps are ordered by two timeline semaphores: `measured`, which frame `n`'s luma submission
//! signals at `2n + 1` and its optical flow at `2n + 2`, and `composed`, which each compose
//! signals one higher. A texture, a pair's buffers, or the cursor's image is written again only
//! once the CPU has seen every compose that read it complete.

use ash::vk;
use metal2vulkan_runtime as rt;
use reims_vgpu_core::platform::Handle as _;

use super::raw::{Owned, color_range, image_info, memory_type, view_info};
use crate::gpu::resource::VulkanTexture;

/// The luma pass's SPIR-V (`build.rs`).
static LUMA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/smooth_luma.spv"));
/// The compose pass's SPIR-V (`build.rs`).
static COMPOSE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/smooth_compose.spv"));

/// Real frames kept: the two of the latest pair, and the one the next is drawn into.
pub(super) const HISTORY: usize = 3;
/// A flow cell's side, in flow-input pixels: the session's 4x4 grid.
const GRID: u32 = 4;
/// The largest frame, in pixels, whose flow is measured at its own size; a larger one is measured
/// at half its size each way.
const FULL_SIZE_FLOW: u32 = 1920 * 1080;
/// The post-stage slots the descriptor pool has compose sets for: more than any swapchain's
/// images.
const MAX_SLOTS: u32 = 16;
/// How long the CPU waits for the GPU before it gives a step up.
const WAIT_NS: u64 = 1_000_000_000;
/// The compose pass's push constants, `smooth_compose.wgsl`'s `Params`, in bytes.
const COMPOSE_PARAMS: u32 = 48;
/// The luma pass's push constants, `smooth_luma.wgsl`'s `Params`, in bytes.
const LUMA_PARAMS: u32 = 16;

/// What one refresh's composed frame is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Composed {
    /// The real frame before the latest, as it is: interpolation's delay.
    Previous,
    /// The frame at phase `t` in (0, 1) between the previous real frame and the latest.
    Between(f32),
    /// The latest real frame carried on by `s` present intervals.
    Beyond(f32),
}

/// The guest's cursor as the compose pass draws it, a glyph pixel to a frame pixel.
#[derive(Clone, Copy, Debug)]
pub struct ComposeCursor<'a> {
    /// What tells one glyph from another: the same for the same glyph.
    pub id: usize,
    /// The glyph's size, in pixels.
    pub size: (u32, u32),
    /// Its pixels, `size.0 * 4` bytes a row, RGBA, the alpha straight; rows the bytes do not
    /// reach are transparent.
    pub rgba: &'a [u8],
    /// Where its top left goes, in the frame's pixels.
    pub at: (i32, i32),
}

/// The newest pair's flow, as the CPU reads it ([`SmoothPass::flow`]): a vector a cell, x in the
/// low 16 bits and y in the high, each S10.5 in flow-input pixels.
#[derive(Clone, Copy, Debug)]
pub struct PairFlow<'a> {
    /// From the previous real frame to the latest.
    pub forward: &'a [u32],
    /// From the latest real frame to the previous.
    pub backward: &'a [u32],
    /// Per cell, the largest change of its luma between the two frames, in 1/255 steps
    /// (`smooth_luma.wgsl`): a cell at 0 holds the same picture in both, and is still whatever
    /// its vectors say, as the compose pass takes it.
    pub changes: &'a [u32],
    /// Cells across and down.
    pub grid: (u32, u32),
    /// A cell's side, in the frame's pixels.
    pub cell: f32,
    /// A flow pixel, in the frame's pixels.
    pub scale: f32,
}

/// A host-visible, coherent buffer shared among queue families, mapped.
#[derive(Clone, Copy)]
struct Mapped {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    at: *mut u8,
    len: u64,
}

impl Default for Mapped {
    fn default() -> Mapped {
        Mapped {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            at: std::ptr::null_mut(),
            len: 0,
        }
    }
}

impl Mapped {
    /// A buffer of `len` bytes for `usage`, concurrent among `families` where more than one.
    fn new(
        vk: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        len: u64,
        usage: vk::BufferUsageFlags,
        families: &[u32],
    ) -> Option<Mapped> {
        let mut info = vk::BufferCreateInfo::default()
            .size(len.max(4))
            .usage(usage);
        if families.len() > 1 {
            info = info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families);
        }
        let mut made = Mapped {
            len,
            ..Mapped::default()
        };
        // SAFETY: valid create infos on the runtime's live device; on a refusal what was made
        // goes.
        let result = unsafe {
            (|| -> Result<(), vk::Result> {
                made.buffer = vk.create_buffer(&info, None)?;
                let needs = vk.get_buffer_memory_requirements(made.buffer);
                let host =
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
                let kind = memory_type(memory, needs.memory_type_bits, host)
                    .ok_or(vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;
                let alloc = vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(kind);
                made.memory = vk.allocate_memory(&alloc, None)?;
                vk.bind_buffer_memory(made.buffer, made.memory, 0)?;
                made.at = vk
                    .map_memory(made.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?
                    .cast::<u8>();
                Ok(())
            })()
        };
        match result {
            Ok(()) => Some(made),
            Err(e) => {
                log::warn!(target: "reims_vgpu_vulkan::swapchain", "smooth motion: a buffer: {e}");
                made.destroy(vk);
                None
            }
        }
    }

    /// Its bytes as 32-bit words.
    ///
    /// # Safety
    ///
    /// No GPU work writes the buffer while the slice lives.
    unsafe fn words(&self) -> &[u32] {
        if self.at.is_null() {
            return &[];
        }
        let len = usize::try_from(self.len / 4).unwrap_or(0);
        // SAFETY: the mapping is the buffer's whole memory, at least `len` bytes, 4-aligned (a
        // mapping is aligned to `minMemoryMapAlignment`); the caller's contract.
        unsafe { std::slice::from_raw_parts(self.at.cast::<u32>(), len) }
    }

    fn destroy(&self, vk: &ash::Device) {
        // SAFETY: nothing pending uses it; null handles are ignored, and freeing the memory
        // unmaps it.
        unsafe {
            vk.destroy_buffer(self.buffer, None);
            vk.free_memory(self.memory, None);
        }
    }
}

/// A compute pipeline of one SPIR-V module, one descriptor set layout and push constants.
#[derive(Clone, Copy, Default)]
struct Pass {
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Pass {
    /// The pass of `spirv`, its bindings `bindings` (each one descriptor of its type, numbered
    /// from 0), `push` bytes of push constants; `None` where any is refused (what was made goes).
    fn new(
        vk: &ash::Device,
        spirv: &[u8],
        bindings: &[vk::DescriptorType],
        push: u32,
    ) -> Option<Pass> {
        let mut pass = Pass::default();
        match pass.make(vk, spirv, bindings, push) {
            Ok(()) => Some(pass),
            Err(e) => {
                log::warn!(target: "reims_vgpu_vulkan::swapchain", "smooth motion: a pipeline: {e}");
                pass.destroy(vk);
                None
            }
        }
    }

    fn make(
        &mut self,
        vk: &ash::Device,
        spirv: &[u8],
        bindings: &[vk::DescriptorType],
        push: u32,
    ) -> Result<(), vk::Result> {
        let words: Vec<u32> = spirv
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let bindings: Vec<_> = (0u32..)
            .zip(bindings)
            .map(|(n, &kind)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(n)
                    .descriptor_type(kind)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(push)];
        // SAFETY: valid create infos on the runtime's live device; on a refusal the caller
        // destroys what was made.
        unsafe {
            self.module =
                vk.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
            self.set_layout = vk.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let layouts = [self.set_layout];
            self.layout = vk.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&ranges),
                None,
            )?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(self.module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout);
            self.pipeline = vk
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
                .map_err(|(_, e)| e)?
                .into_iter()
                .next()
                .unwrap_or_default();
        }
        Ok(())
    }

    fn destroy(&self, vk: &ash::Device) {
        // SAFETY: nothing pending uses them; null handles are ignored.
        unsafe {
            vk.destroy_pipeline(self.pipeline, None);
            vk.destroy_pipeline_layout(self.layout, None);
            vk.destroy_descriptor_set_layout(self.set_layout, None);
            vk.destroy_shader_module(self.module, None);
        }
    }
}

/// One real frame's texture of the history.
struct History {
    /// The runtime's texture the frame is drawn into, BGRA8.
    texture: VulkanTexture,
    /// A view of its image.
    view: vk::ImageView,
    /// The binary semaphore the frame's command buffer signals.
    semaphore: vk::Semaphore,
    /// The luma pass's descriptor set over it.
    set: vk::DescriptorSet,
    /// The `composed` value of the last compose that read it.
    composed: u64,
}

/// One post-stage slot's compose objects.
struct Slot {
    set: vk::DescriptorSet,
    /// The composed frame, RGBA8, at the frame's size.
    output: Owned,
}

/// The cursor's glyph image.
#[derive(Default)]
struct Cursor {
    image: Owned,
    size: (u32, u32),
    /// The glyph it holds, once uploaded.
    id: Option<usize>,
    staging: Mapped,
    /// The next compose uploads the staging buffer into the image.
    upload: bool,
    /// The image rests in `SHADER_READ_ONLY_OPTIMAL`.
    ready: bool,
    /// The `composed` value of the last compose that read it.
    composed: u64,
}

/// The stage (module doc), for frames of one size.
pub(super) struct SmoothPass {
    /// The frame's size, in pixels.
    size: (u32, u32),
    /// The flow input's size, and a flow pixel in frame pixels.
    flow_size: (u32, u32),
    scale: u32,
    /// The flow's cells across and down.
    grid: (u32, u32),
    present_family: u32,
    flow_family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    flow: ash::nv::optical_flow::Device,
    session: vk::OpticalFlowSessionNV,
    /// Command pools of the presenting queue's family and of the optical-flow family.
    pool: vk::CommandPool,
    flow_pool: vk::CommandPool,
    /// Per history texture, the luma submission's command buffer and fence, and whether it is
    /// pending.
    luma_work: [(vk::CommandBuffer, vk::Fence, bool); HISTORY],
    /// Per pair parity, the optical flow submission's.
    flow_work: [(vk::CommandBuffer, vk::Fence, bool); 2],
    measured: vk::Semaphore,
    composed: vk::Semaphore,
    composed_count: u64,
    sampler: vk::Sampler,
    luma_pass: Pass,
    compose_pass: Pass,
    descriptors: vk::DescriptorPool,
    luma: Owned,
    /// The session's input and reference images (R8), and its forward and backward flows.
    flow_input: Owned,
    flow_reference: Owned,
    flow_forward: Owned,
    flow_backward: Owned,
    /// Per pair parity, the forward and backward flows as the CPU and the compose pass read them.
    flows: [[Mapped; 2]; 2],
    /// Per pair parity, each cell's largest luma change between the pair's frames, as the CPU and
    /// the compose pass read them ([`PairFlow::changes`]).
    changes: [Mapped; 2],
    /// Per pair parity, the `composed` value of the last compose that read its flows and changes.
    flows_composed: [u64; 2],
    history: Vec<History>,
    /// Real frames measured: the next is frame `frames`.
    frames: u64,
    /// The newest pair whose flow [`SmoothPass::flow`] gave.
    reported: Option<u64>,
    cursor: Cursor,
    slots: Vec<Option<Slot>>,
}

// SAFETY: the mapped pointers are the stage's own memory, used only by the thread that owns the
// swapchain, one call at a time.
unsafe impl Send for SmoothPass {}

/// `measured`'s value once frame `n`'s luma is in the session's reference image.
fn luma_done(n: u64) -> u64 {
    2 * n + 1
}

/// `measured`'s value once the flow between frames `n - 1` and `n` is in its buffers (for frame
/// 0, once its luma is in).
fn flow_done(n: u64) -> u64 {
    2 * n + 2
}

/// The flow's input size for a frame of `size`, and a flow pixel in frame pixels.
pub(super) fn flow_size(size: (u32, u32)) -> ((u32, u32), u32) {
    if size.0.saturating_mul(size.1) > FULL_SIZE_FLOW {
        ((size.0.div_ceil(2), size.1.div_ceil(2)), 2)
    } else {
        (size, 1)
    }
}

/// An image memory barrier of all of `image`.
fn barrier(
    image: vk::Image,
    (from, src): (vk::ImageLayout, vk::AccessFlags),
    (to, dst): (vk::ImageLayout, vk::AccessFlags),
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .src_access_mask(src)
        .dst_access_mask(dst)
        .old_layout(from)
        .new_layout(to)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(color_range())
}

/// A copy of all of a `size` colour image's one layer.
fn whole_image(size: (u32, u32)) -> vk::Extent3D {
    vk::Extent3D {
        width: size.0,
        height: size.1,
        depth: 1,
    }
}

fn layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1)
}

/// The things the stage is made on.
pub(super) struct Made<'a> {
    pub(super) vk: &'a ash::Device,
    pub(super) handles: &'a rt::DeviceHandles<'a>,
    pub(super) memory: vk::PhysicalDeviceMemoryProperties,
    pub(super) present_family: u32,
    pub(super) flow_family: u32,
    /// The history's textures, of the frame's size.
    pub(super) textures: Vec<VulkanTexture>,
}

impl SmoothPass {
    /// The stage for frames of `size`, on `made`'s device; `None` where the device refuses any of
    /// it, or answers no optical flow for R8 frames into S10.5 flows (what was made goes).
    pub(super) fn new(size: (u32, u32), made: Made<'_>) -> Option<SmoothPass> {
        let (flow_size, scale) = flow_size(size);
        let grid = (flow_size.0.div_ceil(GRID), flow_size.1.div_ceil(GRID));
        let mut pass = SmoothPass {
            size,
            flow_size,
            scale,
            grid,
            present_family: made.present_family,
            flow_family: made.flow_family,
            memory: made.memory,
            flow: ash::nv::optical_flow::Device::new(made.handles.instance, made.vk),
            session: vk::OpticalFlowSessionNV::null(),
            pool: vk::CommandPool::null(),
            flow_pool: vk::CommandPool::null(),
            luma_work: [(vk::CommandBuffer::null(), vk::Fence::null(), false); HISTORY],
            flow_work: [(vk::CommandBuffer::null(), vk::Fence::null(), false); 2],
            measured: vk::Semaphore::null(),
            composed: vk::Semaphore::null(),
            composed_count: 0,
            sampler: vk::Sampler::null(),
            luma_pass: Pass::default(),
            compose_pass: Pass::default(),
            descriptors: vk::DescriptorPool::null(),
            luma: Owned::default(),
            flow_input: Owned::default(),
            flow_reference: Owned::default(),
            flow_forward: Owned::default(),
            flow_backward: Owned::default(),
            flows: [[Mapped::default(); 2]; 2],
            changes: [Mapped::default(); 2],
            flows_composed: [0; 2],
            history: Vec::new(),
            frames: 0,
            reported: None,
            cursor: Cursor::default(),
            slots: Vec::new(),
        };
        match pass.make(&made) {
            Some(()) => Some(pass),
            None => {
                pass.destroy(made.vk);
                None
            }
        }
    }

    /// Makes the stage's objects ([`SmoothPass::new`]).
    fn make(&mut self, made: &Made<'_>) -> Option<()> {
        let vk = made.vk;
        let families = [self.present_family, self.flow_family];
        let flow_formats =
            ash::nv::optical_flow::Instance::new(made.handles.entry, made.handles.instance);
        let formats = |usage: vk::OpticalFlowUsageFlagsNV| -> Vec<vk::Format> {
            let info = vk::OpticalFlowImageFormatInfoNV::default().usage(usage);
            let f = flow_formats
                .fp()
                .get_physical_device_optical_flow_image_formats_nv;
            let mut count = 0u32;
            // SAFETY: the physical device is the instance's, and lists `VK_NV_optical_flow`,
            // which the device enabled (its optical-flow queue says so).
            let r = unsafe {
                f(
                    made.handles.physical_device,
                    &info,
                    &mut count,
                    std::ptr::null_mut(),
                )
            };
            if r != vk::Result::SUCCESS {
                return Vec::new();
            }
            let mut answers =
                vec![vk::OpticalFlowImageFormatPropertiesNV::default(); count as usize];
            // SAFETY: as above, with room for `count` answers.
            let r = unsafe {
                f(
                    made.handles.physical_device,
                    &info,
                    &mut count,
                    answers.as_mut_ptr(),
                )
            };
            if r != vk::Result::SUCCESS {
                return Vec::new();
            }
            answers
                .iter()
                .take(count as usize)
                .map(|a| a.format)
                .collect()
        };
        let input = vk::OpticalFlowUsageFlagsNV::INPUT;
        let output = vk::OpticalFlowUsageFlagsNV::OUTPUT;
        let vector = vk::Format::R16G16_S10_5_NV;
        if !formats(input).contains(&vk::Format::R8_UNORM) || !formats(output).contains(&vector) {
            log::warn!(target: "reims_vgpu_vulkan::swapchain", "smooth motion: the device's optical flow takes no R8 frames into S10.5 flows");
            return None;
        }
        let flow_image = |format, size, usage, flow_usage| {
            let mut of = vk::OpticalFlowImageFormatInfoNV::default().usage(flow_usage);
            let info = image_info(format, size, usage)
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&families)
                .push_next(&mut of);
            Owned::of(vk, &self.memory, &info)
        };
        // Each image takes only the copies it takes part in: the input is copied into, the
        // reference into and out of (to the input), and the flows out of.
        let (into, out) = (
            vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageUsageFlags::TRANSFER_SRC,
        );
        self.flow_input = flow_image(vk::Format::R8_UNORM, self.flow_size, into, input)?;
        self.flow_reference = flow_image(vk::Format::R8_UNORM, self.flow_size, into | out, input)?;
        self.flow_forward = flow_image(vector, self.grid, out, output)?;
        self.flow_backward = flow_image(vector, self.grid, out, output)?;
        self.luma = Owned::new(
            vk,
            &self.memory,
            vk::Format::R8_UNORM,
            self.flow_size,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        let cells = u64::from(self.grid.0) * u64::from(self.grid.1) * 4;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        for parity in &mut self.flows {
            for side in parity {
                *side = Mapped::new(vk, &self.memory, cells, usage, &families)?;
            }
        }
        for changes in &mut self.changes {
            *changes = Mapped::new(vk, &self.memory, cells, usage, &[self.present_family])?;
        }
        let session = vk::OpticalFlowSessionCreateInfoNV::default()
            .width(self.flow_size.0)
            .height(self.flow_size.1)
            .image_format(vk::Format::R8_UNORM)
            .flow_vector_format(vector)
            .output_grid_size(vk::OpticalFlowGridSizeFlagsNV::TYPE_4X4)
            .performance_level(vk::OpticalFlowPerformanceLevelNV::FAST)
            .flags(vk::OpticalFlowSessionCreateFlagsNV::BOTH_DIRECTIONS);
        let fp = self.flow.fp();
        // SAFETY: a valid create info on the device, which enabled `opticalFlow`.
        let r = unsafe {
            (fp.create_optical_flow_session_nv)(
                vk.handle(),
                &session,
                std::ptr::null(),
                &mut self.session,
            )
        };
        if r != vk::Result::SUCCESS {
            log::warn!(target: "reims_vgpu_vulkan::swapchain", "smooth motion: vkCreateOpticalFlowSessionNV: {r}");
            return None;
        }
        use vk::OpticalFlowSessionBindingPointNV as Point;
        for (point, image) in [
            (Point::INPUT, self.flow_input.view),
            (Point::REFERENCE, self.flow_reference.view),
            (Point::FLOW_VECTOR, self.flow_forward.view),
            (Point::BACKWARD_FLOW_VECTOR, self.flow_backward.view),
        ] {
            // SAFETY: the session and the view are the stage's, of images made for its usage.
            let r = unsafe {
                (fp.bind_optical_flow_session_image_nv)(
                    vk.handle(),
                    self.session,
                    point,
                    image,
                    vk::ImageLayout::GENERAL,
                )
            };
            if r != vk::Result::SUCCESS {
                log::warn!(target: "reims_vgpu_vulkan::swapchain", "smooth motion: vkBindOpticalFlowSessionImageNV: {r}");
                return None;
            }
        }
        // SAFETY: valid create infos on the runtime's live device; on a refusal the caller
        // destroys what was made.
        unsafe {
            let pool = |family| {
                vk.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                        .queue_family_index(family),
                    None,
                )
            };
            self.pool = pool(self.present_family).ok()?;
            self.flow_pool = pool(self.flow_family).ok()?;
            let buffers = |pool, count| {
                vk.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(count),
                )
            };
            let luma = buffers(self.pool, HISTORY as u32).ok()?;
            let flow = buffers(self.flow_pool, 2).ok()?;
            for (work, cb) in self.luma_work.iter_mut().zip(luma) {
                work.0 = cb;
                work.1 = vk
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .ok()?;
            }
            for (work, cb) in self.flow_work.iter_mut().zip(flow) {
                work.0 = cb;
                work.1 = vk
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .ok()?;
            }
            let timeline = || {
                let mut kind = vk::SemaphoreTypeCreateInfo::default()
                    .semaphore_type(vk::SemaphoreType::TIMELINE)
                    .initial_value(0);
                vk.create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                    None,
                )
            };
            self.measured = timeline().ok()?;
            self.composed = timeline().ok()?;
            let sampler = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            self.sampler = vk.create_sampler(&sampler, None).ok()?;
            let sets = HISTORY as u32 + MAX_SLOTS;
            let sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLER,
                    descriptor_count: sets,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLED_IMAGE,
                    descriptor_count: 2 * HISTORY as u32 + 3 * MAX_SLOTS,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_IMAGE,
                    descriptor_count: sets,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: HISTORY as u32 + 3 * MAX_SLOTS,
                },
            ];
            self.descriptors = vk
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(sets)
                        .pool_sizes(&sizes),
                    None,
                )
                .ok()?;
        }
        use vk::DescriptorType as D;
        self.luma_pass = Pass::new(
            vk,
            LUMA,
            &[
                D::SAMPLER,
                D::SAMPLED_IMAGE,
                D::STORAGE_IMAGE,
                D::SAMPLED_IMAGE,
                D::STORAGE_BUFFER,
            ],
            LUMA_PARAMS,
        )?;
        self.compose_pass = Pass::new(
            vk,
            COMPOSE,
            &[
                D::SAMPLER,
                D::SAMPLED_IMAGE,
                D::SAMPLED_IMAGE,
                D::STORAGE_BUFFER,
                D::STORAGE_BUFFER,
                D::SAMPLED_IMAGE,
                D::STORAGE_IMAGE,
                D::STORAGE_BUFFER,
            ],
            COMPOSE_PARAMS,
        )?;
        for texture in &made.textures {
            // SAFETY: the runtime keeps owning the texture's image; the history holds the
            // texture for as long as the view lives.
            let image = unsafe { texture.raw.vk_image() }?;
            // SAFETY: a live BGRA8 image (`Swapchain::staging_texture`); valid create infos.
            let view = unsafe {
                vk.create_image_view(&view_info(image, vk::Format::B8G8R8A8_UNORM), None)
            }
            .ok()?;
            let entry = History {
                texture: texture.clone_ref(),
                view,
                semaphore: vk::Semaphore::null(),
                set: vk::DescriptorSet::null(),
                composed: 0,
            };
            self.history.push(entry);
            let made_entry = self.history.last_mut()?;
            // SAFETY: as above.
            made_entry.semaphore =
                unsafe { vk.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.ok()?;
            made_entry.set = allocate(vk, self.descriptors, self.luma_pass.set_layout)?;
            let sampler = [vk::DescriptorImageInfo::default().sampler(self.sampler)];
            let frame = [vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let luma = [vk::DescriptorImageInfo::default()
                .image_view(self.luma.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let set = made_entry.set;
            let write = |n: u32, kind| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(n)
                    .descriptor_type(kind)
            };
            let writes = [
                write(0, D::SAMPLER).image_info(&sampler),
                write(1, D::SAMPLED_IMAGE).image_info(&frame),
                write(2, D::STORAGE_IMAGE).image_info(&luma),
            ];
            // SAFETY: a set of the stage's, used by nothing yet.
            unsafe { vk.update_descriptor_sets(&writes, &[]) };
        }
        if self.history.len() != HISTORY {
            return None;
        }
        // Each frame's luma is compared with the real frame's before it, the entry before its own;
        // the changes buffer is its pair's, written at each measure.
        for (k, entry) in self.history.iter().enumerate() {
            let before = &self.history[(k + HISTORY - 1) % HISTORY];
            let previous = [vk::DescriptorImageInfo::default()
                .image_view(before.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(entry.set)
                .dst_binding(3)
                .descriptor_type(D::SAMPLED_IMAGE)
                .image_info(&previous);
            // SAFETY: as above.
            unsafe { vk.update_descriptor_sets(&[write], &[]) };
        }
        Some(())
    }

    /// The frame size the stage is for.
    pub(super) fn size(&self) -> (u32, u32) {
        self.size
    }

    /// The texture the next real frame is drawn into, once the work that last used it is
    /// complete (waited for up to [`WAIT_NS`]); `None` where it does not complete.
    pub(super) fn next_texture(&mut self, vk: &ash::Device) -> Option<VulkanTexture> {
        let k = self.index(self.frames);
        let composed = self.history.get(k)?.composed;
        if !wait_work(vk, &mut self.luma_work[k]) || !self.wait_composed(vk, composed) {
            return None;
        }
        Some(self.history.get(k)?.texture.clone_ref())
    }

    /// The binary semaphore the next real frame's command buffer signals once it drew into
    /// [`SmoothPass::next_texture`].
    pub(super) fn next_semaphore(&self) -> Option<vk::Semaphore> {
        Some(self.history.get(self.index(self.frames))?.semaphore)
    }

    /// The history index of real frame `n`.
    fn index(&self, n: u64) -> usize {
        usize::try_from(n % HISTORY as u64).unwrap_or(0)
    }

    /// Waits up to [`WAIT_NS`] until every compose up to `value` is complete.
    fn wait_composed(&self, vk: &ash::Device, value: u64) -> bool {
        if value == 0 {
            return true;
        }
        let semaphores = [self.composed];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: the stage's timeline semaphore.
        unsafe { vk.wait_semaphores(&info, WAIT_NS) }.is_ok()
    }

    /// Measures the next real frame, which its command buffer, scheduled now, drew into
    /// [`SmoothPass::next_texture`] and signals [`SmoothPass::next_semaphore`] after: its luma on
    /// `present`'s queue, then the flow between it and the frame before on the device's
    /// optical-flow queue. False where a step is refused: the frame then does not count, and its
    /// semaphore's signal is consumed by the luma submission or by none (the stage is then made
    /// again by its caller).
    pub(super) fn measure(
        &mut self,
        vk: &ash::Device,
        present: &rt::CommandQueue,
        device: &rt::Device,
    ) -> bool {
        let n = self.frames;
        let k = self.index(n);
        let Some(history) = self.history.get(k) else {
            return false;
        };
        let (semaphore, set) = (history.semaphore, history.set);
        // The pair's changes, written again once every compose that read them two pairs ago is
        // complete.
        let parity = usize::from(n % 2 == 1);
        if !self.wait_composed(vk, self.flows_composed[parity]) {
            return false;
        }
        let changes = self.changes[parity];
        let changes_info = [vk::DescriptorBufferInfo::default()
            .buffer(changes.buffer)
            .range(vk::WHOLE_SIZE)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&changes_info);
        // SAFETY: the history entry's set, its last submission complete (`next_texture`).
        unsafe { vk.update_descriptor_sets(&[write], &[]) };
        let cb = self.luma_work[k].0;
        let groups = (self.flow_size.0.div_ceil(16), self.flow_size.1.div_ceil(16));
        let mut params = [0u8; LUMA_PARAMS as usize];
        let words = [
            self.flow_size.0,
            self.flow_size.1,
            self.grid.0,
            u32::from(n > 0),
        ];
        for (at, word) in params.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *at = word.to_le_bytes();
        }
        let general = vk::ImageLayout::GENERAL;
        // SAFETY: the command buffer is the history entry's, its last submission complete
        // (`next_texture`); every object recorded is the stage's, alive until its fences signal.
        let recorded = unsafe {
            vk.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .and_then(|()| {
                    vk.begin_command_buffer(
                        cb,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                })
                .and_then(|()| {
                    vk.cmd_fill_buffer(cb, changes.buffer, 0, vk::WHOLE_SIZE, 0);
                    let cleared = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        );
                    let mut first = vec![barrier(
                        self.luma.image,
                        (vk::ImageLayout::UNDEFINED, vk::AccessFlags::empty()),
                        (general, vk::AccessFlags::SHADER_WRITE),
                    )];
                    if n == 0 {
                        let any = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
                        for image in [
                            self.flow_input.image,
                            self.flow_reference.image,
                            self.flow_forward.image,
                            self.flow_backward.image,
                        ] {
                            first.push(barrier(
                                image,
                                (vk::ImageLayout::UNDEFINED, vk::AccessFlags::empty()),
                                (general, any),
                            ));
                        }
                    }
                    vk.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[cleared],
                        &[],
                        &first,
                    );
                    vk.cmd_bind_pipeline(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        self.luma_pass.pipeline,
                    );
                    vk.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        self.luma_pass.layout,
                        0,
                        &[set],
                        &[],
                    );
                    vk.cmd_push_constants(
                        cb,
                        self.luma_pass.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &params,
                    );
                    vk.cmd_dispatch(cb, groups.0, groups.1, 1);
                    let written = barrier(
                        self.luma.image,
                        (general, vk::AccessFlags::SHADER_WRITE),
                        (
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::AccessFlags::TRANSFER_READ,
                        ),
                    );
                    vk.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[written],
                    );
                    let changed = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ);
                    vk.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[changed],
                        &[],
                        &[],
                    );
                    let copy = |from, from_layout, to| {
                        let region = vk::ImageCopy::default()
                            .src_subresource(layers())
                            .dst_subresource(layers())
                            .extent(whole_image(self.flow_size));
                        vk.cmd_copy_image(cb, from, from_layout, to, general, &[region]);
                    };
                    if n > 0 {
                        // The reference before moves to the input; the flow measured from it
                        // read both, complete before this submission (its wait).
                        copy(self.flow_reference.image, general, self.flow_input.image);
                        let read = barrier(
                            self.flow_reference.image,
                            (general, vk::AccessFlags::TRANSFER_READ),
                            (general, vk::AccessFlags::TRANSFER_WRITE),
                        );
                        vk.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[read],
                        );
                    }
                    copy(
                        self.luma.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        self.flow_reference.image,
                    );
                    vk.end_command_buffer(cb)
                })
        };
        if let Err(e) = recorded {
            log::warn!(target: "reims_vgpu_vulkan::swapchain", "smooth motion: the luma pass: {e}");
            return false;
        }
        let mut waits = vec![semaphore];
        let mut wait_values = vec![0];
        let mut stages = vec![vk::PipelineStageFlags::COMPUTE_SHADER];
        if n > 0 {
            waits.push(self.measured);
            wait_values.push(flow_done(n - 1));
            stages.push(vk::PipelineStageFlags::TRANSFER);
        }
        let signal = if n == 0 { flow_done(0) } else { luma_done(n) };
        let submitted = submit(
            |info, fence| {
                // SAFETY: the queue is lent under the runtime's lock; the submission's objects
                // are the stage's, and the binary semaphore's signal was submitted (the frame's
                // command buffer is scheduled).
                unsafe { present.with_vk_queue(|q, _| vk.queue_submit(q, &[info], fence)) }
            },
            cb,
            (&waits, &wait_values, &stages),
            signal,
            self.measured,
            &mut self.luma_work[k],
        );
        if !submitted {
            return false;
        }
        if n > 0 && !self.measure_flow(vk, device, n) {
            return false;
        }
        self.frames = n + 1;
        true
    }

    /// Submits the flow between frames `n - 1` and `n` on the optical-flow queue
    /// ([`SmoothPass::measure`]).
    fn measure_flow(&mut self, vk: &ash::Device, device: &rt::Device, n: u64) -> bool {
        let parity = usize::from(n % 2 == 1);
        if !wait_work(vk, &mut self.flow_work[parity])
            || !self.wait_composed(vk, self.flows_composed[parity])
        {
            return false;
        }
        let cb = self.flow_work[parity].0;
        let [forward, backward] = self.flows[parity];
        let general = vk::ImageLayout::GENERAL;
        let fp = self.flow.fp();
        // SAFETY: the command buffer is the parity's, its last submission complete; the session,
        // images and buffers are the stage's.
        let recorded = unsafe {
            vk.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .and_then(|()| {
                    vk.begin_command_buffer(
                        cb,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                })
                .and_then(|()| {
                    (fp.cmd_optical_flow_execute_nv)(
                        cb,
                        self.session,
                        &vk::OpticalFlowExecuteInfoNV::default(),
                    );
                    // Every stage, the optical flow's among them, which the first barriers name
                    // only through synchronization2.
                    let flowed = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                    vk.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[flowed],
                        &[],
                        &[],
                    );
                    let region = vk::BufferImageCopy::default()
                        .image_subresource(layers())
                        .image_extent(whole_image(self.grid));
                    vk.cmd_copy_image_to_buffer(
                        cb,
                        self.flow_forward.image,
                        general,
                        forward.buffer,
                        &[region],
                    );
                    vk.cmd_copy_image_to_buffer(
                        cb,
                        self.flow_backward.image,
                        general,
                        backward.buffer,
                        &[region],
                    );
                    let read = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ);
                    vk.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[read],
                        &[],
                        &[],
                    );
                    vk.end_command_buffer(cb)
                })
        };
        if let Err(e) = recorded {
            log::warn!(target: "reims_vgpu_vulkan::swapchain", "smooth motion: the optical flow: {e}");
            return false;
        }
        let waits = [self.measured];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let measured = self.measured;
        submit(
            |info, fence| {
                // SAFETY: the device's optical-flow queue, lent under its lock, to which only
                // this stage submits; the submission's objects are the stage's.
                unsafe { device.with_optical_flow_queue(|q, _| vk.queue_submit(q, &[info], fence)) }
                    .unwrap_or(Err(vk::Result::ERROR_FEATURE_NOT_PRESENT))
            },
            cb,
            (&waits, &[luma_done(n)], &stages),
            flow_done(n),
            measured,
            &mut self.flow_work[parity],
        )
    }

    /// The newest pair's flow, once its measure is complete and only the first time: `None`
    /// before, after, and before two real frames.
    pub(super) fn flow(&mut self, vk: &ash::Device) -> Option<PairFlow<'_>> {
        let n = self.frames.checked_sub(1).filter(|&n| n > 0)?;
        if self.reported == Some(n) {
            return None;
        }
        // SAFETY: the stage's timeline semaphore.
        let reached = unsafe { vk.get_semaphore_counter_value(self.measured) }.ok()?;
        if reached < flow_done(n) {
            return None;
        }
        self.reported = Some(n);
        let parity = usize::from(n % 2 == 1);
        let [forward, backward] = &self.flows[parity];
        // SAFETY: the pair's flow is complete (its timeline value), after its luma pass, and
        // nothing writes these buffers again before frame `n + 2`'s measure, which this thread
        // submits after the slices go.
        let (forward, backward, changes) = unsafe {
            (
                forward.words(),
                backward.words(),
                self.changes[parity].words(),
            )
        };
        Some(PairFlow {
            forward,
            backward,
            changes,
            grid: self.grid,
            cell: (GRID * self.scale) as f32,
            scale: self.scale as f32,
        })
    }

    /// Whether `composed` can be made now: two real frames measured.
    pub(super) fn can_compose(&self) -> bool {
        self.frames >= 2
    }

    /// Readies post-stage slot `index` to compose `composed` with `cursor` over it: the cursor's
    /// glyph staged where it changed, the slot's output and descriptor set. Its last submission
    /// is complete (the post stage's `slot`). The output image, RGBA8 at the frame's size, and
    /// the `measured` value the compose waits for, or `None` where a step is refused.
    pub(super) fn prepare(
        &mut self,
        vk: &ash::Device,
        index: usize,
        composed: Composed,
        cursor: Option<ComposeCursor<'_>>,
    ) -> Option<(vk::Image, u64)> {
        let latest = self.frames.checked_sub(1)?;
        let previous = latest.checked_sub(1)?;
        if let Some(cursor) = cursor {
            self.stage_cursor(vk, cursor)?;
        } else if self.cursor.image.image == vk::Image::null() {
            self.stage_cursor(
                vk,
                ComposeCursor {
                    id: 0,
                    size: (1, 1),
                    rgba: &[0; 4],
                    at: (0, 0),
                },
            )?;
        }
        while self.slots.len() <= index {
            self.slots.push(None);
        }
        if self.slots.get(index).is_some_and(Option::is_none) {
            let set = allocate(vk, self.descriptors, self.compose_pass.set_layout)?;
            let usage = vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC;
            let output = Owned::new(
                vk,
                &self.memory,
                vk::Format::R8G8B8A8_UNORM,
                self.size,
                usage,
            )?;
            *self.slots.get_mut(index)? = Some(Slot { set, output });
        }
        let parity = usize::from(latest % 2 == 1);
        let [forward, backward] = self.flows[parity];
        let changes = self.changes[parity];
        let (previous_view, latest_view) = (
            self.history.get(self.index(previous))?.view,
            self.history.get(self.index(latest))?.view,
        );
        let slot = self.slots.get(index)?.as_ref()?;
        let image = |view, layout| {
            [vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(layout)]
        };
        let general = vk::ImageLayout::GENERAL;
        let sampler = [vk::DescriptorImageInfo::default().sampler(self.sampler)];
        let (p, l, c, o) = (
            image(previous_view, general),
            image(latest_view, general),
            image(
                self.cursor.image.view,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            ),
            image(slot.output.view, general),
        );
        let (f, b) = (
            [vk::DescriptorBufferInfo::default()
                .buffer(forward.buffer)
                .range(vk::WHOLE_SIZE)],
            [vk::DescriptorBufferInfo::default()
                .buffer(backward.buffer)
                .range(vk::WHOLE_SIZE)],
        );
        let changed = [vk::DescriptorBufferInfo::default()
            .buffer(changes.buffer)
            .range(vk::WHOLE_SIZE)];
        use vk::DescriptorType as D;
        let write = |n: u32, kind| {
            vk::WriteDescriptorSet::default()
                .dst_set(slot.set)
                .dst_binding(n)
                .descriptor_type(kind)
        };
        let writes = [
            write(0, D::SAMPLER).image_info(&sampler),
            write(1, D::SAMPLED_IMAGE).image_info(&p),
            write(2, D::SAMPLED_IMAGE).image_info(&l),
            write(3, D::STORAGE_BUFFER).buffer_info(&f),
            write(4, D::STORAGE_BUFFER).buffer_info(&b),
            write(5, D::SAMPLED_IMAGE).image_info(&c),
            write(6, D::STORAGE_IMAGE).image_info(&o),
            write(7, D::STORAGE_BUFFER).buffer_info(&changed),
        ];
        // SAFETY: the slot's set, not in use (its last submission is complete).
        unsafe { vk.update_descriptor_sets(&writes, &[]) };
        let waited = match composed {
            Composed::Previous => flow_done(previous),
            Composed::Between(_) | Composed::Beyond(_) => flow_done(latest),
        };
        Some((slot.output.image, waited))
    }

    /// Stages `cursor`'s glyph for the next compose where it is not the one the image holds:
    /// once every compose that read the image is complete, the image made again at the glyph's
    /// size where it differs, and its pixels written into the staging buffer.
    fn stage_cursor(&mut self, vk: &ash::Device, cursor: ComposeCursor<'_>) -> Option<()> {
        if self.cursor.id == Some(cursor.id) && self.cursor.size == cursor.size {
            return Some(());
        }
        if !self.wait_composed(vk, self.cursor.composed) {
            return None;
        }
        let size = (cursor.size.0.max(1), cursor.size.1.max(1));
        let len = u64::from(size.0) * u64::from(size.1) * 4;
        if self.cursor.size != size || self.cursor.image.image == vk::Image::null() {
            self.cursor.image.destroy(vk);
            self.cursor.staging.destroy(vk);
            self.cursor = Cursor::default();
            let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
            self.cursor.image =
                Owned::new(vk, &self.memory, vk::Format::R8G8B8A8_UNORM, size, usage)?;
            self.cursor.staging = Mapped::new(
                vk,
                &self.memory,
                len,
                vk::BufferUsageFlags::TRANSFER_SRC,
                &[],
            )?;
            self.cursor.size = size;
        }
        let len = usize::try_from(len).ok()?;
        let given = cursor.rgba.len().min(len);
        // SAFETY: the staging buffer's mapping is `len` bytes, and no submission reads it (every
        // compose is complete).
        unsafe {
            let at = self.cursor.staging.at;
            at.copy_from_nonoverlapping(cursor.rgba.as_ptr(), given);
            at.add(given).write_bytes(0, len - given);
        }
        self.cursor.id = Some(cursor.id);
        self.cursor.upload = true;
        Some(())
    }

    /// Records in `cb` the compose of `composed` into slot `index`'s output, which
    /// [`SmoothPass::prepare`] readied, the cursor over it at `cursor_at` where `cursor`, leaving
    /// the output in `TRANSFER_SRC_OPTIMAL` for the post stage's blit, or in `GENERAL` for NIS's
    /// scaler where `for_nis`.
    pub(super) fn record(
        &mut self,
        vk: &ash::Device,
        cb: vk::CommandBuffer,
        index: usize,
        composed: Composed,
        cursor_at: Option<(i32, i32)>,
        for_nis: bool,
    ) {
        let Some(Some(slot)) = self.slots.get(index) else {
            return;
        };
        let (set, output) = (slot.set, slot.output.image);
        let general = vk::ImageLayout::GENERAL;
        let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let (kind, phase) = match composed {
            Composed::Previous => (0u32, 0.0f32),
            Composed::Between(t) => (1, t),
            Composed::Beyond(s) => (2, s),
        };
        let cursor_size = match cursor_at {
            Some(_) => self.cursor.size,
            None => (0, 0),
        };
        let at = cursor_at.unwrap_or_default();
        let mut params = Vec::with_capacity(COMPOSE_PARAMS as usize);
        for word in [
            self.size.0,
            self.size.1,
            self.grid.0,
            self.grid.1,
            at.0.cast_unsigned(),
            at.1.cast_unsigned(),
            cursor_size.0,
            cursor_size.1,
            kind,
            phase.to_bits(),
            ((GRID * self.scale) as f32).to_bits(),
            (self.scale as f32).to_bits(),
        ] {
            params.extend_from_slice(&word.to_le_bytes());
        }
        let groups = (self.size.0.div_ceil(16), self.size.1.div_ceil(16));
        // SAFETY: `cb` is recording, outside a render pass; every object recorded is the
        // stage's or the slot's, alive until the slot's fence signals.
        unsafe {
            if self.cursor.upload || !self.cursor.ready {
                let from = if self.cursor.ready {
                    read
                } else {
                    vk::ImageLayout::UNDEFINED
                };
                let to_copy = barrier(
                    self.cursor.image.image,
                    (from, vk::AccessFlags::empty()),
                    (
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                );
                vk.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_copy],
                );
                let region = vk::BufferImageCopy::default()
                    .image_subresource(layers())
                    .image_extent(whole_image(self.cursor.size));
                vk.cmd_copy_buffer_to_image(
                    cb,
                    self.cursor.staging.buffer,
                    self.cursor.image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
                let to_read = barrier(
                    self.cursor.image.image,
                    (
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                    (read, vk::AccessFlags::SHADER_READ),
                );
                vk.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_read],
                );
                self.cursor.upload = false;
                self.cursor.ready = true;
            }
            let to_general = barrier(
                output,
                (vk::ImageLayout::UNDEFINED, vk::AccessFlags::empty()),
                (general, vk::AccessFlags::SHADER_WRITE),
            );
            vk.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_general],
            );
            vk.cmd_bind_pipeline(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.compose_pass.pipeline,
            );
            vk.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.compose_pass.layout,
                0,
                &[set],
                &[],
            );
            vk.cmd_push_constants(
                cb,
                self.compose_pass.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &params,
            );
            vk.cmd_dispatch(cb, groups.0, groups.1, 1);
            let done = if for_nis {
                barrier(
                    output,
                    (general, vk::AccessFlags::SHADER_WRITE),
                    (general, vk::AccessFlags::SHADER_READ),
                )
            } else {
                barrier(
                    output,
                    (general, vk::AccessFlags::SHADER_WRITE),
                    (
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::AccessFlags::TRANSFER_READ,
                    ),
                )
            };
            let next = if for_nis {
                vk::PipelineStageFlags::COMPUTE_SHADER
            } else {
                vk::PipelineStageFlags::TRANSFER
            };
            vk.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                next,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[done],
            );
        }
    }

    /// The `composed` semaphore, and the value the next compose signals.
    pub(super) fn next_composed(&self) -> (vk::Semaphore, u64) {
        (self.composed, self.composed_count + 1)
    }

    /// The `measured` semaphore.
    pub(super) fn measured(&self) -> vk::Semaphore {
        self.measured
    }

    /// The compose [`SmoothPass::next_composed`] named was submitted: what it read is not
    /// written again until it completes.
    pub(super) fn composed_submitted(&mut self) {
        self.composed_count += 1;
        let value = self.composed_count;
        let Some(latest) = self.frames.checked_sub(1) else {
            return;
        };
        for n in [latest, latest.saturating_sub(1)] {
            let k = self.index(n);
            if let Some(history) = self.history.get_mut(k) {
                history.composed = value;
            }
        }
        self.flows_composed[usize::from(latest % 2 == 1)] = value;
        self.cursor.composed = value;
    }

    /// Destroys everything, once its submissions complete (each waited for up to [`WAIT_NS`]).
    pub(super) fn destroy(&mut self, vk: &ash::Device) {
        for work in self.luma_work.iter_mut().chain(self.flow_work.iter_mut()) {
            let _ = wait_work(vk, work);
        }
        let _ = self.wait_composed(vk, self.composed_count);
        // SAFETY: nothing pending uses any of it; null handles are ignored.
        unsafe {
            for slot in self.slots.iter().flatten() {
                slot.output.destroy(vk);
            }
            for history in &self.history {
                vk.destroy_image_view(history.view, None);
                vk.destroy_semaphore(history.semaphore, None);
            }
            self.cursor.image.destroy(vk);
            self.cursor.staging.destroy(vk);
            for side in self.flows.iter().flatten().chain(&self.changes) {
                side.destroy(vk);
            }
            for image in [
                &self.luma,
                &self.flow_input,
                &self.flow_reference,
                &self.flow_forward,
                &self.flow_backward,
            ] {
                image.destroy(vk);
            }
            if self.session != vk::OpticalFlowSessionNV::null() {
                (self.flow.fp().destroy_optical_flow_session_nv)(
                    vk.handle(),
                    self.session,
                    std::ptr::null(),
                );
            }
            vk.destroy_descriptor_pool(self.descriptors, None);
            self.luma_pass.destroy(vk);
            self.compose_pass.destroy(vk);
            vk.destroy_sampler(self.sampler, None);
            vk.destroy_semaphore(self.measured, None);
            vk.destroy_semaphore(self.composed, None);
            for work in self.luma_work.iter().chain(self.flow_work.iter()) {
                vk.destroy_fence(work.1, None);
            }
            vk.destroy_command_pool(self.pool, None);
            vk.destroy_command_pool(self.flow_pool, None);
        }
        self.history.clear();
        self.slots.clear();
        self.session = vk::OpticalFlowSessionNV::null();
    }
}

/// A descriptor set of `layout` from `pool`.
fn allocate(
    vk: &ash::Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
) -> Option<vk::DescriptorSet> {
    let layouts = [layout];
    let info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    // SAFETY: the pool and layout are the stage's, the pool sized for every set it makes.
    unsafe { vk.allocate_descriptor_sets(&info) }
        .ok()?
        .into_iter()
        .next()
}

/// Waits up to [`WAIT_NS`] for `work`'s last submission, where pending, and resets its fence.
fn wait_work(vk: &ash::Device, work: &mut (vk::CommandBuffer, vk::Fence, bool)) -> bool {
    if !work.2 {
        return true;
    }
    // SAFETY: the stage's fence, of this device.
    let done = unsafe { vk.wait_for_fences(&[work.1], true, WAIT_NS) }.is_ok()
        // SAFETY: as above; nothing is pending on it now.
        && unsafe { vk.reset_fences(&[work.1]) }.is_ok();
    if done {
        work.2 = false;
    }
    done
}

/// Submits `cb` through `queue_submit`, waiting for `waits` (each semaphore, its value where a
/// timeline's, and the stage it waits at) and signalling `timeline` at `signal`, with `work`'s
/// fence, which it marks pending.
fn submit(
    queue_submit: impl FnOnce(vk::SubmitInfo<'_>, vk::Fence) -> Result<(), vk::Result>,
    cb: vk::CommandBuffer,
    (waits, wait_values, stages): (&[vk::Semaphore], &[u64], &[vk::PipelineStageFlags]),
    signal: u64,
    timeline: vk::Semaphore,
    work: &mut (vk::CommandBuffer, vk::Fence, bool),
) -> bool {
    let buffers = [cb];
    let signals = [timeline];
    let signal_values = [signal];
    let mut values = vk::TimelineSemaphoreSubmitInfo::default()
        .wait_semaphore_values(wait_values)
        .signal_semaphore_values(&signal_values);
    let info = vk::SubmitInfo::default()
        .wait_semaphores(waits)
        .wait_dst_stage_mask(stages)
        .command_buffers(&buffers)
        .signal_semaphores(&signals)
        .push_next(&mut values);
    match queue_submit(info, work.1) {
        Ok(()) => {
            work.2 = true;
            true
        }
        Err(e) => {
            log::warn!(target: "reims_vgpu_vulkan::swapchain", "smooth motion: vkQueueSubmit: {e}");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use metal2vulkan::metal::{PixelFormat, TextureUsage};

    use super::*;
    use crate::gpu::metal_space::Hold;

    /// The frame's size: the live guest's, whose flow is measured at half its size each way.
    const SIZE: (u32, u32) = (2560, 1440);
    /// The textured part of the picture, in frame pixels (x, y, width, height): a window over a
    /// flat desktop.
    const TEXTURED: (u32, u32, u32, u32) = (512, 256, 1536, 1024);
    /// The part of it that moves between a pair's frames.
    const REGION: (u32, u32, u32, u32) = (1024, 512, 512, 512);
    /// How far right the region's content moves, in frame pixels.
    const SHIFT: u32 = 8;

    fn within((rx, ry, rw, rh): (u32, u32, u32, u32), x: u32, y: u32) -> bool {
        (rx..rx + rw).contains(&x) && (ry..ry + rh).contains(&y)
    }

    /// Noise, a grey a 4x4 block of frame pixels.
    fn noise(x: u32, y: u32) -> u8 {
        let mut h = (x / 4).wrapping_mul(0x9e37_79b1) ^ (y / 4).wrapping_mul(0x85eb_ca77);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2c1b_3c6d);
        h ^= h >> 12;
        h.to_le_bytes()[3]
    }

    /// A frame's BGRA8 pixels: flat grey with [`TEXTURED`] noise, and where `moved`, [`REGION`]'s
    /// noise [`SHIFT`] pixels right of where it is otherwise.
    fn frame(moved: bool) -> Vec<u8> {
        let mut px = Vec::with_capacity((SIZE.0 * SIZE.1 * 4) as usize);
        for y in 0..SIZE.1 {
            for x in 0..SIZE.0 {
                let v = if moved && within(REGION, x, y) {
                    noise(x - SHIFT, y)
                } else if within(TEXTURED, x, y) {
                    noise(x, y)
                } else {
                    0x50
                };
                px.extend_from_slice(&[v, v, v, 0xff]);
            }
        }
        px
    }

    /// A cell's vector, in flow pixels, as the window decodes it (`motion_of`): x in the low 16
    /// bits and y in the high, each S10.5, and zero where the cell did not change.
    fn vector(flow: &Flow, i: usize) -> (f32, f32) {
        let b = flow.forward[i].to_le_bytes();
        let s10_5 = |lo, hi| f32::from(i16::from_le_bytes([lo, hi])) / 32.0;
        if flow.masked && flow.changes[i] == 0 {
            return (0.0, 0.0);
        }
        (s10_5(b[0], b[1]), s10_5(b[2], b[3]))
    }

    /// A pair's flow as the test reads it: [`PairFlow`]'s, copied.
    struct Flow {
        forward: Vec<u32>,
        backward: Vec<u32>,
        changes: Vec<u32>,
        grid: (u32, u32),
        /// Whether still cells' vectors are taken as zero, as the window and the compose pass
        /// take them.
        masked: bool,
    }

    impl Flow {
        /// The backward flow, its vectors read as [`vector`] reads the forward's.
        fn backward(&self) -> Flow {
            Flow {
                forward: self.backward.clone(),
                backward: Vec::new(),
                changes: self.changes.clone(),
                grid: self.grid,
                masked: self.masked,
            }
        }

        /// The flow at flow pixel `(x, y)`, bilinear between the cells' centres, the nearest
        /// edge's past the outer ones (`reims_vgpu_window::smooth::flow_at`).
        fn at(&self, (x, y): (f32, f32)) -> (f32, f32) {
            let (columns, rows) = (self.grid.0 as usize, self.grid.1 as usize);
            let gx = (x / GRID as f32 - 0.5).clamp(0.0, (columns - 1) as f32);
            let gy = (y / GRID as f32 - 0.5).clamp(0.0, (rows - 1) as f32);
            let (c0, r0) = (gx.floor() as usize, gy.floor() as usize);
            let (c1, r1) = ((c0 + 1).min(columns - 1), (r0 + 1).min(rows - 1));
            let (fx, fy) = (gx.fract(), gy.fract());
            let at = |c: usize, r: usize| vector(self, r * columns + c);
            let mix = |a: (f32, f32), b: (f32, f32), f: f32| {
                (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f)
            };
            mix(
                mix(at(c0, r0), at(c1, r0), fx),
                mix(at(c0, r1), at(c1, r1), fx),
                fy,
            )
        }
    }

    /// What a pair's flow says, in flow pixels.
    struct Read {
        /// As `reims_vgpu_window::smooth::pair_motion` counts them: cells longer than half a
        /// pixel, the mean length, and cells whose backward vector where the forward lands agrees
        /// within a pixel.
        moving_share: f32,
        mean_pixels: f32,
        confident_share: f32,
        /// The share of cells at least 64 frame pixels outside [`REGION`] that read still, within
        /// half a pixel.
        still_share: f32,
        /// The share of cells at least 32 frame pixels inside it that read `expected` within a
        /// pixel.
        moved_share: f32,
    }

    fn read(flow: &Flow, expected: (f32, f32)) -> Read {
        let (rx, ry, rw, rh) = REGION;
        let backward = flow.backward();
        let (mut moving, mut length, mut confident) = (0usize, 0f32, 0usize);
        let (mut still, mut still_cells, mut moved, mut moved_cells) =
            (0usize, 0usize, 0usize, 0usize);
        for r in 0..flow.grid.1 {
            for c in 0..flow.grid.0 {
                let v = vector(flow, (r * flow.grid.0 + c) as usize);
                let centre = (
                    (c as f32 + 0.5) * GRID as f32,
                    (r as f32 + 0.5) * GRID as f32,
                );
                let len = v.0.hypot(v.1);
                moving += usize::from(len > 0.5);
                length += len;
                let b = backward.at((centre.0 + v.0, centre.1 + v.1));
                confident += usize::from((v.0 + b.0).hypot(v.1 + b.1) <= 1.0);
                // The centre in frame pixels, and how far it is outside the region (negative
                // inside).
                let (x, y) = (centre.0 * 2.0, centre.1 * 2.0);
                let outside = [
                    rx as f32 - x,
                    x - (rx + rw) as f32,
                    ry as f32 - y,
                    y - (ry + rh) as f32,
                ]
                .into_iter()
                .fold(f32::MIN, f32::max);
                if outside > 64.0 {
                    still_cells += 1;
                    still += usize::from(len <= 0.5);
                } else if outside < -32.0 {
                    moved_cells += 1;
                    moved += usize::from((v.0 - expected.0).hypot(v.1 - expected.1) <= 1.0);
                }
            }
        }
        let cells = (flow.grid.0 * flow.grid.1) as f32;
        Read {
            moving_share: moving as f32 / cells,
            mean_pixels: length / cells,
            confident_share: confident as f32 / cells,
            still_share: still as f32 / still_cells as f32,
            moved_share: moved as f32 / moved_cells.max(1) as f32,
        }
    }

    /// Real frames of a flat desktop with a textured window, whose middle moves [`SHIFT`] pixels
    /// right, stays, then moves back, each blitted by the runtime into the texture the stage keeps
    /// it in (made as `Swapchain::staging_texture` makes the window's) and measured as the window
    /// has it measured. Each pair's flow, as the window reads it back, is still outside the moved
    /// region, flat cells included, where the accelerator writes arbitrary vectors (zero where
    /// the luma did not change, `PairFlow::changes`); [`SHIFT`] each way inside it, half that in
    /// flow pixels; and its forward and backward vectors agree in most cells, as the window's
    /// gate needs (`reims_vgpu_window::smooth::CONFIDENT_SHARE`). Nothing on a device without an
    /// optical-flow queue.
    #[test]
    fn the_flow_reads_a_moved_region_and_a_still_background() {
        let mut options = crate::platform::device_options().clone();
        options.optical_flow = true;
        let device = crate::gpu::device::tests::device_of_options(&options);
        // SAFETY: only the family is read.
        let Some(flow_family) = (unsafe { device.raw.with_optical_flow_queue(|_, f| f) }) else {
            eprintln!("skipped: the device has no optical-flow queue");
            return;
        };
        let present = device.raw.new_command_queue_for_presenting().unwrap();
        // SAFETY: only the family is read, under the runtime's lock of the queue.
        let present_family = unsafe { present.with_vk_queue(|_, family| family) };
        // SAFETY: the handles are the runtime's, alive while `device` lives.
        let handles = unsafe { device.raw.raw() };
        let vk = handles.device.clone();
        // SAFETY: the instance and its physical device, both live.
        let memory = unsafe {
            handles
                .instance
                .get_physical_device_memory_properties(handles.physical_device)
        };
        let (w, h) = (u64::from(SIZE.0), u64::from(SIZE.1));
        let kept = || {
            let mut descriptor =
                rt::TextureDescriptor::texture_2d(PixelFormat::BGRA8Unorm, w, h, false);
            descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            descriptor.resource_options = rt::ResourceOptions::private();
            descriptor.placement = rt::IdPlacement::Outside;
            let raw = device.raw.new_texture(&descriptor).unwrap();
            device.texture_of(raw, None, 0, Arc::new(Hold::NONE))
        };
        let made = Made {
            vk: &vk,
            handles: &handles,
            memory,
            present_family,
            flow_family,
            textures: (0..HISTORY).map(|_| kept()).collect(),
        };
        let mut pass = SmoothPass::new(SIZE, made).expect("the stage");
        let queue = device.raw.new_command_queue().unwrap();
        let source = |moved| {
            let texture = device
                .raw
                .new_texture(&rt::TextureDescriptor::texture_2d(
                    PixelFormat::BGRA8Unorm,
                    w,
                    h,
                    false,
                ))
                .unwrap();
            let all = rt::Region::new_2d(0, 0, w, h);
            texture
                .replace_region(all, 0, 0, &frame(moved), w * 4, 0)
                .unwrap();
            texture
        };
        let (still, moved) = (source(false), source(true));
        let mut flows = Vec::new();
        for (n, frame) in [&still, &moved, &moved, &still].into_iter().enumerate() {
            let texture = pass.next_texture(&vk).expect("a kept texture");
            let cb = queue.command_buffer().unwrap();
            let mut blit = cb.blit_command_encoder().unwrap();
            let (origin, size) = (rt::Origin::new(0, 0, 0), rt::Size::new(w, h, 1));
            blit.copy_from_texture_to_texture(
                frame,
                0,
                0,
                origin,
                size,
                &texture.raw,
                0,
                0,
                origin,
            )
            .unwrap();
            blit.end_encoding().unwrap();
            // SAFETY: the stage's binary semaphore, unsignalled, alive past the command buffer.
            unsafe { cb.encode_signal_vk_semaphore(pass.next_semaphore().unwrap()) }.unwrap();
            cb.commit().unwrap();
            cb.wait_until_scheduled().unwrap();
            assert!(
                pass.measure(&vk, &present, &device.raw),
                "frame {n} measured"
            );
            if n == 0 {
                continue;
            }
            let semaphores = [pass.measured];
            let values = [flow_done(n as u64)];
            let info = vk::SemaphoreWaitInfo::default()
                .semaphores(&semaphores)
                .values(&values);
            // SAFETY: the stage's timeline semaphore.
            unsafe { vk.wait_semaphores(&info, WAIT_NS) }.unwrap();
            let flow = pass.flow(&vk).expect("the pair's flow");
            assert_eq!((flow.grid, flow.scale), ((320, 180), 2.0));
            flows.push(Flow {
                forward: flow.forward.to_vec(),
                backward: flow.backward.to_vec(),
                changes: flow.changes.to_vec(),
                grid: flow.grid,
                masked: true,
            });
        }
        pass.destroy(&vk);
        let shift = SHIFT as f32 / 2.0;
        for (flow, expected) in flows
            .iter_mut()
            .zip([(shift, 0.0), (0.0, 0.0), (-shift, 0.0)])
        {
            flow.masked = false;
            let raw = read(flow, expected);
            flow.masked = true;
            let read = read(flow, expected);
            for (how, r) in [
                ("as the accelerator wrote it", &raw),
                ("still cells zero", &read),
            ] {
                eprintln!(
                    "pair moving {expected:?}, {how}: moving share {:.3}, mean length {:.2} px, \
                     confident share {:.3}; still cells still {:.3}, moved cells at the shift {:.3}",
                    r.moving_share, r.mean_pixels, r.confident_share, r.still_share, r.moved_share
                );
            }
            assert!(read.still_share >= 0.95, "still cells read still");
            assert!(read.moved_share >= 0.9, "moved cells read the shift");
            assert!(read.confident_share >= 0.6, "the flow is confident");
        }
        // The still pair changed nowhere.
        assert!(flows[1].changes.iter().all(|&c| c == 0));
    }
}
