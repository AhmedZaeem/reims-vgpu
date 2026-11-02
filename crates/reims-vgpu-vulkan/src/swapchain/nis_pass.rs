//! The window's NIS scaling in the swapchain's post stage, on Linux (`REIMS_VGPU_WINDOW_SCALE=nis`):
//! NVIDIA Image Scaling's scaler (`crate::os::nis`), a compute pass with raw Vulkan on the
//! runtime's device, from the frame's texture at the guest's size into an `rgba8` image of the
//! image's region, which the post stage then blits into the swapchain's image.
//!
//! What the pass keeps, made at its first frame: the shader module, the pipeline and its layouts,
//! a linear clamp-to-edge sampler, a descriptor pool, and NIS's two coefficient textures, uploaded
//! by the first frame's command buffer. Per post-stage slot: a descriptor set, the constant
//! buffer (host-visible, written before each frame, the slot's last frame complete), the output
//! image, made again where the region's size changes, and a view of the frame's texture, made
//! again where the texture changes. NIS's sharpness is its middle, 0.5.

use ash::vk;

use super::raw::{Owned, color_range, host_buffer, view_info};
use crate::os::nis;

/// NIS's sharpness, its middle.
const SHARPNESS: f32 = 0.5;
/// The slots the descriptor pool has sets for: more than any swapchain's images.
const MAX_SLOTS: u32 = 16;
/// A coefficient table's bytes: 64 rows of eight floats.
const TABLE_BYTES: u64 = 64 * 8 * 4;

/// One post-stage slot's NIS objects.
struct NisSlot {
    /// The descriptor set.
    set: vk::DescriptorSet,
    /// The constant buffer, its memory, and where it is mapped.
    constants: (vk::Buffer, vk::DeviceMemory, *mut u8),
    /// The output image and its size, once made.
    output: Option<(Owned, (u32, u32))>,
    /// The frame's texture's image and the view of it, once made.
    input: Option<(vk::Image, vk::ImageView)>,
}

/// The pass (module doc).
pub(super) struct NisPass {
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    sampler: vk::Sampler,
    pool: vk::DescriptorPool,
    /// The scaling and sharpening coefficient textures.
    coefficients: [Owned; 2],
    /// Their texels, which the first submitted frame uploads, kept until the pass's end.
    upload: (vk::Buffer, vk::DeviceMemory, *mut u8),
    /// Whether a submitted frame uploaded them.
    uploaded: bool,
    /// Whether the frame being recorded uploads them.
    uploading: bool,
    /// The device's memory types.
    memory: vk::PhysicalDeviceMemoryProperties,
    /// The slots' objects, by slot index.
    slots: Vec<Option<NisSlot>>,
}

// SAFETY: the mapped pointers are the pass's own memory, used only by the thread that owns the
// swapchain, one call at a time.
unsafe impl Send for NisPass {}

impl NisPass {
    /// The pass's shared objects on `vk`; `None` where any is refused (what was made goes).
    pub(super) fn new(
        vk: &ash::Device,
        memory: vk::PhysicalDeviceMemoryProperties,
    ) -> Option<NisPass> {
        let mut pass = NisPass {
            module: vk::ShaderModule::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            sampler: vk::Sampler::null(),
            pool: vk::DescriptorPool::null(),
            coefficients: [Owned::default(); 2],
            upload: (
                vk::Buffer::null(),
                vk::DeviceMemory::null(),
                std::ptr::null_mut(),
            ),
            uploaded: false,
            uploading: false,
            memory,
            slots: Vec::new(),
        };
        match pass.make(vk) {
            Some(()) => Some(pass),
            None => {
                pass.destroy(vk);
                None
            }
        }
    }

    /// Makes the shared objects ([`NisPass::new`]).
    fn make(&mut self, vk: &ash::Device) -> Option<()> {
        let words: Vec<u32> = nis::SPIRV
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let binding = |n: u32, kind: vk::DescriptorType| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(n)
                .descriptor_type(kind)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [
            binding(0, vk::DescriptorType::UNIFORM_BUFFER),
            binding(1, vk::DescriptorType::SAMPLER),
            binding(2, vk::DescriptorType::SAMPLED_IMAGE),
            binding(3, vk::DescriptorType::STORAGE_IMAGE),
            binding(4, vk::DescriptorType::SAMPLED_IMAGE),
            binding(5, vk::DescriptorType::SAMPLED_IMAGE),
        ];
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: MAX_SLOTS,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: MAX_SLOTS,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 3 * MAX_SLOTS,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: MAX_SLOTS,
            },
        ];
        // SAFETY: valid create infos on the runtime's live device; on a refusal the caller
        // destroys what was made.
        unsafe {
            self.module = vk
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .ok()?;
            self.set_layout = vk
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .ok()?;
            let layouts = [self.set_layout];
            self.pipeline_layout = vk
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                    None,
                )
                .ok()?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(self.module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.pipeline_layout);
            self.pipeline = vk
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
                .map_err(|(_, e)| e)
                .ok()?
                .into_iter()
                .next()?;
            let sampler = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            self.sampler = vk.create_sampler(&sampler, None).ok()?;
            let pool = vk::DescriptorPoolCreateInfo::default()
                .max_sets(MAX_SLOTS)
                .pool_sizes(&sizes);
            self.pool = vk.create_descriptor_pool(&pool, None).ok()?;
        }
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        for slot in &mut self.coefficients {
            *slot = Owned::new(
                vk,
                &self.memory,
                vk::Format::R32G32B32A32_SFLOAT,
                (2, 64),
                usage,
            )?;
        }
        let texels = [
            nis::table_texels(&nis::COEF_SCALE),
            nis::table_texels(&nis::COEF_USM),
        ];
        let len = texels.iter().map(Vec::len).sum::<usize>();
        let upload = host_buffer(
            vk,
            &self.memory,
            u64::try_from(len).ok()?,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        let mut at = 0;
        for table in &texels {
            // SAFETY: the mapping is `len` bytes, and the tables fill it once, in order.
            unsafe {
                upload
                    .2
                    .add(at)
                    .copy_from_nonoverlapping(table.as_ptr(), table.len())
            };
            at += table.len();
        }
        self.upload = upload;
        Some(())
    }

    /// Readies slot `index` for a frame: the image `input` of the frame, in its format
    /// (`input_size` pixels, resting in `GENERAL`), an output image of `output` pixels, NIS's
    /// constants for them, and the descriptor set over them. False where any is refused, or NIS
    /// takes no such ratio.
    pub(super) fn prepare(
        &mut self,
        vk: &ash::Device,
        index: usize,
        (input, format): (vk::Image, vk::Format),
        input_size: (u32, u32),
        output: (u32, u32),
    ) -> bool {
        let Some(config) =
            nis::scaler_config(SHARPNESS, input_size, (0, 0, output.0, output.1), output)
        else {
            return false;
        };
        while self.slots.len() <= index {
            self.slots.push(None);
        }
        if self.slots.get(index).is_some_and(Option::is_none) {
            let made = self.make_slot(vk);
            if let Some(slot) = self.slots.get_mut(index) {
                *slot = made;
            }
        }
        let memory = self.memory;
        let Some(Some(slot)) = self.slots.get_mut(index) else {
            return false;
        };
        if slot.output.as_ref().is_none_or(|(_, size)| *size != output) {
            if let Some((old, _)) = slot.output.take() {
                old.destroy(vk);
            }
            let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC;
            let Some(made) = Owned::new(vk, &memory, vk::Format::R8G8B8A8_UNORM, output, usage)
            else {
                return false;
            };
            slot.output = Some((made, output));
        }
        if slot.input.is_none_or(|(image, _)| image != input) {
            if let Some((_, view)) = slot.input.take() {
                // SAFETY: the slot's last frame is complete (the post stage's `slot`).
                unsafe { vk.destroy_image_view(view, None) };
            }
            // SAFETY: the frame's image is live, of `format`: the post stage's texture, BGRA8 as
            // the swapchain's images are (`Swapchain::staging_texture`), or smooth motion's
            // composed frame.
            let Ok(view) = (unsafe { vk.create_image_view(&view_info(input, format), None) })
            else {
                return false;
            };
            slot.input = Some((input, view));
        }
        // SAFETY: the mapping holds the constant buffer's 112 bytes; the slot's last frame, the
        // only reader, is complete.
        unsafe {
            let bytes = config.bytes();
            slot.constants
                .2
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
        let (Some((out, _)), Some((_, input_view))) = (slot.output.as_ref(), slot.input) else {
            return false;
        };
        let buffer = [vk::DescriptorBufferInfo::default()
            .buffer(slot.constants.0)
            .range(112)];
        let sampler = [vk::DescriptorImageInfo::default().sampler(self.sampler)];
        let image = |view: vk::ImageView, layout: vk::ImageLayout| {
            [vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(layout)]
        };
        let (frame, target) = (
            image(input_view, vk::ImageLayout::GENERAL),
            image(out.view, vk::ImageLayout::GENERAL),
        );
        let coefficients = [
            image(
                self.coefficients[0].view,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            ),
            image(
                self.coefficients[1].view,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            ),
        ];
        let write = |n: u32, kind: vk::DescriptorType| {
            vk::WriteDescriptorSet::default()
                .dst_set(slot.set)
                .dst_binding(n)
                .descriptor_type(kind)
        };
        let writes = [
            write(0, vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&buffer),
            write(1, vk::DescriptorType::SAMPLER).image_info(&sampler),
            write(2, vk::DescriptorType::SAMPLED_IMAGE).image_info(&frame),
            write(3, vk::DescriptorType::STORAGE_IMAGE).image_info(&target),
            write(4, vk::DescriptorType::SAMPLED_IMAGE).image_info(&coefficients[0]),
            write(5, vk::DescriptorType::SAMPLED_IMAGE).image_info(&coefficients[1]),
        ];
        // SAFETY: the set is the slot's, not in use (its last frame is complete).
        unsafe { vk.update_descriptor_sets(&writes, &[]) };
        true
    }

    /// A slot's objects: a set from the pool and its constant buffer.
    fn make_slot(&self, vk: &ash::Device) -> Option<NisSlot> {
        let layouts = [self.set_layout];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.pool)
            .set_layouts(&layouts);
        // SAFETY: the pool and layout are the pass's; the pool holds a set per slot.
        let set = unsafe { vk.allocate_descriptor_sets(&info) }
            .ok()?
            .into_iter()
            .next()?;
        let constants = host_buffer(vk, &self.memory, 112, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        Some(NisSlot {
            set,
            constants,
            output: None,
            input: None,
        })
    }

    /// Destroys slot `index`'s view of the frame's texture, before the post stage replaces the
    /// texture (`Swapchain::prepare_post`): a new image may have the old one's handle.
    pub(super) fn forget_input(&mut self, vk: &ash::Device, index: usize) {
        let Some(Some(slot)) = self.slots.get_mut(index) else {
            return;
        };
        if let Some((_, view)) = slot.input.take() {
            // SAFETY: the slot's last frame is complete (the post stage's `slot`).
            unsafe { vk.destroy_image_view(view, None) };
        }
    }

    /// The output image of slot `index`, once [`NisPass::prepare`] made it.
    pub(super) fn output(&self, index: usize) -> Option<vk::Image> {
        let (out, _) = self.slots.get(index)?.as_ref()?.output.as_ref()?;
        Some(out.image)
    }

    /// Records slot `index`'s pass in `cb`: the coefficients' upload where no submitted frame has
    /// made it yet, then the scaler over the whole output, which it leaves in
    /// `TRANSFER_SRC_OPTIMAL` for the post stage's blit. The frame's texture is in `GENERAL`, and
    /// the submission waits for the frame at the compute stage.
    pub(super) fn record(&mut self, vk: &ash::Device, cb: vk::CommandBuffer, index: usize) {
        let Some(Some(slot)) = self.slots.get(index) else {
            return;
        };
        let Some((out, size)) = slot.output.as_ref() else {
            return;
        };
        let barrier = |image: vk::Image,
                       from: vk::ImageLayout,
                       to: vk::ImageLayout,
                       src: vk::AccessFlags,
                       dst: vk::AccessFlags| {
            vk::ImageMemoryBarrier::default()
                .src_access_mask(src)
                .dst_access_mask(dst)
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(color_range())
        };
        let (groups_x, groups_y) = nis::groups((0, 0, size.0, size.1));
        // SAFETY: `cb` is recording, outside a render pass; every object recorded is the pass's
        // or the slot's, alive until the slot's fence signals.
        unsafe {
            if !self.uploaded {
                let buffer = self.upload.0;
                let coefficients = self.coefficients.map(|c| c.image);
                let to_dst: Vec<_> = coefficients
                    .iter()
                    .map(|&i| {
                        barrier(
                            i,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::AccessFlags::empty(),
                            vk::AccessFlags::TRANSFER_WRITE,
                        )
                    })
                    .collect();
                vk.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_dst,
                );
                for (n, &image) in coefficients.iter().enumerate() {
                    let region = vk::BufferImageCopy::default()
                        .buffer_offset(TABLE_BYTES * n as u64)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .layer_count(1),
                        )
                        .image_extent(vk::Extent3D {
                            width: 2,
                            height: 64,
                            depth: 1,
                        });
                    vk.cmd_copy_buffer_to_image(
                        cb,
                        buffer,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                    );
                }
                let to_read: Vec<_> = coefficients
                    .iter()
                    .map(|&i| {
                        barrier(
                            i,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        )
                    })
                    .collect();
                vk.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_read,
                );
                self.uploading = true;
            }
            let to_general = barrier(
                out.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::SHADER_WRITE,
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
            vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            vk.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[slot.set],
                &[],
            );
            vk.cmd_dispatch(cb, groups_x, groups_y, 1);
            let to_source = barrier(
                out.image,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            );
            vk.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_source],
            );
        }
    }

    /// The frame [`NisPass::record`] recorded was submitted (`true`) or not: once a frame that
    /// uploads the coefficients is submitted, later frames record no upload.
    pub(super) fn submitted(&mut self, submitted: bool) {
        self.uploaded |= self.uploading && submitted;
        self.uploading = false;
    }

    /// Destroys everything: the caller has waited for every slot's last frame.
    pub(super) fn destroy(self, vk: &ash::Device) {
        // SAFETY: nothing pending uses any of it; null handles are ignored.
        unsafe {
            for slot in self.slots.iter().flatten() {
                if let Some((out, _)) = &slot.output {
                    out.destroy(vk);
                }
                if let Some((_, view)) = slot.input {
                    vk.destroy_image_view(view, None);
                }
                vk.destroy_buffer(slot.constants.0, None);
                vk.free_memory(slot.constants.1, None);
            }
            vk.destroy_buffer(self.upload.0, None);
            vk.free_memory(self.upload.1, None);
            for c in &self.coefficients {
                c.destroy(vk);
            }
            vk.destroy_descriptor_pool(self.pool, None);
            vk.destroy_sampler(self.sampler, None);
            vk.destroy_pipeline(self.pipeline, None);
            vk.destroy_pipeline_layout(self.pipeline_layout, None);
            vk.destroy_descriptor_set_layout(self.set_layout, None);
            vk.destroy_shader_module(self.module, None);
        }
    }
}
