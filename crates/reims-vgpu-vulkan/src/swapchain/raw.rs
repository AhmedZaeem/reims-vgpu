//! The raw Vulkan objects the post stage's passes make on the runtime's device, on Linux
//! (`nis_pass.rs`, `smooth_pass.rs`): images of their own, host-visible buffers, and what they
//! are described with.

use ash::vk;

/// An image of a pass's own, its memory and its view.
#[derive(Clone, Copy, Default)]
pub(super) struct Owned {
    /// The image.
    pub(super) image: vk::Image,
    /// Its memory, device-local.
    pub(super) memory: vk::DeviceMemory,
    /// A view of all of it.
    pub(super) view: vk::ImageView,
}

impl Owned {
    /// A 2D image of `format`, `size` pixels and `usage`, of one queue family, in device-local
    /// memory, with a view.
    pub(super) fn new(
        vk: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        format: vk::Format,
        size: (u32, u32),
        usage: vk::ImageUsageFlags,
    ) -> Option<Owned> {
        Owned::of(vk, memory, &image_info(format, size, usage))
    }

    /// The image `info` describes, in device-local memory, with a view of its format; `None`
    /// where a step is refused (what was made goes).
    pub(super) fn of(
        vk: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        info: &vk::ImageCreateInfo,
    ) -> Option<Owned> {
        let mut owned = Owned::default();
        match owned.make(vk, memory, info, info.format) {
            Ok(()) => Some(owned),
            Err(e) => {
                log::warn!(target: "reims_vgpu_vulkan::swapchain", "an image of the post stage's own (format {}): {e}", info.format.as_raw());
                owned.destroy(vk);
                None
            }
        }
    }

    /// Makes the image of `info`, its memory and its view into `self`, which holds what was made
    /// where a step is refused.
    fn make(
        &mut self,
        vk: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        info: &vk::ImageCreateInfo,
        format: vk::Format,
    ) -> Result<(), vk::Result> {
        // SAFETY: valid create infos on the runtime's live device; the image is bound once.
        unsafe {
            self.image = vk.create_image(info, None)?;
            let needs = vk.get_image_memory_requirements(self.image);
            let kind = memory_type(
                memory,
                needs.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(kind);
            self.memory = vk.allocate_memory(&alloc, None)?;
            vk.bind_image_memory(self.image, self.memory, 0)?;
            self.view = vk.create_image_view(&view_info(self.image, format), None)?;
        }
        Ok(())
    }

    /// Destroys what was made.
    pub(super) fn destroy(&self, vk: &ash::Device) {
        // SAFETY: the caller's: nothing pending uses them; a null handle is ignored.
        unsafe {
            vk.destroy_image_view(self.view, None);
            vk.destroy_image(self.image, None);
            vk.free_memory(self.memory, None);
        }
    }
}

/// A 2D image of `format`, `size` pixels and `usage`, optimal, of one queue family, its contents
/// undefined.
pub(super) fn image_info<'a>(
    format: vk::Format,
    size: (u32, u32),
    usage: vk::ImageUsageFlags,
) -> vk::ImageCreateInfo<'a> {
    vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: size.0,
            height: size.1,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
}

/// A 2D view of all of `image` in `format`.
pub(super) fn view_info(image: vk::Image, format: vk::Format) -> vk::ImageViewCreateInfo<'static> {
    vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(color_range())
}

/// A colour image's one level and layer.
pub(super) fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}

/// The first memory type of `bits` with `flags`.
pub(super) fn memory_type(
    memory: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Option<u32> {
    let count = usize::try_from(memory.memory_type_count).ok()?;
    (0..count)
        .zip(memory.memory_types.iter())
        .find(|(i, t)| bits & (1 << i) != 0 && t.property_flags.contains(flags))
        .and_then(|(i, _)| u32::try_from(i).ok())
}

/// A host-visible, coherent buffer of `len` bytes for `usage`, mapped; `None` where refused.
pub(super) fn host_buffer(
    vk: &ash::Device,
    memory: &vk::PhysicalDeviceMemoryProperties,
    len: u64,
    usage: vk::BufferUsageFlags,
) -> Option<(vk::Buffer, vk::DeviceMemory, *mut u8)> {
    let info = vk::BufferCreateInfo::default().size(len).usage(usage);
    // SAFETY: valid create infos on the runtime's live device; on a refusal what was made goes.
    unsafe {
        let buffer = vk.create_buffer(&info, None).ok()?;
        let needs = vk.get_buffer_memory_requirements(buffer);
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(kind) = memory_type(memory, needs.memory_type_bits, host) else {
            vk.destroy_buffer(buffer, None);
            return None;
        };
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(kind);
        let Ok(mem) = vk.allocate_memory(&alloc, None) else {
            vk.destroy_buffer(buffer, None);
            return None;
        };
        let mapped = vk
            .bind_buffer_memory(buffer, mem, 0)
            .and_then(|()| vk.map_memory(mem, 0, len, vk::MemoryMapFlags::empty()));
        match mapped {
            Ok(ptr) => Some((buffer, mem, ptr.cast::<u8>())),
            Err(_) => {
                vk.destroy_buffer(buffer, None);
                vk.free_memory(mem, None);
                None
            }
        }
    }
}
