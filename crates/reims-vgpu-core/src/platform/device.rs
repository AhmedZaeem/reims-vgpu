//! Platform trait: `GpuDevice`: MTLDevice selectors, SPI included, and the two Metal C SPI
//! functions that take a device.
//!
//! Conventions (architecture 4.2): zero-argument getters return `T` (the metal crate's `send_get`
//! dies on a raise); every method with arguments and every creator returns `RaiseResult<T>`;
//! creators return `Option` because Metal can return nil whether or not core checks.
//!
//! Creators and encoders hand Metal much of what the guest sends as it is, so Metal's own
//! validation, or the driver, ends the process at the op whose input breaks Metal's rules: a
//! pipeline made from a nil or invalid function or with an unspecialized function constant, a
//! malformed serialized descriptor, a texture descriptor Metal refuses, a second encoder over an
//! open one, an encoder open at the commit, a nil indirect buffer. An isolated task's thread is no
//! exception (`tasks::isolation::life`). A method whose input can do so says it on an `aborts:`
//! line.

use std::sync::Arc;

use super::caps::DeviceCaps;
use super::host_range::HostRange;
use super::types::{
    NsErrorText, PixelFormatInfo, SizeAndAlign, TextureLevelInfo, TextureLevelQuery,
};
use super::values::{
    BufferDesc, DepthStencilDesc, HeapDesc, HeapMade, IcbDesc, RenderPipelineDesc, SamplerDesc,
};
use super::{Handle, Platform};
use crate::raise::{OnFault, RaiseResult};
use crate::rt::Hold;

/// A deallocator Metal calls once when a no-copy buffer is freed (the
/// `newBufferWithBytesNoCopy:…deallocator:` block). `None` is a nil block.
pub type NoCopyDeallocator = Box<dyn FnOnce() + Send>;

/// The deserialization context's `functionWithFunctionRef:` (`MTLDeserializationContext`,
/// PGResourceManagerDeserializationContext): runs synchronously on the calling thread, during the
/// SPI call, once per function reference the blob names, under the hold the platform
/// hands it (Metal's runs it under a handler of its own). `Err` is a throw inside the lookup (a
/// task cursor or a creator raising), which the platform carries through Metal's send to the
/// caller as the same raise.
pub type FunctionResolver<'a, P> =
    &'a mut dyn FnMut(Hold<'_>, u64) -> RaiseResult<Option<<P as Platform>::Function>>;

/// A hold of the range of Metal's GPU address space a no-copy buffer takes, made without the
/// buffer ([`GpuDevice::hold_buffer_range`]): later placements number after it as after the
/// buffer, and its drop frees the range as the buffer's release does. The platform's own value,
/// boxed.
pub struct RangeHold(Box<dyn std::any::Any + Send + Sync>);

impl RangeHold {
    /// The platform's hold.
    pub fn new(hold: impl std::any::Any + Send + Sync) -> RangeHold {
        RangeHold(Box::new(hold))
    }

    /// The platform's hold, where it is a `T`.
    pub fn take<T: std::any::Any>(self) -> Result<T, RangeHold> {
        match self.0.downcast::<T>() {
            Ok(hold) => Ok(*hold),
            Err(other) => Err(RangeHold(other)),
        }
    }
}

impl std::fmt::Debug for RangeHold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RangeHold")
    }
}

/// A region of a buffer of the platform's own, outside Metal's space, that the CPU writes and a
/// blit reads ([`GpuDevice::page_in_staging`]): `length` bytes from `offset` in `buffer`, at
/// `host` on the CPU, the region given back as `release` drops.
pub struct Staging<P: Platform> {
    /// The buffer.
    pub buffer: P::Buffer,
    /// The region's first byte in it.
    pub offset: u64,
    /// The region's first byte on the CPU.
    pub host: crate::host::HostPtr,
    /// Its length.
    pub length: u64,
    /// Gives the region back as it drops: after the last command buffer that reads it completed.
    pub release: Box<dyn Send>,
}

/// How far page-ins are copied on the CPU (`REIMS_VGPU_PAGEIN_HOST_COPY`,
/// `crate::resources::page_in`): not at all; where the exec's paging buffer waits for nothing
/// and no page-out of its task is in flight (`1`); or wherever no page-out of any task is in
/// flight (`2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum CopyLevel {
    /// Never: every page-in binds its transfer buffer.
    #[default]
    Off,
    /// Where the paging buffer waits for nothing and the task has no page-out in flight.
    WaitMet,
    /// Wherever no task has a page-out in flight, whatever the paging buffer waits for.
    NoPageOuts,
}

/// Why [`GpuDevice::page_in_staging`] gave no region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagingRefused {
    /// The platform offers none, or more than its regions hold.
    Unavailable,
    /// None is free now.
    Full,
}

/// `id<MTLDevice>` (`id<MTLDeviceSPI>`).
pub trait GpuDevice<P: Platform>: Handle {
    /// sel: allowLibrariesFromOtherPlatforms SPI
    /// Side effect only; sent once per device, where no handler is live: a raise inside it dies
    /// at the send.
    fn allow_foreign_libraries(&self);
    /// sel: heapTextureSizeAndAlignWithDescriptor:
    /// The result reaches the guest (opcode 64, info 451/469).
    fn heap_texture_size_and_align(&self, desc: &P::TextureDescriptor)
    -> RaiseResult<SizeAndAlign>;
    /// sel: newBufferWithBytesNoCopy:length:options:deallocator: — (nil
    /// deallocator),. Wraps host memory with no copy: `bytes` is the pointer and the length, and
    /// its constructor's contract keeps it mapped until Metal runs `deallocator`, or, with no
    /// deallocator, for as long as the buffer lives.
    /// Reached both under a handler and with none: `on` says which this call is.
    fn new_buffer_over_host_memory(
        &self,
        on: OnFault,
        bytes: HostRange<'_>,
        options: u64,
        deallocator: Option<NoCopyDeallocator>,
    ) -> RaiseResult<Option<P::Buffer>>;
    /// sel: newBufferWithIOSurface: SPI — The buffer retains
    /// the surface (a guest-visible count).
    fn new_buffer_on_surface(
        &self,
        iosurface: Option<&P::Surface>,
    ) -> RaiseResult<Option<P::Buffer>>;
    /// sel: newBufferWithLength:options:
    /// nil means the resource is refused.
    /// Reached both under a handler and with none: `on` says which this call is.
    fn new_buffer_of_length(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
    ) -> RaiseResult<Option<P::Buffer>>;
    /// sel: newCommandQueue
    /// Never nil-checked. No path reaches it under a handler: a raise inside it dies at the send.
    fn new_command_queue(&self) -> Option<P::CommandQueue>;
    /// sel: newCommandQueueWithMaxCommandBufferCount:
    /// A queue of at most `count` uncompleted command buffers. Never nil-checked, as
    /// [`new_command_queue`](Self::new_command_queue). A platform without its own makes Metal's
    /// default queue, of 64.
    fn new_command_queue_with_max_command_buffer_count(
        &self,
        count: usize,
    ) -> Option<P::CommandQueue> {
        let _ = count;
        self.new_command_queue()
    }
    /// How far page-ins may copy the guest's bytes on the CPU into a staging region and blit
    /// from there ([`page_in_staging`](Self::page_in_staging)), in place of a no-copy buffer
    /// over the guest's pages ([`CopyLevel`]). Not a Metal call: a platform without its own
    /// answers [`CopyLevel::Off`].
    fn page_in_host_copy(&self) -> CopyLevel {
        CopyLevel::Off
    }
    /// A hold of the range of Metal's space a no-copy buffer of `length` bytes takes, its first
    /// byte starting a page ([`RangeHold`]), made now. `None` where the platform keeps no model of
    /// Metal's space (Metal numbers its own buffers) or the space refuses the range, where such a
    /// buffer made now would be nil. Not a Metal call.
    fn hold_buffer_range(&self, length: u64) -> Option<RangeHold> {
        let _ = length;
        None
    }
    /// [`new_buffer_over_host_memory`](Self::new_buffer_over_host_memory), the buffer made in the
    /// range `range` holds where it fits there ([`hold_buffer_range`](Self::hold_buffer_range)),
    /// else where the space places it now. A platform without its own makes it as the plain call
    /// does.
    fn new_buffer_over_host_memory_in(
        &self,
        on: OnFault,
        bytes: HostRange<'_>,
        options: u64,
        deallocator: Option<NoCopyDeallocator>,
        range: RangeHold,
    ) -> RaiseResult<Option<P::Buffer>> {
        drop(range);
        self.new_buffer_over_host_memory(on, bytes, options, deallocator)
    }
    /// A staging region of `length` bytes for a page-in's copy on the CPU ([`Staging`]). Not a
    /// Metal call: a platform without its own has none.
    fn page_in_staging(&self, length: u64) -> Result<Staging<P>, StagingRefused> {
        let _ = length;
        Err(StagingRefused::Unavailable)
    }
    /// sel: newComputePipelineDescriptorWithSerializedData:deserializationContext: SPI
    /// `data` becomes a `dispatch_data_t` with core's destructor; `context` runs synchronously
    /// during the call. aborts: a malformed or truncated blob, inside Metal's deserializer.
    fn deserialize_compute_pipeline_descriptor(
        &self,
        hold: Hold<'_>,
        data: &[u8],
        context: FunctionResolver<'_, P>,
    ) -> RaiseResult<Option<P::ComputePipelineDescriptor>>;
    /// sel: newComputePipelineStateWithDescriptor:options:reflection:error:
    /// Core passes nil `reflection`; `Err` is the `NSError` (nil error with a nil state is
    /// `Ok(None)`). The descriptor is nil when its serialized form deserializes to nil; core sends
    /// it unchecked, and Metal answers nil with an error (testing.md 6.18).
    fn new_compute_pipeline_state(
        &self,
        descriptor: Option<&P::ComputePipelineDescriptor>,
        options: u64,
    ) -> RaiseResult<Result<Option<P::ComputePipeline>, NsErrorText>>;
    /// sel: newComputePipelineStateWithFunction:error:
    /// The function may be nil (a library with no such function); core asserts on nil in the
    /// service. No path reaches it under a handler: a raise inside it dies at the send.
    fn new_compute_pipeline_state_for_function(
        &self,
        compute_function: Option<&P::Function>,
    ) -> Result<Option<P::ComputePipeline>, NsErrorText>;
    /// sel: newLibraryWithSource:options:error:
    /// The library of our own shaders: the display's present functions and the XR10 blit
    /// kernels, from the Metal Shading Language the platform embeds. It is compiled once per
    /// Metal device, and each call answers a new reference to it; `Err` is the compiler's
    /// `NSError`. No path reaches it under a handler: a raise inside it dies at the send.
    fn new_shader_library(&self) -> Result<Option<P::Library>, NsErrorText>;
    /// sel: newEvent
    /// Reached both under a handler and with none: `on` says which this call is.
    fn new_event(&self, on: OnFault) -> RaiseResult<Option<P::Event>>;
    /// sel: newFence
    fn new_fence(&self) -> RaiseResult<Option<P::Fence>>;
    /// sel: newLibraryWithData:error: — `data` becomes a
    /// `dispatch_data_t`; `Err` is the `NSError`, whose description core logs.
    fn new_library(&self, data: &[u8]) -> RaiseResult<Result<Option<P::Library>, NsErrorText>>;
    /// sel: newRasterizationRateMapWithDescriptor:
    /// aborts: the third layer on the suite's host (render_ratemap_three_layers).
    fn new_rate_map(&self, descriptor: &P::RateMapDescriptor) -> RaiseResult<Option<P::RateMap>>;
    /// sel: newRenderPipelineDescriptorWithSerializedData:deserializationContext: SPI
    /// As the compute form. aborts: malformed blobs.
    fn deserialize_render_pipeline_descriptor(
        &self,
        hold: Hold<'_>,
        data: &[u8],
        context: FunctionResolver<'_, P>,
    ) -> RaiseResult<Option<P::RenderPipelineDescriptor>>;
    /// sel: newRenderPipelineStateWithDescriptor:options:reflection:error:
    /// Core passes nil `reflection`, and a nil descriptor unchecked, as the compute form.
    fn new_render_pipeline_state_from_descriptor(
        &self,
        descriptor: Option<&P::RenderPipelineDescriptor>,
        options: u64,
    ) -> RaiseResult<Result<Option<P::RenderPipeline>, NsErrorText>>;
    /// sel: newRenderPipelineStateWithTileDescriptor:options:reflection:error:
    /// Core passes nil `reflection`, and a nil descriptor unchecked, as the compute form.
    fn new_tile_render_pipeline_state(
        &self,
        descriptor: Option<&P::TileRenderPipelineDescriptor>,
        options: u64,
    ) -> RaiseResult<Result<Option<P::RenderPipeline>, NsErrorText>>;
    /// sel: newSharedEvent — One per FIFO. No path reaches it under a handler: a raise inside
    /// it dies at the send.
    fn new_shared_event(&self) -> Option<P::SharedEvent>;
    /// sel: newSharedEventWithHandle: — Opens the FIFO
    /// event the host sent; the handle may be nil (decoded from the wire). No path reaches it
    /// under a handler: a raise inside it dies at the send.
    fn open_shared_event(
        &self,
        shared_event_handle: Option<&P::SharedEventHandle>,
    ) -> Option<P::SharedEvent>;
    /// sel: newSharedTextureWithDescriptor:
    fn new_shared_texture(
        &self,
        descriptor: &P::TextureDescriptor,
    ) -> RaiseResult<Option<P::Texture>>;
    /// sel: newSharedTextureWithHandle:withResourceIndex: SPI
    /// The index is the guest's placement word, unverified.
    fn open_shared_texture(
        &self,
        handle: Option<&P::SharedTextureHandle>,
        resource_index: u64,
    ) -> RaiseResult<Option<P::Texture>>;
    /// sel: newTextureWithDescriptor:
    /// Reached both under a handler and with none: `on` says which this call is.
    fn new_texture(
        &self,
        on: OnFault,
        descriptor: &P::TextureDescriptor,
    ) -> RaiseResult<Option<P::Texture>>;
    /// sel: newTextureWithDescriptor:iosurface:plane:
    /// The texture retains the surface (guest-visible count). aborts: display opcode 8 with some
    /// descriptors (testing.md 7.4).
    fn new_texture_on_surface(
        &self,
        descriptor: &P::TextureDescriptor,
        iosurface: Option<&P::Surface>,
        plane: u64,
    ) -> RaiseResult<Option<P::Texture>>;
    /// sel: newTileRenderPipelineDescriptorWithSerializedData:deserializationContext: SPI
    /// As the compute form, over core's buffer: `malloc(buffer_length)` (the cursor's remaining
    /// bytes) holding `data` (the `descriptorLength` bytes read into it, which the data spans),
    /// never freed. aborts: malformed blobs.
    fn deserialize_tile_render_pipeline_descriptor(
        &self,
        hold: Hold<'_>,
        data: &[u8],
        buffer_length: u64,
        context: FunctionResolver<'_, P>,
    ) -> RaiseResult<Option<P::TileRenderPipelineDescriptor>>;
    /// sel: reserveResourceIndicesForResourceType:indices:indexCount: SPI
    /// (types 0, 1 and 5). `indexCount` is `indices.len()`.
    fn reserve_resource_indices(&self, resource_type: u64, indices: &[u64]) -> RaiseResult<()>;
    /// C SPI `MTLPixelFormatGetInfoForDevice(device, format)`
    /// 0x38 bytes, copied out whole.
    fn pixel_format_info(&self, format: u64) -> PixelFormatInfo;
    /// C SPI `MTLGetTextureLevelInfoForDeviceWithOptions(device, …)`
    /// 0x68 bytes.
    fn texture_level_info(&self, q: &TextureLevelQuery) -> TextureLevelInfo;

    // Capabilities and creators from values.
    /// The device's capabilities: read in full on the first call for this device, then shared.
    fn caps(&self) -> Arc<DeviceCaps>;
    /// sel: newBufferWithDescriptor: SPI — from a private `MTLBufferDescriptor` made from
    /// `desc`.
    fn new_buffer(&self, desc: BufferDesc<'_>) -> RaiseResult<Option<P::Buffer>>;
    /// sel: newHeapWithDescriptor: — from a heap descriptor made from `desc`, and that
    /// descriptor's `resourceOptions` read after the creation.
    fn new_heap(&self, desc: &HeapDesc<'_, P>) -> RaiseResult<HeapMade<P>>;
    /// sel: newSamplerStateWithDescriptor: — from a sampler descriptor made from `desc`.
    fn new_sampler_state(&self, desc: &SamplerDesc) -> RaiseResult<Option<P::SamplerState>>;
    /// sel: newDepthStencilStateWithDescriptor: — from a depth-stencil descriptor made from
    /// `desc`.
    fn new_depth_stencil_state(
        &self,
        desc: &DepthStencilDesc,
    ) -> RaiseResult<Option<P::DepthStencilState>>;
    /// sel: newIndirectCommandBufferWithDescriptor:maxCommandCount:options: — from an ICB
    /// descriptor made from `desc`.
    fn new_indirect_command_buffer(
        &self,
        desc: &IcbDesc,
        max_count: u64,
        options: u64,
    ) -> RaiseResult<Option<P::Icb>>;
    /// sel: newRenderPipelineStateWithDescriptor:error: — from a render pipeline descriptor
    /// made from `desc` (a raise from its colour attachment lookup comes first). No path reaches
    /// it under a handler: either raise dies at its send.
    fn new_render_pipeline_state(
        &self,
        desc: &RenderPipelineDesc<'_, P>,
    ) -> Result<Option<P::RenderPipeline>, NsErrorText>;
}
