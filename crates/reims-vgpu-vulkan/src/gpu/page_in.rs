//! This platform's side of core's page-ins copied on the CPU (`reims_vgpu_core::resources::page_in`):
//! the switch, `REIMS_VGPU_PAGEIN_HOST_COPY` at `1` or `2` (off by default; [`level`]), and the
//! staging regions the copies go to.
//!
//! - **The staging buffer.** One a device, made at its first such page-in: [`CAPACITY`] bytes of
//!   `Shared` storage, which the CPU writes and a blit reads, made outside Metal's space
//!   (`AddressPlacement::Outside`), so it numbers nothing the guest sees ([`super::metal_space`]).
//! - **Regions.** A page-in takes its length rounded up to [`ALIGN`], at the lowest free offset
//!   that holds it ([`Space`]); the region goes back as its release drops, which core does once
//!   the paging buffer that reads it completed. A page-in that finds no room takes the transfer
//!   buffer as before (core counts it).
//! - **Counted**: a transfer buffer made later in a page-in's held range that did not fit there
//!   ([`moved`]), which the timing log shows.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use metal2vulkan_runtime as rt;
use reims_vgpu_core::host::HostPtr;
use reims_vgpu_core::platform::Handle;
use reims_vgpu_core::platform::device::{CopyLevel, Staging, StagingRefused};
use reims_vgpu_core::platform::resource::Buffer as _;
use reims_vgpu_core::sync::Mutex;

use super::device::VulkanDevice;
use super::resource::VulkanBuffer;
use crate::VulkanPlatform;

/// The staging buffer's bytes.
pub const CAPACITY: u64 = 64 << 20;

/// A region's alignment: a page, past every texel block a blit's source offset must keep.
pub const ALIGN: u64 = 1 << 12;

/// How far page-ins are copied on the CPU ([`CopyLevel`]): `REIMS_VGPU_PAGEIN_HOST_COPY` set to
/// `2` for [`CopyLevel::NoPageOuts`], to `1`, `true`, `yes` or `on` for [`CopyLevel::WaitMet`],
/// else off; read once.
pub fn level() -> CopyLevel {
    static LEVEL: OnceLock<CopyLevel> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let set = std::env::var("REIMS_VGPU_PAGEIN_HOST_COPY").unwrap_or_default();
        match set.trim().to_ascii_lowercase().as_str() {
            "2" => CopyLevel::NoPageOuts,
            "1" | "true" | "yes" | "on" => CopyLevel::WaitMet,
            _ => CopyLevel::Off,
        }
    })
}

/// Whether page-ins are copied on the CPU at all ([`level`]).
pub fn on() -> bool {
    level() != CopyLevel::Off
}

/// The transfer buffers made later in a page-in's held range that did not fit there, and so
/// were placed anew ([`super::metal_space::placing_in`]).
static MOVED: AtomicU64 = AtomicU64::new(0);

/// The offset into one of Metal's pages a page-in's hold of its transfer buffer's range takes
/// ([`super::metal_space::hold_no_copy`]): the largest a mapping of core's may start at, Metal's
/// page less the host's (12 KiB on Linux's 4 KiB pages, none on a Mac's 16 KiB ones), so that the
/// transfer buffer made later in the range fits wherever the kernel maps it. Its numbering is the
/// one a mapping at that offset gives the buffer.
pub fn hold_offset() -> u64 {
    use reims_vgpu_core::platform::os::vm::HostVm as _;
    let page = super::metal_space::PAGE;
    page.saturating_sub(crate::os::OsVm::new().page_size()) % page
}

/// Where a transfer buffer of `length` bytes whose first byte is at host address `at` is made in
/// the range `hold` keeps ([`super::metal_space::placing_in`]), counted where it does not fit and
/// is placed anew ([`moved`]).
pub fn placing_held(
    hold: super::metal_space::Hold,
    length: u64,
    at: u64,
) -> (rt::AddressPlacement, super::metal_space::Placing) {
    let bytes = super::metal_space::Bytes::NoCopy(at);
    let (placement, placing, fitted) = super::metal_space::placing_in(hold, length, bytes);
    if !fitted {
        MOVED.fetch_add(1, Ordering::Relaxed);
    }
    (placement, placing)
}

/// The transfer buffers placed anew so far ([`count_moved`]).
pub fn moved() -> u64 {
    MOVED.load(Ordering::Relaxed)
}

/// The free bytes of a staging buffer: first byte to length, whole [`ALIGN`] units, none
/// touching another.
#[derive(Debug)]
struct Space {
    free: BTreeMap<u64, u64>,
}

impl Space {
    /// A buffer of `capacity` bytes, all free.
    fn new(capacity: u64) -> Space {
        Space {
            free: BTreeMap::from([(0, capacity)]),
        }
    }

    /// The lowest free offset that holds `length` bytes, now taken; `None` where none does.
    fn take(&mut self, length: u64) -> Option<u64> {
        let (&at, &free) = self.free.iter().find(|&(_, &free)| free >= length)?;
        self.free.remove(&at);
        if free > length {
            self.free.insert(at + length, free - length);
        }
        Some(at)
    }

    /// `length` bytes at `at` free again, joined to the free bytes they touch.
    fn give(&mut self, at: u64, length: u64) {
        let (mut start, mut end) = (at, at + length);
        if let Some((&before, &free)) = self.free.range(..at).next_back()
            && before + free == at
        {
            self.free.remove(&before);
            start = before;
        }
        if let Some(free) = self.free.remove(&end) {
            end += free;
        }
        self.free.insert(start, end - start);
    }
}

/// A device's staging buffer.
struct Ring {
    /// The device it is of, by its id.
    device: u64,
    /// The buffer.
    buffer: VulkanBuffer,
    /// Its first byte on the CPU.
    host: HostPtr,
    /// Its free bytes.
    space: Mutex<Space>,
}

/// A region a page-in holds until core drops it, which gives it back.
struct Region {
    ring: Arc<Ring>,
    at: u64,
    length: u64,
}

impl Drop for Region {
    fn drop(&mut self) {
        self.ring.space.lock().give(self.at, self.length);
    }
}

/// Every device's staging buffer, made at its first page-in copied on the CPU and kept for the
/// process.
static RINGS: Mutex<Vec<Arc<Ring>>> = Mutex::new(Vec::new());

/// `device`'s staging buffer, made now where it has none; `None` where the runtime makes none.
fn ring_of(device: &VulkanDevice) -> Option<Arc<Ring>> {
    let id = device.id().0;
    let mut rings = RINGS.lock();
    if let Some(ring) = rings.iter().find(|r| r.device == id) {
        return Some(Arc::clone(ring));
    }
    let descriptor = rt::BufferDescriptor::new(
        CAPACITY,
        rt::ResourceOptions::shared(),
        rt::BufferContents::Zero,
    )
    .with_placement(rt::AddressPlacement::Outside);
    let raw = match device.raw.new_buffer_with_descriptor(descriptor) {
        Ok(raw) => raw,
        Err(e) => {
            log::warn!(
                target: "reims_vgpu_vulkan::copies",
                "page-ins copied on the CPU: the runtime made no staging buffer: {e}"
            );
            return None;
        }
    };
    let buffer = device.buffer(raw, None);
    let host = buffer.contents();
    if host.is_null() {
        return None;
    }
    let ring = Arc::new(Ring {
        device: id,
        buffer,
        host,
        space: Mutex::new(Space::new(CAPACITY)),
    });
    rings.push(Arc::clone(&ring));
    Some(ring)
}

/// A staging region of `length` bytes on `device` (`GpuDevice::page_in_staging`).
pub fn staging(
    device: &VulkanDevice,
    length: u64,
) -> Result<Staging<VulkanPlatform>, StagingRefused> {
    if !on() || length == 0 || length > CAPACITY {
        return Err(StagingRefused::Unavailable);
    }
    let ring = ring_of(device).ok_or(StagingRefused::Unavailable)?;
    let taken = length.next_multiple_of(ALIGN);
    let at = ring.space.lock().take(taken).ok_or(StagingRefused::Full)?;
    Ok(Staging {
        buffer: ring.buffer.clone_ref(),
        offset: at,
        host: ring.host.wrapping_add(at),
        length,
        release: Box::new(Region {
            ring: Arc::clone(&ring),
            at,
            length: taken,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hold at [`hold_offset`] takes the transfer buffer made later in it wherever its
    /// mapping lies in a page, at every length, and counts nothing placed anew; one at offset 0
    /// places anew, and counts, a buffer whose bytes reach a page further. On the process's
    /// space, as the device's holds are.
    #[test]
    fn a_hold_at_the_largest_offset_takes_every_later_buffer() {
        use super::super::metal_space::{PAGE, hold_no_copy};
        let host = PAGE - hold_offset();
        let lengths = [
            host,
            6 * host,
            0x5800,
            0x16000,
            3 * PAGE,
            0x40000,
            0x40000 + host,
        ];
        let before = moved();
        for length in lengths {
            for at in (0..PAGE).step_by(usize::try_from(host).unwrap()) {
                let hold = hold_no_copy(length, hold_offset()).unwrap();
                let held_at = hold.address();
                let (placement, placing) = placing_held(hold, length, at);
                let expected = held_at.map(|a| a + at);
                assert!(
                    matches!(placement, rt::AddressPlacement::At(a) if Some(a.0) == expected),
                    "length {length:#x} at {at:#x}"
                );
                drop(placing.made());
            }
        }
        assert_eq!(moved(), before, "nothing placed anew");
        if hold_offset() != 0 {
            let hold = hold_no_copy(3 * PAGE, 0).unwrap();
            let (_, placing) = placing_held(hold, 3 * PAGE, hold_offset());
            drop(placing.made());
            assert_eq!(moved(), before + 1, "a page further, placed anew");
        }
    }

    /// The lowest free offset that holds the length is taken, split from the rest.
    #[test]
    fn regions_are_taken_lowest_first() {
        let mut space = Space::new(16 * ALIGN);
        assert_eq!(space.take(4 * ALIGN), Some(0));
        assert_eq!(space.take(4 * ALIGN), Some(4 * ALIGN));
        assert_eq!(space.take(8 * ALIGN), Some(8 * ALIGN));
        assert_eq!(space.take(ALIGN), None);
    }

    /// A region given back joins the free bytes on both sides, so a larger one fits again.
    #[test]
    fn regions_given_back_join_their_neighbours() {
        let mut space = Space::new(12 * ALIGN);
        let a = space.take(4 * ALIGN).unwrap();
        let b = space.take(4 * ALIGN).unwrap();
        let c = space.take(4 * ALIGN).unwrap();
        space.give(a, 4 * ALIGN);
        space.give(c, 4 * ALIGN);
        assert_eq!(space.take(8 * ALIGN), None);
        space.give(b, 4 * ALIGN);
        assert_eq!(space.take(12 * ALIGN), Some(0));
    }

    /// Regions given back out of order, the lowest hole that fits is taken.
    #[test]
    fn the_lowest_hole_that_fits_is_reused() {
        let mut space = Space::new(10 * ALIGN);
        let a = space.take(2 * ALIGN).unwrap();
        let _b = space.take(2 * ALIGN).unwrap();
        let c = space.take(4 * ALIGN).unwrap();
        space.give(c, 4 * ALIGN);
        space.give(a, 2 * ALIGN);
        assert_eq!(space.take(3 * ALIGN), Some(c));
        assert_eq!(space.take(2 * ALIGN), Some(a));
    }
}
