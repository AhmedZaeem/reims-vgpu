//! Page-ins copied on the CPU (`REIMS_VGPU_PAGEIN_HOST_COPY` on the Vulkan platform, off by
//! default; [`CopyLevel`]): a single-plane texture's page-in copies the guest's bytes into a
//! staging region of the platform's own ([`GpuDevice::page_in_staging`]) and blits from there,
//! in place of the no-copy buffer over the guest's pages its transfer buffer is (a mapping of the
//! pages, then the device's import of them). Everything the GPU does stays as today: the same
//! paging buffer, its waits and signal, and the same blits, from other bytes holding the same
//! values.
//!
//! - **When.** Only where the guest's bytes are final when the CPU reads them, at the exec's
//!   prepare, rather than when the paging buffer's blit runs ([`outer`], [`inner`]). What writes
//!   guest memory from the GPU: an exec's page-out buffer (`complete_resources`, on its task's
//!   paging queue, behind its exec), a flush's evictions (committed and waited for, so never in
//!   flight), and GPU work that writes memory over guest pages in place (a buffer, heap or shared
//!   backing over them). The levels:
//!   - **1, the wait met**: the paging buffer waits for nothing (the exec's wait is on its own
//!     task's previous exec, `prepare_event` none), and no page-out of the task is in flight
//!     ([`TaskCore::pageouts_in_flight`](crate::tasks::shared::TaskCore)). That the wait is met does
//!     not mean the previous exec completed: its GPU work, and with it the task's page-outs, may
//!     still run; a page-in's blit on the same paging queue reads after them, where the CPU would
//!     read before, so they are counted.
//!   - **2, no page-out anywhere**: no task's page-out is in flight ([`pageouts_in_flight`]),
//!     whatever the paging buffer waits for. The wait it skips is on an exec's *scheduling*
//!     (`encodeSignalEventScheduled`), not its completion, so today's blit is not ordered after
//!     that exec's GPU writes either, only after its page-outs where they share its paging queue.
//!     The FIFO runs its commands in order, and an exec's `complete_resources` commits its page-out
//!     buffer before the FIFO takes its next command: at a later exec's prepare every earlier
//!     page-out of that FIFO is committed and counted, so none in flight means each one's writes
//!     are in memory before the copy reads it. A page-out another FIFO commits after the count is
//!     read lies on its own task's paging queue, unordered against this page-in's blit today too.
//!
//!   Either way the texture holds no transfer buffer (one held is reused as today), every guest
//!   page of it has a host address in the memory map, where the mapping would map it (a run the
//!   mapping refuses takes today's path, which refuses it as before), and it is at most
//!   [`LARGEST`] bytes, so the copy stays short on the FIFO thread. GPU work that writes those
//!   guest pages in place is unordered against the page-in on both paths: today's blit reads them
//!   as it runs, the copy at the prepare.
//! - **Numbering.** The transfer buffer took a range of Metal's GPU address space, and every later
//!   placement is numbered after it. The host path takes the same range without the buffer
//!   ([`GpuDevice::hold_buffer_range`]) and keeps it where the buffer would be, with the walk's
//!   runs ([`HostPaged`]): a discard or the texture's release drops it, which frees the range as
//!   the buffer's release does; a later page-out or page-in that needs the transfer buffer makes it
//!   over the kept runs, in the held range ([`GpuDevice::new_buffer_over_host_memory_in`]), as the
//!   first page-in would have made it. The one difference: a real buffer's range is freed once the
//!   last paging buffer that used it completed, the hold's at the drop, which differ only where a
//!   placement lands between a discard and that completion.
//! - **Counted** ([`counts`]), for each level: page-ins by the host path and their bytes, and
//!   today's path taken by reason ([`Fallback`]), while the switch is on.
//!
//! [`GpuDevice::page_in_staging`]: crate::platform::device::GpuDevice::page_in_staging
//! [`GpuDevice::hold_buffer_range`]: crate::platform::device::GpuDevice::hold_buffer_range
//! [`GpuDevice::new_buffer_over_host_memory_in`]: crate::platform::device::GpuDevice::new_buffer_over_host_memory_in

use std::sync::atomic::{AtomicU64, Ordering};

use crate::host::{HostPtr, PhysRange};
pub use crate::platform::device::CopyLevel;
use crate::platform::device::RangeHold;

/// The largest page-in the host path copies: past it, the copy's time on the FIFO thread would
/// outgrow what the transfer buffer costs.
pub const LARGEST: u64 = 4 << 20;

/// Why a page-in took today's path while the host path is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fallback {
    /// No paging buffer: nothing would read a staging region.
    NoPagingBuffer,
    /// The paging buffer waits for another task's or FIFO's work (level 1).
    WaitNotMet,
    /// A page-out may still write the guest's pages: the task's (level 1), any task's (level 2).
    PageOutsInFlight,
    /// Not a single-plane texture.
    Layout,
    /// The texture holds its transfer buffer.
    TransferBufferHeld,
    /// More than [`LARGEST`] bytes.
    Large,
    /// A guest page without a host address in the memory map, or no memory map.
    NoHostAddress,
    /// No staging region free.
    StagingFull,
    /// The platform gave no staging region or no hold of the range.
    Unavailable,
}

impl Fallback {
    /// Every reason, in [`counts`]' order.
    pub const ALL: [Fallback; 9] = [
        Fallback::NoPagingBuffer,
        Fallback::WaitNotMet,
        Fallback::PageOutsInFlight,
        Fallback::Layout,
        Fallback::TransferBufferHeld,
        Fallback::Large,
        Fallback::NoHostAddress,
        Fallback::StagingFull,
        Fallback::Unavailable,
    ];

    /// The reason's name in the timing log.
    pub const fn name(self) -> &'static str {
        match self {
            Fallback::NoPagingBuffer => "no paging buffer",
            Fallback::WaitNotMet => "wait not met",
            Fallback::PageOutsInFlight => "page-outs in flight",
            Fallback::Layout => "layout",
            Fallback::TransferBufferHeld => "transfer buffer held",
            Fallback::Large => "large",
            Fallback::NoHostAddress => "no host address",
            Fallback::StagingFull => "staging full",
            Fallback::Unavailable => "unavailable",
        }
    }

    /// Its slot in a level's [`COUNTS`].
    const fn slot(self) -> usize {
        match self {
            Fallback::NoPagingBuffer => 2,
            Fallback::WaitNotMet => 3,
            Fallback::PageOutsInFlight => 4,
            Fallback::Layout => 5,
            Fallback::TransferBufferHeld => 6,
            Fallback::Large => 7,
            Fallback::NoHostAddress => 8,
            Fallback::StagingFull => 9,
            Fallback::Unavailable => 10,
        }
    }
}

/// The process's counts for each level on (1 and 2): host page-ins, their bytes, then each
/// [`Fallback`]'s.
static COUNTS: [[AtomicU64; 11]; 2] = [const { [const { AtomicU64::new(0) }; 11] }; 2];

/// A level's counts, none for [`CopyLevel::Off`].
fn counts_of(level: CopyLevel) -> Option<&'static [AtomicU64; 11]> {
    match level {
        CopyLevel::Off => None,
        CopyLevel::WaitMet => COUNTS.first(),
        CopyLevel::NoPageOuts => COUNTS.get(1),
    }
}

/// The process's counts so far at `level`: page-ins by the host path, their bytes, and today's
/// path by reason, in [`Fallback::ALL`]'s order. A diagnostic.
pub fn counts(level: CopyLevel) -> (u64, u64, [u64; 9]) {
    let at = |slot: usize| {
        counts_of(level)
            .and_then(|c| c.get(slot))
            .map_or(0, |c| c.load(Ordering::Relaxed))
    };
    (at(0), at(1), Fallback::ALL.map(|f| at(f.slot())))
}

/// Counts a page-in by the host path of `bytes` at `level`.
fn count_host(level: CopyLevel, bytes: u64) {
    if let Some([n, b, ..]) = counts_of(level) {
        n.fetch_add(1, Ordering::Relaxed);
        b.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Counts a page-in that took today's path for `why` at `level`.
fn count_fallback(level: CopyLevel, why: Fallback) {
    if let Some(c) = counts_of(level).and_then(|c| c.get(why.slot())) {
        c.fetch_add(1, Ordering::Relaxed);
    }
}

/// The process's paging-out buffers committed and not yet completed, every task's (level 2).
static PAGEOUTS_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);

/// A paging-out buffer is about to be committed: counted in flight until its completion
/// ([`pageout_completed`]).
pub fn pageout_committed() {
    PAGEOUTS_IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
}

/// A paging-out buffer [`pageout_committed`] counted completed.
pub fn pageout_completed() {
    PAGEOUTS_IN_FLIGHT.fetch_sub(1, Ordering::SeqCst);
}

/// Every task's paging-out buffers in flight now.
pub fn pageouts_in_flight() -> u64 {
    PAGEOUTS_IN_FLIGHT.load(Ordering::SeqCst)
}

/// What an exec knows of its page-ins' order: whether it has a paging buffer, whether that
/// buffer waits for nothing, and the page-outs in flight of its task and of every task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Facts {
    /// It has a paging buffer.
    pub paging_buffer: bool,
    /// The paging buffer waits for nothing.
    pub wait_met: bool,
    /// The task's page-outs in flight.
    pub task_pageouts: u64,
    /// Every task's page-outs in flight.
    pub all_pageouts: u64,
}

/// The first reason an exec's page-ins all take today's path at `level`, from its `facts`;
/// `None` where each may take the host path ([`CopyLevel`]).
pub fn outer(level: CopyLevel, facts: Facts) -> Option<Fallback> {
    if !facts.paging_buffer {
        return Some(Fallback::NoPagingBuffer);
    }
    match level {
        CopyLevel::Off => Some(Fallback::Unavailable),
        CopyLevel::WaitMet if !facts.wait_met => Some(Fallback::WaitNotMet),
        CopyLevel::WaitMet if facts.task_pageouts != 0 => Some(Fallback::PageOutsInFlight),
        CopyLevel::NoPageOuts if facts.all_pageouts != 0 => Some(Fallback::PageOutsInFlight),
        CopyLevel::WaitMet | CopyLevel::NoPageOuts => None,
    }
}

/// The first reason one texture's page-in takes today's path, from the texture alone: whether
/// it holds its transfer buffer, and its length. `None` where it may take the host path.
pub fn inner(transfer_buffer_held: bool, length: u64) -> Option<Fallback> {
    if transfer_buffer_held {
        Some(Fallback::TransferBufferHeld)
    } else if length > LARGEST {
        Some(Fallback::Large)
    } else {
        None
    }
}

/// An exec's page-ins' route: off, all on today's path for one reason, or each decided by its
/// texture; and the staging regions the paging buffer reads, which go once it completes.
pub struct HostRoute {
    /// The level: nothing is counted where it is off.
    level: CopyLevel,
    /// Why every page-in takes today's path ([`outer`]).
    blocked: Option<Fallback>,
    /// The staging regions the paging buffer's blits read.
    kept: Vec<Box<dyn Send>>,
}

impl HostRoute {
    /// Today's path for every page-in, counting nothing: the switch off, or a caller with no
    /// paging buffer of its own (a shared backing's own page-in).
    pub fn off() -> HostRoute {
        HostRoute {
            level: CopyLevel::Off,
            blocked: None,
            kept: Vec::new(),
        }
    }

    /// The route of an exec whose task's device answers `level`, from its `facts` ([`outer`]).
    pub fn new(level: CopyLevel, facts: Facts) -> Self {
        HostRoute {
            level,
            blocked: outer(level, facts),
            kept: Vec::new(),
        }
    }

    /// Whether a page-in may try the host path: on, and not blocked.
    pub(crate) fn open(&self) -> bool {
        self.level != CopyLevel::Off && self.blocked.is_none()
    }

    /// A page-in took today's path for `why` (the route's own reason where blocked).
    pub(crate) fn fell_back(&self, why: Fallback) {
        count_fallback(self.level, self.blocked.unwrap_or(why));
    }

    /// A page-in of `bytes` took the host path, reading `region` until the paging buffer completes.
    pub(crate) fn took(&mut self, bytes: u64, region: Box<dyn Send>) {
        count_host(self.level, bytes);
        self.kept.push(region);
    }

    /// The staging regions the paging buffer reads, for its completed handler; none where no
    /// page-in took the host path.
    pub fn kept(&mut self) -> Option<Vec<Box<dyn Send>>> {
        (!self.kept.is_empty()).then(|| std::mem::take(&mut self.kept))
    }
}

/// The guest pages of a page-in as the transfer buffer's mapping maps them: the walk's runs of
/// guest physical pages, each one's host address in the memory map, and whether a page is
/// read-only (the mapping is then read-only).
#[derive(Debug, Clone)]
pub struct PagedRuns {
    /// The runs of guest physical pages, in the texture's order.
    pub physical: Vec<PhysRange>,
    /// Where each run lies in the memory map.
    pub host: Vec<HostPtr>,
    /// Whether a page is read-only.
    pub read_only: bool,
}

impl PagedRuns {
    /// Their bytes.
    pub fn length(&self) -> u64 {
        (self.physical.iter()).fold(0u64, |n, r| n.wrapping_add(r.physical_length))
    }
}

/// What a texture paged in by the host path keeps where its transfer buffer would be: the
/// first walk's runs, which a later transfer buffer is made over, and the range of Metal's space
/// the buffer would hold.
#[derive(Debug)]
pub struct HostPaged {
    /// The runs.
    pub runs: PagedRuns,
    /// The range.
    pub range: RangeHold,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Facts that let both levels through.
    const CLEAR: Facts = Facts {
        paging_buffer: true,
        wait_met: true,
        task_pageouts: 0,
        all_pageouts: 0,
    };

    /// Level 1: the paging buffer, the wait, the task's page-outs, in that order; other tasks'
    /// page-outs do not matter.
    #[test]
    fn level_one_reasons_in_order() {
        let at = |f: Facts| outer(CopyLevel::WaitMet, f);
        let none = Facts::default();
        assert_eq!(at(none), Some(Fallback::NoPagingBuffer));
        let unmet = Facts {
            wait_met: false,
            task_pageouts: 1,
            ..CLEAR
        };
        assert_eq!(at(unmet), Some(Fallback::WaitNotMet));
        let task = Facts {
            task_pageouts: 1,
            all_pageouts: 1,
            ..CLEAR
        };
        assert_eq!(at(task), Some(Fallback::PageOutsInFlight));
        let others = Facts {
            all_pageouts: 3,
            ..CLEAR
        };
        assert_eq!(at(others), None);
        assert_eq!(at(CLEAR), None);
    }

    /// Level 2: the paging buffer, then any task's page-outs; the wait does not matter.
    #[test]
    fn level_two_reasons_in_order() {
        let at = |f: Facts| outer(CopyLevel::NoPageOuts, f);
        assert_eq!(at(Facts::default()), Some(Fallback::NoPagingBuffer));
        let unmet = Facts {
            wait_met: false,
            ..CLEAR
        };
        assert_eq!(at(unmet), None);
        let others = Facts {
            wait_met: false,
            all_pageouts: 1,
            ..CLEAR
        };
        assert_eq!(at(others), Some(Fallback::PageOutsInFlight));
        assert_eq!(outer(CopyLevel::Off, CLEAR), Some(Fallback::Unavailable));
    }

    /// A held transfer buffer comes before the length; [`LARGEST`] itself is copied.
    #[test]
    fn inner_reasons_in_order() {
        assert_eq!(inner(true, LARGEST + 1), Some(Fallback::TransferBufferHeld));
        assert_eq!(inner(false, LARGEST + 1), Some(Fallback::Large));
        assert_eq!(inner(false, LARGEST), None);
        assert_eq!(inner(false, 4096), None);
    }

    /// Off counts nothing; a blocked route counts its own reason, at its own level only.
    #[test]
    fn a_route_counts_its_own_reason_at_its_level() {
        let off = HostRoute::off();
        assert!(!off.open());
        let unmet = Facts {
            wait_met: false,
            ..CLEAR
        };
        let blocked = HostRoute::new(CopyLevel::WaitMet, unmet);
        assert!(!blocked.open());
        let at = |f: Fallback| Fallback::ALL.iter().position(|&g| g == f).unwrap();
        let (one, two) = (
            counts(CopyLevel::WaitMet).2,
            counts(CopyLevel::NoPageOuts).2,
        );
        blocked.fell_back(Fallback::Layout);
        off.fell_back(Fallback::Layout);
        let (one_after, two_after) = (
            counts(CopyLevel::WaitMet).2,
            counts(CopyLevel::NoPageOuts).2,
        );
        // Other tests count too: at least this one's at level 1, and none of `off`'s anywhere.
        assert!(one_after[at(Fallback::WaitNotMet)] > one[at(Fallback::WaitNotMet)]);
        assert_eq!(two_after[at(Fallback::Layout)], two[at(Fallback::Layout)]);
        assert_eq!(counts(CopyLevel::Off), (0, 0, [0; 9]));
        assert!(HostRoute::new(CopyLevel::NoPageOuts, unmet).open());
    }

    /// The regions a host page-in kept go to the completed handler once, and none where none.
    #[test]
    fn kept_regions_are_taken_once() {
        let mut route = HostRoute::new(CopyLevel::WaitMet, CLEAR);
        assert!(route.kept().is_none());
        route.took(4096, Box::new(7u32));
        route.took(8192, Box::new(8u32));
        assert_eq!(route.kept().map(|k| k.len()), Some(2));
        assert!(route.kept().is_none());
    }

    /// The process's page-outs in flight go up at a commit and down at its completion.
    #[test]
    fn pageouts_are_counted_in_flight() {
        let before = pageouts_in_flight();
        pageout_committed();
        assert!(pageouts_in_flight() > before);
        // Other tests may count too, so only the step up is checked.
        pageout_completed();
    }

    /// Every reason has its own slot after the two host counts, and its own name.
    #[test]
    fn reasons_have_their_own_slots_and_names() {
        let mut slots: Vec<usize> = Fallback::ALL.iter().map(|f| f.slot()).collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots, (2..11).collect::<Vec<_>>());
        let mut names: Vec<&str> = Fallback::ALL.iter().map(|f| f.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Fallback::ALL.len());
    }
}
