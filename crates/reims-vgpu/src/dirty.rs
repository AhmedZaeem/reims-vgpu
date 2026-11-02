//! A host's dirty source ([`DirtySource`]), and the device's harvest of it.
//!
//! On a discrete GPU, and on an iGPU whose driver cannot reference the guest's memory, the
//! Vulkan runtime keeps copies of the guest's pages, and copies again only the pages core's
//! [`DirtyLog`] shows written since its last copy. The guest's own writes reach the log here:
//! QEMU under KVM gives the device its VM's file descriptor and a [`DirtyHost`], and the device
//! reads KVM's dirty log itself, on a thread of its own (`reims-vgpu.dirty`), each time the log
//! wants a harvest. A harvest, in this order:
//!
//! 1. [`DirtyLog::begin`] numbers it and gives the watched runs;
//! 2. where the CPU buffers a vCPU's writes until the vCPU exits (Intel's page-modification
//!    log, `pml` of `kvm_intel` or `kvm_amd`), [`DirtyHost::flush_vcpus`] makes each vCPU in
//!    `KVM_RUN` leave it once: `KVM_GET_DIRTY_LOG` kicks them, and does not wait;
//! 3. for each memory slot that logs ([`DirtyHost::for_each_slot`], under the host's lock on its
//!    slots) that holds a watched page: one `KVM_GET_DIRTY_LOG`, which under KVM's manual
//!    dirty-log protection clears nothing, then one `KVM_CLEAR_DIRTY_LOG` of exactly the watched
//!    pages it shows written, which KVM then protects again; and the host's own writes into those
//!    pages ([`DirtyHost::take_host_writes`], QEMU's DMA);
//! 4. [`DirtyLog::end`] publishes the pages written.
//!
//! A write between the read and the clear of a page the clear names is in memory before the
//! publish, so before any copy the publish allows; one to a page it does not name keeps its
//! bit for the next harvest. What the harvest cannot answer reads as written: a page no logged
//! slot of address space 0 holds (the log before its start among them), a slot whose read KVM
//! refused, a host that reads the log itself ([`DirtyHost::for_each_slot`] false), a flush past
//! its time, and the host's writes where a granule's place in the host's record does not keep
//! its guest address's offset in a [`GRANULE`]. Each costs a copy, never a missed write.
//!
//! The log is started ([`DirtyHost::start`]) at the first harvest, not with the device: KVM maps
//! a logged slot's pages 4 KiB at a time, so a device whose runtime never asks costs the guest
//! no huge pages.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

use reims_vgpu_core::memory::dirty::{DirtyLog, DirtyStamp, GRANULE, PAGE_SIZE};
use reims_vgpu_core::sync::Mutex;

/// How long a flush of the vCPUs may take: the log's own wait, past which a harvest no longer
/// spares the copy it was wanted for.
const FLUSH_TIMEOUT: Duration = Duration::from_millis(4);

/// The harvest thread's slice under Linux's fair scheduler, EEVDF (`sched_runtime` of
/// `sched_setattr`, from Linux 6.12; 0.1 to 100 ms): shorter than the default slice, which is
/// longer than 0.75 ms on a host of several CPUs, so that a want's wake preempts the thread on
/// the harvest thread's CPU, often a busy vCPU's, at once rather than at the end of that thread's
/// slice. Its share of the CPU is
/// unchanged: the nice stays, and nothing needs a privilege. Measured on Linux 6.18, a thread
/// woken every 5 ms on one CPU beside two busy ones: wake latency p50 1.1 to 0.006 ms, p90 2.2-3.3
/// to 0.6-2.0 ms, p99 4.5-4.7 to 3.9-4.1 ms.
const HARVEST_SLICE: Duration = Duration::from_micros(300);

/// Gives the calling thread [`HARVEST_SLICE`] where it runs under `SCHED_OTHER`. Best effort: a
/// kernel before 6.12 ignores the slice, and a refusal leaves the thread as it was.
#[cfg(target_os = "linux")]
fn shorten_slice() {
    /// `struct sched_attr` (linux/sched/types.h), its first version.
    #[repr(C)]
    struct SchedAttr {
        size: u32,
        policy: u32,
        flags: u64,
        nice: i32,
        priority: u32,
        runtime: u64,
        deadline: u64,
        period: u64,
    }
    // SAFETY: both read the calling thread's scheduling.
    let (policy, nice) = unsafe {
        (
            libc::sched_getscheduler(0),
            libc::getpriority(libc::PRIO_PROCESS, 0),
        )
    };
    if policy != libc::SCHED_OTHER {
        return;
    }
    let attr = SchedAttr {
        size: size_of::<SchedAttr>() as u32,
        policy: libc::SCHED_OTHER as u32,
        flags: 0,
        nice,
        priority: 0,
        runtime: HARVEST_SLICE.as_nanos() as u64,
        deadline: 0,
        period: 0,
    };
    // SAFETY: the kernel reads `attr.size` bytes of `attr`, for the calling thread (0).
    let r = unsafe { libc::syscall(libc::SYS_sched_setattr, 0, &raw const attr, 0) };
    if r != 0 {
        log::debug!(
            "reims-vgpu: the dirty-log harvest keeps its slice ({})",
            std::io::Error::last_os_error()
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn shorten_slice() {}

/// One memory slot of the host's KVM VM that logs dirty pages ([`DirtyHost::for_each_slot`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvmSlot {
    /// As `KVM_GET_DIRTY_LOG` and `KVM_CLEAR_DIRTY_LOG` take it: the address space's ID << 16 |
    /// the slot's ID.
    pub slot: u32,
    /// The guest physical address of its first page.
    pub guest_physical_address: u64,
    /// Its length in bytes, a multiple of 4 KiB.
    pub length: u64,
    /// Where its first page lies in the host's own record of its writes
    /// ([`DirtyHost::take_host_writes`]): QEMU's `ram_addr_t`.
    pub host_offset: u64,
}

/// What the host does for a harvest. Each method is called on the device's harvest thread, one
/// at a time, and must not wait for the library or take a lock the host holds while it calls the
/// library (QEMU's BQL).
pub trait DirtyHost: Send + Sync {
    /// Starts logging the guest's RAM's dirty pages, with KVM's manual dirty-log protection and
    /// every page logged as written at its start (`KVM_DIRTY_LOG_INITIALLY_SET`). Called once, at
    /// the first harvest. It must not block: the log may start later, and until it does
    /// [`DirtyHost::for_each_slot`] lists none of the RAM's slots.
    fn start(&self);

    /// Waits until each vCPU that was inside `KVM_RUN` has returned from it once, so that KVM has
    /// drained the CPU's buffer of its writes into the slots' logs, `timeout` at most. False at
    /// the timeout. Called only where the CPU buffers them.
    fn flush_vcpus(&self, timeout: Duration) -> bool;

    /// Calls `slot` for each memory slot that logs dirty pages, holding the host's lock on its
    /// slots, so none changes before it returns. False, calling none, where the host reads and
    /// clears the log itself (QEMU's global dirty tracking).
    fn for_each_slot(&self, slot: &mut dyn FnMut(KvmSlot)) -> bool;

    /// ORs into `words`, one bit a 4 KiB page from `host_offset`, the pages of `length` bytes
    /// the host itself wrote since its last take, and clears them in its record. Called only
    /// inside [`DirtyHost::for_each_slot`]'s `slot`, with `host_offset` and `length` multiples
    /// of [`GRANULE`].
    fn take_host_writes(&self, host_offset: u64, length: u64, words: &mut [u64]);
}

/// A host's dirty source ([`crate::DeviceConfig::dirty_source`]).
#[derive(Clone)]
pub struct DirtySource {
    /// The KVM VM's file descriptor, open while the device lives.
    pub kvm_vm_fd: i32,
    /// What the host does for a harvest.
    pub host: Arc<dyn DirtyHost>,
}

impl std::fmt::Debug for DirtySource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirtySource")
            .field("kvm_vm_fd", &self.kvm_vm_fd)
            .finish_non_exhaustive()
    }
}

/// KVM's two dirty-log ioctls on one slot (the VM's in the product, a fake in tests).
pub(crate) trait KvmLog: Send {
    /// `KVM_GET_DIRTY_LOG` into `bitmap`, which holds a bit for each of the slot's pages.
    fn get(&self, slot: u32, bitmap: &mut [u64]) -> bool;
    /// `KVM_CLEAR_DIRTY_LOG` of the pages `bitmap` sets, from `first_page` (a multiple of 64)
    /// for `num_pages`.
    fn clear(&self, slot: u32, first_page: u64, num_pages: u32, bitmap: &[u64]) -> bool;
}

/// The VM's file descriptor, borrowed from the host.
struct VmFd(i32);

/// `struct kvm_dirty_log` (linux/kvm.h).
#[repr(C)]
struct KvmDirtyLog {
    slot: u32,
    padding1: u32,
    dirty_bitmap: *mut u64,
}

/// `struct kvm_clear_dirty_log` (linux/kvm.h).
#[repr(C)]
struct KvmClearDirtyLog {
    slot: u32,
    num_pages: u32,
    first_page: u64,
    dirty_bitmap: *const u64,
}

/// `_IOW(KVMIO, 0x42, struct kvm_dirty_log)`.
const KVM_GET_DIRTY_LOG: u64 = 0x4010_ae42;
/// `_IOWR(KVMIO, 0xc0, struct kvm_clear_dirty_log)`.
const KVM_CLEAR_DIRTY_LOG: u64 = 0xc018_aec0;

const _: () = assert!(size_of::<KvmDirtyLog>() == 16 && size_of::<KvmClearDirtyLog>() == 24);

impl KvmLog for VmFd {
    fn get(&self, slot: u32, bitmap: &mut [u64]) -> bool {
        let mut log = KvmDirtyLog {
            slot,
            padding1: 0,
            dirty_bitmap: bitmap.as_mut_ptr(),
        };
        // SAFETY: KVM writes the slot's bitmap, a bit a page rounded up to a 64-bit word, which
        // `bitmap` holds: the host's lock on its slots keeps the slot as listed.
        unsafe { libc::ioctl(self.0, KVM_GET_DIRTY_LOG as _, &raw mut log) == 0 }
    }

    fn clear(&self, slot: u32, first_page: u64, num_pages: u32, bitmap: &[u64]) -> bool {
        let mut log = KvmClearDirtyLog {
            slot,
            num_pages,
            first_page,
            dirty_bitmap: bitmap.as_ptr(),
        };
        // SAFETY: KVM reads `num_pages` bits of `bitmap`, which holds them.
        unsafe { libc::ioctl(self.0, KVM_CLEAR_DIRTY_LOG as _, &raw mut log) == 0 }
    }
}

/// Whether the CPU buffers a vCPU's dirty pages until the vCPU exits: `pml` of `kvm_intel`, or
/// of `kvm_amd` where KVM has it. Without it KVM write-protects a logged page, and marks it in the
/// slot's log at the fault, before the write completes.
fn cpu_buffers_writes() -> bool {
    [
        "/sys/module/kvm_intel/parameters/pml",
        "/sys/module/kvm_amd/parameters/pml",
    ]
    .iter()
    .any(|p| std::fs::read(p).is_ok_and(|v| matches!(v.first(), Some(b'Y' | b'1'))))
}

/// The scratch one harvest uses, kept for the next.
#[derive(Default)]
pub(crate) struct Scratch {
    watched: Vec<Range<u64>>,
    /// The pages written, a word a granule of `watched`.
    written: Vec<u64>,
    /// The pages a logged slot of address space 0 answered for, a word a granule.
    known: Vec<u64>,
    /// The first granule of each run of `watched`, in their order.
    firsts: Vec<usize>,
    /// A slot's watched granules, by run of `watched`.
    parts: Vec<(usize, Range<u64>)>,
    /// A slot's log as `KVM_GET_DIRTY_LOG` wrote it, at the slot's length (longer where an
    /// earlier slot was longer, and never zeroed: KVM writes the slot's every word).
    log: Vec<u64>,
    /// A slot's pages to clear, a word of 64 pages from its first page: all zero between slots.
    clear: Vec<u64>,
    /// Whether the last harvest's flush of the vCPUs finished in time (statistics,
    /// [`HarvestStats`]).
    flush_ok: bool,
    /// Whether a harvest times its steps (statistics: while `REIMS_VGPU_STATS` is set).
    timed: bool,
    /// The last harvest's steps, timed where `timed` (statistics).
    steps: Steps,
    /// The harvests begun (statistics).
    count: u64,
    /// The words each slot's last clear named (statistics).
    recent: Recent,
}

/// The words each slot's last clear named, a bit a word, and the harvest that cleared them
/// (statistics: how many words a clear names again the very next harvest, which a clear that
/// skipped words written in a row would save, at a copy each for those then left alone).
#[derive(Default)]
struct Recent(Vec<(u32, u64, Vec<u64>)>);

impl Recent {
    /// Counts the words of `clear` with a page set (words `lo..` of slot `slot`, of `words`) that
    /// the slot's clear in harvest `n - 1` named too, and keeps them as harvest `n`'s.
    fn again(&mut self, slot: u32, n: u64, lo: usize, clear: &[u64], words: usize) -> u64 {
        let i = match self.0.iter().position(|e| e.0 == slot) {
            Some(i) => i,
            None => {
                self.0.push((slot, 0, Vec::new()));
                self.0.len() - 1
            }
        };
        let (_, at, last) = &mut self.0[i];
        let consecutive = *at + 1 == n;
        last.resize(words.div_ceil(64), 0);
        let set = |b: usize| (b / 64, 1u64 << (b % 64));
        let mut again = 0;
        for (k, w) in clear.iter().enumerate() {
            let (x, bit) = set(lo + k);
            again += u64::from(*w != 0 && consecutive && last[x] & bit != 0);
        }
        last.fill(0);
        for (k, w) in clear.iter().enumerate() {
            if *w != 0 {
                let (x, bit) = set(lo + k);
                last[x] |= bit;
            }
        }
        *at = n;
        again
    }
}

/// The steps of one harvest, as [`HarvestStats`] logs them: their durations where the harvest
/// is timed (zero where not), and what they moved.
#[derive(Clone, Copy, Debug, Default)]
struct Steps {
    /// [`HarvestLog::begin`].
    begin: Duration,
    /// [`DirtyHost::flush_vcpus`].
    flush: Duration,
    /// [`DirtyHost::for_each_slot`] whole: the next three, the host's lock on its slots, and the
    /// walk of the watched granules.
    slots_walk: Duration,
    /// Every slot's `KVM_GET_DIRTY_LOG`.
    get: Duration,
    /// Every slot's `KVM_CLEAR_DIRTY_LOG`.
    clear: Duration,
    /// Every slot's pass over the host's own writes ([`DirtyHost::take_host_writes`]).
    host: Duration,
    /// [`HarvestLog::end`]: the written pages' stamps, and the publication.
    end: Duration,
    /// The slots read.
    slots: u64,
    /// The bitmap bytes `KVM_GET_DIRTY_LOG` wrote, and `KVM_CLEAR_DIRTY_LOG` read.
    get_bytes: u64,
    clear_bytes: u64,
    /// The words the clears named with a page set, and those of them the same slot's clear in
    /// the harvest before named too.
    cleared_words: u64,
    cleared_again: u64,
}

/// The wall clock, for the statistics only: they time the harvest thread's own work, which no
/// guest or host clock paces.
#[allow(clippy::disallowed_methods)] // statistics (HarvestStats)
fn wall_now() -> Instant {
    Instant::now()
}

/// A step's clock, read only where the harvest is timed.
struct Lap(Option<Instant>);

impl Lap {
    fn start(timed: bool) -> Lap {
        Lap(timed.then(wall_now))
    }

    fn took(&self) -> Duration {
        self.0.map_or(Duration::ZERO, |at| at.elapsed())
    }
}

/// The harvest thread's statistics while `REIMS_VGPU_STATS` is set, logged once a second under
/// `reims_vgpu::dirty`: harvests, their and their flushes' durations, flushes past
/// [`FLUSH_TIMEOUT`], the granules watched and written, how long the oldest want waited for
/// the harvest that published it, and each step's durations ([`Steps`]: `scan` is the slot walk
/// less its reads, clears and host passes) with what a harvest moved. A diagnostic: nothing the
/// guest or the host sees changes.
#[derive(Default)]
struct HarvestStats {
    from: Option<Instant>,
    harvests: Vec<Duration>,
    flushes: Vec<Duration>,
    waits: Vec<Duration>,
    begins: Vec<Duration>,
    gets: Vec<Duration>,
    clears: Vec<Duration>,
    hosts: Vec<Duration>,
    scans: Vec<Duration>,
    ends: Vec<Duration>,
    flush_timeouts: u64,
    granules: u64,
    written: u64,
    pages: u64,
    slots: u64,
    get_bytes: u64,
    clear_bytes: u64,
    cleared_words: u64,
    cleared_again: u64,
}

impl HarvestStats {
    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("REIMS_VGPU_STATS").is_some_and(|v| !v.is_empty() && v != "0")
        })
    }

    fn add(&mut self, took: Duration, waited: Option<Duration>, s: &Scratch) {
        let now = wall_now();
        let from = *self.from.get_or_insert(now);
        let st = &s.steps;
        self.harvests.push(took);
        self.flushes.push(st.flush);
        self.waits.extend(waited);
        self.begins.push(st.begin);
        self.gets.push(st.get);
        self.clears.push(st.clear);
        self.hosts.push(st.host);
        self.scans
            .push(st.slots_walk.saturating_sub(st.get + st.clear + st.host));
        self.ends.push(st.end);
        self.flush_timeouts += u64::from(!s.flush_ok);
        self.granules += s.written.len() as u64;
        self.written += s.written.iter().filter(|w| **w != 0).count() as u64;
        self.pages += s
            .written
            .iter()
            .map(|w| u64::from(w.count_ones()))
            .sum::<u64>();
        self.slots += st.slots;
        self.get_bytes += st.get_bytes;
        self.clear_bytes += st.clear_bytes;
        self.cleared_words += st.cleared_words;
        self.cleared_again += st.cleared_again;
        let secs = now.duration_since(from).as_secs_f64();
        if secs < 1.0 {
            return;
        }
        let pick = |v: &mut Vec<Duration>, q: f64| -> f64 {
            v.sort_unstable();
            v.get(((v.len() as f64 * q) as usize).min(v.len().saturating_sub(1)))
                .map_or(0.0, |d| d.as_secs_f64() * 1e3)
        };
        let n = self.harvests.len() as f64;
        let mut steps = String::new();
        for (name, v) in [
            ("begin", &mut self.begins),
            ("flush", &mut self.flushes),
            ("get", &mut self.gets),
            ("clear", &mut self.clears),
            ("host", &mut self.hosts),
            ("scan", &mut self.scans),
            ("end", &mut self.ends),
        ] {
            let sep = if steps.is_empty() { "" } else { ", " };
            let (p50, p99) = (pick(v, 0.5), pick(v, 0.99));
            steps.push_str(&format!("{sep}{name} {p50:.3}/{p99:.3}"));
        }
        log::info!(
            target: "reims_vgpu::dirty",
            "harvests a second: {:.0}, taking p50 {:.2} p99 {:.2} ms; flushes p50 {:.2} p99 {:.2} ms, \
             {:.0} past the {} ms bound; want to publish p50 {:.2} p99 {:.2} ms; granules watched \
             {:.0}, written {:.0} a harvest; steps p50/p99 ms: {steps}; a harvest: slots {:.1}, \
             pages written {:.0}, bitmap KiB by GET {:.0}, by CLEAR {:.0}, words cleared {:.0}, \
             {:.0} of them cleared the harvest before",
            n / secs,
            pick(&mut self.harvests, 0.5),
            pick(&mut self.harvests, 0.99),
            pick(&mut self.flushes, 0.5),
            pick(&mut self.flushes, 0.99),
            self.flush_timeouts as f64 / secs,
            FLUSH_TIMEOUT.as_millis(),
            pick(&mut self.waits, 0.5),
            pick(&mut self.waits, 0.99),
            self.granules as f64 / n,
            self.written as f64 / n,
            self.slots as f64 / n,
            self.pages as f64 / n,
            self.get_bytes as f64 / n / 1024.0,
            self.clear_bytes as f64 / n / 1024.0,
            self.cleared_words as f64 / n,
            self.cleared_again as f64 / n,
        );
        *self = HarvestStats::default();
    }
}

/// The `n` bits of `bitmap` from bit `at`, `n` at most 64, in the low bits of the result.
fn bits(bitmap: &[u64], at: u64, n: u64) -> u64 {
    let (w, s) = ((at / 64) as usize, at % 64);
    let lo = bitmap.get(w).copied().unwrap_or(0) >> s;
    let hi = if s == 0 {
        0
    } else {
        bitmap.get(w + 1).copied().unwrap_or(0) << (64 - s)
    };
    let all = lo | hi;
    if n >= 64 {
        all
    } else {
        all & ((1u64 << n) - 1)
    }
}

/// Sets in `bitmap` the low `n` bits of `value` from bit `at`.
fn set_bits(bitmap: &mut [u64], at: u64, value: u64) {
    let (w, s) = ((at / 64) as usize, at % 64);
    if let Some(x) = bitmap.get_mut(w) {
        *x |= value << s;
    }
    if s != 0
        && let Some(x) = bitmap.get_mut(w + 1)
    {
        *x |= value >> (64 - s);
    }
}

/// One slot's part of a harvest (step 3 of the module docs).
fn harvest_slot(host: &dyn DirtyHost, kvm: &dyn KvmLog, s: &mut Scratch, slot: KvmSlot) {
    let base = slot.guest_physical_address;
    let end = base.saturating_add(slot.length);
    let pages = slot.length / PAGE_SIZE;
    let words = pages.div_ceil(64) as usize;
    let primary = slot.slot >> 16 == 0;
    // The granules of the watched runs this slot holds a page of, by run: the runs ascend apart,
    // so the slot's are those from the first that ends past its base.
    s.parts.clear();
    let from = s.watched.partition_point(|r| r.end <= base);
    for (i, run) in s.watched.iter().enumerate().skip(from) {
        if run.start >= end {
            break;
        }
        s.parts.push((i, run.start.max(base)..run.end.min(end)));
    }
    if s.parts.is_empty() {
        return;
    }
    if s.log.len() < words {
        s.log.resize(words, 0);
    }
    if s.clear.len() < words {
        s.clear.resize(words, 0);
    }
    let lap = Lap::start(s.timed);
    let read = kvm.get(slot.slot, &mut s.log[..words]);
    s.steps.get += lap.took();
    s.steps.slots += 1;
    s.steps.get_bytes += (words * 8) as u64;
    let log = &s.log[..words];
    let clear = &mut s.clear[..words];
    // The words of `clear` with a page set.
    let (mut lo, mut hi) = (usize::MAX, 0usize);
    for (i, part) in &s.parts {
        let run_start = s.watched[*i].start;
        let mut g = (part.start - run_start) / GRANULE * GRANULE + run_start;
        while g < part.end {
            let (a, b) = (g.max(part.start), (g + GRANULE).min(part.end));
            let n = (b - a) / PAGE_SIZE;
            let at = (a - base) / PAGE_SIZE;
            let shift = (a - g) / PAGE_SIZE;
            let mask = if n >= 64 {
                !0
            } else {
                ((1u64 << n) - 1) << shift
            };
            let word = s.firsts[*i] + ((g - run_start) / GRANULE) as usize;
            if read {
                let dirty = bits(log, at, n);
                s.written[word] |= dirty << shift;
                if primary {
                    s.known[word] |= mask;
                }
                if dirty != 0 {
                    set_bits(clear, at, dirty);
                    let top = at + u64::from(63 - dirty.leading_zeros());
                    lo = lo.min((at + u64::from(dirty.trailing_zeros())) as usize / 64);
                    hi = hi.max(top as usize / 64);
                }
            } else {
                s.written[word] |= mask;
            }
            g += GRANULE;
        }
    }
    if lo <= hi {
        // From the first word with a page to clear to the last: KVM takes whole words, or a run
        // that reaches the slot's end. `clear` is zero again after.
        let first_page = lo as u64 * 64;
        let num_pages = ((hi as u64 + 1) * 64).min(pages) - first_page;
        let lap = Lap::start(s.timed);
        let ok = kvm.clear(slot.slot, first_page, num_pages as u32, &clear[lo..=hi]);
        s.steps.clear += lap.took();
        s.steps.clear_bytes += ((hi - lo + 1) * 8) as u64;
        if s.timed {
            let named = &clear[lo..=hi];
            s.steps.cleared_words += named.iter().filter(|w| **w != 0).count() as u64;
            s.steps.cleared_again += s.recent.again(slot.slot, s.count, lo, named, words);
        }
        clear[lo..=hi].fill(0);
        if !ok {
            log::warn!(
                "reims-vgpu: KVM refused a clear of its dirty log for slot {:#x}",
                slot.slot
            );
        }
    }
    if !primary || !read {
        return;
    }
    let lap = Lap::start(s.timed);
    // The host's own writes, from its record a word a granule: where a granule lies whole in
    // the slot and keeps its offset in the record; elsewhere its pages read as written.
    for (i, part) in &s.parts {
        let run_start = s.watched[*i].start;
        let mut g = (part.start - run_start) / GRANULE * GRANULE + run_start;
        while g < part.end {
            let word = s.firsts[*i] + ((g - run_start) / GRANULE) as usize;
            let offset = slot.host_offset.wrapping_add(g.wrapping_sub(base));
            let whole = g >= base && g + GRANULE <= end && offset.is_multiple_of(GRANULE);
            if whole {
                // Every whole granule from here on in this part, in one take.
                let mut e = g;
                while e + GRANULE <= part.end.min(end) {
                    e += GRANULE;
                }
                let words = ((e - g) / GRANULE) as usize;
                if let Some(out) = s.written.get_mut(word..word + words) {
                    host.take_host_writes(offset, e - g, out);
                }
                g = e;
            } else {
                s.known[word] = 0;
                g += GRANULE;
            }
        }
    }
    s.steps.host += lap.took();
}

/// The log's side of a harvest: [`DirtyLog`]'s, or a test's.
pub(crate) trait HarvestLog {
    /// [`DirtyLog::begin`].
    fn begin(&self, watched: &mut Vec<Range<u64>>) -> Option<DirtyStamp>;
    /// [`DirtyLog::end`].
    fn end(&self, stamp: DirtyStamp, written: &[u64]) -> bool;
}

impl HarvestLog for DirtyLog {
    fn begin(&self, watched: &mut Vec<Range<u64>>) -> Option<DirtyStamp> {
        DirtyLog::begin(self, watched)
    }

    fn end(&self, stamp: DirtyStamp, written: &[u64]) -> bool {
        DirtyLog::end(self, stamp, written)
    }
}

/// One harvest of `log` (the module docs).
pub(crate) fn harvest(
    log: &dyn HarvestLog,
    host: &dyn DirtyHost,
    kvm: &dyn KvmLog,
    flush: bool,
    s: &mut Scratch,
) -> Option<DirtyStamp> {
    let lap = Lap::start(s.timed);
    let stamp = log.begin(&mut s.watched)?;
    s.count += 1;
    s.steps = Steps {
        begin: lap.took(),
        ..Steps::default()
    };
    s.firsts.clear();
    let mut granules = 0usize;
    for run in &s.watched {
        s.firsts.push(granules);
        granules += ((run.end - run.start) / GRANULE) as usize;
    }
    s.written.clear();
    s.written.resize(granules, 0);
    s.known.clear();
    s.known.resize(granules, 0);
    let lap = Lap::start(s.timed);
    let flushed = !flush || host.flush_vcpus(FLUSH_TIMEOUT);
    s.steps.flush = lap.took();
    s.flush_ok = flushed;
    if flushed {
        let lap = Lap::start(s.timed);
        let mut scratch = std::mem::take(s);
        if !host.for_each_slot(&mut |slot| harvest_slot(host, kvm, &mut scratch, slot)) {
            scratch.known.fill(0);
        }
        *s = scratch;
        s.steps.slots_walk = lap.took();
    }
    for (w, k) in s.written.iter_mut().zip(&s.known) {
        *w |= !k;
    }
    let lap = Lap::start(s.timed);
    log.end(stamp, &s.written);
    s.steps.end = lap.took();
    Some(stamp)
}

/// What the harvest thread and the log's hook share.
struct Wake {
    wanted: AtomicBool,
    /// When the oldest want not yet harvested came (statistics).
    wanted_at: Mutex<Option<Instant>>,
    stop: AtomicBool,
    thread: std::sync::OnceLock<Thread>,
}

impl Wake {
    fn wake(&self) {
        if let Some(t) = self.thread.get() {
            t.unpark();
        }
    }
}

/// The device's harvest of a host's dirty source: its log and the thread that harvests it. Its
/// drop retires the log and ends the thread.
pub(crate) struct Harvester {
    log: Arc<DirtyLog>,
    wake: Arc<Wake>,
    thread: Option<JoinHandle<()>>,
}

impl Harvester {
    /// The log of the guest's RAM `ram` (guest physical ranges), harvested from `source`.
    pub(crate) fn new(ram: &[Range<u64>], source: DirtySource) -> Harvester {
        let kvm = VmFd(source.kvm_vm_fd);
        Harvester::with_kvm(ram, source.host, Box::new(kvm), cpu_buffers_writes())
    }

    /// As [`Harvester::new`], over `kvm`, flushing the vCPUs where `flush` (tests).
    pub(crate) fn with_kvm(
        ram: &[Range<u64>],
        host: Arc<dyn DirtyHost>,
        kvm: Box<dyn KvmLog>,
        flush: bool,
    ) -> Harvester {
        let wake = Arc::new(Wake {
            wanted: AtomicBool::new(false),
            wanted_at: Mutex::new(None),
            stop: AtomicBool::new(false),
            thread: std::sync::OnceLock::new(),
        });
        let hook = wake.clone();
        let log = Arc::new(DirtyLog::new(
            ram,
            Box::new(move || {
                if HarvestStats::on() {
                    hook.wanted_at.lock().get_or_insert_with(wall_now);
                }
                hook.wanted.store(true, Ordering::SeqCst);
                hook.wake();
            }),
        ));
        let (l, w) = (log.clone(), wake.clone());
        let thread = thread::Builder::new()
            .name("reims-vgpu.dirty".into())
            .spawn(move || {
                shorten_slice();
                let mut scratch = Scratch {
                    timed: HarvestStats::on(),
                    ..Scratch::default()
                };
                let mut stats = HarvestStats::default();
                let mut started = false;
                loop {
                    if w.stop.load(Ordering::SeqCst) {
                        return;
                    }
                    if !w.wanted.swap(false, Ordering::SeqCst) {
                        thread::park();
                        continue;
                    }
                    if !started {
                        host.start();
                        started = true;
                    }
                    if !HarvestStats::on() {
                        harvest(&*l, &*host, &*kvm, flush, &mut scratch);
                        continue;
                    }
                    let wanted_at = w.wanted_at.lock().take();
                    let began = wall_now();
                    harvest(&*l, &*host, &*kvm, flush, &mut scratch);
                    let ended = wall_now();
                    let waited = wanted_at.map(|at| ended.duration_since(at));
                    stats.add(ended.duration_since(began), waited, &scratch);
                }
            });
        let thread = match thread {
            Ok(t) => {
                let _ = wake.thread.set(t.thread().clone());
                wake.wake();
                Some(t)
            }
            Err(e) => {
                log::warn!(
                    "reims-vgpu: no dirty-log harvest thread ({e}); every page reads as written"
                );
                None
            }
        };
        Harvester { log, wake, thread }
    }

    /// The log.
    pub(crate) fn log(&self) -> &Arc<DirtyLog> {
        &self.log
    }
}

impl Drop for Harvester {
    fn drop(&mut self) {
        self.log.retire();
        self.wake.stop.store(true, Ordering::SeqCst);
        self.wake.wake();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests;
