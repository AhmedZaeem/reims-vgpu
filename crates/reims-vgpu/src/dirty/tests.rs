#![expect(
    clippy::single_range_in_vec_init,
    reason = "a list of one range is the argument the log and the harvest take"
)]
#![allow(clippy::disallowed_methods)] // test scaffolding: real-time waits for the device's thread

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use reims_vgpu_core::memory::dirty::{DirtyLog, DirtyStamp, GRANULE, PAGE_SIZE, Segment};
use reims_vgpu_core::sync::Mutex;

use super::*;

const G: u64 = GRANULE;
const P: u64 = PAGE_SIZE;

/// A log that hands out fixed runs and keeps what the harvest published.
struct FakeLog {
    runs: Vec<Range<u64>>,
    ended: Mutex<Option<(DirtyStamp, Vec<u64>)>>,
}

impl FakeLog {
    fn new(runs: Vec<Range<u64>>) -> FakeLog {
        FakeLog {
            runs,
            ended: Mutex::new(None),
        }
    }

    fn words(&self) -> Vec<u64> {
        self.ended
            .lock()
            .as_ref()
            .map(|(_, w)| w.clone())
            .unwrap_or_default()
    }
}

impl HarvestLog for FakeLog {
    fn begin(&self, watched: &mut Vec<Range<u64>>) -> Option<DirtyStamp> {
        watched.clone_from(&self.runs);
        Some(7)
    }

    fn end(&self, stamp: DirtyStamp, written: &[u64]) -> bool {
        *self.ended.lock() = Some((stamp, written.to_vec()));
        true
    }
}

/// A clear KVM was asked for: the slot, the first page, the pages and the bitmap.
type Clear = (u32, u64, u32, Vec<u64>);

/// KVM's log of each slot, a set of dirty pages, and the clears it was asked for.
#[derive(Default)]
struct FakeKvm {
    dirty: Mutex<Vec<(u32, Vec<u64>)>>,
    refuse_get: Vec<u32>,
    clears: Arc<Mutex<Vec<Clear>>>,
    gets: Arc<AtomicU32>,
}

impl FakeKvm {
    fn with(dirty: &[(u32, &[u64])]) -> FakeKvm {
        FakeKvm {
            dirty: Mutex::new(dirty.iter().map(|(s, p)| (*s, p.to_vec())).collect()),
            ..FakeKvm::default()
        }
    }
}

impl KvmLog for FakeKvm {
    fn get(&self, slot: u32, bitmap: &mut [u64]) -> bool {
        self.gets.fetch_add(1, Ordering::SeqCst);
        if self.refuse_get.contains(&slot) {
            return false;
        }
        bitmap.fill(0);
        for (s, pages) in self.dirty.lock().iter() {
            if *s == slot {
                for &p in pages {
                    bitmap[(p / 64) as usize] |= 1 << (p % 64);
                }
            }
        }
        true
    }

    fn clear(&self, slot: u32, first_page: u64, num_pages: u32, bitmap: &[u64]) -> bool {
        assert_eq!(first_page % 64, 0);
        self.clears
            .lock()
            .push((slot, first_page, num_pages, bitmap.to_vec()));
        let mut d = self.dirty.lock();
        for (s, pages) in d.iter_mut() {
            if *s == slot {
                pages.retain(|&p| {
                    let i = p.wrapping_sub(first_page);
                    !(p >= first_page && i < u64::from(num_pages) && bits(bitmap, i, 1) == 1)
                });
            }
        }
        true
    }
}

/// The host's slots, its own writes (pages of its record) and what it was asked.
#[derive(Default)]
struct FakeHost {
    slots: Vec<KvmSlot>,
    own: Mutex<Vec<u64>>,
    reads_itself: bool,
    flush_fails: bool,
    starts: AtomicU32,
    flushes: AtomicU32,
    takes: Mutex<Vec<(u64, u64)>>,
}

impl DirtyHost for FakeHost {
    fn start(&self) {
        self.starts.fetch_add(1, Ordering::SeqCst);
    }

    fn flush_vcpus(&self, timeout: Duration) -> bool {
        assert_eq!(timeout, Duration::from_millis(4));
        self.flushes.fetch_add(1, Ordering::SeqCst);
        !self.flush_fails
    }

    fn for_each_slot(&self, slot: &mut dyn FnMut(KvmSlot)) -> bool {
        if self.reads_itself {
            return false;
        }
        self.slots.iter().for_each(|s| slot(*s));
        true
    }

    fn take_host_writes(&self, host_offset: u64, length: u64, words: &mut [u64]) {
        assert_eq!(host_offset % G, 0);
        assert_eq!(length % G, 0);
        assert_eq!(words.len() as u64, length / G);
        self.takes.lock().push((host_offset, length));
        let first = host_offset / P;
        self.own.lock().retain(|&p| {
            let i = p.wrapping_sub(first);
            if p >= first && i < length / P {
                words[(i / 64) as usize] |= 1 << (i % 64);
                false
            } else {
                true
            }
        });
    }
}

fn slot(slot: u32, gpa: u64, length: u64, host_offset: u64) -> KvmSlot {
    KvmSlot {
        slot,
        guest_physical_address: gpa,
        length,
        host_offset,
    }
}

fn run(runs: Vec<Range<u64>>, host: &FakeHost, kvm: &FakeKvm, flush: bool) -> Vec<u64> {
    let log = FakeLog::new(runs);
    assert_eq!(
        harvest(&log, host, kvm, flush, &mut Scratch::default()),
        Some(7)
    );
    log.words()
}

#[test]
fn bits_read_and_set_across_words() {
    let mut b = vec![0u64; 3];
    set_bits(&mut b, 60, 0b1_0110);
    assert_eq!(b, vec![0x6000_0000_0000_0000, 0b1, 0]);
    assert_eq!(bits(&b, 60, 5), 0b1_0110);
    assert_eq!(bits(&b, 61, 1), 1);
    assert_eq!(bits(&b, 0, 64), 0x6000_0000_0000_0000);
    assert_eq!(bits(&b, 64, 64), 1);
    assert_eq!(bits(&b, 190, 64), 0, "past the end reads as zero");
}

/// A slot's watched pages KVM shows written are published, cleared and no others, and the
/// host's own writes join them; the unwatched page keeps its bit in KVM's log.
#[test]
fn a_harvest_takes_exactly_the_watched_pages_written() {
    let kvm = FakeKvm::with(&[(0, &[5, 128, 200, 703])]);
    let host = FakeHost {
        slots: vec![slot(0, 0, 1 << 30, 1 << 20)],
        own: Mutex::new(vec![(1 << 20) / P + 640 + 3]),
        ..FakeHost::default()
    };
    let words = run(vec![2 * G..4 * G, 10 * G..11 * G], &host, &kvm, false);
    assert_eq!(words, vec![1, 1 << 8, (1 << 3) | (1 << 63)]);
    let clears = kvm.clears.lock().clone();
    assert_eq!(clears.len(), 1, "one clear a slot");
    let (s, first, num, bitmap) = &clears[0];
    assert_eq!((*s, *first, *num), (0, 128, 704 - 128));
    assert_eq!(bitmap[0], 1);
    assert_eq!(bitmap[1], 1 << 8);
    assert_eq!(bitmap[8], 1 << 63);
    assert_eq!(*kvm.dirty.lock(), vec![(0, vec![5])]);
    assert_eq!(
        *host.takes.lock(),
        vec![((1 << 20) + 2 * G, 2 * G), ((1 << 20) + 10 * G, G)]
    );
    assert_eq!(host.flushes.load(Ordering::SeqCst), 0);
}

/// What no logged slot of address space 0 answers for reads as written: a page outside every
/// slot, and SMM's address space only adds its writes.
#[test]
fn unanswered_pages_read_as_written() {
    let kvm = FakeKvm::with(&[(1 << 16, &[64 + 2])]);
    let host = FakeHost {
        slots: vec![slot(0, 0, G * 2, 0), slot(1 << 16, 0, G * 2, 0)],
        ..FakeHost::default()
    };
    let words = run(vec![0..3 * G], &host, &kvm, false);
    assert_eq!(words, vec![0, 1 << 2, !0]);
    assert_eq!(
        host.takes.lock().len(),
        1,
        "the host's writes are taken once, for space 0"
    );
}

/// A slot that starts inside a granule answers for its pages, and its granule's host writes
/// cannot be taken a word at a time, so that granule reads as written; so does one whose host
/// offset is out of step with its guest address.
#[test]
fn granules_the_host_cannot_take_whole_read_as_written() {
    let kvm = FakeKvm::default();
    let host = FakeHost {
        slots: vec![
            slot(0, 0, 160 * P, 0),
            slot(1, 192 * P, 64 * P, 192 * P),
            slot(2, 5 * G, G, 5 * G + P),
        ],
        ..FakeHost::default()
    };
    let words = run(vec![0..4 * G, 5 * G..6 * G], &host, &kvm, false);
    assert_eq!(words, vec![0, 0, !0, 0, !0]);
    let clears = kvm.clears.lock().clone();
    assert!(clears.is_empty(), "nothing written, nothing cleared");
}

/// A host that reads its log itself, a flush past its time and a read KVM refuses give every
/// page as written, and a refused read clears nothing.
#[test]
fn a_harvest_that_cannot_answer_gives_every_page() {
    let one = || FakeHost {
        slots: vec![slot(0, 0, 4 * G, 0)],
        ..FakeHost::default()
    };
    let host = FakeHost {
        reads_itself: true,
        ..one()
    };
    assert_eq!(
        run(vec![0..2 * G], &host, &FakeKvm::default(), false),
        vec![!0, !0]
    );

    let host = FakeHost {
        flush_fails: true,
        ..one()
    };
    let kvm = FakeKvm::default();
    assert_eq!(run(vec![0..2 * G], &host, &kvm, true), vec![!0, !0]);
    assert_eq!(host.flushes.load(Ordering::SeqCst), 1);
    assert_eq!(
        kvm.gets.load(Ordering::SeqCst),
        0,
        "no read after a failed flush"
    );

    let kvm = FakeKvm {
        refuse_get: vec![0],
        ..FakeKvm::with(&[(0, &[1])])
    };
    assert_eq!(run(vec![0..2 * G], &one(), &kvm, true), vec![!0, !0]);
    assert!(kvm.clears.lock().is_empty());
}

/// The device's thread starts the log at the first harvest it is asked for, and publishes each.
#[test]
fn the_thread_harvests_what_the_log_requests() {
    let host = Arc::new(FakeHost {
        slots: vec![slot(0, 0, 4 * G, 0)],
        ..FakeHost::default()
    });
    let kvm = FakeKvm::with(&[(0, &[3])]);
    let gets = kvm.gets.clone();
    let h = Harvester::with_kvm(&[0..4 * G], host.clone(), Box::new(kvm), false);
    h.log().watch(&[0..G]);
    for _ in 0..2 {
        let stamp = h.log().request();
        let deadline = Instant::now() + Duration::from_secs(5);
        while h.log().published() < stamp {
            assert!(Instant::now() < deadline, "harvest {stamp} never published");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    assert_eq!(host.starts.load(Ordering::SeqCst), 1);
    assert!(gets.load(Ordering::SeqCst) >= 2);
    drop(h);
}

/// A log the harvester never started still drops cleanly.
#[test]
fn a_harvester_drops_without_a_harvest() {
    let host = Arc::new(FakeHost::default());
    let h = Harvester::with_kvm(&[0..G], host.clone(), Box::new(FakeKvm::default()), false);
    let _: &Arc<DirtyLog> = h.log();
    drop(h);
    assert_eq!(host.starts.load(Ordering::SeqCst), 0);
}

/// A timed harvest counts the slots it read and the bitmap bytes KVM moved (statistics): a slot
/// with no watched page is not read.
#[test]
fn a_timed_harvest_counts_its_steps() {
    let kvm = FakeKvm::with(&[(0, &[128, 703])]);
    let host = FakeHost {
        slots: vec![slot(0, 0, 1 << 30, 0), slot(1, 1 << 31, G, 1 << 30)],
        ..FakeHost::default()
    };
    let log = FakeLog::new(vec![2 * G..4 * G, 10 * G..11 * G]);
    let mut s = Scratch {
        timed: true,
        ..Scratch::default()
    };
    assert_eq!(harvest(&log, &host, &kvm, false, &mut s), Some(7));
    assert_eq!(s.steps.slots, 1);
    assert_eq!(s.steps.get_bytes, (1 << 30) / P / 8);
    assert_eq!(s.steps.clear_bytes, (704 - 128) / 8);
    assert_eq!(kvm.gets.load(Ordering::SeqCst), 1);
}

/// One slot of KVM's log under manual protection, every page logged at its start: a bit a page,
/// and whether the page is protected again, so that its next write sets its bit. A write to a page
/// not protected sets nothing. Each page keeps its version: the writes to it so far.
struct ModelSlot {
    bitmap: Vec<u64>,
    protected: Vec<bool>,
    versions: Vec<u64>,
}

impl ModelSlot {
    fn new(pages: usize) -> ModelSlot {
        let mut bitmap = vec![!0u64; pages.div_ceil(64)];
        if !pages.is_multiple_of(64) {
            bitmap[pages / 64] = (1 << (pages % 64)) - 1;
        }
        ModelSlot {
            bitmap,
            protected: vec![false; pages],
            versions: vec![0; pages],
        }
    }

    fn write(&mut self, p: usize) {
        self.versions[p] += 1;
        if self.protected[p] {
            self.protected[p] = false;
            self.bitmap[p / 64] |= 1 << (p % 64);
        }
    }
}

/// KVM's log of the model's slots (a slot's ID is its index), whose guest writes a few pages at
/// random at each point of a harvest: before and after the read, and before and after the clear.
struct ModelKvm {
    m: Mutex<(Vec<ModelSlot>, u64)>,
}

impl ModelKvm {
    fn guest_writes(&self) {
        let (slots, rng) = &mut *self.m.lock();
        guest_writes(slots, rng);
    }
}

fn xorshift(rng: &mut u64) -> u64 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    *rng
}

fn guest_writes(slots: &mut [ModelSlot], rng: &mut u64) {
    for _ in 0..xorshift(rng) % 6 {
        let s = (xorshift(rng) % slots.len() as u64) as usize;
        let p = (xorshift(rng) % slots[s].versions.len() as u64) as usize;
        slots[s].write(p);
    }
}

impl KvmLog for ModelKvm {
    fn get(&self, slot: u32, bitmap: &mut [u64]) -> bool {
        let (slots, rng) = &mut *self.m.lock();
        guest_writes(slots, rng);
        bitmap.copy_from_slice(&slots[slot as usize].bitmap);
        guest_writes(slots, rng);
        true
    }

    fn clear(&self, slot: u32, first_page: u64, num_pages: u32, bitmap: &[u64]) -> bool {
        let (slots, rng) = &mut *self.m.lock();
        guest_writes(slots, rng);
        let s = &mut slots[slot as usize];
        assert_eq!(first_page % 64, 0);
        let end = first_page + u64::from(num_pages);
        assert!(end <= s.versions.len() as u64);
        assert!(num_pages.is_multiple_of(64) || end == s.versions.len() as u64);
        assert_eq!(bitmap.len() as u64, u64::from(num_pages).div_ceil(64));
        for i in 0..u64::from(num_pages) {
            let p = (first_page + i) as usize;
            if bits(bitmap, i, 1) == 1 && bits(&s.bitmap, p as u64, 1) == 1 {
                s.bitmap[p / 64] &= !(1 << (p % 64));
                s.protected[p] = true;
            }
        }
        guest_writes(slots, rng);
        true
    }
}

/// The harvest clears in KVM only the watched pages it read as written, so a guest write that
/// races any point of a harvest still shows: after each publication, every watched page the
/// guest wrote before the stamp's request reads as written since the runtime's last copy. Two
/// slots, the larger read first, and the smaller ending inside a granule.
#[test]
fn every_write_before_a_request_shows_however_it_races_the_harvest() {
    let (big, small) = (6 * 64, 2 * 64 + 10);
    let kvm = ModelKvm {
        m: Mutex::new((
            vec![ModelSlot::new(big), ModelSlot::new(small)],
            0x2545_F491_4F6C_DD1D,
        )),
    };
    let host = FakeHost {
        slots: vec![
            slot(0, 0, big as u64 * P, 0),
            slot(1, 16 * G, small as u64 * P, 16 * G),
        ],
        ..FakeHost::default()
    };
    let log = DirtyLog::new(
        &[0..big as u64 * P, 16 * G..16 * G + small as u64 * P],
        Box::new(|| {}),
    );
    log.watch(&[0..4 * G, 16 * G..19 * G]);
    let import = [
        Segment {
            offset: 0,
            length: 4 * G,
            guest: Some(0),
        },
        Segment {
            offset: 4 * G,
            length: small as u64 * P,
            guest: Some(16 * G),
        },
    ];
    // The page of an offset in the import: (slot, page).
    let page_of = |o: u64| {
        if o < 4 * G {
            (0, (o / P) as usize)
        } else {
            (1, ((o - 4 * G) / P) as usize)
        }
    };
    let mut copy = [vec![0u64; 256], vec![0u64; small]];
    let mut since = 0;
    let mut s = Scratch::default();
    let mut out = Vec::new();
    for round in 0..3000 {
        kvm.guest_writes();
        let wanted: Vec<Vec<u64>> = (kvm.m.lock().0.iter())
            .map(|m| m.versions.clone())
            .collect();
        let stamp = log.request();
        assert_eq!(harvest(&log, &host, &kvm, false, &mut s), Some(stamp));
        assert!(log.published() >= stamp);
        out.clear();
        log.changed(&import, since, &mut out);
        let m = kvm.m.lock();
        for r in &out {
            for o in (r.start..r.end).step_by(P as usize) {
                let (sl, p) = page_of(o);
                copy[sl][p] = m.0[sl].versions[p];
            }
        }
        since = stamp;
        for (sl, c) in copy.iter().enumerate() {
            for (p, v) in c.iter().enumerate() {
                assert!(
                    *v >= wanted[sl][p],
                    "round {round}: slot {sl} page {p}, written before the request for stamp \
                     {stamp}, reads as unchanged"
                );
            }
        }
    }
}

/// A clear spans only the words with a page to clear, not every watched one, and one that reaches
/// a slot's end may end inside a word.
#[test]
fn a_clear_spans_only_the_words_with_pages_to_clear() {
    let kvm = FakeKvm::with(&[(0, &[5 * 64 + 3, 6 * 64 + 1]), (1, &[64 + 7])]);
    let host = FakeHost {
        slots: vec![slot(0, 0, 16 * G, 0), slot(1, 32 * G, 74 * P, 32 * G)],
        ..FakeHost::default()
    };
    let words = run(vec![0..16 * G, 32 * G..34 * G], &host, &kvm, false);
    assert_eq!(words[5..7], [1 << 3, 1 << 1]);
    assert_eq!(
        words[17], !0,
        "the slot ends inside it: the host's writes cannot be taken"
    );
    assert_eq!(
        *kvm.clears.lock(),
        vec![
            (0, 5 * 64, 128, vec![1 << 3, 1 << 1]),
            (1, 64, 10, vec![1 << 7])
        ]
    );
}

/// The harvest thread's slice is set where the kernel has slices (6.12 on, where a thread's
/// slice reads as its default before; earlier kernels read 0), and its policy and nice stay.
#[cfg(target_os = "linux")]
#[test]
fn the_harvest_thread_takes_a_short_slice() {
    #[repr(C)]
    #[derive(Default)]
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
    let attr = || {
        let mut a = SchedAttr::default();
        // SAFETY: the kernel writes at most `size_of::<SchedAttr>()` bytes of `a`.
        let r = unsafe {
            libc::syscall(
                libc::SYS_sched_getattr,
                0,
                &raw mut a,
                size_of::<SchedAttr>() as u32,
                0,
            )
        };
        assert_eq!(r, 0, "{}", std::io::Error::last_os_error());
        a
    };
    let (before, after) = std::thread::spawn(move || {
        let before = attr();
        shorten_slice();
        (before, attr())
    })
    .join()
    .unwrap();
    assert_eq!((after.policy, after.nice), (before.policy, before.nice));
    if before.runtime != 0 {
        assert_eq!(after.runtime, HARVEST_SLICE.as_nanos() as u64);
    }
}

/// A timed harvest counts the words its clears name, and those the harvest before named too.
#[test]
fn a_timed_harvest_counts_the_words_it_clears_again() {
    let kvm = FakeKvm::with(&[(0, &[3, 64 + 5])]);
    let host = FakeHost {
        slots: vec![slot(0, 0, 4 * G, 0)],
        ..FakeHost::default()
    };
    let log = FakeLog::new(vec![0..4 * G]);
    let mut s = Scratch {
        timed: true,
        ..Scratch::default()
    };
    let mut once = |dirty: Vec<u64>| {
        *kvm.dirty.lock() = vec![(0, dirty)];
        harvest(&log, &host, &kvm, false, &mut s);
        (s.steps.cleared_words, s.steps.cleared_again)
    };
    assert_eq!(once(vec![3, 64 + 5]), (2, 0));
    assert_eq!(once(vec![64 + 9, 128]), (2, 1));
    assert_eq!(once(vec![]), (0, 0));
    assert_eq!(once(vec![128]), (1, 0), "not the harvest just before");
}
