//! Lock hints on Linux (reims-vgpu-core's `iosurface` docs): whether the platform offers them,
//! whether the guest turned them on, and the host addresses of the surfaces they cover.
//!
//! - **Offered** unless `REIMS_VGPU_LOCK_HINTS=0`: then the IOSurface device offers none, and
//!   every GPU write reaches the guest's pages as its command completes, as before.
//! - **Covered**: once the guest turned them on, each surface the IOSurface device makes over the
//!   guest's pages registers its allocation's host addresses here for as long as its memory
//!   lives ([`Registration`]). An import whose pointer lies in one asks the runtime to write the
//!   GPU's writes back on request (`rt::WriteBack::OnRequest`, `os/linux/dirty.rs`): at the
//!   guest's synchronize, at the host's own lock or lend of the surface, and wherever the runtime
//!   must (another use of the bytes, the shadow's end). A surface made before they were turned on
//!   is covered by none, and writes back as before.
//!
//! The registry's lock is a leaf: nothing is called under it.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use reims_vgpu_core::sync::Mutex;

/// Whether the guest turned lock hints on.
static ENABLED: AtomicBool = AtomicBool::new(false);

/// The covered surfaces' allocations, by their first host address: their end, and how many
/// registrations hold the range (lookups of one surface share its memory, so one at most).
static COVERED: Mutex<BTreeMap<u64, (u64, usize)>> = Mutex::new(BTreeMap::new());

/// Whether the platform offers lock hints: `REIMS_VGPU_LOCK_HINTS=0` turns them off.
pub(crate) fn offered() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| offered_by(std::env::var_os("REIMS_VGPU_LOCK_HINTS").as_deref()))
}

/// The switch as `REIMS_VGPU_LOCK_HINTS` reads: off at `0` alone.
fn offered_by(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

/// The guest turned lock hints on (`IoSurfaces::enable_lock_hints`).
pub(crate) fn enable() {
    ENABLED.store(true, Ordering::SeqCst);
}

/// Whether the guest turned lock hints on.
pub(crate) fn enabled() -> bool {
    ENABLED.load(Ordering::SeqCst)
}

/// A covered surface's allocation, registered while it lives.
#[derive(Debug)]
pub(crate) struct Registration {
    range: Range<u64>,
}

impl Registration {
    /// The allocation's host addresses.
    pub(crate) fn range(&self) -> Range<u64> {
        self.range.clone()
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let mut covered = COVERED.lock();
        if let Some((_, holders)) = covered.get_mut(&self.range.start) {
            *holders = holders.saturating_sub(1);
            if *holders == 0 {
                covered.remove(&self.range.start);
            }
        }
    }
}

/// Covers the allocation at host addresses `range` while the result lives, where lock hints are
/// on and the range holds a byte; `None` otherwise.
pub(crate) fn register(range: Range<u64>) -> Option<Registration> {
    if !enabled() || range.is_empty() {
        return None;
    }
    let mut covered = COVERED.lock();
    let entry = covered.entry(range.start).or_insert((range.end, 0));
    entry.0 = entry.0.max(range.end);
    entry.1 = entry.1.saturating_add(1);
    Some(Registration { range })
}

/// Whether host address `at` lies in a covered allocation.
pub(crate) fn covers(at: u64) -> bool {
    let covered = COVERED.lock();
    covered
        .range(..=at)
        .next_back()
        .is_some_and(|(_, &(end, _))| at < end)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Off at `0` alone.
    #[test]
    fn the_switch() {
        assert!(offered_by(None));
        assert!(offered_by(Some(std::ffi::OsStr::new("1"))));
        assert!(!offered_by(Some(std::ffi::OsStr::new("0"))));
    }

    /// A registration covers its range while it lives, and only once lock hints are on. The
    /// test's addresses are its own, far from any surface's.
    #[test]
    fn registrations_cover_their_range_while_they_live() {
        let base = 0xdead_0000_0000_u64;
        let before = register(base..base + 0x1000);
        assert!(
            before.is_none() || enabled(),
            "nothing registers before they are on"
        );
        drop(before);
        enable();
        let r = register(base..base + 0x2000).unwrap();
        assert_eq!(r.range(), base..base + 0x2000);
        assert!(covers(base) && covers(base + 0x1fff));
        assert!(!covers(base - 1) && !covers(base + 0x2000));
        drop(r);
        assert!(!covers(base));
        assert!(register(base..base).is_none(), "an empty range");
    }
}
