//! Paging around an exec: the resources it pages in before it runs ([`GpuTask::prepare_resources`])
//! and the synchronized ones it pages out after it ([`GpuTask::complete_resources`]), each on the
//! task's paging queue.
//!
//! Each encodes inside a handler whose cleanup always runs: the open encoders end, the buffer is
//! signalled and committed, and only then does a raise go back to the caller as `Err` (the
//! caller's handler logs it and replies 2).

use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::DeathKind;
use super::service::GpuTask;
use crate::fatal_unless;
use crate::fifo::wire::Records;
use crate::guest::records::CmdExecIndirectResource3;
use crate::platform::Platform;
use crate::platform::blit::{BlitCmd, BlitEncoder};
use crate::platform::command::{CommandBuffer, CommandQueue, CompletedHandler};
use crate::platform::compute::{ComputeCmd, ComputeEncoder};
use crate::platform::event::EventRef;
use crate::raise::{OnFault, RaiseResult};
use crate::resources::host::ResourceHost;
use crate::resources::page_in::{self, HostRoute};
use crate::resources::resource::Resource;
use crate::rt::Hold;

/// What paging-in left for the exec.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct PrepareSync {
    /// The exec waits for the paging buffer: one was committed.
    pub(super) needs_sync: bool,
    /// The exec pages synchronized resources out after it.
    pub(super) needs_complete: bool,
    /// The paging event's value the paging buffer signals.
    pub(super) value: u64,
}

/// What paging-out waits for: the FIFO's event at the exec's signal.
pub(super) struct CompleteSync<P: Platform> {
    /// Paging-out has resources to synchronize.
    pub(super) needs_complete: bool,
    /// The FIFO's event.
    pub(super) event: Option<P::SharedEvent>,
    /// The value the exec signals.
    pub(super) value: u64,
}

/// With the trace on, a resource's CPU paging this long or longer is written with its kind
/// (`pagecpu`).
const SLOW_CPU_PAGING_NS: u64 = 1_000_000;

impl<P: Platform> GpuTask<P> {
    /// Pages in the resources the records name, under the prepare lock.
    ///
    /// Each record's resource is marked (host-invalid, guest-valid) as its flags say and sorted
    /// by how it pages: CPU, compute or blit. Blit and compute resources get one paging buffer,
    /// which waits on `event` at `value` when given, then one blit encoder and one compute
    /// encoder; the cleanup ends them, bumps the paging counter, signals the paging event at
    /// the new value and commits, before a raise goes on. CPU paging runs next, then the
    /// guest-invalidated resources are marked, and their shared-texture backings go to
    /// `shared_texture_backing_ids`.
    pub(super) fn prepare_resources(
        &self,
        hold: Hold<'_>,
        resources: Records<'_, CmdExecIndirectResource3>,
        event: Option<&P::SharedEvent>,
        value: u64,
        shared_texture_backing_ids: &mut Vec<u32>,
    ) -> RaiseResult<PrepareSync> {
        // With the trace on, where the page-in's time goes: each step's end, from its start.
        let traced = crate::trace::on();
        let started = crate::trace::now();
        let mut marks = [0u64; 6];
        let mut mark = |at: usize| {
            if traced && let Some(m) = marks.get_mut(at) {
                *m = crate::trace::now().saturating_sub(started);
            }
        };
        let _prepare = self.prepare_lock.lock();
        mark(0);
        let core = self.core();
        let mut blit_resources: Vec<Arc<Resource<P>>> = Vec::new();
        let mut compute_resources: Vec<Arc<Resource<P>>> = Vec::new();
        let mut cpu_resources: Vec<Arc<Resource<P>>> = Vec::new();
        let mut invalidated_resources: Vec<(u32, Option<Arc<Resource<P>>>)> = Vec::new();
        let mut sync = PrepareSync::default();
        for record in resources.iter() {
            // Reference 0 is none
            let resource = core.get_host_resource(hold, record.reference)?;
            if let Some(r) = resource.as_ref().filter(|_| record.invalidate_host()) {
                r.set_is_guest_valid(true);
                r.set_is_host_valid(false);
            }
            if let Some(r) = resource.as_ref().filter(|r| r.needs_prepare()) {
                if r.needs_cpu_paging() {
                    cpu_resources.push(Arc::clone(r));
                } else if r.needs_compute_paging() {
                    compute_resources.push(Arc::clone(r));
                } else {
                    blit_resources.push(Arc::clone(r));
                }
            }
            if record.invalidate_guest() {
                invalidated_resources.push((record.reference, resource.clone()));
            }
            if record.synchronize() {
                sync.needs_complete = true;
            }
        }
        mark(1);
        if !blit_resources.is_empty() || !compute_resources.is_empty() {
            let command_buffer = match &core.paging_queue {
                Some(queue) => queue.command_buffer(OnFault::Return)?,
                None => None,
            };
            mark(2);
            // The page-ins' route: copied on the CPU where the paging buffer waits for nothing
            // and no page-out of the task may still write the guest's pages (`page_in`).
            let mut route = HostRoute::new(
                ResourceHost::page_in_host_copy(self),
                page_in::Facts {
                    paging_buffer: command_buffer.is_some(),
                    wait_met: event.is_none(),
                    task_pageouts: core.pageouts_in_flight.load(Ordering::SeqCst),
                    all_pageouts: page_in::pageouts_in_flight(),
                },
            );
            // With the trace on: the GPU paging's own steps, and each resource's encode.
            let gpu_started = if traced { crate::trace::now() } else { 0 };
            let mut gpu_marks = [0u64; 3];
            let timed =
                |r: &Arc<Resource<P>>, mode: u64, encode: &mut dyn FnMut() -> RaiseResult<()>| {
                    let before = if traced { crate::trace::now() } else { 0 };
                    let done = encode();
                    if traced {
                        let took = crate::trace::now().saturating_sub(before);
                        if took >= SLOW_CPU_PAGING_NS {
                            // pageblit: task id, ns one resource's GPU paging encode took, 0 (blit)
                            // or 1 (compute), its kind
                            crate::trace::event_text(
                                "pageblit",
                                &[u64::from(self.id()), took, mode],
                                r.kind_name(),
                            );
                        }
                    }
                    done
                };
            if let Some(e) = event
                && let Some(b) = &command_buffer
            {
                b.encode_wait(Some(EventRef::Shared(e)), value)?;
            }
            let mut blit_encoder: Option<P::BlitEncoder> = None;
            let mut compute_encoder: Option<P::ComputeEncoder> = None;
            let mut encoded = (|| -> RaiseResult<_> {
                if !blit_resources.is_empty() {
                    blit_encoder = match &command_buffer {
                        Some(b) => b.blit_encoder(OnFault::Return)?,
                        None => None,
                    };
                    for r in &blit_resources {
                        timed(r, 0, &mut || {
                            r.prepare_in_encoder_routed(hold, blit_encoder.as_ref(), &mut route)
                        })?;
                    }
                    if let Some(e) = &blit_encoder {
                        e.encode(OnFault::Return, BlitCmd::EndEncoding)?;
                    }
                    blit_encoder = None;
                }
                if !compute_resources.is_empty() {
                    compute_encoder = match &command_buffer {
                        Some(b) => b.compute_encoder(OnFault::Return)?,
                        None => None,
                    };
                    for r in &compute_resources {
                        timed(r, 1, &mut || {
                            r.prepare_in_compute_encoder(hold, compute_encoder.as_ref())
                        })?;
                    }
                    if let Some(e) = &compute_encoder {
                        e.encode(OnFault::Return, ComputeCmd::EndEncoding)?;
                    }
                    compute_encoder = None;
                }
                Ok(())
            })();
            // The cleanup, on both paths: a raise here goes on in place of the body's
            if let Some(e) = &blit_encoder {
                hold.cleanup_step(
                    &mut encoded,
                    e.encode(OnFault::Return, BlitCmd::EndEncoding),
                )?;
            }
            if let Some(e) = &compute_encoder {
                hold.cleanup_step(
                    &mut encoded,
                    e.encode(OnFault::Return, ComputeCmd::EndEncoding),
                )?;
            }
            if traced && let Some(m) = gpu_marks.get_mut(0) {
                *m = crate::trace::now().saturating_sub(gpu_started);
            }
            sync.value = core
                .paging_counter
                .fetch_add(1, Ordering::SeqCst)
                .wrapping_add(1);
            if let Some(b) = &command_buffer {
                let event = core.paging_event.as_ref().map(EventRef::Event);
                let signalled = b.encode_signal(event, sync.value);
                hold.cleanup_step(&mut encoded, signalled)?;
            }
            if traced && let Some(m) = gpu_marks.get_mut(1) {
                *m = crate::trace::now().saturating_sub(gpu_started);
            }
            // The staging regions the blits read go once the buffer completes. A raise in adding
            // the handler drops them at once, with the buffer's page-in raised anyway.
            if let Some(b) = &command_buffer
                && let Some(kept) = route.kept()
            {
                let added = b.add_completed_handler(OnFault::Return, Box::new(move |_| drop(kept)));
                hold.cleanup_step(&mut encoded, added)?;
            }
            if let Some(b) = &command_buffer {
                hold.cleanup_step(&mut encoded, b.commit(OnFault::Return))?;
            }
            if traced && let Some(m) = gpu_marks.get_mut(2) {
                *m = crate::trace::now().saturating_sub(gpu_started);
                if *m >= SLOW_CPU_PAGING_NS {
                    // pagegpu: task id, then ns from the GPU paging's start to: its encoders
                    // ended, its signal encoded, its commit
                    let mut values = [0u64; 4];
                    values[0] = u64::from(self.id());
                    values[1..].copy_from_slice(&gpu_marks);
                    crate::trace::event("pagegpu", &values);
                }
            }
            // Every caller is under a handler (an exec's or an info's): the raise goes on
            encoded?;
            // Only when nothing raised
            sync.needs_sync = true;
            mark(3);
        }
        // A handler that re-raises what it catches
        (|| -> RaiseResult<_> {
            for r in &cpu_resources {
                let before = if traced { crate::trace::now() } else { 0 };
                r.prepare_with_cpu(hold)?;
                if traced {
                    let took = crate::trace::now().saturating_sub(before);
                    if took >= SLOW_CPU_PAGING_NS {
                        // pagecpu: task id, ns one resource's CPU paging took, its kind
                        crate::trace::event_text(
                            "pagecpu",
                            &[u64::from(self.id()), took],
                            r.kind_name(),
                        );
                    }
                }
            }
            Ok(())
        })()?;
        mark(4);
        for (reference, resource) in &invalidated_resources {
            if let Some(r) = resource {
                r.set_is_guest_valid(false);
            }
            let backing = match resource {
                Some(r) => r.get_shared_texture_backing_id()?,
                None => 0,
            };
            // The host invalidates the kernel task's backings after the reply
            if backing != 0 {
                shared_texture_backing_ids.push(backing);
            }
            if !resource.as_ref().is_some_and(|r| r.is_host_valid()) {
                log::warn!(
                    "task {}: guest copy of reference {reference} invalidated while it has no \
                     valid host copy",
                    self.id()
                );
            }
        }
        mark(5);
        if traced {
            // pagein: task id; blit, compute, CPU-paged and guest-invalidated resource counts;
            // then ns from the start to: the prepare lock taken, the resources looked up, the
            // paging command buffer made, the GPU paging committed, the CPU paging done, the
            // invalidations done (0: not reached)
            let counts = [
                blit_resources.len(),
                compute_resources.len(),
                cpu_resources.len(),
                invalidated_resources.len(),
            ];
            let mut values = [0u64; 11];
            values[0] = u64::from(self.id());
            for (at, n) in counts.iter().enumerate() {
                if let Some(v) = values.get_mut(at.wrapping_add(1)) {
                    *v = u64::try_from(*n).unwrap_or(u64::MAX);
                }
            }
            if let Some(tail) = values.get_mut(5..) {
                tail.copy_from_slice(&marks);
            }
            crate::trace::event("pagein", &values);
        }
        Ok(sync)
    }

    /// Pages out, behind the exec, the resources the records mark to synchronize (not the CPU
    /// ones): one paging buffer waits on the FIFO's event at the exec's signal, takes
    /// `completion_handler`, and gets one blit and one compute encoder; the cleanup ends them and
    /// commits before a raise goes on. Nothing without `needs_complete`.
    pub(super) fn complete_resources(
        &self,
        hold: Hold<'_>,
        resources: Records<'_, CmdExecIndirectResource3>,
        sync: CompleteSync<P>,
        completion_handler: CompletedHandler,
    ) -> RaiseResult<()> {
        let mut blit_resources: Vec<Arc<Resource<P>>> = Vec::new();
        let mut compute_resources: Vec<Arc<Resource<P>>> = Vec::new();
        if !sync.needs_complete {
            return Ok(());
        }
        let core = self.core();
        for record in resources.iter() {
            if !record.synchronize() {
                continue;
            }
            let resource = core.get_existing_host_resource(record.reference);
            // The service leaves CPU-paging resources out.
            if let Some(r) = resource.filter(|r| r.needs_sync() && !r.needs_cpu_paging()) {
                if r.needs_compute_paging() {
                    compute_resources.push(r);
                } else {
                    blit_resources.push(r);
                }
            }
        }
        let command_buffer = match &core.paging_queue {
            Some(queue) => queue.command_buffer(OnFault::Return)?,
            None => None,
        };
        fatal_unless!(sync.event.is_some(), DeathKind::SyncWithoutFifoEvent);
        if let Some(b) = &command_buffer {
            b.encode_wait(sync.event.as_ref().map(EventRef::Shared), sync.value)?;
        }
        if let Some(b) = &command_buffer {
            // Counted in flight, the task's and the process's, until it completes: a host page-in
            // reads the guest's pages only where no page-out may still write them (`page_in`).
            // The one handler, so the calls stay as they were.
            let in_flight = Arc::clone(&core.pageouts_in_flight);
            let counted = Arc::clone(&in_flight);
            let handler: CompletedHandler = Box::new(move |info| {
                counted.fetch_sub(1, Ordering::SeqCst);
                page_in::pageout_completed();
                completion_handler(info);
            });
            b.add_completed_handler(OnFault::Return, handler)?;
            in_flight.fetch_add(1, Ordering::SeqCst);
            page_in::pageout_committed();
        }
        let mut blit_encoder: Option<P::BlitEncoder> = None;
        let mut compute_encoder: Option<P::ComputeEncoder> = None;
        let mut encoded = (|| -> RaiseResult<_> {
            if !blit_resources.is_empty() {
                blit_encoder = match &command_buffer {
                    Some(b) => b.blit_encoder(OnFault::Return)?,
                    None => None,
                };
                for r in &blit_resources {
                    r.synchronize_in_encoder(hold, blit_encoder.as_ref())?;
                }
                if let Some(e) = &blit_encoder {
                    e.encode(OnFault::Return, BlitCmd::EndEncoding)?;
                }
                blit_encoder = None;
            }
            if !compute_resources.is_empty() {
                compute_encoder = match &command_buffer {
                    Some(b) => b.compute_encoder(OnFault::Return)?,
                    None => None,
                };
                for r in &compute_resources {
                    r.synchronize_in_compute_encoder(hold, compute_encoder.as_ref())?;
                }
                if let Some(e) = &compute_encoder {
                    e.encode(OnFault::Return, ComputeCmd::EndEncoding)?;
                }
                compute_encoder = None;
            }
            Ok(())
        })();
        // The cleanup, on both paths: a raise here goes on in place of the body's
        if let Some(e) = &blit_encoder {
            hold.cleanup_step(
                &mut encoded,
                e.encode(OnFault::Return, BlitCmd::EndEncoding),
            )?;
        }
        if let Some(e) = &compute_encoder {
            hold.cleanup_step(
                &mut encoded,
                e.encode(OnFault::Return, ComputeCmd::EndEncoding),
            )?;
        }
        if let Some(b) = &command_buffer {
            hold.cleanup_step(&mut encoded, b.commit(OnFault::Return))?;
        }
        // The one caller is under the exec's handler: the encoding's raise goes on
        encoded
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::*;
    use super::*;
    use crate::platform::device::GpuDevice;
    use crate::testkit::capture::catch_death;
    use crate::testkit::script::Step;

    /// Nothing to page: no buffer, the paging counter unmoved, nothing to wait for
    #[test]
    fn nothing_to_page_makes_no_buffer() {
        let tx = ready(&rw_pages(4));
        let mark = tx.p.call_log().mark();
        let mut ids = Vec::new();
        let sync = tx
            .task
            .prepare_resources(Hold::NONE, Records::new(&[], 0).unwrap(), None, 0, &mut ids)
            .unwrap();
        assert_eq!(sync, PrepareSync::default());
        assert!(tx.p.call_log().sels_since(mark).is_empty());
        let r = tx.task.complete_resources(
            Hold::NONE,
            Records::new(&[], 0).unwrap(),
            CompleteSync {
                needs_complete: false,
                event: None,
                value: 0,
            },
            Box::new(|_| {}),
        );
        assert_eq!(r, Ok(()));
        assert!(tx.p.call_log().sels_since(mark).is_empty());
    }

    /// Paging-out with resources to synchronize but no FIFO event dies before any send
    #[test]
    fn paging_out_without_a_fifo_event_dies() {
        let tx = ready(&rw_pages(4));
        let d = catch_death(|| {
            tx.task.complete_resources(
                Hold::NONE,
                Records::new(&[], 0).unwrap(),
                CompleteSync {
                    needs_complete: true,
                    event: None,
                    value: 0,
                },
                Box::new(|_| {}),
            )
        });
        assert_eq!(d.unwrap_err(), DeathKind::SyncWithoutFifoEvent.site());
    }

    /// Paging-out waits on the FIFO's event, adds the handler, then commits; a raise before
    /// the encoding (the handler's) goes on with no commit
    #[test]
    fn paging_out_order_and_an_early_raise() {
        let tx = ready(&rw_pages(4));
        let event = tx.p.device().new_shared_event();
        let mark = tx.p.call_log().mark();
        // The wait is the first send inside; the commit comes after the handler
        tx.p.script().push(
            "addCompletedHandler:",
            Step::raise("NSInternalInconsistencyException", "x"),
        );
        let r = tx.task.complete_resources(
            Hold::NONE,
            Records::new(&[], 0).unwrap(),
            CompleteSync {
                needs_complete: true,
                event,
                value: 1,
            },
            Box::new(|_| {}),
        );
        // The handler's raise is outside the encoding: it goes on before the commit
        assert!(r.is_err());
        let sels = tx.p.call_log().sels_since(mark);
        assert!(sels.contains(&"encodeWaitForEvent:value:"));
        assert!(!sels.contains(&"commit"));
        tx.p.script().clear();
        let mark = tx.p.call_log().mark();
        let r = tx.task.complete_resources(
            Hold::NONE,
            Records::new(&[], 0).unwrap(),
            CompleteSync {
                needs_complete: true,
                event: tx.p.device().new_shared_event(),
                value: 1,
            },
            Box::new(|_| {}),
        );
        assert_eq!(r, Ok(()));
        let sels = tx.p.call_log().sels_since(mark);
        let pos = |s: &str| sels.iter().position(|x| *x == s).unwrap();
        assert!(pos("encodeWaitForEvent:value:") < pos("addCompletedHandler:"));
        assert!(pos("addCompletedHandler:") < pos("commit"));
    }
}
