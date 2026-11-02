//! A window's render thread, which draws the display's current frame into the window's swapchain
//! when there is something new to show, the [`Surface`] it shares with the window and the UI
//! thread, and what the display's sink gives it ([`FrameSink`]).
//!
//! One thread per window (`reims-vgpu.window`), started when the window attaches. It waits until
//! there is something to draw: a new guest frame, a new layout (the window resized, or moved to a
//! screen of another scale, or the guest set a mode), the window showing again, or a change of
//! the guest's cursor where the window draws it ([`Window::drawn_cursor`], which each draw hands
//! the presenter). It draws only
//! while the window is shown, once SDL's window and the layout exist, through a presenter the sink
//! makes over the window ([`FrameSink::presenter`]), which makes the window's Vulkan surface
//! ([`VulkanTarget`]), as `crate::present` says: made at the first draw, tried again after
//! [`RETRY`] where no image came in time, made again where one ends.
//!
//! In smooth motion (`crate::smooth`, `REIMS_VGPU_WINDOW_SMOOTH`) it holds a [`Smooth`]: every
//! draw goes through [`Presenter::draw_smooth`], with whether a real frame came, and while frames
//! are generated it draws again at the next refresh of [`SMOOTH_REFRESH_HZ`] (or
//! `REIMS_VGPU_WINDOW_REFRESH`'s rate), with nothing new. A key going down shuts the gate, and
//! Ctrl+Alt+M turns smooth motion off and on again ([`Surface::toggle_smooth`]).
//!
//! Requests that come while it draws fold into one: it draws the latest frame once more. It
//! copies the sink out of the window's lock before asking it, and holds no lock of the window's
//! while it draws.
//!
//! It ends at the window's end ([`Surface::close`]): it drops its presenter, which destroys the
//! swapchain and the Vulkan surface, and only then posts to the UI thread that SDL's window may go
//! ([`crate::sdl::shell::released`]), so the surface always goes before the window under it.
//! Nothing joins it, and the window's end waits for nothing.

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use reims_vgpu_core::rt::spawn_named;
use reims_vgpu_core::sync::{Condvar, Mutex};
use reims_vgpu_vulkan::os::OsThreads;
use sdl3_sys::everything::{SDL_Vulkan_CreateSurface, SDL_Window};

use crate::geometry::Layout;
use crate::handle::Window;
use crate::present::{Presenter, Presenting, RETRY, VulkanTarget};
use crate::smooth::{Mode, Smooth};
use reims_vgpu_core::platform::os::MonoTime;

/// The render thread's stack.
const STACK: usize = 512 * 1024;

/// The refresh rate smooth motion draws generated frames at, where `REIMS_VGPU_WINDOW_REFRESH`
/// names none.
const SMOOTH_REFRESH_HZ: f64 = 60.0;

/// What draws a display's current frame into a window: `reims-vgpu`'s, over the display, which it
/// holds weakly.
pub trait FrameSink: Send + Sync {
    /// A presenter over `target`'s window: one that makes the window's surface on the sink's
    /// Vulkan instance and a swapchain over it. `None` where there is none (the display has
    /// ended, or this host has no swapchain): the window then stays empty.
    fn presenter(&self, target: &dyn VulkanTarget) -> Option<Box<dyn Presenter>>;

    /// The guest's cursor position, in its mode's pixels, as the display reads it now: `None`
    /// once the display has ended, without a guest display, while it is paused, and for a sink
    /// that cannot tell. Asked on the thread of the display's callbacks
    /// ([`Window::cursor_moved`](crate::Window::cursor_moved)).
    fn guest_cursor_position(&self) -> Option<(u16, u16)> {
        None
    }
}

/// SDL's window, as its render thread holds it: only to make the window's Vulkan surface of it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Target(pub(super) *mut SDL_Window);

// SAFETY: SDL's thread makes and destroys the window, and destroys it only once the render thread
// has let its surface go ([`crate::sdl::shell::released`]); the render thread, the only other one
// the target reaches, only has SDL make the window's Vulkan surface of it ([`Target`]'s
// `create_surface`), while the window lives.
unsafe impl Send for Target {}

impl VulkanTarget for Target {
    /// SDL's surface of the window: SDL looks the instance's commands up through the loader it
    /// opened, the same library as the runtime's, so the instance's own look-up is not needed.
    fn create_surface(
        &self,
        _get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
        instance: vk::Instance,
    ) -> Option<vk::SurfaceKHR> {
        let mut surface = vk::SurfaceKHR::null();
        // SAFETY: the window is SDL's, made with `SDL_WINDOW_VULKAN`, and lives until the render
        // thread has posted its end ([`crate::sdl::shell::released`]); SDL only reads it here.
        let made =
            unsafe { SDL_Vulkan_CreateSurface(self.0, instance, std::ptr::null(), &mut surface) };
        if made {
            Some(surface)
        } else {
            log::warn!(
                target: "reims_vgpu_window",
                "SDL made no Vulkan surface: {}",
                crate::sdl::sdl_error()
            );
            None
        }
    }
}

/// What the render thread draws with, shared with the window and the UI thread.
#[derive(Debug, Default)]
pub(crate) struct Surface {
    state: Mutex<SurfaceState>,
    wake: Condvar,
}

/// The surface's state.
#[derive(Debug, Default)]
struct SurfaceState {
    /// SDL's window, once it has opened on the UI thread.
    target: Option<Target>,
    /// Where the drawable and the image are, once the window has laid out.
    layout: Option<Layout>,
    /// Whether the window is shown.
    visible: bool,
    /// Something new to show: a frame, a layout, the window showing again.
    dirty: bool,
    /// The guest's frames presented so far.
    frames: u64,
    /// When a key last went down in the window.
    key: Option<MonoTime>,
    /// How many times smooth motion's hotkey was pressed.
    toggles: u64,
    /// The window has ended: the render thread ends.
    closed: bool,
}

/// A draw the render thread takes: SDL's window and the layout, and the surface's frame count,
/// last key and hotkey count as they stood.
struct Work {
    target: Target,
    layout: Layout,
    frames: u64,
    key: Option<MonoTime>,
    toggles: u64,
}

impl SurfaceState {
    /// The draw to make now, if any: something new, the window shown, its window and layout
    /// there.
    fn take(&mut self) -> Option<Work> {
        if !(self.dirty && self.visible) {
            return None;
        }
        let work = self.now()?;
        self.dirty = false;
        Some(work)
    }

    /// A draw of what stands now, new or not, once the window and the layout are there.
    fn now(&self) -> Option<Work> {
        let (Some(target), Some(layout)) = (self.target, self.layout) else {
            return None;
        };
        Some(Work {
            target,
            layout,
            frames: self.frames,
            key: self.key,
            toggles: self.toggles,
        })
    }

    /// The draw to make again after one that had no image in time: the newest, else the same,
    /// while the window is shown. None while it is hidden: the draw waits for it to show, which
    /// asks for one ([`Surface::set_visible`]).
    fn retake(&mut self, work: Work) -> Option<Work> {
        if !self.visible {
            return None;
        }
        Some(self.take().unwrap_or(work))
    }
}

impl Surface {
    /// An empty surface: no window, no layout, not shown.
    pub(crate) fn new() -> Surface {
        Surface::default()
    }

    /// Changes the state with `f` and wakes the render thread.
    fn update(&self, f: impl FnOnce(&mut SurfaceState)) {
        f(&mut self.state.lock());
        self.wake.notify_all();
    }

    /// SDL's window, from the UI thread as the window opens.
    pub(crate) fn set_target(&self, target: Target) {
        self.update(|s| {
            s.target = Some(target);
            s.dirty = true;
        });
    }

    /// The window's layout: a changed one is drawn.
    pub(crate) fn set_layout(&self, layout: Layout) {
        self.update(|s| {
            if s.layout != Some(layout) {
                s.layout = Some(layout);
                s.dirty = true;
            }
        });
    }

    /// Whether the window is shown: nothing is drawn while it is not, and it is drawn again when
    /// it shows.
    pub(crate) fn set_visible(&self, visible: bool) {
        self.update(|s| {
            if visible && !s.visible {
                s.dirty = true;
            }
            s.visible = visible;
        });
    }

    /// Something changed in the frame: it is drawn.
    pub(crate) fn request_draw(&self) {
        self.update(|s| s.dirty = true);
    }

    /// The guest presented a frame: it is drawn, and counted.
    pub(crate) fn request_frame(&self) {
        self.update(|s| {
            s.dirty = true;
            s.frames = s.frames.wrapping_add(1);
        });
    }

    /// A key went down in the window at `at`: no frame is generated for a while after.
    pub(crate) fn key_down(&self, at: MonoTime) {
        self.state.lock().key = Some(at);
    }

    /// Smooth motion's hotkey was pressed: it turns off, or on again.
    pub(crate) fn toggle_smooth(&self) {
        self.update(|s| {
            s.toggles = s.toggles.wrapping_add(1);
            s.dirty = true;
        });
    }

    /// The window's end: the render thread ends.
    pub(crate) fn close(&self) {
        self.update(|s| s.closed = true);
    }

    /// Waits for the next draw; `None` at the window's end. `retry` asks for the last draw
    /// again after [`RETRY`], where nothing newer comes first; `at` asks for a draw of what
    /// stands then, while the window is shown, where nothing newer comes first.
    fn next(&self, retry: Option<Work>, mut at: Option<MonoTime>) -> Option<Work> {
        let mut state = self.state.lock();
        if let Some(work) = retry
            && !state.closed
        {
            self.wake.wait_for(&mut state, RETRY);
            if state.closed {
                return None;
            }
            if let Some(work) = state.retake(work) {
                return Some(work);
            }
        }
        loop {
            if state.closed {
                return None;
            }
            if let Some(work) = state.take() {
                return Some(work);
            }
            match at {
                Some(deadline) => {
                    let left = deadline.saturating_duration_since(super::now());
                    if self.wake.wait_for(&mut state, left).timed_out() {
                        if state.closed {
                            return None;
                        }
                        if let Some(work) = state.take() {
                            return Some(work);
                        }
                        if state.visible
                            && let Some(work) = state.now()
                        {
                            return Some(work);
                        }
                        at = None;
                    }
                }
                None => self.wake.wait(&mut state),
            }
        }
    }
}

/// Starts `window`'s render thread.
pub(crate) fn start(window: Arc<Window>) {
    spawn_named(
        &OsThreads::without_hints(),
        "reims-vgpu.window",
        STACK,
        Box::new(()),
        move || run(&window),
    );
}

/// The render thread's body: draws until the window's end, then lets its presenter go and posts
/// the window's release to the UI thread.
fn run(window: &Window) {
    let surface = window.surface();
    let mut presenting = Presenting::default();
    let mut retry = None;
    let settings = crate::env::settings();
    let refresh = Duration::from_secs_f64(1.0 / settings.refresh_hz.unwrap_or(SMOOTH_REFRESH_HZ));
    let mut smooth = Smooth::new(settings.smooth, super::now(), refresh);
    let (mut frames, mut key, mut toggles) = (0, None, 0);
    let mut at = None;
    while let Some(work) = surface.next(retry.take(), at.take()) {
        if presenting.needs_presenter() {
            // The sink is copied out of the window's lock: none is held while it answers.
            let Some(sink) = window.sink() else {
                continue;
            };
            presenting.make(|| sink.presenter(&work.target));
        }
        let cursor = window.drawn_cursor();
        let layout = &work.layout;
        if work.toggles.wrapping_sub(toggles) % 2 == 1 {
            smooth.toggle();
        }
        toggles = work.toggles;
        if work.key != key
            && let Some(down) = work.key
        {
            smooth.key_pressed(down);
        }
        key = work.key;
        let real = work.frames != frames;
        frames = work.frames;
        let again = match (smooth.mode(), layout.guest) {
            (Mode::Off, _) | (_, None) => presenting.draw_with(
                layout.drawable,
                layout.pixels,
                cursor.as_ref(),
                layout.scaled,
            ),
            (_, Some(guest)) => {
                let now = super::now();
                let draw = smooth.draw(real, now);
                let (again, motion) = presenting.draw_smooth(
                    layout.drawable,
                    layout.pixels,
                    cursor.as_ref(),
                    layout.scaled,
                    (guest, draw),
                );
                if let Some(motion) = motion {
                    smooth.measured(motion);
                }
                if let Some(line) = smooth.report(now) {
                    log::info!(target: "reims_vgpu_window::smooth", "smooth motion: {line}");
                }
                at = smooth.next_draw(draw.show, now);
                again
            }
        };
        if again {
            at = None;
            retry = Some(work);
        }
    }
    drop(presenting);
    let id = window.id();
    super::ui::post(move || crate::sdl::shell::released(id));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{self, Insets};

    /// A layout for a 100×50 point window at scale 2.
    fn a_layout() -> Layout {
        geometry::layout((100.0, 50.0), 2.0, Insets::default(), Some((1920, 1080)))
    }

    /// A target that names no window, for the state's logic.
    fn a_target() -> Target {
        Target(std::ptr::null_mut())
    }

    /// Nothing is drawn while the window is hidden, and the window is drawn again as it shows
    #[test]
    fn a_hidden_window_is_drawn_when_it_shows() {
        let mut s = SurfaceState {
            target: Some(a_target()),
            layout: Some(a_layout()),
            dirty: true,
            ..SurfaceState::default()
        };
        assert!(s.take().is_none());
        s.visible = true;
        assert!(s.take().is_some());
        assert!(s.take().is_none(), "one draw per request");
    }

    /// Nothing is drawn before SDL's window and the layout
    #[test]
    fn nothing_is_drawn_before_the_window_and_layout() {
        let mut s = SurfaceState {
            visible: true,
            dirty: true,
            ..SurfaceState::default()
        };
        assert!(s.take().is_none());
        s.layout = Some(a_layout());
        assert!(s.take().is_none());
        s.target = Some(a_target());
        assert_eq!(s.take().map(|w| w.layout), Some(a_layout()));
    }

    /// Showing again, a new layout and a new frame each ask for a draw; an unchanged layout does
    /// not; a draw with no image comes again
    #[test]
    fn what_asks_for_a_draw() {
        let surface = Surface::new();
        surface.set_target(a_target());
        surface.set_layout(a_layout());
        surface.set_visible(true);
        assert!(surface.state.lock().take().is_some());
        surface.set_layout(a_layout());
        assert!(surface.state.lock().take().is_none());
        surface.request_draw();
        let work = surface.next(None, None).unwrap();
        let again = surface.next(Some(work), None).unwrap();
        assert_eq!(
            again.layout,
            a_layout(),
            "the draw with no image comes again"
        );
        surface.set_visible(false);
        surface.set_visible(true);
        assert!(surface.state.lock().take().is_some());
        surface.close();
        assert!(surface.next(None, None).is_none());
    }

    /// Smooth motion's refresh: a draw asked for at a time gives what stands then where nothing
    /// newer comes, with the frame count, the last key and the hotkey count as they stood; a
    /// hidden window gives none, and waits.
    #[test]
    fn a_refresh_draws_what_stands() {
        let surface = Surface::new();
        surface.set_target(a_target());
        surface.set_layout(a_layout());
        surface.set_visible(true);
        surface.request_frame();
        surface.key_down(MonoTime::from_nanos(5));
        surface.toggle_smooth();
        let first = surface.next(None, None).unwrap();
        assert_eq!(
            (first.frames, first.key, first.toggles),
            (1, Some(MonoTime::from_nanos(5)), 1)
        );
        let refresh = surface.next(None, Some(super::super::now())).unwrap();
        assert_eq!((refresh.frames, refresh.layout), (1, a_layout()));
        surface.set_visible(false);
        surface.close();
        assert!(surface.next(None, Some(super::super::now())).is_none());
    }

    /// A draw that had no image in time is not made again while the window is hidden: it is
    /// made once the window shows
    #[test]
    fn a_hidden_window_takes_no_retry() {
        let mut s = SurfaceState {
            target: Some(a_target()),
            layout: Some(a_layout()),
            visible: true,
            dirty: true,
            ..SurfaceState::default()
        };
        let work = s.take().unwrap();
        assert!(s.retake(work).is_some(), "shown, the draw comes again");
        let work = Work {
            target: a_target(),
            layout: a_layout(),
            frames: 0,
            key: None,
            toggles: 0,
        };
        s.visible = false;
        assert!(s.retake(work).is_none(), "hidden, it does not");
        let surface = Surface::new();
        surface.set_target(a_target());
        surface.set_layout(a_layout());
        surface.set_visible(false);
        surface.set_visible(true);
        assert!(
            surface.state.lock().take().is_some(),
            "shown again, it is drawn"
        );
    }
}
