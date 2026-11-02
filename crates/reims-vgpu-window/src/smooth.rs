//! Smooth motion: what decides whether the window shows frames it generates between the guest's
//! presents, which frame each refresh shows, and the math of the warp that makes one. Pure: times
//! are durations since an epoch the caller chooses, and the GPU's work (the optical flow, the
//! synthesis pass) is the sink's. The render thread holds a [`Smooth`] on Linux and asks its
//! presenter for each refresh's [`SmoothDraw`].
//!
//! - **Mode** ([`Mode`], `REIMS_VGPU_WINDOW_SMOOTH`): off unless named; `interpolate` shows frames
//!   between the last two real ones, a guest frame behind; `extrapolate` carries the last real
//!   frame on along its motion, with no delay, until the next arrives.
//! - **Gate** ([`Gate`]): generated frames only while the picture moves, two moving pairs in a
//!   row opening it, never on a static picture or across a scene cut, and never in the
//!   [`KEY_QUIET`] after a key press: text and typing stay exactly the guest's.
//! - **Pacing** ([`Pacer`]): at each refresh, the real frame or a generated one at a phase of the
//!   guest's present interval, an average of the last ones.
//! - **Measure** ([`pair_motion`]): what the flow of the last pair says, from its vectors as the
//!   CPU reads them.
//! - **Warp** ([`flow_at`], [`interpolation`], [`extrapolation`]): the optical-flow accelerator's
//!   vectors (S10.5 fixed point, one per cell of a grid) sampled bilinearly, positions to sample
//!   each real frame at, and weights that fall back to the nearer real frame where the flow is
//!   unsure.

use std::time::Duration;

use reims_vgpu_core::platform::os::MonoTime;

/// Whether, and how, the window generates frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Every refresh shows the guest's latest frame, as without the mode.
    #[default]
    Off,
    /// Frames between the last two real ones, one guest frame behind.
    Interpolate,
    /// The last real frame carried on along its motion until the next arrives.
    Extrapolate,
}

/// The mode `REIMS_VGPU_WINDOW_SMOOTH` names: `interpolate` or `extrapolate`, in any case; off for
/// anything else, or unset.
pub fn mode_from(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("interpolate") => Mode::Interpolate,
        Some(v) if v.eq_ignore_ascii_case("extrapolate") => Mode::Extrapolate,
        _ => Mode::Off,
    }
}

/// How long after a key press nothing is generated, so what the person types shows exactly.
pub const KEY_QUIET: Duration = Duration::from_millis(300);

/// The share of the grid's cells that must move for a pair to count as moving.
pub const MOVING_SHARE: f32 = 0.005;
/// The mean motion of the moving cells, in pixels, a moving pair must reach.
pub const MOVING_PIXELS: f32 = 0.5;
/// The share of cells whose flow must be confident; below it the pair is a scene cut.
pub const CONFIDENT_SHARE: f32 = 0.6;
/// How many moving pairs in a row open the gate.
pub const OPENING_PAIRS: u32 = 2;

/// What the optical flow of one pair of real frames says about it ([`pair_motion`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PairMotion {
    /// The share of cells whose vector is longer than half a pixel.
    pub moving_share: f32,
    /// The mean length of the moving cells' vectors, in pixels; 0 where none moves.
    pub mean_pixels: f32,
    /// The share of cells whose cost is low and whose forward and backward vectors agree.
    pub confident_share: f32,
}

impl PairMotion {
    /// Whether the pair moved enough to generate frames for.
    pub fn moves(&self) -> bool {
        self.moving_share >= MOVING_SHARE && self.mean_pixels >= MOVING_PIXELS
    }

    /// Whether the flow is too unsure to warp with: a scene cut, or content the accelerator
    /// cannot match.
    pub fn is_cut(&self) -> bool {
        self.confident_share < CONFIDENT_SHARE
    }
}

/// Whether frames may be generated now (module docs).
#[derive(Clone, Debug, Default)]
pub struct Gate {
    /// When the last key went down.
    last_key: Option<Duration>,
    /// Moving pairs in a row, up to [`OPENING_PAIRS`].
    moving_pairs: u32,
}

impl Gate {
    /// A key went down at `now`.
    pub fn key_pressed(&mut self, now: Duration) {
        self.last_key = Some(now);
    }

    /// The flow of the latest pair of real frames: a pair that does not move, or a cut, shuts the
    /// gate until [`OPENING_PAIRS`] moving pairs in a row open it again.
    pub fn pair(&mut self, motion: PairMotion) {
        self.moving_pairs = match motion.moves() && !motion.is_cut() {
            true => self.moving_pairs.saturating_add(1).min(OPENING_PAIRS),
            false => 0,
        };
    }

    /// Whether frames may be generated at `now`.
    pub fn open(&self, now: Duration) -> bool {
        let quiet = self
            .last_key
            .is_none_or(|key| now.saturating_sub(key) >= KEY_QUIET);
        quiet && self.moving_pairs >= OPENING_PAIRS
    }
}

/// The shortest present interval the pacer takes, 125 presents a second.
pub const MIN_INTERVAL: Duration = Duration::from_millis(8);
/// The longest, 5 a second: slower than that, nothing is generated.
pub const MAX_INTERVAL: Duration = Duration::from_millis(200);
/// How far extrapolation carries the last frame, in present intervals.
pub const MAX_EXTRAPOLATION: f32 = 1.0;

/// What one refresh shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Show {
    /// The guest's latest frame, as without the mode.
    Latest,
    /// The frame before it: interpolation's one-frame delay, before the first generated frame.
    Previous,
    /// A frame between the previous real frame and the latest, at phase `t` in (0, 1).
    Between(f32),
    /// The latest frame carried on by `s` present intervals, in (0, [`MAX_EXTRAPOLATION`]].
    Beyond(f32),
}

/// Which frame each refresh shows (module docs). Interpolation shows the latest real frame a
/// present interval after it arrived, and frames between it and the one before until then;
/// extrapolation shows it as it arrives, then carries it on.
#[derive(Clone, Debug, Default)]
pub struct Pacer {
    /// When the latest real frame arrived.
    latest: Option<Duration>,
    /// The average present interval, once two frames arrived.
    interval: Option<Duration>,
}

impl Pacer {
    /// A real frame arrived at `now`: the interval moves a quarter of the way to the new one,
    /// clamped to [`MIN_INTERVAL`]..=[`MAX_INTERVAL`].
    pub fn frame(&mut self, now: Duration) {
        if let Some(latest) = self.latest {
            let new = now.saturating_sub(latest).clamp(MIN_INTERVAL, MAX_INTERVAL);
            self.interval = Some(match self.interval {
                Some(old) if new >= old => old + (new - old) / 4,
                Some(old) => old - (old - new) / 4,
                None => new,
            });
        }
        self.latest = Some(now);
    }

    /// The average present interval, once two frames arrived.
    pub fn interval(&self) -> Option<Duration> {
        self.interval
    }

    /// What the refresh at `now` shows in `mode`, with the gate `open` or not.
    pub fn show(&self, mode: Mode, open: bool, now: Duration) -> Show {
        let (Some(latest), Some(interval), true) = (self.latest, self.interval, open) else {
            return Show::Latest;
        };
        let phase = now.saturating_sub(latest).as_secs_f32() / interval.as_secs_f32();
        match mode {
            Mode::Off => Show::Latest,
            Mode::Interpolate if phase >= 1.0 => Show::Latest,
            Mode::Interpolate if phase <= 0.0 => Show::Previous,
            Mode::Interpolate => Show::Between(phase),
            Mode::Extrapolate if phase <= 0.0 => Show::Latest,
            Mode::Extrapolate => Show::Beyond(phase.min(MAX_EXTRAPOLATION)),
        }
    }
}

/// What the render thread asks its presenter for at one draw in smooth motion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmoothDraw {
    /// The guest presented a frame since the last draw: the presenter keeps it, and measures
    /// the pair it makes with the frame before.
    pub real: bool,
    /// What the draw shows.
    pub show: Show,
}

/// The render thread's smooth motion (module docs): the mode the environment asked for, which
/// the hotkey turns off and on, the gate and the pacer.
#[derive(Clone, Debug)]
pub struct Smooth {
    asked: Mode,
    on: bool,
    gate: Gate,
    pacer: Pacer,
    epoch: MonoTime,
    /// How long a refresh of the window's screen lasts.
    refresh: Duration,
    /// What it did since its last report ([`Smooth::report`]).
    tally: Tally,
    /// When it last reported.
    reported: Duration,
}

/// How often [`Smooth::report`] answers a line.
pub const REPORT_INTERVAL: Duration = Duration::from_secs(10);

/// What smooth motion did over one [`REPORT_INTERVAL`], for its log line.
#[derive(Clone, Debug, Default)]
struct Tally {
    /// Draws that brought a real frame.
    real: u32,
    /// Pairs measured, and of them those that moved and those cut.
    pairs: u32,
    moving: u32,
    cuts: u32,
    /// The sums over the pairs of their moving share, mean length and confident share.
    moving_share: f32,
    mean_pixels: f32,
    confident_share: f32,
    /// Draws with the gate open.
    open: u32,
    /// Draws that showed the latest frame, the previous one, a frame between and one beyond.
    shows: [u32; 4],
}

impl Smooth {
    /// Smooth motion in `asked`, on unless off, its times counted from `epoch`, at refreshes of
    /// `refresh`.
    pub fn new(asked: Mode, epoch: MonoTime, refresh: Duration) -> Smooth {
        Smooth {
            asked,
            on: asked != Mode::Off,
            gate: Gate::default(),
            pacer: Pacer::default(),
            epoch,
            refresh,
            tally: Tally::default(),
            reported: Duration::ZERO,
        }
    }

    /// The mode now: the asked one while on, else off.
    pub fn mode(&self) -> Mode {
        if self.on { self.asked } else { Mode::Off }
    }

    /// Turns it off, or on again in the asked mode, starting over: nothing is generated until
    /// [`OPENING_PAIRS`] moving pairs open the gate again. Nothing changes where none was asked.
    pub fn toggle(&mut self) {
        if self.asked != Mode::Off {
            self.on = !self.on;
            self.gate = Gate::default();
            self.pacer = Pacer::default();
        }
    }

    /// A key went down at `at`.
    pub fn key_pressed(&mut self, at: MonoTime) {
        self.gate
            .key_pressed(at.saturating_duration_since(self.epoch));
    }

    /// The presenter measured a pair of real frames.
    pub fn measured(&mut self, motion: PairMotion) {
        self.gate.pair(motion);
        let t = &mut self.tally;
        t.pairs += 1;
        t.moving += u32::from(motion.moves());
        t.cuts += u32::from(motion.is_cut());
        t.moving_share += motion.moving_share;
        t.mean_pixels += motion.mean_pixels;
        t.confident_share += motion.confident_share;
    }

    /// The draw at `now`, `real` where the guest presented a frame since the last. At the draw
    /// that brings a real frame, interpolation shows the frame before it: the flow from that frame
    /// to the new one is measured after the draw.
    pub fn draw(&mut self, real: bool, now: MonoTime) -> SmoothDraw {
        let at = now.saturating_duration_since(self.epoch);
        if real {
            self.pacer.frame(at);
        }
        let open = self.gate.open(at);
        let mut show = self.pacer.show(self.mode(), open, at);
        if real && matches!(show, Show::Between(_)) {
            show = Show::Previous;
        }
        let t = &mut self.tally;
        t.real += u32::from(real);
        t.open += u32::from(open);
        t.shows[match show {
            Show::Latest => 0,
            Show::Previous => 1,
            Show::Between(_) => 2,
            Show::Beyond(_) => 3,
        }] += 1;
        SmoothDraw { real, show }
    }

    /// What it did since the last line, once every [`REPORT_INTERVAL`] while on: the real frames,
    /// the pairs measured with their mean motion, the draws the gate let through and what each
    /// draw showed. `None` between lines, and while off.
    pub fn report(&mut self, now: MonoTime) -> Option<String> {
        let at = now.saturating_duration_since(self.epoch);
        if self.mode() == Mode::Off || at.saturating_sub(self.reported) < REPORT_INTERVAL {
            return None;
        }
        self.reported = at;
        let t = std::mem::take(&mut self.tally);
        let n = t.pairs.max(1) as f32;
        Some(format!(
            "{} real frames, {} pairs measured ({} moving, {} cut; mean moving share {:.3}, \
             length {:.2} px, confident share {:.2}), gate open at {} draws; shown: latest {}, \
             previous {}, between {}, beyond {}",
            t.real,
            t.pairs,
            t.moving,
            t.cuts,
            t.moving_share / n,
            t.mean_pixels / n,
            t.confident_share / n,
            t.open,
            t.shows[0],
            t.shows[1],
            t.shows[2],
            t.shows[3],
        ))
    }

    /// When to draw again after a draw at `now` that showed `show`, with nothing new: the next
    /// refresh while generated frames go on, `None` once the latest real frame shows, or
    /// extrapolation holds. Extrapolation starts from the latest real frame: where the gate is
    /// open, the refresh after the draw that showed it carries it on.
    pub fn next_draw(&self, show: Show, now: MonoTime) -> Option<MonoTime> {
        let at = now.saturating_duration_since(self.epoch);
        match show {
            Show::Latest
                if self.mode() == Mode::Extrapolate
                    && self.gate.open(at)
                    && self.pacer.interval().is_some() =>
            {
                Some(now.saturating_add(self.refresh))
            }
            Show::Latest => None,
            Show::Beyond(s) if s >= MAX_EXTRAPOLATION => None,
            Show::Previous | Show::Between(_) | Show::Beyond(_) => {
                Some(now.saturating_add(self.refresh))
            }
        }
    }
}

/// One flow vector as the accelerator writes it: x and y in S10.5 fixed point (1/32 pixel).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawVector {
    /// x, in 1/32 pixel.
    pub x: i16,
    /// y, in 1/32 pixel.
    pub y: i16,
}

/// A vector in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vector {
    /// x, in pixels.
    pub x: f32,
    /// y, in pixels.
    pub y: f32,
}

impl From<RawVector> for Vector {
    fn from(v: RawVector) -> Vector {
        Vector {
            x: f32::from(v.x) / 32.0,
            y: f32::from(v.y) / 32.0,
        }
    }
}

/// A grid of flow vectors, one per `cell`×`cell` pixels, `columns` by `rows`, row-major.
pub struct FlowGrid<'a> {
    /// The vectors.
    pub vectors: &'a [RawVector],
    /// Cells across.
    pub columns: usize,
    /// Cells down.
    pub rows: usize,
    /// A cell's side, in pixels.
    pub cell: f32,
}

/// The flow at pixel `(x, y)`: bilinear between the four nearest cells' vectors, each standing at
/// its cell's centre; a pixel past the outer centres takes the nearest edge's. Zero for an empty
/// grid.
pub fn flow_at(grid: &FlowGrid<'_>, x: f32, y: f32) -> Vector {
    let at = |column: usize, row: usize| -> Vector {
        (row.checked_mul(grid.columns))
            .and_then(|start| start.checked_add(column))
            .and_then(|i| grid.vectors.get(i))
            .map_or(Vector::default(), |&v| v.into())
    };
    if grid.columns == 0 || grid.rows == 0 || grid.cell <= 0.0 {
        return Vector::default();
    }
    let last = |count: usize| count.saturating_sub(1) as f32;
    let gx = (x / grid.cell - 0.5).clamp(0.0, last(grid.columns));
    let gy = (y / grid.cell - 0.5).clamp(0.0, last(grid.rows));
    let (c0, r0) = (gx.floor() as usize, gy.floor() as usize);
    let (c1, r1) = ((c0 + 1).min(grid.columns - 1), (r0 + 1).min(grid.rows - 1));
    let (fx, fy) = (gx - gx.floor(), gy - gy.floor());
    let mix = |a: Vector, b: Vector, f: f32| Vector {
        x: a.x + (b.x - a.x) * f,
        y: a.y + (b.y - a.y) * f,
    };
    mix(
        mix(at(c0, r0), at(c1, r0), fx),
        mix(at(c0, r1), at(c1, r1), fx),
        fy,
    )
}

/// How far, in pixels, a forward vector and the backward vector where it lands may disagree
/// before the flow there counts as unsure.
pub const CONSISTENCY_PIXELS: f32 = 1.0;

/// What one side of a generated pixel's blend knows: the flow from the frame being made toward
/// that real frame, whether it holds up, and how much to trust it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Side {
    /// The flow from the generated pixel to where it samples the real frame.
    pub flow: Vector,
    /// Whether the forward and backward vectors agree within [`CONSISTENCY_PIXELS`] and the
    /// accelerator's cost is low: the flow holds up.
    pub sure: bool,
}

/// Whether a forward vector `forward` and the backward vector `backward` found where it lands
/// agree within [`CONSISTENCY_PIXELS`].
pub fn consistent(forward: Vector, backward: Vector) -> bool {
    let (dx, dy) = (forward.x + backward.x, forward.y + backward.y);
    dx * dx + dy * dy <= CONSISTENCY_PIXELS * CONSISTENCY_PIXELS
}

/// What the flow of a pair says ([`PairMotion`]): each cell's forward vector at its centre, its
/// length against half a pixel, and whether the backward vector where it lands agrees
/// ([`consistent`]). In the grids' own pixels; zero for an empty grid.
pub fn pair_motion(forward: &FlowGrid<'_>, backward: &FlowGrid<'_>) -> PairMotion {
    let cells = forward.columns * forward.rows;
    if cells == 0 || forward.vectors.len() < cells {
        return PairMotion::default();
    }
    let (mut moving, mut length, mut confident) = (0usize, 0f32, 0usize);
    for row in 0..forward.rows {
        for column in 0..forward.columns {
            let Some(&raw) = forward.vectors.get(row * forward.columns + column) else {
                continue;
            };
            let v = Vector::from(raw);
            let len = v.x.hypot(v.y);
            if len > 0.5 {
                moving += 1;
                length += len;
            }
            let (x, y) = (
                (column as f32 + 0.5) * forward.cell,
                (row as f32 + 0.5) * forward.cell,
            );
            confident += usize::from(consistent(v, flow_at(backward, x + v.x, y + v.y)));
        }
    }
    let n = cells as f32;
    PairMotion {
        moving_share: moving as f32 / n,
        mean_pixels: if moving == 0 {
            0.0
        } else {
            length / moving as f32
        },
        confident_share: confident as f32 / n,
    }
}

/// Where to sample each real frame, and with which weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blend {
    /// The position in the previous real frame.
    pub previous: (f32, f32),
    /// The position in the latest real frame.
    pub latest: (f32, f32),
    /// The previous frame's weight; the latest's is `1 - previous_weight`.
    pub previous_weight: f32,
}

/// The pixel at `(x, y)` of the frame at phase `t` between the previous real frame and the
/// latest: the previous sampled `t` of the way back along the forward flow `forward` (previous to
/// latest), the latest `1 - t` of the way along the backward flow `backward` (latest to
/// previous), weighted `1 - t` and `t`. A side whose flow is unsure drops out; with both unsure,
/// the nearer real frame, unwarped, has it all.
pub fn interpolation(x: f32, y: f32, t: f32, forward: Side, backward: Side) -> Blend {
    let t = t.clamp(0.0, 1.0);
    let previous = (x - t * forward.flow.x, y - t * forward.flow.y);
    let latest = (
        x - (1.0 - t) * backward.flow.x,
        y - (1.0 - t) * backward.flow.y,
    );
    match (forward.sure, backward.sure) {
        (true, true) => Blend {
            previous,
            latest,
            previous_weight: 1.0 - t,
        },
        (true, false) => Blend {
            previous,
            latest,
            previous_weight: 1.0,
        },
        (false, true) => Blend {
            previous,
            latest,
            previous_weight: 0.0,
        },
        (false, false) => Blend {
            previous: (x, y),
            latest: (x, y),
            previous_weight: if t < 0.5 { 1.0 } else { 0.0 },
        },
    }
}

/// The position in the latest real frame of the pixel at `(x, y)` of the frame `s` present
/// intervals after it, the motion `forward` (the forward flow of the last pair) carried on; the
/// latest frame's own pixel where that flow is unsure.
pub fn extrapolation(x: f32, y: f32, s: f32, forward: Side) -> (f32, f32) {
    match forward.sure {
        true => {
            let s = s.clamp(0.0, MAX_EXTRAPOLATION);
            (x - s * forward.flow.x, y - s * forward.flow.y)
        }
        false => (x, y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    const MOVING: PairMotion = PairMotion {
        moving_share: 0.2,
        mean_pixels: 4.0,
        confident_share: 0.9,
    };
    const STILL: PairMotion = PairMotion {
        moving_share: 0.0,
        mean_pixels: 0.0,
        confident_share: 1.0,
    };
    const CUT: PairMotion = PairMotion {
        moving_share: 0.9,
        mean_pixels: 40.0,
        confident_share: 0.1,
    };

    fn sure(x: f32, y: f32) -> Side {
        Side {
            flow: Vector { x, y },
            sure: true,
        }
    }

    fn unsure() -> Side {
        Side {
            flow: Vector { x: 9.0, y: 9.0 },
            sure: false,
        }
    }

    /// Off unless `interpolate` or `extrapolate` is named, in any case.
    #[test]
    fn the_mode_is_off_unless_named() {
        assert_eq!(mode_from(None), Mode::Off);
        assert_eq!(mode_from(Some("")), Mode::Off);
        assert_eq!(mode_from(Some("1")), Mode::Off);
        assert_eq!(mode_from(Some("on")), Mode::Off);
        assert_eq!(mode_from(Some("interpolate")), Mode::Interpolate);
        assert_eq!(mode_from(Some(" Interpolate ")), Mode::Interpolate);
        assert_eq!(mode_from(Some("EXTRAPOLATE")), Mode::Extrapolate);
    }

    /// Two moving pairs in a row open the gate; a still pair or a cut shuts it.
    #[test]
    fn the_gate_opens_on_motion_alone() {
        let mut g = Gate::default();
        assert!(!g.open(ms(1000)), "nothing seen");
        g.pair(MOVING);
        assert!(!g.open(ms(1000)), "one moving pair");
        g.pair(MOVING);
        assert!(g.open(ms(1000)));
        g.pair(STILL);
        assert!(!g.open(ms(1000)), "a static picture is never generated");
        g.pair(MOVING);
        g.pair(MOVING);
        g.pair(CUT);
        assert!(!g.open(ms(1000)), "a scene cut");
    }

    /// Nothing is generated for KEY_QUIET after a key press, however much the picture moves.
    #[test]
    fn nothing_is_generated_just_after_a_key() {
        let mut g = Gate::default();
        g.pair(MOVING);
        g.pair(MOVING);
        g.key_pressed(ms(1000));
        assert!(!g.open(ms(1000)));
        assert!(!g.open(ms(1299)));
        assert!(g.open(ms(1300)));
    }

    /// The interval moves a quarter of the way to each new one, clamped.
    #[test]
    fn the_interval_follows_the_presents() {
        let mut p = Pacer::default();
        p.frame(ms(0));
        assert_eq!(p.interval(), None);
        p.frame(ms(40));
        assert_eq!(p.interval(), Some(ms(40)));
        p.frame(ms(60));
        assert_eq!(p.interval(), Some(ms(35)));
        p.frame(ms(1060));
        assert_eq!(p.interval(), Some(ms(35) + (MAX_INTERVAL - ms(35)) / 4));
        p.frame(ms(1061));
        assert!(p.interval().unwrap() > MIN_INTERVAL);
    }

    /// Interpolation is a frame behind; extrapolation carries the latest frame on, no further
    /// than MAX_EXTRAPOLATION; a shut gate or Off shows the latest frame.
    #[test]
    fn each_refresh_shows_by_mode() {
        let mut p = Pacer::default();
        p.frame(ms(0));
        p.frame(ms(40));
        let at = |mode, now| p.show(mode, true, ms(now));
        assert_eq!(at(Mode::Interpolate, 40), Show::Previous);
        assert_eq!(at(Mode::Interpolate, 50), Show::Between(0.25));
        assert_eq!(at(Mode::Interpolate, 80), Show::Latest);
        assert_eq!(at(Mode::Extrapolate, 40), Show::Latest);
        assert_eq!(at(Mode::Extrapolate, 60), Show::Beyond(0.5));
        assert_eq!(at(Mode::Extrapolate, 200), Show::Beyond(MAX_EXTRAPOLATION));
        assert_eq!(at(Mode::Off, 50), Show::Latest);
        assert_eq!(p.show(Mode::Interpolate, false, ms(50)), Show::Latest);
        assert_eq!(
            Pacer::default().show(Mode::Interpolate, true, ms(5)),
            Show::Latest
        );
    }

    /// Extrapolation's real frame shows as it arrives, and the gate open, the refresh after it
    /// carries it on, each refresh until a present interval has passed; the gate shut, nothing
    /// follows the latest frame.
    #[test]
    fn extrapolation_follows_each_real_frame() {
        let epoch = MonoTime::from_nanos(1_000_000_000);
        let mut smooth = Smooth::new(Mode::Extrapolate, epoch, ms(8));
        let at = |n: u64| epoch.saturating_add(ms(n));
        assert_eq!(smooth.draw(true, at(0)).show, Show::Latest);
        assert_eq!(smooth.draw(true, at(40)).show, Show::Latest);
        assert_eq!(
            smooth.next_draw(Show::Latest, at(40)),
            None,
            "the gate is shut"
        );
        smooth.measured(MOVING);
        smooth.measured(MOVING);
        assert_eq!(smooth.draw(true, at(80)).show, Show::Latest);
        assert_eq!(smooth.next_draw(Show::Latest, at(80)), Some(at(88)));
        let beyond = smooth.draw(false, at(88));
        assert!(matches!(beyond.show, Show::Beyond(s) if s > 0.0 && s < 1.0));
        assert_eq!(smooth.next_draw(beyond.show, at(88)), Some(at(96)));
        let held = smooth.draw(false, at(130));
        assert_eq!(held.show, Show::Beyond(MAX_EXTRAPOLATION));
        assert_eq!(smooth.next_draw(held.show, at(130)), None);
    }

    /// S10.5: 32 is a pixel, the sign kept.
    #[test]
    fn vectors_are_s10_5() {
        let v: Vector = RawVector { x: 32, y: -48 }.into();
        assert_eq!(v, Vector { x: 1.0, y: -1.5 });
        let v: Vector = RawVector { x: i16::MIN, y: 1 }.into();
        assert_eq!(
            v,
            Vector {
                x: -1024.0,
                y: 1.0 / 32.0
            }
        );
    }

    /// Each vector stands at its cell's centre; between centres, bilinear; past the outer
    /// centres, the edge's.
    #[test]
    fn the_flow_is_bilinear_between_cell_centres() {
        let vectors = [
            RawVector { x: 0, y: 0 },
            RawVector { x: 64, y: 0 },
            RawVector { x: 0, y: 128 },
            RawVector { x: 64, y: 128 },
        ];
        let grid = FlowGrid {
            vectors: &vectors,
            columns: 2,
            rows: 2,
            cell: 4.0,
        };
        assert_eq!(flow_at(&grid, 2.0, 2.0), Vector { x: 0.0, y: 0.0 });
        assert_eq!(flow_at(&grid, 6.0, 2.0), Vector { x: 2.0, y: 0.0 });
        assert_eq!(flow_at(&grid, 4.0, 4.0), Vector { x: 1.0, y: 2.0 });
        assert_eq!(flow_at(&grid, 0.0, 0.0), Vector { x: 0.0, y: 0.0 });
        assert_eq!(flow_at(&grid, 100.0, 100.0), Vector { x: 2.0, y: 4.0 });
        let empty = FlowGrid {
            vectors: &[],
            columns: 0,
            rows: 0,
            cell: 4.0,
        };
        assert_eq!(flow_at(&empty, 1.0, 1.0), Vector::default());
    }

    /// Forward and backward agree when they cancel to within a pixel.
    #[test]
    fn consistency_is_within_a_pixel() {
        let f = Vector { x: 10.0, y: -4.0 };
        assert!(consistent(f, Vector { x: -10.0, y: 4.0 }));
        assert!(consistent(f, Vector { x: -9.5, y: 4.5 }));
        assert!(!consistent(f, Vector { x: -8.0, y: 4.0 }));
    }

    /// A uniform motion of 8 pixels: halfway, each frame is sampled 4 pixels back toward
    /// itself and weighted evenly; at the ends, the real frames.
    #[test]
    fn interpolation_follows_the_motion() {
        let (f, b) = (sure(8.0, 0.0), sure(-8.0, 0.0));
        let half = interpolation(100.0, 50.0, 0.5, f, b);
        assert_eq!(half.previous, (96.0, 50.0));
        assert_eq!(half.latest, (104.0, 50.0));
        assert_eq!(half.previous_weight, 0.5);
        assert_eq!(
            interpolation(100.0, 50.0, 0.0, f, b).previous,
            (100.0, 50.0)
        );
        let end = interpolation(100.0, 50.0, 1.0, f, b);
        assert_eq!((end.latest, end.previous_weight), ((100.0, 50.0), 0.0));
    }

    /// An unsure side drops out; with both unsure, the nearer real frame, unwarped.
    #[test]
    fn unsure_flow_falls_back_to_the_nearer_real_frame() {
        let one = interpolation(10.0, 10.0, 0.3, sure(2.0, 0.0), unsure());
        assert_eq!(one.previous_weight, 1.0);
        let other = interpolation(10.0, 10.0, 0.3, unsure(), sure(-2.0, 0.0));
        assert_eq!(other.previous_weight, 0.0);
        let early = interpolation(10.0, 10.0, 0.3, unsure(), unsure());
        assert_eq!(
            early,
            Blend {
                previous: (10.0, 10.0),
                latest: (10.0, 10.0),
                previous_weight: 1.0
            }
        );
        let late = interpolation(10.0, 10.0, 0.7, unsure(), unsure());
        assert_eq!(late.previous_weight, 0.0);
    }

    /// Extrapolation carries the motion on, at most MAX_EXTRAPOLATION intervals; unsure flow
    /// keeps the latest frame's own pixel.
    #[test]
    fn extrapolation_carries_the_motion_on() {
        let f = sure(8.0, -2.0);
        assert_eq!(extrapolation(100.0, 50.0, 0.5, f), (96.0, 51.0));
        assert_eq!(extrapolation(100.0, 50.0, 3.0, f), (92.0, 52.0));
        assert_eq!(extrapolation(100.0, 50.0, 0.5, unsure()), (100.0, 50.0));
    }

    /// A grid of `columns` by `rows` cells of 4 pixels, every vector `(x, y)` in 1/32 pixel.
    fn uniform(vectors: &[RawVector], columns: usize, rows: usize) -> FlowGrid<'_> {
        FlowGrid {
            vectors,
            columns,
            rows,
            cell: 4.0,
        }
    }

    /// A whole picture moving by (2, 1), its backward flow the opposite: every cell moves and is
    /// sure. A still picture moves nowhere; a backward flow that disagrees is a cut; an empty
    /// grid says nothing.
    #[test]
    fn pair_motion_reads_a_pairs_flow() {
        let n = 8 * 6;
        let forward = vec![RawVector { x: 64, y: 32 }; n];
        let backward = vec![RawVector { x: -64, y: -32 }; n];
        let moved = pair_motion(&uniform(&forward, 8, 6), &uniform(&backward, 8, 6));
        assert_eq!((moved.moving_share, moved.confident_share), (1.0, 1.0));
        assert!((moved.mean_pixels - 5f32.sqrt()).abs() < 1e-5);
        assert!(moved.moves() && !moved.is_cut());
        let still = vec![RawVector::default(); n];
        let at_rest = pair_motion(&uniform(&still, 8, 6), &uniform(&still, 8, 6));
        assert_eq!((at_rest.moving_share, at_rest.mean_pixels), (0.0, 0.0));
        // A small window moving 8 px on a still picture (one cell of 48) moves: the mean is over
        // the moving cells, not the still ones around them.
        let mut window = still.clone();
        window[20] = RawVector { x: 256, y: 0 };
        let mut back = still.clone();
        back[22] = RawVector { x: -256, y: 0 };
        let small = pair_motion(&uniform(&window, 8, 6), &uniform(&back, 8, 6));
        assert!((small.mean_pixels - 8.0).abs() < 1e-5);
        assert!(small.moves());
        assert!(!at_rest.moves());
        let elsewhere = vec![RawVector { x: 64, y: 32 }; n];
        let cut = pair_motion(&uniform(&forward, 8, 6), &uniform(&elsewhere, 8, 6));
        assert!(cut.is_cut());
        assert_eq!(
            pair_motion(&uniform(&[], 0, 0), &uniform(&[], 0, 0)),
            PairMotion::default()
        );
    }

    /// The controller: off where none was asked, the hotkey inert; asked, it shows the latest
    /// frame until two moving pairs open the gate, then frames between, the real frame's own
    /// draw showing the one before; a key press shuts it, and the toggle starts it over.
    #[test]
    fn the_controller_follows_the_gate_and_the_pacer() {
        let epoch = MonoTime::from_nanos(1_000_000_000);
        let refresh = ms(8);
        let mut off = Smooth::new(Mode::Off, epoch, refresh);
        off.toggle();
        assert_eq!(off.mode(), Mode::Off);
        let mut smooth = Smooth::new(Mode::Interpolate, epoch, refresh);
        let moving = PairMotion {
            moving_share: 1.0,
            mean_pixels: 3.0,
            confident_share: 1.0,
        };
        let at = |n: u64| epoch.saturating_add(ms(n));
        assert_eq!(smooth.draw(true, at(0)).show, Show::Latest);
        assert_eq!(
            smooth.draw(true, at(33)).show,
            Show::Latest,
            "the gate is shut"
        );
        smooth.measured(moving);
        smooth.measured(moving);
        assert_eq!(smooth.draw(true, at(66)).show, Show::Previous);
        let between = smooth.draw(false, at(74));
        assert!(matches!(between.show, Show::Between(t) if t > 0.0 && t < 1.0));
        assert_eq!(smooth.next_draw(between.show, at(74)), Some(at(82)));
        assert_eq!(smooth.draw(false, at(100)).show, Show::Latest);
        assert_eq!(smooth.next_draw(Show::Latest, at(100)), None);
        smooth.key_pressed(at(101));
        assert_eq!(
            smooth.draw(true, at(133)).show,
            Show::Latest,
            "a key went down"
        );
        smooth.toggle();
        assert_eq!(smooth.mode(), Mode::Off);
        smooth.toggle();
        assert_eq!(smooth.mode(), Mode::Interpolate);
        assert_eq!(
            smooth.draw(true, at(600)).show,
            Show::Latest,
            "started over"
        );
    }
}
