//! Shares every display interval between drawing and simulating, and keeps the motion on screen
//! even while steps finish at uneven times.

/// Part of the display interval that may be planned; the rest absorbs surprises.
const FILL: f64 = 0.92;
const MIN_HEADROOM: f64 = 0.4;
/// Lag that means a refresh has gone by without a new frame, in display intervals.
const LATE: f64 = 0.85;
/// Frames until a change of headroom has shown its effect.
const REACTION: u32 = 30;
/// Longest time between pictures, in display intervals.
const MAX_INTERVALS: u32 = 4;

/// Decides how much GPU time the simulation gets. All times are in milliseconds.
///
/// Something is presented at every refresh of the display. If the picture takes long to draw, it
/// is renewed only every so many refreshes; that looks far smoother than an irregular frame rate.
pub struct Pacer {
    /// Time between refreshes of the display.
    refresh: f64,
    /// Refreshes per picture.
    intervals: u32,
    since_picture: u32,
    /// Running mean of the GPU time for a frame with a new picture.
    pub picture_ms: f64,
    /// The same for a frame that shows the old picture again.
    repeat_ms: f64,
    /// Shrinks when frames come late, then slowly recovers.
    headroom: f64,
    /// How far frames have fallen behind the display. One by one they start early or late, which
    /// the queue in front of the display evens out, so only the sum tells whether it ran dry.
    lag: f64,
    /// Frames to wait before shrinking the headroom again.
    patience: u32,
    /// Steps the speed limit still allows.
    credit: f64,
    /// Time left over from earlier frames, or overdrawn. Work comes in lumps that rarely fit
    /// exactly, and the frames queued for display absorb the difference.
    balance: f64,
}

impl Pacer {
    pub fn new(refresh: f64) -> Self {
        Self {
            refresh,
            intervals: 1,
            since_picture: 0,
            picture_ms: 2.0,
            repeat_ms: 0.5,
            headroom: 1.0,
            lag: 0.0,
            patience: 0,
            credit: 0.0,
            balance: 0.0,
        }
    }

    pub fn set_refresh(&mut self, refresh: f64) {
        self.refresh = refresh;
    }

    /// Refreshes per picture.
    pub fn intervals(&self) -> u32 {
        self.intervals
    }

    /// Part of the display interval in use at present.
    pub fn headroom(&self) -> f64 {
        self.headroom
    }

    /// Rounds a measured time between frames to whole display intervals, because the moment a
    /// frame starts on the CPU says less about when it will be seen than the display's clock.
    pub fn snap(&self, elapsed: f64) -> f64 {
        let whole = (elapsed / self.refresh).round().max(1.0) * self.refresh;
        if (elapsed - whole).abs() < 0.35 * self.refresh { whole } else { elapsed }
    }

    /// Starts a frame. Returns true if it is time for a new picture.
    pub fn picture_due(&mut self) -> bool {
        self.since_picture += 1;
        let due = self.since_picture >= self.intervals;
        if due {
            self.since_picture = 0;
        }
        due
    }

    /// Notes that a frame, with or without a new picture, took `ms` to draw.
    pub fn drew(&mut self, picture: bool, ms: f64) {
        let mean = if picture { &mut self.picture_ms } else { &mut self.repeat_ms };
        *mean += 0.1 * (ms - *mean);
    }

    /// Picks the picture rate that leaves the simulation at least `share` times as much time as
    /// the pictures take.
    fn choose_rate(&mut self, share: f64) {
        let enough = |k: u32, share: f64| {
            let time = f64::from(k) * self.refresh * FILL * self.headroom;
            time - self.picture_ms - f64::from(k - 1) * self.repeat_ms >= share * self.picture_ms
        };
        let wanted = (1..MAX_INTERVALS).find(|&k| enough(k, share)).unwrap_or(MAX_INTERVALS);
        if wanted > self.intervals || enough(wanted, share + 0.3) {
            self.intervals = wanted;
        }
    }

    /// Announces that the next frames may come late for reasons other than the simulation.
    pub fn excuse(&mut self) {
        self.patience = REACTION;
    }

    /// For frames that leave the simulation alone.
    pub fn rest(&mut self) {
        self.balance = 0.0;
        self.lag = 0.0;
        self.choose_rate(0.0);
    }

    /// GPU time to give to the simulation in a frame that came `elapsed` after the previous one.
    /// Zero if there is none to spare, or if `max_rate` steps per second have been reached.
    pub fn budget(&mut self, elapsed: f64, picture: bool, step_cost: f64, max_rate: f64) -> f64 {
        self.lag = (self.lag + elapsed - self.refresh).max(0.0);
        self.patience = self.patience.saturating_sub(1);
        if self.lag > LATE * self.refresh {
            // Much longer gaps mean that the window was hidden, not that the GPU was busy.
            if self.lag < 10.0 * self.refresh && self.patience == 0 {
                self.headroom = (self.headroom * 0.9).max(MIN_HEADROOM);
                self.patience = REACTION;
            }
            self.lag = 0.0;
            self.balance = 0.0;
        } else {
            self.headroom = (self.headroom * 1.0005).min(1.0);
        }
        self.choose_rate(1.0);

        let drawing = if picture { self.picture_ms } else { self.repeat_ms };
        let limits = (-self.refresh * f64::from(MAX_INTERVALS), 0.3 * self.refresh);
        self.balance = self.balance.clamp(limits.0, limits.1);
        self.balance += self.refresh * FILL * self.headroom - drawing;
        // Allow for a little bunching of steps, but do not catch up after a pause.
        let allowance = max_rate * elapsed * 1e-3;
        self.credit = (self.credit + allowance).min(allowance.max(1.0) * 1.5);
        self.balance.min(self.credit * step_cost).max(0.0)
    }

    /// Settles what the simulation actually used.
    pub fn spent(&mut self, ms: f64, step_cost: f64) {
        self.credit -= ms / step_cost;
        self.balance -= ms;
    }
}

/// How far, in steps, the display runs ahead of the simulation's progress. Steps never complete
/// exactly on time, and this leaves room on both sides of the interval that can be shown.
const LEAD: f64 = 0.25;

/// The moment on display, counted in steps.
///
/// Steps complete in bursts or spread over several frames. This clock runs at their average rate
/// instead, steering gently towards the simulation's own progress.
pub struct DisplayClock {
    pub shown: f64,
    /// Average progress in steps per second.
    pub rate: f64,
    last: f64,
}

impl DisplayClock {
    pub fn new() -> Self {
        Self { shown: 0.0, rate: 0.0, last: 0.0 }
    }

    /// Moves on by `dt` seconds. `progress` is where the simulation stands and `steps` how many
    /// steps it completed. The last of them can be shown, plus a short way into the next.
    pub fn tick(&mut self, dt: f64, progress: f64, steps: u64) {
        let rate = (progress - self.last) / dt;
        self.last = progress;
        self.rate += (rate - self.rate) * (1.0 - (-dt / 0.6).exp());
        let steer = (progress + LEAD - self.shown) * (1.0 - (-dt / 0.5).exp());
        let ahead = (self.rate * dt + steer).max(0.0);
        let steps = steps as f64;
        self.shown = (self.shown + ahead).clamp(steps - 1.0, steps + 2.0 * LEAD);
    }

    /// Glides to the newest state, for when nothing moves.
    pub fn settle(&mut self, dt: f64, steps: u64) {
        let newest = steps as f64;
        self.shown += (newest - self.shown) * (1.0 - (-dt / 0.1).exp());
        self.shown = self.shown.max(newest - 1.0);
        self.rate = 0.0;
        self.last = newest - 1.0;
    }
}

impl Default for DisplayClock {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REFRESH: f64 = 1000.0 / 60.0;

    /// Runs `frames` frames on a simulated GPU whose work comes in lumps of `lump`. Returns the
    /// simulation's time per frame and the number of pictures.
    fn play(pacer: &mut Pacer, frames: u32, picture: f64, lump: f64, rate: f64) -> (f64, u32) {
        let (mut total, mut pictures) = (0.0, 0);
        for _ in 0..frames {
            let fresh = pacer.picture_due();
            pictures += u32::from(fresh);
            pacer.drew(fresh, if fresh { picture } else { 0.5 });
            let budget = pacer.budget(REFRESH, fresh, 40.0, rate);
            if budget > 0.0 {
                let used = (budget / lump).floor().max(1.0) * lump;
                pacer.spent(used, 40.0);
                total += used;
            }
        }
        (total / f64::from(frames), pictures)
    }

    #[test]
    fn simulation_gets_what_drawing_leaves() {
        for lump in [0.01, 3.0, 7.0, 25.0] {
            let mut pacer = Pacer::new(REFRESH);
            play(&mut pacer, 100, 3.0, lump, 1e9);
            let (mean, pictures) = play(&mut pacer, 600, 3.0, lump, 1e9);
            let expected = REFRESH * FILL - 3.0;
            assert_eq!(pictures, 600);
            assert!((mean / expected - 1.0).abs() < 0.02, "{mean} rather than {expected}");
        }
    }

    #[test]
    fn expensive_pictures_come_at_a_regular_lower_rate() {
        let mut pacer = Pacer::new(REFRESH);
        play(&mut pacer, 100, 10.0, 4.0, 1e9);
        let (mean, pictures) = play(&mut pacer, 600, 10.0, 4.0, 1e9);
        let expected = REFRESH * FILL - (10.0 + 0.5) / 2.0;
        assert_eq!(pictures, 300);
        assert!((mean / expected - 1.0).abs() < 0.02, "{mean} rather than {expected}");
        // With the simulation at rest there is time to draw every frame.
        pacer.rest();
        assert_eq!(pacer.intervals(), 1);
    }

    #[test]
    fn late_frames_shrink_the_budget_for_a_while() {
        let mut pacer = Pacer::new(REFRESH);
        play(&mut pacer, 100, 3.0, 0.1, 1e9);
        let before = play(&mut pacer, 60, 3.0, 0.1, 1e9).0;
        pacer.budget(2.0 * REFRESH, true, 40.0, 1e9);
        assert!(play(&mut pacer, 60, 3.0, 0.1, 1e9).0 < 0.95 * before);
        play(&mut pacer, 500, 3.0, 0.1, 1e9);
        assert!(play(&mut pacer, 60, 3.0, 0.1, 1e9).0 > 0.99 * before);
        // Saving a picture, for example, says nothing about the simulation.
        pacer.excuse();
        pacer.budget(4.0 * REFRESH, true, 40.0, 1e9);
        assert!(play(&mut pacer, 60, 3.0, 0.1, 1e9).0 > 0.99 * before);
    }

    #[test]
    fn uneven_starts_do_not_count_as_late() {
        let mut pacer = Pacer::new(REFRESH);
        for elapsed in [28.0, 7.0, 21.0, 10.0, 22.0, 12.0].repeat(20) {
            pacer.budget(elapsed, true, 40.0, 1e9);
        }
        assert_eq!(pacer.headroom, 1.0);
        // But being a little too slow all the time does.
        for _ in 0..20 {
            pacer.budget(18.0, true, 40.0, 1e9);
        }
        assert!(pacer.headroom < 0.95);
    }

    #[test]
    fn speed_limit_holds_on_average() {
        let mut pacer = Pacer::new(REFRESH);
        // Ten steps of 40 ms per second is a fraction of what the GPU could do.
        let (mean, _) = play(&mut pacer, 1200, 3.0, 5.0, 10.0);
        let steps_per_second = mean / 40.0 / REFRESH * 1e3;
        assert!((steps_per_second / 10.0 - 1.0).abs() < 0.03, "{steps_per_second}");
    }

    #[test]
    fn display_advances_evenly_while_steps_come_in_lumps() {
        // Two steps take seven frames, advancing unevenly. Progress in twentieths of a step.
        let mut clock = DisplayClock::new();
        let dt = REFRESH * 1e-3;
        let lumps = [2, 10, 4, 4, 11, 5, 4];
        let mut progress = 0;
        let mut moves = Vec::new();
        for frame in 0..600 {
            progress += lumps[frame % 7];
            let before = clock.shown;
            clock.tick(dt, progress as f64 / 20.0, progress / 20 + 1);
            assert!(clock.shown >= before, "never runs backwards");
            moves.push(clock.shown - before);
        }
        let mean = 2.0 / 7.0;
        for m in &moves[300..] {
            assert!((m - mean).abs() < 0.05 * mean, "moved by {m} rather than {mean}");
        }
    }
}
