//! Time-varying rates: inhomogeneous Poisson arrivals and bounded trend/cycle patterns.

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::rng::Rng;
use crate::time::{DAYS_PER_YEAR, Span, Ts};

pub const THINNING_WINDOW_DAYS: f64 = 30.0;
pub const CYCLE_PERIODS_DAYS: [f64; 4] = [7.0, 30.4375, 91.3125, DAYS_PER_YEAR];

/// Next arrival after `now` of a Poisson process with per-day `rate`, by windowed thinning.
///
/// `bound(t0, t1)` must upper-bound `rate` on `[t0, t1]`. Only randomness drawn here is consumed,
/// and windows are anchored at `now`, so the result never depends on any simulation horizon.
pub fn next_arrival(rng: &mut Rng, now: Ts, rate: impl Fn(Ts) -> f64, bound: impl Fn(Ts, Ts) -> f64) -> Ts {
    let window = Span::days(THINNING_WINDOW_DAYS);
    let mut t = now;
    loop {
        let window_end = t + window;
        let lam = bound(t, window_end);
        if lam <= 0.0 {
            t = window_end;
            continue;
        }
        let candidate = t.plus_days(rng.exponential(1.0 / lam));
        if candidate > window_end {
            t = window_end;
            continue;
        }
        t = candidate;
        if rng.random() * lam <= rate(t) {
            return t;
        }
    }
}

/// Bounded trend + cycle in elapsed calendar time (cf. `PluRel`'s exogenous temporal inputs).
///
/// `value(d) = clip(trend_scale * (d / year) ^ trend_exponent, ±trend_cap)
///            + cycle_scale * sin(2π d / cycle_period_days + cycle_phase)`
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TemporalPattern {
    pub trend_scale: f64,
    pub trend_exponent: f64,
    pub trend_cap: f64,
    pub cycle_scale: f64,
    pub cycle_period_days: f64,
    pub cycle_phase: f64,
}

impl TemporalPattern {
    #[must_use]
    pub fn value(&self, days: f64) -> f64 {
        let raw = self.trend_scale * (days.max(0.0) / DAYS_PER_YEAR).powf(self.trend_exponent);
        let trend = raw.clamp(-self.trend_cap, self.trend_cap);
        trend + self.cycle_scale * (TAU * days / self.cycle_period_days + self.cycle_phase).sin()
    }

    #[must_use]
    pub fn upper(&self) -> f64 {
        self.trend_cap + self.cycle_scale.abs()
    }
}

/// Constant, sub-linear, linear, or super-linear trends with one dominant cycle.
pub fn sample_pattern(rng: &mut Rng, strength: f64) -> TemporalPattern {
    TemporalPattern {
        trend_scale: rng.normal(0.0, 0.5 * strength),
        trend_exponent: *rng.pick(&[0.5, 1.0, 1.0, 2.0]),
        trend_cap: rng.uniform(0.2, 1.0) * strength,
        cycle_scale: rng.uniform(0.0, 0.5) * strength,
        cycle_period_days: *rng.pick(&CYCLE_PERIODS_DAYS),
        cycle_phase: rng.uniform(0.0, TAU),
    }
}
