//! Typed readouts: map a standardized causal-node value to an observable cell value.
//!
//! Readouts are monotone in the node value (categories are ordinal bins, lowest first), so the
//! sign of a causal edge carries over to the observable column. Value ranges (e.g. chosen when
//! naming a column `age`) only rescale a readout; they never change the causal structure.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::rng::Rng;
use crate::store::schema::{ColumnType, Value};

pub const CATEGORY_LABELS: [&str; 26] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U",
    "V", "W", "X", "Y", "Z",
];
const Z90: f64 = 1.6449;

#[must_use]
pub fn category_label(index: usize) -> String {
    CATEGORY_LABELS.get(index).map_or_else(|| format!("cat_{}", index + 1), |&s| s.to_owned())
}

#[must_use]
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[must_use]
pub fn logit(p: f64) -> f64 {
    (p / (1.0 - p)).ln()
}

/// Round half away from zero to `digits` decimals.
#[must_use]
pub fn round_to(x: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (x * scale).round() / scale
}

/// Empirical quantile with linear interpolation (numpy's default) of an unsorted sample.
#[must_use]
pub fn quantile(samples: &[f64], q: f64) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let position = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let low = position.floor() as usize;
    let high = (low + 1).min(sorted.len() - 1);
    let frac = position - low as f64;
    sorted[low] + frac * (sorted[high] - sorted[low])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FeatureKind {
    Numeric,
    Amount,
    Count,
    Category,
    Flag,
}

impl FeatureKind {
    pub const ALL: [FeatureKind; 5] = [
        FeatureKind::Numeric,
        FeatureKind::Amount,
        FeatureKind::Count,
        FeatureKind::Category,
        FeatureKind::Flag,
    ];

    #[must_use]
    pub fn dtype(self) -> ColumnType {
        match self {
            FeatureKind::Numeric | FeatureKind::Amount => ColumnType::Float,
            FeatureKind::Count => ColumnType::Int,
            FeatureKind::Category => ColumnType::String,
            FeatureKind::Flag => ColumnType::Bool,
        }
    }

    #[must_use]
    pub fn prefix(self) -> &'static str {
        match self {
            FeatureKind::Numeric => "num",
            FeatureKind::Amount => "amt",
            FeatureKind::Count => "cnt",
            FeatureKind::Category => "cat",
            FeatureKind::Flag => "flag",
        }
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            FeatureKind::Numeric => "numeric",
            FeatureKind::Amount => "amount",
            FeatureKind::Count => "count",
            FeatureKind::Category => "category",
            FeatureKind::Flag => "flag",
        }
    }

    #[must_use]
    pub fn has_range(self) -> bool {
        matches!(self, FeatureKind::Numeric | FeatureKind::Amount | FeatureKind::Count)
    }
}

impl fmt::Display for FeatureKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `numeric = offset + scale*s`; `amount = exp(offset + scale*s)`;
/// `count ~ Poisson(exp(offset + scale*s))`; `flag = s > threshold`; `category = bin(s, cuts)`.
///
/// `frequencies` (categories) and `true_rate` (flags) are targets; [`Readout::calibrated`] turns
/// them into `cuts` / `threshold` using empirical quantiles of the node's calibration samples.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Readout {
    pub kind: FeatureKind,
    pub offset: f64,
    pub scale: f64,
    pub digits: i32,
    pub frequencies: Vec<f64>,
    pub true_rate: f64,
    pub cuts: Vec<f64>,
    pub threshold: f64,
}

impl Readout {
    #[must_use]
    pub fn new(kind: FeatureKind) -> Self {
        Readout {
            kind,
            offset: 0.0,
            scale: 1.0,
            digits: 3,
            frequencies: Vec::new(),
            true_rate: 0.5,
            cuts: Vec::new(),
            threshold: 0.0,
        }
    }

    #[must_use]
    pub fn category_index(&self, s: f64) -> usize {
        self.cuts.iter().filter(|c| s > **c).count()
    }

    pub fn value(&self, rng: &mut Rng, s: f64) -> Value {
        let linear = self.offset + self.scale * s;
        match self.kind {
            FeatureKind::Numeric => Value::Float(round_to(linear, self.digits)),
            FeatureKind::Amount => Value::Float(round_to(linear.min(30.0).exp(), self.digits)),
            FeatureKind::Count => Value::Int(rng.poisson(linear.min(12.0).exp()) as i64),
            FeatureKind::Flag => Value::Bool(s > self.threshold),
            FeatureKind::Category => Value::Str(category_label(self.category_index(s))),
        }
    }

    #[must_use]
    pub fn calibrated(&self, samples: &[f64]) -> Readout {
        match self.kind {
            FeatureKind::Category => {
                if self.frequencies.len() < 2 {
                    return self.clone();
                }
                let mut cumulative = 0.0;
                let cuts = self.frequencies[..self.frequencies.len() - 1]
                    .iter()
                    .map(|f| {
                        cumulative += f;
                        quantile(samples, cumulative)
                    })
                    .collect();
                Readout { cuts, ..self.clone() }
            }
            FeatureKind::Flag => {
                Readout { threshold: quantile(samples, 1.0 - self.true_rate), ..self.clone() }
            }
            _ => self.clone(),
        }
    }

    /// Rescale so the node's central 90% maps onto `[low, high]` (log scale if positive).
    #[must_use]
    pub fn with_range(&self, low: f64, high: f64) -> Readout {
        if self.kind == FeatureKind::Numeric {
            let span = high - low;
            let digits = if span >= 1000.0 {
                0
            } else if span >= 50.0 {
                1
            } else if span >= 2.0 {
                2
            } else {
                4
            };
            return Readout {
                offset: f64::midpoint(low, high),
                scale: span / (2.0 * Z90),
                digits,
                ..self.clone()
            };
        }
        let floor = if self.kind == FeatureKind::Amount { 0.01 } else { 0.05 };
        let (lo, hi) = (low.max(floor).ln(), high.max(2.0 * floor).ln());
        Readout { offset: f64::midpoint(lo, hi), scale: (hi - lo).max(0.05) / (2.0 * Z90), ..self.clone() }
    }

    /// Apply naming-chosen rescaling (`range` for numeric/amount/count, `true_rate` for flag).
    pub fn apply_naming(&mut self, range: Option<(f64, f64)>, true_rate: Option<f64>) {
        if let Some((low, high)) = range
            && self.kind.has_range()
        {
            *self = self.with_range(low, high);
        }
        if let Some(rate) = true_rate
            && self.kind == FeatureKind::Flag
        {
            self.true_rate = rate;
        }
    }
}

/// Sample a readout with configurable Dirichlet concentration (`category_alpha < 1.0` produces
/// Zipf-like skewed categories) and optional bimodal flag rates (`skewed_flags = true` draws
/// `Beta(0.4, 0.4)` clamped to `[0.02, 0.98]`, matching sparse production boolean columns).
pub fn sample_readout(
    rng: &mut Rng,
    kind: FeatureKind,
    n_categories: usize,
    category_alpha: f64,
    skewed_flags: bool,
) -> Readout {
    let base = Readout::new(kind);
    match kind {
        FeatureKind::Numeric => {
            Readout { offset: rng.normal(0.0, 10.0), scale: rng.standard_normal().exp(), ..base }
        }
        FeatureKind::Amount => {
            Readout { offset: rng.uniform(1.0, 5.0), scale: rng.uniform(0.3, 1.2), digits: 2, ..base }
        }
        FeatureKind::Count => {
            Readout { offset: rng.uniform(0.0, 2.5), scale: rng.uniform(0.3, 1.0), digits: 0, ..base }
        }
        FeatureKind::Flag => {
            let true_rate =
                if skewed_flags { rng.dirichlet(0.4, 2)[0].clamp(0.02, 0.98) } else { rng.uniform(0.1, 0.9) };
            Readout { true_rate, ..base }
        }
        FeatureKind::Category => {
            Readout { frequencies: rng.dirichlet(category_alpha.max(0.05), n_categories.max(2)), ..base }
        }
    }
}
