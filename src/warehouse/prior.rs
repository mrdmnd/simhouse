//! Structural prior for synthetic analytical data warehouses.
//!
//! Parameterizes table count, warehouse table roles (`lookup`, `entity`, `bridge`, `activity`,
//! `event_stream`, `snapshot`, `staging`), per-role table widths, column type mix, foreign-key
//! shapes, graph topology, noise/missingness, SCD behavior, and block-structured linking.

use serde::{Deserialize, Serialize};

use crate::causal::readout::FeatureKind;
use crate::causal::scm::Activation;
use crate::rng::Rng;
use crate::warehouse::graphs::GraphPrior;

/// Relative weights over the seven warehouse table roles.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RoleWeights {
    pub lookup: f64,
    pub entity: f64,
    pub bridge: f64,
    pub activity: f64,
    pub event_stream: f64,
    pub snapshot: f64,
    pub staging: f64,
}

impl Default for RoleWeights {
    fn default() -> Self {
        RoleWeights {
            lookup: 0.08,
            entity: 0.22,
            bridge: 0.06,
            activity: 0.24,
            event_stream: 0.18,
            snapshot: 0.08,
            staging: 0.14,
        }
    }
}

/// Log-normal total column count distribution for one table role, clamped to `[min_cols, max_cols]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WidthPrior {
    pub log_mean: f64,
    pub log_std: f64,
    pub min_cols: usize,
    pub max_cols: usize,
}

impl WidthPrior {
    pub fn sample(&self, rng: &mut Rng) -> usize {
        let raw = rng.normal(self.log_mean, self.log_std).exp().round();
        let count = if raw.is_finite() && raw > 0.0 { raw as usize } else { self.min_cols };
        count.clamp(self.min_cols, self.max_cols)
    }
}

/// Per-role table width (total column count) distributions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WidthByRole {
    pub lookup: WidthPrior,
    pub entity: WidthPrior,
    pub bridge: WidthPrior,
    pub activity: WidthPrior,
    pub event_stream: WidthPrior,
    pub snapshot: WidthPrior,
    pub staging: WidthPrior,
}

impl Default for WidthByRole {
    fn default() -> Self {
        WidthByRole {
            lookup: WidthPrior { log_mean: 2.0, log_std: 0.45, min_cols: 4, max_cols: 20 },
            entity: WidthPrior { log_mean: 2.75, log_std: 0.65, min_cols: 6, max_cols: 65 },
            bridge: WidthPrior { log_mean: 1.85, log_std: 0.50, min_cols: 4, max_cols: 20 },
            activity: WidthPrior { log_mean: 2.70, log_std: 0.55, min_cols: 7, max_cols: 60 },
            event_stream: WidthPrior { log_mean: 2.80, log_std: 0.70, min_cols: 6, max_cols: 70 },
            snapshot: WidthPrior { log_mean: 2.35, log_std: 0.55, min_cols: 5, max_cols: 40 },
            staging: WidthPrior { log_mean: 2.30, log_std: 0.75, min_cols: 4, max_cols: 50 },
        }
    }
}

/// Share of non-key column kinds (used for both causal features and noise columns).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColumnTypeMix {
    pub numeric: f64,
    pub amount: f64,
    pub count: f64,
    pub category: f64,
    pub code: f64,
    pub flag: f64,
    pub timestamp: f64,
}

impl ColumnTypeMix {
    /// Weights aligned with [`FeatureKind::ALL`] (excluding `code` & `timestamp`).
    #[must_use]
    pub fn causal_feature_weights(&self) -> [f64; 5] {
        [self.numeric, self.amount, self.count, self.category, self.flag]
    }

    /// Weights aligned with `[Numeric, Amount, Count, Category, Code, Flag, Timestamp]`.
    #[must_use]
    pub fn noise_column_weights(&self) -> [f64; 7] {
        [self.numeric, self.amount, self.count, self.category, self.code, self.flag, self.timestamp]
    }
}

impl Default for ColumnTypeMix {
    fn default() -> Self {
        ColumnTypeMix {
            numeric: 0.08,
            amount: 0.08,
            count: 0.12,
            category: 0.36,
            code: 0.16,
            flag: 0.08,
            timestamp: 0.12,
        }
    }
}

/// Foreign-key shape parameters: fan-in, nullable FKs, parallel FKs, self-referential FKs, and 1:1 links.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FkShapePrior {
    pub max_parents: usize,
    pub nullable_fk_prob: f64,
    pub fk_null_rate_range: (f64, f64),
    pub parallel_fk_prob: f64,
    pub self_fk_prob: f64,
    pub self_fk_null_rate_range: (f64, f64),
    pub one_to_one_prob: f64,
}

impl Default for FkShapePrior {
    fn default() -> Self {
        FkShapePrior {
            max_parents: 4,
            nullable_fk_prob: 0.35,
            fk_null_rate_range: (0.05, 0.45),
            parallel_fk_prob: 0.12,
            self_fk_prob: 0.12,
            self_fk_null_rate_range: (0.25, 0.70),
            one_to_one_prob: 0.08,
        }
    }
}

/// Column noise, missingness, and cardinality parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColumnNoisePrior {
    pub feature_null_prob: f64,
    pub feature_null_rate_range: (f64, f64),
    pub noise_null_prob: f64,
    pub noise_null_rate_range: (f64, f64),
    pub category_dirichlet_alpha: f64,
    pub skewed_flags: bool,
    pub code_cardinality_range: (usize, usize),
    pub aux_timestamp_offset_days: (f64, f64),
}

impl Default for ColumnNoisePrior {
    fn default() -> Self {
        ColumnNoisePrior {
            feature_null_prob: 0.20,
            feature_null_rate_range: (0.02, 0.25),
            noise_null_prob: 0.55,
            noise_null_rate_range: (0.05, 0.65),
            category_dirichlet_alpha: 0.55,
            skewed_flags: true,
            code_cardinality_range: (25, 500),
            aux_timestamp_offset_days: (0.5, 30.0),
        }
    }
}

/// Table lifecycle and snapshot cadence parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LifecyclePrior {
    pub bridge_status_prob: f64,
    pub snapshot_cadence_days: Vec<f64>,
    pub snapshot_sample_frac: f64,
}

impl Default for LifecyclePrior {
    fn default() -> Self {
        LifecyclePrior {
            bridge_status_prob: 0.35,
            snapshot_cadence_days: vec![7.0, 14.0, 30.0],
            snapshot_sample_frac: 0.5,
        }
    }
}

/// Complete structural prior over synthetic analytical warehouse worlds. Ranges are inclusive.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldPrior {
    pub n_tables: (usize, usize),
    pub graph_priors: Vec<GraphPrior>,
    pub graph_weights: Vec<(GraphPrior, f64)>,
    pub features_per_table: (usize, usize),
    pub hidden_per_table: (usize, usize),
    pub feature_kinds: Vec<FeatureKind>,
    pub categories: (usize, usize),
    pub max_inputs: usize,
    pub activations: Vec<Activation>,
    pub lookup_initial_rows: (usize, usize),
    pub entity_initial_rows: (usize, usize),
    pub staging_initial_rows: (usize, usize),
    pub entity_rows_per_day: (f64, f64),
    pub activity_rows_per_day: (f64, f64),
    pub bridge_rows_per_day: (f64, f64),
    pub event_stream_rows_per_day: (f64, f64),
    pub staging_rows_per_day: (f64, f64),
    pub top_blocks: (usize, usize),
    pub sub_blocks: (usize, usize),
    pub stay_top: (f64, f64),
    pub stay_sub: (f64, f64),
    pub propensity_power: (f64, f64),
    pub elasticity: (f64, f64),
    pub entity_status_prob: f64,
    pub entity_level_prob: f64,
    pub entity_scd2_prob: f64,
    pub entity_scd1_prob: f64,
    pub activity_lifecycle_prob: f64,
    pub calibration_samples: usize,
    pub role_weights: RoleWeights,
    pub width_by_role: WidthByRole,
    pub column_type_mix: ColumnTypeMix,
    pub fk_shapes: FkShapePrior,
    pub noise: ColumnNoisePrior,
    pub lifecycle: LifecyclePrior,
}

impl Default for WorldPrior {
    fn default() -> Self {
        WorldPrior {
            n_tables: (5, 12),
            graph_priors: GraphPrior::ALL.to_vec(),
            graph_weights: vec![
                (GraphPrior::StarSnowflake, 0.45),
                (GraphPrior::BarabasiAlbert, 0.25),
                (GraphPrior::RandomTree, 0.12),
                (GraphPrior::WattsStrogatz, 0.10),
                (GraphPrior::ReverseRandomTree, 0.08),
            ],
            features_per_table: (2, 5),
            hidden_per_table: (1, 3),
            feature_kinds: FeatureKind::ALL.to_vec(),
            categories: (2, 12),
            max_inputs: 3,
            activations: Activation::ALL.to_vec(),
            lookup_initial_rows: (6, 35),
            entity_initial_rows: (15, 100),
            staging_initial_rows: (10, 60),
            entity_rows_per_day: (0.1, 1.5),
            activity_rows_per_day: (2.0, 20.0),
            bridge_rows_per_day: (0.5, 6.0),
            event_stream_rows_per_day: (5.0, 40.0),
            staging_rows_per_day: (0.1, 2.0),
            top_blocks: (1, 6),
            sub_blocks: (1, 4),
            stay_top: (0.2, 0.95),
            stay_sub: (0.1, 0.9),
            propensity_power: (0.0, 2.0),
            elasticity: (0.0, 2.5),
            entity_status_prob: 0.8,
            entity_level_prob: 0.6,
            entity_scd2_prob: 0.45,
            entity_scd1_prob: 0.55,
            activity_lifecycle_prob: 0.7,
            calibration_samples: 2000,
            role_weights: RoleWeights::default(),
            width_by_role: WidthByRole::default(),
            column_type_mix: ColumnTypeMix::default(),
            fk_shapes: FkShapePrior::default(),
            noise: ColumnNoisePrior::default(),
            lifecycle: LifecyclePrior::default(),
        }
    }
}
