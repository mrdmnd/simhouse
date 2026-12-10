//! Explicit structural causal models (SCMs) for random tables.
//!
//! Each table owns a small DAG of scalar nodes: hidden factors, observable columns, the initial
//! `level`, and *behavior* nodes that drive dynamics (link attractiveness, deactivation hazard,
//! level drift, failure risk). A node's inputs are earlier nodes of the same row, nodes of the
//! rows its foreign keys reference, and calendar-time patterns:
//!
//! ```text
//! value = standardize(activation(bias + sum_i weight_i * input_i) + noise * N(0, 1))
//! ```
//!
//! Activations are monotone non-decreasing, so the sign of an edge weight is the direction of a
//! direct effect (holding the node's other inputs fixed). That makes the graph nameable and
//! checkable: "`customer.income` increases `order.amount`" is a statement about one signed edge.
//!
//! Every node is standardized with a mean/std fitted on calibration samples drawn through the
//! whole schema, so values stay on a unit scale however deep the schema is.

use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::rng::Rng;

pub const SELF: &str = "self";
pub const TIME: &str = "time";
pub const WORLD: &str = "world";

/// Shared world-level macro latent factors that multiple tables' SCMs can subscribe to.
pub const WORLD_FACTORS: [&str; 3] = ["macro_demand", "price_sensitivity", "risk_pressure"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    Linear,
    Relu,
    LeakyRelu,
    Elu,
    Softsign,
    Tanh,
}

impl Activation {
    pub const ALL: [Activation; 6] = [
        Activation::Linear,
        Activation::Relu,
        Activation::LeakyRelu,
        Activation::Elu,
        Activation::Softsign,
        Activation::Tanh,
    ];

    #[must_use]
    pub fn apply(self, x: f64) -> f64 {
        match self {
            Activation::Linear => x,
            Activation::Relu => x.max(0.0),
            Activation::LeakyRelu => {
                if x > 0.0 {
                    x
                } else {
                    0.1 * x
                }
            }
            Activation::Elu => {
                if x > 0.0 {
                    x
                } else {
                    x.exp_m1()
                }
            }
            Activation::Softsign => x / (1.0 + x.abs()),
            Activation::Tanh => x.tanh(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NodeRole {
    Hidden,
    Feature,
    Level,
    Behavior,
}

/// An input to a node: `scope` is `self`, `time`, or the name of a referenced parent table.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Source {
    pub scope: String,
    pub node: String,
}

impl Source {
    #[must_use]
    pub fn new(scope: impl Into<String>, node: impl Into<String>) -> Self {
        Source { scope: scope.into(), node: node.into() }
    }

    #[must_use]
    pub fn key(&self) -> String {
        format!("{}.{}", self.scope, self.node)
    }
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.scope, self.node)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CausalEdge {
    #[serde(flatten)]
    pub source: Source,
    pub weight: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CausalNode {
    pub name: String,
    pub role: NodeRole,
    pub inputs: Vec<CausalEdge>,
    pub bias: f64,
    pub noise: f64,
    pub activation: Activation,
    #[serde(default)]
    pub mean: f64,
    #[serde(default = "one")]
    pub std: f64,
}

fn one() -> f64 {
    1.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TableScm {
    pub nodes: Vec<CausalNode>,
}

impl TableScm {
    #[must_use]
    pub fn node(&self, name: &str) -> Option<&CausalNode> {
        self.nodes.iter().find(|n| n.name == name)
    }

    #[must_use]
    pub fn index(&self, name: &str) -> Option<usize> {
        self.nodes.iter().position(|n| n.name == name)
    }

    /// One row: standardized values of every node (aligned with `nodes`), given external inputs.
    pub fn evaluate(&self, rng: &mut Rng, external: impl Fn(&Source) -> f64) -> Vec<f64> {
        self.evaluate_with(rng, external, |_, _, _| 0.0, |_, _, _| 0.0)
    }

    /// Evaluate one row with optional pre-activation input adjustment (`edge_delta`) and
    /// post-standardization z-score adjustment (`node_delta`), used by narrative interventions.
    pub fn evaluate_with(
        &self,
        rng: &mut Rng,
        external: impl Fn(&Source) -> f64,
        mut edge_delta: impl FnMut(usize, &CausalNode, &[f64]) -> f64,
        mut node_delta: impl FnMut(usize, &CausalNode, &[f64]) -> f64,
    ) -> Vec<f64> {
        let mut values: Vec<f64> = Vec::with_capacity(self.nodes.len());
        for (node_idx, node) in self.nodes.iter().enumerate() {
            let mut total = node.bias;
            for edge in &node.inputs {
                let input = if edge.source.scope == SELF {
                    values[self.index(&edge.source.node).expect("self input precedes its node")]
                } else {
                    external(&edge.source)
                };
                total += edge.weight * input;
            }
            total += edge_delta(node_idx, node, &values);
            let raw = node.activation.apply(total) + node.noise * rng.standard_normal();
            let mut z = (raw - node.mean) / node.std;
            z += node_delta(node_idx, node, &values);
            values.push(z);
        }
        values
    }

    /// Fit each node's standardization on `n` samples; return the fitted SCM and the samples
    /// (aligned with `nodes`). `external` maps source keys (`scope.node`) to `n` input samples.
    pub fn calibrate(
        &self,
        rng: &mut Rng,
        external: &HashMap<String, Vec<f64>>,
        n: usize,
    ) -> (TableScm, Vec<Vec<f64>>) {
        let mut values: Vec<Vec<f64>> = Vec::with_capacity(self.nodes.len());
        let mut fitted = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let inputs: Vec<(&[f64], f64)> = node
                .inputs
                .iter()
                .map(|edge| {
                    let samples = if edge.source.scope == SELF {
                        &values[self.index(&edge.source.node).expect("self input precedes node")]
                    } else {
                        &external[&edge.source.key()]
                    };
                    (samples.as_slice(), edge.weight)
                })
                .collect();
            let raw: Vec<f64> = (0..n)
                .map(|i| {
                    let total = node.bias + inputs.iter().map(|(s, w)| w * s[i]).sum::<f64>();
                    node.activation.apply(total) + node.noise * rng.standard_normal()
                })
                .collect();
            let mean = raw.iter().sum::<f64>() / n as f64;
            let var = raw.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
            let std = var.sqrt().max(1e-6);
            values.push(raw.iter().map(|x| (x - mean) / std).collect());
            fitted.push(CausalNode { mean, std, ..node.clone() });
        }
        (TableScm { nodes: fitted }, values)
    }
}

/// Sample a sparse DAG over `ordered` nodes (behavior nodes should come last).
///
/// Each node draws `0..=max_inputs` inputs (at least one for behavior nodes) from `external`
/// sources and earlier non-behavior nodes. Each scope in `required_scopes` (e.g. every referenced
/// parent table) is guaranteed at least one outgoing edge, so foreign keys carry causal signal.
pub fn sample_table_scm(
    rng: &mut Rng,
    ordered: &[(String, NodeRole)],
    external: &[Source],
    required_scopes: &[String],
    activations: &[Activation],
    max_inputs: usize,
) -> TableScm {
    let mut nodes: Vec<CausalNode> = Vec::with_capacity(ordered.len());
    for (index, (name, role)) in ordered.iter().enumerate() {
        let mut candidates: Vec<Source> = external.to_vec();
        candidates.extend(
            ordered[..index]
                .iter()
                .filter(|(_, r)| *r != NodeRole::Behavior)
                .map(|(other, _)| Source::new(SELF, other)),
        );
        let low = i64::from(*role == NodeRole::Behavior);
        let k = (rng.int_between(low, max_inputs as i64) as usize).min(candidates.len());
        let mut chosen = rng.sample_indices(candidates.len(), k);
        chosen.sort_unstable();
        let scale = (k.max(1) as f64).sqrt();
        let inputs: Vec<CausalEdge> = chosen
            .into_iter()
            .map(|i| CausalEdge { source: candidates[i].clone(), weight: signed_weight(rng) / scale })
            .collect();
        let noise = if inputs.is_empty() { 1.0 } else { rng.uniform(0.2, 0.8) };
        nodes.push(CausalNode {
            name: name.clone(),
            role: *role,
            inputs,
            bias: rng.normal(0.0, 0.5),
            noise,
            activation: *rng.pick(activations),
            mean: 0.0,
            std: 1.0,
        });
    }
    for scope in required_scopes {
        if nodes.iter().any(|n| n.inputs.iter().any(|e| e.source.scope == *scope)) {
            continue;
        }
        let options: Vec<&Source> = external.iter().filter(|s| s.scope == *scope).collect();
        if options.is_empty() || nodes.is_empty() {
            continue;
        }
        let source = (*rng.pick(&options)).clone();
        let target = rng.below(nodes.len());
        let weight = signed_weight(rng);
        let node = &mut nodes[target];
        node.inputs.push(CausalEdge { source, weight });
        node.noise = node.noise.min(0.8);
    }
    TableScm { nodes }
}

fn signed_weight(rng: &mut Rng) -> f64 {
    rng.sign() * rng.uniform(0.5, 2.0)
}
