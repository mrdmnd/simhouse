//! The direct, signed causal effects a warehouse spec encodes: SCM edges and link elasticities.

use crate::causal::scm::{SELF, TIME, WORLD};
use crate::warehouse::{LEVEL_COL, RandomWorldSpec};

/// Pseudo-node prefix for a link elasticity: `@link:<parent>` is "how often a row of `<parent>`
/// is picked for this foreign key".
pub const LINK_PREFIX: &str = "@link:";

/// A node of the world graph: `(table, node)`.
pub type NodeRef = (String, String);

/// A direct effect: an SCM edge (`scm_edge`) or a link elasticity.
#[derive(Clone, Debug, PartialEq)]
pub struct Effect {
    pub cause: NodeRef,
    pub effect: NodeRef,
    pub weight: f64,
    pub scm_edge: bool,
}

impl Effect {
    #[must_use]
    pub fn key(&self) -> String {
        format!("{}.{} -> {}.{}", self.cause.0, self.cause.1, self.effect.0, self.effect.1)
    }

    #[must_use]
    pub fn sign(&self) -> i32 {
        if self.weight > 0.0 { 1 } else { -1 }
    }

    #[must_use]
    pub fn strength(&self) -> &'static str {
        match self.weight.abs() {
            w if w >= 1.2 => "strong",
            w if w >= 0.6 => "moderate",
            _ => "weak",
        }
    }

    #[must_use]
    pub fn describe(&self) -> String {
        let sign = if self.sign() > 0 { '+' } else { '-' };
        format!("{} ({sign}, {})", self.key(), self.strength())
    }
}

/// Every direct, signed effect in the world (time inputs excluded).
#[must_use]
pub fn effects(spec: &RandomWorldSpec) -> Vec<Effect> {
    let mut out = Vec::new();
    for table in &spec.tables {
        for node in &table.scm.nodes {
            for edge in &node.inputs {
                let src = &edge.source;
                if src.scope == TIME || src.scope == WORLD {
                    continue;
                }
                let cause_table = if src.scope == SELF { &table.name } else { &src.scope };
                out.push(Effect {
                    cause: (cause_table.clone(), src.node.clone()),
                    effect: (table.name.clone(), node.name.clone()),
                    weight: edge.weight,
                    scm_edge: true,
                });
            }
        }
        for link in table.links.iter().filter(|l| l.elasticity > 0.0) {
            out.push(Effect {
                cause: (link.parent.clone(), LEVEL_COL.to_owned()),
                effect: (table.name.clone(), format!("{LINK_PREFIX}{}", link.parent)),
                weight: -link.elasticity,
                scm_edge: false,
            });
        }
    }
    out
}
