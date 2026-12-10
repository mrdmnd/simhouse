//! Public names for one rendering of a world ([`NameMap`]) and the bidirectional public/internal
//! symbol resolver built from it ([`WorldDictionary`]), shared by rendering and narrative
//! compilation.

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;

use crate::causal::readout::{FeatureKind, category_label};
use crate::causal::scm::SELF;
use crate::naming::NameMode;
use crate::naming::strings::StringGenerator;
use crate::warehouse::{DISPLAY_NAME_COL, LinkSpec, NoiseColumnKind, RandomWorldSpec, STATUS_COL, TableSpec};

/// Public names for one rendering of a world, keyed by internal table/column names.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NameMap {
    pub mode: NameMode,
    pub domain: String,
    #[serde(skip)]
    pub domain_description: String,
    pub tables: BTreeMap<String, String>,
    #[serde(skip)]
    pub table_descriptions: BTreeMap<String, String>,
    pub columns: BTreeMap<String, BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fk_columns: BTreeMap<String, BTreeMap<String, String>>,
    #[serde(skip)]
    pub column_descriptions: BTreeMap<String, BTreeMap<String, String>>,
    /// Value relabelings (category letters, statuses): table -> column -> old -> new.
    pub values: BTreeMap<String, BTreeMap<String, BTreeMap<String, String>>>,
    /// Semantic string generators for `display_name` and `NoiseColumnKind::Code` columns:
    /// table -> internal column -> generator.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub string_generators: BTreeMap<String, BTreeMap<String, StringGenerator>>,
    /// Static row-level coherent rosters for `Lookup` tables: table -> rows ordered from lowest
    /// to highest `@propensity`, each mapping internal column id -> concrete string value.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub lookup_rosters: BTreeMap<String, Vec<BTreeMap<String, String>>>,
}

impl NameMap {
    /// Public table name for an internal table id, falling back to `internal`.
    #[must_use]
    pub fn table_name<'a>(&'a self, internal: &'a str) -> &'a str {
        self.tables.get(internal).map_or(internal, String::as_str)
    }

    /// Public column name for `(internal_table, internal_col)`, falling back to `internal_col`.
    #[must_use]
    pub fn column_name<'a>(&'a self, internal_table: &str, internal_col: &'a str) -> &'a str {
        self.columns
            .get(internal_table)
            .and_then(|cols| cols.get(internal_col))
            .map_or(internal_col, String::as_str)
    }

    /// Public value label for `(internal_table, internal_col, internal_val)`, falling back to `internal_val`.
    #[must_use]
    pub fn value_name<'a>(
        &'a self,
        internal_table: &str,
        internal_col: &str,
        internal_val: &'a str,
    ) -> &'a str {
        self.values
            .get(internal_table)
            .and_then(|t| t.get(internal_col))
            .and_then(|c| c.get(internal_val))
            .map_or(internal_val, String::as_str)
    }

    /// Public FK column name for `link` on `internal_table`.
    #[must_use]
    pub fn fk_column_name(&self, internal_table: &str, link: &LinkSpec) -> String {
        let internal_col = link.column_name();
        self.fk_columns
            .get(internal_table)
            .and_then(|m| m.get(&internal_col))
            .cloned()
            .unwrap_or_else(|| default_fk_public_name(link, self.table_name(&link.parent)))
    }

    /// Complete `internal_col -> public_col` mapping for every non-companion column of `t`.
    #[must_use]
    pub fn full_table_columns(&self, t: &TableSpec) -> BTreeMap<String, String> {
        let public = self.table_name(&t.name);
        let mut out = BTreeMap::new();
        out.insert(t.pkey(), format!("{public}_id"));
        for col_name in t.reserved_structural_columns() {
            out.insert(col_name.to_owned(), col_name.to_owned());
        }
        if t.has_display_name {
            out.insert(DISPLAY_NAME_COL.to_owned(), DISPLAY_NAME_COL.to_owned());
        }
        for link in &t.links {
            out.insert(link.column_name(), self.fk_column_name(&t.name, link));
        }
        for nc in &t.noise_columns {
            out.insert(nc.name.clone(), nc.name.clone());
        }
        if let Some(cols) = self.columns.get(&t.name) {
            out.extend(cols.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        out
    }
}

/// Bidirectional public/internal symbol resolver built from a [`RandomWorldSpec`] and [`NameMap`].
#[derive(Clone, Debug)]
pub struct WorldDictionary {
    tables: HashMap<String, String>,
    /// `internal_table -> (public_or_internal_col -> internal_col)`
    columns: HashMap<String, HashMap<String, String>>,
    /// `internal_table -> (public_or_internal_scope -> internal_scope)`
    scopes: HashMap<String, HashMap<String, String>>,
    /// `internal_table -> internal_col -> (public_or_internal_val -> internal_val)`
    values: HashMap<String, HashMap<String, HashMap<String, String>>>,
}

impl WorldDictionary {
    #[must_use]
    pub fn new(spec: &RandomWorldSpec, names: &NameMap) -> Self {
        let mut tables = HashMap::new();
        let mut columns = HashMap::new();
        let mut scopes = HashMap::new();
        let mut values = HashMap::new();

        for t in &spec.tables {
            tables.insert(t.name.clone(), t.name.clone());
            if let Some(pub_t) = names.tables.get(&t.name) {
                tables.insert(pub_t.clone(), t.name.clone());
            }

            let mut cmap: HashMap<String, String> = names
                .full_table_columns(t)
                .into_iter()
                .flat_map(|(int_c, pub_c)| [(int_c.clone(), int_c.clone()), (pub_c, int_c)])
                .collect();
            for node in &t.scm.nodes {
                cmap.insert(node.name.clone(), node.name.clone());
                if let Some(stripped) = node.name.strip_prefix('@') {
                    cmap.entry(stripped.to_owned()).or_insert_with(|| node.name.clone());
                }
            }
            columns.insert(t.name.clone(), cmap);

            let mut smap =
                HashMap::from([(SELF.to_owned(), SELF.to_owned()), (t.name.clone(), SELF.to_owned())]);
            if let Some(pub_t) = names.tables.get(&t.name) {
                smap.insert(pub_t.clone(), SELF.to_owned());
            }
            for link in &t.links {
                let scope = link.scope_name().to_owned();
                smap.insert(scope.clone(), scope.clone());
                smap.insert(link.parent.clone(), scope.clone());
                if let Some(pub_p) = names.tables.get(&link.parent) {
                    smap.entry(pub_p.clone()).or_insert_with(|| scope.clone());
                }
                let pub_fk = names.fk_column_name(&t.name, link);
                smap.insert(pub_fk.clone(), scope.clone());
                if let Some(stem) = pub_fk.strip_suffix("_id") {
                    smap.insert(stem.to_owned(), scope);
                }
            }
            scopes.insert(t.name.clone(), smap);

            let mut vmap: HashMap<String, HashMap<String, String>> = HashMap::new();
            for (col_name, count) in t
                .features
                .iter()
                .filter(|f| f.kind == FeatureKind::Category)
                .map(|f| (f.name.as_str(), f.n_categories.max(2)))
                .chain(
                    t.noise_columns
                        .iter()
                        .filter(|nc| nc.kind == NoiseColumnKind::Category)
                        .map(|nc| (nc.name.as_str(), nc.cardinality.max(2))),
                )
            {
                let entry = vmap.entry(col_name.to_owned()).or_default();
                for idx in 0..count {
                    let lbl = category_label(idx);
                    entry.insert(lbl.clone(), lbl);
                }
            }
            if t.has_status {
                let entry = vmap.entry(STATUS_COL.to_owned()).or_default();
                for &st in t.statuses() {
                    entry.insert(st.to_owned(), st.to_owned());
                }
            }
            if let Some(tvals) = names.values.get(&t.name) {
                for (internal_col, mapping) in tvals {
                    let entry = vmap.entry(internal_col.clone()).or_default();
                    for (internal_val, public_val) in mapping {
                        entry.insert(public_val.clone(), internal_val.clone());
                        entry.insert(public_val.to_lowercase(), internal_val.clone());
                    }
                }
            }
            values.insert(t.name.clone(), vmap);
        }

        WorldDictionary { tables, columns, scopes, values }
    }

    #[must_use]
    pub fn resolve_table(&self, name: &str) -> Option<&str> {
        self.tables.get(name).map(String::as_str)
    }

    #[must_use]
    pub fn resolve_col(&self, internal_table: &str, name: &str) -> Option<String> {
        self.columns.get(internal_table).and_then(|m| m.get(name)).cloned()
    }

    #[must_use]
    pub fn resolve_node(&self, table: &TableSpec, name: &str) -> String {
        let candidate = self.resolve_col(&table.name, name).unwrap_or_else(|| name.to_owned());
        if table.scm.node(&candidate).is_some() {
            return candidate;
        }
        let with_at = format!("@{candidate}");
        if table.scm.node(&with_at).is_some() { with_at } else { candidate }
    }

    #[must_use]
    pub fn resolve_scope(&self, internal_table: &str, scope: &str) -> Option<String> {
        self.scopes.get(internal_table).and_then(|m| m.get(scope)).cloned()
    }

    #[must_use]
    pub fn resolve_val(&self, internal_table: &str, internal_col: &str, val: &str) -> Option<String> {
        self.values
            .get(internal_table)
            .and_then(|m| m.get(internal_col))
            .and_then(|m| m.get(val).or_else(|| m.get(&val.to_lowercase())))
            .cloned()
    }
}

fn default_fk_public_name(link: &LinkSpec, parent_public: &str) -> String {
    let internal_col = link.column_name();
    if link.self_ref {
        format!("parent_{parent_public}_id")
    } else if internal_col == TableSpec::fk(&link.parent) {
        format!("{parent_public}_id")
    } else if let Some(suffix) = internal_col.strip_prefix(&link.parent) {
        format!("{parent_public}{suffix}")
    } else {
        format!("{parent_public}_{internal_col}")
    }
}
