//! Deterministic, row-coherent semantic string generators for synthetic warehouses.
//!
//! Replaces generic `code_0001` placeholders with realistic domain values:
//!
//! - [`StringGenerator::Semantic`]: built-in Faker-style generators backed by correlated
//!   geographic, person, and organization records so columns on the same row (e.g. `city`,
//!   `state_region`, `country`, `timezone`, `currency_code`, or `first_name`, `last_name`,
//!   `email`) always agree. When a row's `top_block` is supplied, geographic places are
//!   partitioned by macro-region across blocks so relational block locality manifests as genuine
//!   geographic clustering.
//! - [`StringGenerator::Pattern`]: formatted code/token templates (`"INV-{A}{A}-{N}"`).
//! - [`StringGenerator::Pool`]: domain-specific value pools chosen by the LLM.
//! - [`StringGenerator::Grammar`]: compositional templates combining custom slot lists with
//!   row-coherent placeholders (`"{city} {venue_type}"`).
//!
//! Everything is purely a function of `(world_salt, table_id, row_id, top_block, col_key, index)`
//! so rendering is fast, deterministic, and strictly prefix-invariant across simulation horizons.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

const MAX_TEMPLATE_LEN: usize = 80;
const MAX_POOL_VALUES: usize = 100;
const MAX_VALUE_LEN: usize = 80;
const MAX_SLOT_LEN: usize = 40;
const MAX_SLOTS: usize = 8;

/// Built-in semantic string kinds supported by [`StringGenerator::Semantic`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticKind {
    PersonName,
    FirstName,
    LastName,
    Username,
    Email,
    Phone,
    CompanyName,
    JobTitle,
    City,
    StateRegion,
    Country,
    CountryCode,
    Continent,
    Timezone,
    PostalCode,
    StreetAddress,
    Location,
    Url,
    DomainName,
    IpAddress,
    Uuid,
    Semver,
    CurrencyCode,
}

/// Strategy for rendering a high-cardinality string or entity display-name column.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StringGenerator {
    /// Formatted alphanumeric code/token template.
    ///
    /// Supported placeholders: `{A}` uppercase ASCII letter, `{a}` lowercase ASCII letter,
    /// `{D}` decimal digit, `{X}` uppercase hex digit, `{N}` zero-padded 4-digit sequence index.
    Pattern { template: String },
    /// Built-in correlated Faker-style semantic generator.
    Semantic {
        #[serde(alias = "type")]
        semantic: SemanticKind,
    },
    /// Finite domain-specific pool of strings chosen by the LLM.
    Pool { values: Vec<String> },
    /// Compositional template combining custom slot lists and built-in row-context placeholders
    /// (`{city}`, `{state_region}`, `{country}`, `{country_code}`, `{continent}`, `{first}`,
    /// `{last}`, `{company}`, `{A}`, `{a}`, `{D}`, `{X}`, `{N}`).
    Grammar {
        template: String,
        #[serde(default)]
        slots: BTreeMap<String, Vec<String>>,
    },
}

impl StringGenerator {
    /// Short human-readable hint appended to public column descriptions when informative.
    #[must_use]
    pub fn description_hint(&self) -> Option<String> {
        match self {
            StringGenerator::Pattern { template } => Some(format!("format {template}")),
            StringGenerator::Semantic { .. }
            | StringGenerator::Pool { .. }
            | StringGenerator::Grammar { .. } => None,
        }
    }

    /// Validate generator invariants and append human-readable diagnostics to `errors`.
    pub fn validate(&self, at: &str, errors: &mut Vec<String>) {
        match self {
            StringGenerator::Pattern { template } => validate_pattern(template, at, errors),
            StringGenerator::Semantic { .. } => {}
            StringGenerator::Pool { values } => {
                validate_string_list(values, MAX_VALUE_LEN, &format!("{at}.values"), "value", errors);
            }
            StringGenerator::Grammar { template, slots } => {
                validate_grammar(template, slots, at, errors);
            }
        }
    }

    /// Deterministically render one string value for a row cell.
    ///
    /// - `code_index`: 1-based code bucket index when rendering a `NoiseColumnKind::Code` cell
    ///   (preserving power-law frequency skew across rows). `None` for per-row identity columns
    ///   such as `display_name`.
    /// - `unique_per_row`: when `true` (e.g. entity `display_name`), seeds grammar slots from
    ///   `ctx.row_id` and disambiguates overflowing `Pool` entries so rows get distinct names.
    /// - `occurrence`: 0-based count of prior columns on the same table sharing the same
    ///   [`SemanticKind`]; `0` uses the primary row profile, `> 0` derives an independent
    ///   secondary profile (e.g. `origin_city` vs. `destination_city`).
    #[must_use]
    pub fn render(
        &self,
        ctx: &RowContext,
        col_key: &str,
        code_index: Option<usize>,
        unique_per_row: bool,
        occurrence: usize,
    ) -> String {
        let col_hash = fnv1a_str(col_key);
        match self {
            StringGenerator::Pattern { template } => {
                let idx = code_index.unwrap_or_else(|| ctx.row_id.max(1) as usize);
                let mut state = mix_all(&[ctx.world_salt, ctx.table_hash, col_hash, idx as u64]);
                render_template(template, None, &BTreeMap::new(), idx, &mut state)
            }
            StringGenerator::Semantic { semantic } => {
                let effective = if occurrence == 0 { *ctx } else { ctx.with_occurrence(occurrence as u64) };
                render_semantic(*semantic, &effective, col_hash, code_index)
            }
            StringGenerator::Pool { values } => {
                if values.is_empty() {
                    return String::new();
                }
                if let Some(idx) = code_index {
                    values[idx.saturating_sub(1) % values.len()].clone()
                } else {
                    let zero_based = ctx.row_id.max(1) as usize - 1;
                    let base = &values[zero_based % values.len()];
                    if unique_per_row && zero_based >= values.len() {
                        format!("{base} #{}", zero_based / values.len() + 1)
                    } else {
                        base.clone()
                    }
                }
            }
            StringGenerator::Grammar { template, slots } => {
                let idx = if unique_per_row {
                    ctx.row_id.max(1) as usize
                } else {
                    code_index.unwrap_or_else(|| ctx.row_id.max(1) as usize)
                };
                let seed_id = if unique_per_row { ctx.row_id as u64 } else { idx as u64 };
                let mut state = mix_all(&[ctx.world_salt, ctx.table_hash, col_hash, seed_id]);
                render_template(template, Some(ctx), slots, idx, &mut state)
            }
        }
    }
}

/// Coherent per-row synthetic profile (geographic place + person + organization).
///
/// Every semantic column on the same row shares the same [`RowContext`], so `city`, `country`,
/// `timezone`, `currency_code`, `first_name`, `last_name`, `email`, and `company_name` agree.
#[derive(Clone, Copy, Debug)]
pub struct RowContext {
    pub world_salt: u64,
    pub table_hash: u64,
    pub row_id: i64,
    seed: u64,
    geo_idx: usize,
}

/// Independent per-profile attributes, each drawn from its own hash of the profile seed.
#[derive(Clone, Copy)]
enum Attr {
    First,
    Last,
    OrgPrefix,
    OrgRoot,
    OrgSuffix,
    Tld,
    Street,
    StreetType,
    HouseNumber,
    Title,
    PhoneTail,
    UserNum,
    PostalTail,
}

impl RowContext {
    /// Build a deterministic row context.
    ///
    /// When `top_block` is `Some(b)` and `n_top_blocks > 1`, the row's geographic place is drawn
    /// from the macro-region assigned to block `b` (permuted by `world_salt`), so relational
    /// block locality manifests as genuine geographic clustering.
    #[must_use]
    pub fn for_row(
        world_salt: u64,
        table_id: &str,
        row_id: i64,
        top_block: Option<usize>,
        n_top_blocks: usize,
    ) -> Self {
        let table_hash = fnv1a_str(table_id);
        Self::build(world_salt, table_hash, row_id, top_block, n_top_blocks, 0)
    }

    /// Derive a secondary profile on the same row for repeated semantic kinds
    /// (e.g. `origin_city` vs. `destination_city` on the same table).
    #[must_use]
    pub fn with_occurrence(&self, occurrence: u64) -> Self {
        Self::build(self.world_salt, self.table_hash, self.row_id, None, 0, occurrence)
    }

    /// Derive a versioned attribute profile for SCD updates on an existing entity while keeping
    /// the entity's geographic identity (`geo_idx`, dialing code, currency, block alignment) intact.
    #[must_use]
    pub fn with_attr_version(&self, version: u64) -> Self {
        Self { geo_idx: self.geo_idx, ..self.with_occurrence(version) }
    }

    fn build(
        world_salt: u64,
        table_hash: u64,
        row_id: i64,
        top_block: Option<usize>,
        n_top_blocks: usize,
        occurrence: u64,
    ) -> Self {
        let seed = mix_all(&[world_salt, table_hash, row_id as u64, occurrence]);
        let mut state = seed;
        let geo_idx = pick_geo_index(world_salt, top_block, n_top_blocks, &mut state);
        RowContext { world_salt, table_hash, row_id, seed, geo_idx }
    }

    fn draw(&self, attr: Attr, modulus: u64) -> u64 {
        mix_all(&[self.seed, attr as u64]) % modulus
    }

    fn pick(&self, attr: Attr, items: &[&'static str]) -> &'static str {
        items[self.draw(attr, items.len() as u64) as usize]
    }

    #[must_use]
    pub fn geo(&self) -> &'static GeoPlace {
        &GEO_PLACES[self.geo_idx]
    }

    #[must_use]
    pub fn first_name(&self) -> &'static str {
        self.pick(Attr::First, FIRST_NAMES)
    }

    #[must_use]
    pub fn last_name(&self) -> &'static str {
        self.pick(Attr::Last, LAST_NAMES)
    }

    #[must_use]
    pub fn full_name(&self) -> String {
        format!("{} {}", self.first_name(), self.last_name())
    }

    #[must_use]
    pub fn company_name(&self) -> String {
        format!(
            "{} {} {}",
            self.pick(Attr::OrgPrefix, ORG_PREFIXES),
            self.pick(Attr::OrgRoot, ORG_ROOTS),
            self.pick(Attr::OrgSuffix, ORG_SUFFIXES)
        )
    }

    #[must_use]
    pub fn domain_name(&self) -> String {
        let p = ascii_slug(self.pick(Attr::OrgPrefix, ORG_PREFIXES));
        let r = ascii_slug(self.pick(Attr::OrgRoot, ORG_ROOTS));
        format!("{p}{r}.{}", self.pick(Attr::Tld, DOMAIN_TLDS))
    }

    #[must_use]
    pub fn username(&self) -> String {
        let first = ascii_slug(self.first_name());
        let last = ascii_slug(self.last_name());
        let initial = first.chars().next().unwrap_or('u');
        format!("{initial}{last}{}", 10 + self.draw(Attr::UserNum, 90))
    }

    #[must_use]
    pub fn email(&self) -> String {
        let first = ascii_slug(self.first_name());
        let last = ascii_slug(self.last_name());
        format!("{first}.{last}@{}", self.domain_name())
    }

    #[must_use]
    pub fn phone(&self) -> String {
        let tail = 1_000_000 + self.draw(Attr::PhoneTail, 9_000_000);
        format!("{}-{:03}-{:04}", self.geo().dial_code, tail / 10_000, tail % 10_000)
    }

    #[must_use]
    pub fn postal_code(&self) -> String {
        let prefix = self.geo().postal_prefix;
        if prefix.len() >= 5 {
            prefix.to_owned()
        } else {
            format!("{prefix}{:02}", 10 + self.draw(Attr::PostalTail, 90))
        }
    }

    #[must_use]
    pub fn street_address(&self) -> String {
        format!(
            "{} {} {}",
            10 + self.draw(Attr::HouseNumber, 9890),
            self.pick(Attr::Street, STREET_NAMES),
            self.pick(Attr::StreetType, STREET_TYPES)
        )
    }

    #[must_use]
    pub fn location(&self) -> String {
        let geo = self.geo();
        format!("{}, {}", geo.city, geo.country)
    }
}

/// One real-world geographic location with internally consistent regional attributes.
#[derive(Clone, Copy, Debug)]
pub struct GeoPlace {
    pub macro_region: usize,
    pub city: &'static str,
    pub state_region: &'static str,
    pub country: &'static str,
    pub country_code: &'static str,
    pub continent: &'static str,
    pub timezone: &'static str,
    pub currency: &'static str,
    pub dial_code: &'static str,
    pub postal_prefix: &'static str,
}

// ---- hashing & rendering helpers ----------------------------------------------------------------

const PATTERN_TOKENS: &[&str] = &["A", "a", "D", "X", "N"];
const CONTEXT_TOKENS: &[&str] =
    &["city", "state_region", "country", "country_code", "continent", "first", "last", "company"];

/// Value of a row-coherent grammar token (one of [`CONTEXT_TOKENS`]) for `ctx`.
fn context_token(ctx: &RowContext, token: &str) -> Option<String> {
    let geo = ctx.geo();
    Some(match token {
        "city" => geo.city.to_owned(),
        "state_region" => geo.state_region.to_owned(),
        "country" => geo.country.to_owned(),
        "country_code" => geo.country_code.to_owned(),
        "continent" => geo.continent.to_owned(),
        "first" => ctx.first_name().to_owned(),
        "last" => ctx.last_name().to_owned(),
        "company" => ctx.company_name(),
        _ => return None,
    })
}

#[must_use]
pub fn fnv1a_str(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    splitmix64(*state)
}

fn mix_all(parts: &[u64]) -> u64 {
    let mut acc: u64 = 0x243f_6a88_85a3_08d3;
    for &p in parts {
        acc = splitmix64(acc ^ p.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    }
    acc
}

fn pick_idx(state: &mut u64, len: usize) -> usize {
    if len <= 1 { 0 } else { (next_u64(state) as usize) % len }
}

fn ascii_slug(text: &str) -> String {
    text.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect()
}

fn pick_geo_index(world_salt: u64, top_block: Option<usize>, n_top_blocks: usize, state: &mut u64) -> usize {
    if let Some(block) = top_block
        && n_top_blocks > 1
    {
        // Deterministically permute the 6 macro-regions using `world_salt` so each top block
        // corresponds to a distinct geographic macro-region.
        let mut perm = [0_usize, 1, 2, 3, 4, 5];
        let mut ps = splitmix64(world_salt ^ 0x517c_c1b7_2722_0a95);
        for i in (1..perm.len()).rev() {
            let j = (next_u64(&mut ps) as usize) % (i + 1);
            perm.swap(i, j);
        }
        let region = perm[block % perm.len()];
        let (start, len) = MACRO_REGION_RANGES[region];
        return start + pick_idx(state, len);
    }
    pick_idx(state, GEO_PLACES.len())
}

fn render_semantic(kind: SemanticKind, ctx: &RowContext, col_hash: u64, code_index: Option<usize>) -> String {
    match kind {
        SemanticKind::PersonName => ctx.full_name(),
        SemanticKind::FirstName => ctx.first_name().to_owned(),
        SemanticKind::LastName => ctx.last_name().to_owned(),
        SemanticKind::Username => ctx.username(),
        SemanticKind::Email => ctx.email(),
        SemanticKind::Phone => ctx.phone(),
        SemanticKind::CompanyName => ctx.company_name(),
        SemanticKind::JobTitle => ctx.pick(Attr::Title, JOB_TITLES).to_owned(),
        SemanticKind::City => ctx.geo().city.to_owned(),
        SemanticKind::StateRegion => ctx.geo().state_region.to_owned(),
        SemanticKind::Country => ctx.geo().country.to_owned(),
        SemanticKind::CountryCode => ctx.geo().country_code.to_owned(),
        SemanticKind::Continent => ctx.geo().continent.to_owned(),
        SemanticKind::Timezone => ctx.geo().timezone.to_owned(),
        SemanticKind::PostalCode => ctx.postal_code(),
        SemanticKind::StreetAddress => ctx.street_address(),
        SemanticKind::Location => ctx.location(),
        SemanticKind::Url => format!("https://{}", ctx.domain_name()),
        SemanticKind::DomainName => ctx.domain_name(),
        SemanticKind::CurrencyCode => ctx.geo().currency.to_owned(),
        SemanticKind::IpAddress => {
            let key = code_index.map_or(ctx.row_id as u64, |i| i as u64);
            let mut state = mix_all(&[ctx.world_salt, ctx.table_hash, col_hash, key]);
            let octet1 = [10_u64, 172, 192, 198, 203][pick_idx(&mut state, 5)];
            let octet2 = (next_u64(&mut state) % 254) + 1;
            let octet3 = next_u64(&mut state) % 255;
            let octet4 = (next_u64(&mut state) % 253) + 1;
            format!("{octet1}.{octet2}.{octet3}.{octet4}")
        }
        SemanticKind::Uuid => {
            // UUIDs are per-row unique identifiers.
            let mut s = mix_all(&[ctx.world_salt, ctx.table_hash, col_hash, ctx.row_id as u64]);
            let hi = next_u64(&mut s);
            let lo = next_u64(&mut s);
            let time_low = (hi >> 32) as u32;
            let time_mid = ((hi >> 16) & 0xffff) as u16;
            let time_hi = ((hi & 0x0fff) as u16) | 0x4000;
            let clock_seq = (((lo >> 48) & 0x3fff) as u16) | 0x8000;
            let node = lo & 0xffff_ffff_ffff;
            format!("{time_low:08x}-{time_mid:04x}-{time_hi:04x}-{clock_seq:04x}-{node:012x}")
        }
        SemanticKind::Semver => {
            let key = code_index.map_or(ctx.row_id as u64, |i| i as u64);
            let mut s = mix_all(&[ctx.world_salt, ctx.table_hash, col_hash, key]);
            let major = (next_u64(&mut s) % 5) + 1;
            let minor = next_u64(&mut s) % 20;
            let patch = next_u64(&mut s) % 15;
            format!("{major}.{minor}.{patch}")
        }
    }
}

fn parse_placeholders(template: &str) -> std::result::Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let Some(rel_end) = template[i + 1..].find('}') else {
                return Err("unclosed '{' placeholder".to_owned());
            };
            let end = i + 1 + rel_end;
            let token = &template[i + 1..end];
            if token.is_empty() || token.contains('{') {
                return Err(format!("invalid placeholder {{{token}}}"));
            }
            tokens.push(token.to_owned());
            i = end + 1;
        } else if bytes[i] == b'}' {
            return Err("unexpected '}' without matching '{'".to_owned());
        } else {
            i += 1;
        }
    }
    Ok(tokens)
}

fn validate_string_list(
    values: &[String],
    max_len: usize,
    at: &str,
    item_label: &str,
    errors: &mut Vec<String>,
) {
    if values.len() < 2 || values.len() > MAX_POOL_VALUES {
        errors.push(format!("{at}: expected between 2 and {MAX_POOL_VALUES} {item_label}s"));
        return;
    }
    let mut seen = HashSet::new();
    for v in values {
        let trimmed = v.trim();
        if trimmed.is_empty() || trimmed.len() > max_len {
            errors.push(format!(
                "{at}: each {item_label} must be a non-empty string of at most {max_len} chars"
            ));
            return;
        }
        if !seen.insert(trimmed) {
            errors.push(format!("{at}: {item_label}s must be distinct"));
            return;
        }
    }
}

fn validate_pattern(template: &str, at: &str, errors: &mut Vec<String>) {
    let trimmed = template.trim();
    if trimmed.is_empty() || trimmed.len() > 48 {
        errors.push(format!("{at}.template: expected non-empty pattern of at most 48 characters"));
        return;
    }
    if !trimmed.bytes().all(|b| b.is_ascii_graphic() || b == b' ') {
        errors.push(format!("{at}.template: pattern must use printable ASCII characters"));
        return;
    }
    validate_placeholders(
        trimmed,
        |tok| PATTERN_TOKENS.contains(&tok),
        "use {A}, {a}, {D}, {X}, or {N}",
        at,
        errors,
    );
}

fn validate_placeholders(
    template: &str,
    is_known: impl Fn(&str) -> bool,
    allowed: &str,
    at: &str,
    errors: &mut Vec<String>,
) {
    match parse_placeholders(template) {
        Err(msg) => errors.push(format!("{at}.template: {msg}")),
        Ok(tokens) if tokens.is_empty() => {
            errors.push(format!("{at}.template: must contain at least one placeholder ({allowed})"));
        }
        Ok(tokens) => {
            for tok in tokens.iter().filter(|tok| !is_known(tok)) {
                errors.push(format!("{at}.template: unknown placeholder {{{tok}}}; {allowed}"));
            }
        }
    }
}

fn validate_grammar(
    template: &str,
    slots: &BTreeMap<String, Vec<String>>,
    at: &str,
    errors: &mut Vec<String>,
) {
    let trimmed = template.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_TEMPLATE_LEN {
        errors.push(format!(
            "{at}.template: expected non-empty grammar template of at most {MAX_TEMPLATE_LEN} characters"
        ));
        return;
    }
    if slots.len() > MAX_SLOTS {
        errors.push(format!("{at}.slots: at most {MAX_SLOTS} slot lists are allowed"));
    }
    for (slot_name, options) in slots {
        validate_string_list(options, MAX_SLOT_LEN, &format!("{at}.slots.{slot_name}"), "option", errors);
    }
    validate_placeholders(
        trimmed,
        |tok| PATTERN_TOKENS.contains(&tok) || CONTEXT_TOKENS.contains(&tok) || slots.contains_key(tok),
        "use a built-in token or define the slot in slots",
        at,
        errors,
    );
}

fn render_template(
    template: &str,
    ctx: Option<&RowContext>,
    slots: &BTreeMap<String, Vec<String>>,
    index: usize,
    state: &mut u64,
) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{'
            && let Some(rel_end) = template[i + 1..].find('}')
        {
            let end = i + 1 + rel_end;
            let token = &template[i + 1..end];
            match token {
                "A" => out.push(char::from(b'A' + (next_u64(state) % 26) as u8)),
                "a" => out.push(char::from(b'a' + (next_u64(state) % 26) as u8)),
                "D" => out.push(char::from(b'0' + (next_u64(state) % 10) as u8)),
                "X" => out.push(char::from(b"0123456789ABCDEF"[(next_u64(state) % 16) as usize])),
                "N" => {
                    let _ = write!(out, "{index:04}");
                }
                other if CONTEXT_TOKENS.contains(&other) => {
                    out.push_str(&ctx.and_then(|c| context_token(c, other)).unwrap_or_default());
                }
                other => {
                    if let Some(options) = slots.get(other)
                        && !options.is_empty()
                    {
                        out.push_str(&options[pick_idx(state, options.len())]);
                    }
                }
            }
            i = end + 1;
            continue;
        }
        if let Some(ch) = template[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

// ---- correlated static datasets -----------------------------------------------------------------

/// `(start_index, count)` slices into [`GEO_PLACES`] for each of the 6 macro-regions:
/// 0=Europe, 1=North America, 2=Asia, 3=Middle East, 4=South America, 5=Oceania & Africa.
const MACRO_REGION_RANGES: [(usize, usize); 6] = [(0, 16), (16, 14), (30, 12), (42, 10), (52, 8), (60, 10)];

#[rustfmt::skip]
const GEO_PLACES: &[GeoPlace] = &[
    // 0: Europe (16)
    GeoPlace { macro_region: 0, city: "Monza", state_region: "Lombardy", country: "Italy", country_code: "IT", continent: "Europe", timezone: "Europe/Rome", currency: "EUR", dial_code: "+39", postal_prefix: "209" },
    GeoPlace { macro_region: 0, city: "Silverstone", state_region: "Northamptonshire", country: "United Kingdom", country_code: "GB", continent: "Europe", timezone: "Europe/London", currency: "GBP", dial_code: "+44", postal_prefix: "NN12" },
    GeoPlace { macro_region: 0, city: "London", state_region: "England", country: "United Kingdom", country_code: "GB", continent: "Europe", timezone: "Europe/London", currency: "GBP", dial_code: "+44", postal_prefix: "EC2A" },
    GeoPlace { macro_region: 0, city: "Paris", state_region: "Ile-de-France", country: "France", country_code: "FR", continent: "Europe", timezone: "Europe/Paris", currency: "EUR", dial_code: "+33", postal_prefix: "750" },
    GeoPlace { macro_region: 0, city: "Munich", state_region: "Bavaria", country: "Germany", country_code: "DE", continent: "Europe", timezone: "Europe/Berlin", currency: "EUR", dial_code: "+49", postal_prefix: "803" },
    GeoPlace { macro_region: 0, city: "Berlin", state_region: "Berlin", country: "Germany", country_code: "DE", continent: "Europe", timezone: "Europe/Berlin", currency: "EUR", dial_code: "+49", postal_prefix: "101" },
    GeoPlace { macro_region: 0, city: "Barcelona", state_region: "Catalonia", country: "Spain", country_code: "ES", continent: "Europe", timezone: "Europe/Madrid", currency: "EUR", dial_code: "+34", postal_prefix: "080" },
    GeoPlace { macro_region: 0, city: "Madrid", state_region: "Community of Madrid", country: "Spain", country_code: "ES", continent: "Europe", timezone: "Europe/Madrid", currency: "EUR", dial_code: "+34", postal_prefix: "280" },
    GeoPlace { macro_region: 0, city: "Amsterdam", state_region: "North Holland", country: "Netherlands", country_code: "NL", continent: "Europe", timezone: "Europe/Amsterdam", currency: "EUR", dial_code: "+31", postal_prefix: "101" },
    GeoPlace { macro_region: 0, city: "Zandvoort", state_region: "North Holland", country: "Netherlands", country_code: "NL", continent: "Europe", timezone: "Europe/Amsterdam", currency: "EUR", dial_code: "+31", postal_prefix: "204" },
    GeoPlace { macro_region: 0, city: "Zurich", state_region: "Zurich", country: "Switzerland", country_code: "CH", continent: "Europe", timezone: "Europe/Zurich", currency: "CHF", dial_code: "+41", postal_prefix: "800" },
    GeoPlace { macro_region: 0, city: "Vienna", state_region: "Vienna", country: "Austria", country_code: "AT", continent: "Europe", timezone: "Europe/Vienna", currency: "EUR", dial_code: "+43", postal_prefix: "101" },
    GeoPlace { macro_region: 0, city: "Milan", state_region: "Lombardy", country: "Italy", country_code: "IT", continent: "Europe", timezone: "Europe/Rome", currency: "EUR", dial_code: "+39", postal_prefix: "201" },
    GeoPlace { macro_region: 0, city: "Stockholm", state_region: "Stockholm", country: "Sweden", country_code: "SE", continent: "Europe", timezone: "Europe/Stockholm", currency: "SEK", dial_code: "+46", postal_prefix: "111" },
    GeoPlace { macro_region: 0, city: "Dublin", state_region: "Leinster", country: "Ireland", country_code: "IE", continent: "Europe", timezone: "Europe/Dublin", currency: "EUR", dial_code: "+353", postal_prefix: "D02" },
    GeoPlace { macro_region: 0, city: "Budapest", state_region: "Pest", country: "Hungary", country_code: "HU", continent: "Europe", timezone: "Europe/Budapest", currency: "HUF", dial_code: "+36", postal_prefix: "105" },

    // 1: North America (14)
    GeoPlace { macro_region: 1, city: "Austin", state_region: "Texas", country: "United States", country_code: "US", continent: "North America", timezone: "America/Chicago", currency: "USD", dial_code: "+1", postal_prefix: "787" },
    GeoPlace { macro_region: 1, city: "Miami", state_region: "Florida", country: "United States", country_code: "US", continent: "North America", timezone: "America/New_York", currency: "USD", dial_code: "+1", postal_prefix: "331" },
    GeoPlace { macro_region: 1, city: "Seattle", state_region: "Washington", country: "United States", country_code: "US", continent: "North America", timezone: "America/Los_Angeles", currency: "USD", dial_code: "+1", postal_prefix: "981" },
    GeoPlace { macro_region: 1, city: "Denver", state_region: "Colorado", country: "United States", country_code: "US", continent: "North America", timezone: "America/Denver", currency: "USD", dial_code: "+1", postal_prefix: "802" },
    GeoPlace { macro_region: 1, city: "Boston", state_region: "Massachusetts", country: "United States", country_code: "US", continent: "North America", timezone: "America/New_York", currency: "USD", dial_code: "+1", postal_prefix: "021" },
    GeoPlace { macro_region: 1, city: "Chicago", state_region: "Illinois", country: "United States", country_code: "US", continent: "North America", timezone: "America/Chicago", currency: "USD", dial_code: "+1", postal_prefix: "606" },
    GeoPlace { macro_region: 1, city: "San Francisco", state_region: "California", country: "United States", country_code: "US", continent: "North America", timezone: "America/Los_Angeles", currency: "USD", dial_code: "+1", postal_prefix: "941" },
    GeoPlace { macro_region: 1, city: "New York", state_region: "New York", country: "United States", country_code: "US", continent: "North America", timezone: "America/New_York", currency: "USD", dial_code: "+1", postal_prefix: "100" },
    GeoPlace { macro_region: 1, city: "Atlanta", state_region: "Georgia", country: "United States", country_code: "US", continent: "North America", timezone: "America/New_York", currency: "USD", dial_code: "+1", postal_prefix: "303" },
    GeoPlace { macro_region: 1, city: "Las Vegas", state_region: "Nevada", country: "United States", country_code: "US", continent: "North America", timezone: "America/Los_Angeles", currency: "USD", dial_code: "+1", postal_prefix: "891" },
    GeoPlace { macro_region: 1, city: "Montreal", state_region: "Quebec", country: "Canada", country_code: "CA", continent: "North America", timezone: "America/Toronto", currency: "CAD", dial_code: "+1", postal_prefix: "H2Y" },
    GeoPlace { macro_region: 1, city: "Toronto", state_region: "Ontario", country: "Canada", country_code: "CA", continent: "North America", timezone: "America/Toronto", currency: "CAD", dial_code: "+1", postal_prefix: "M5V" },
    GeoPlace { macro_region: 1, city: "Vancouver", state_region: "British Columbia", country: "Canada", country_code: "CA", continent: "North America", timezone: "America/Vancouver", currency: "CAD", dial_code: "+1", postal_prefix: "V6B" },
    GeoPlace { macro_region: 1, city: "Mexico City", state_region: "CDMX", country: "Mexico", country_code: "MX", continent: "North America", timezone: "America/Mexico_City", currency: "MXN", dial_code: "+52", postal_prefix: "066" },

    // 2: Asia (12)
    GeoPlace { macro_region: 2, city: "Suzuka", state_region: "Mie", country: "Japan", country_code: "JP", continent: "Asia", timezone: "Asia/Tokyo", currency: "JPY", dial_code: "+81", postal_prefix: "510" },
    GeoPlace { macro_region: 2, city: "Tokyo", state_region: "Tokyo", country: "Japan", country_code: "JP", continent: "Asia", timezone: "Asia/Tokyo", currency: "JPY", dial_code: "+81", postal_prefix: "100" },
    GeoPlace { macro_region: 2, city: "Osaka", state_region: "Osaka", country: "Japan", country_code: "JP", continent: "Asia", timezone: "Asia/Tokyo", currency: "JPY", dial_code: "+81", postal_prefix: "530" },
    GeoPlace { macro_region: 2, city: "Singapore", state_region: "Central Region", country: "Singapore", country_code: "SG", continent: "Asia", timezone: "Asia/Singapore", currency: "SGD", dial_code: "+65", postal_prefix: "048" },
    GeoPlace { macro_region: 2, city: "Shanghai", state_region: "Shanghai", country: "China", country_code: "CN", continent: "Asia", timezone: "Asia/Shanghai", currency: "CNY", dial_code: "+86", postal_prefix: "200" },
    GeoPlace { macro_region: 2, city: "Seoul", state_region: "Seoul", country: "South Korea", country_code: "KR", continent: "Asia", timezone: "Asia/Seoul", currency: "KRW", dial_code: "+82", postal_prefix: "045" },
    GeoPlace { macro_region: 2, city: "Bangalore", state_region: "Karnataka", country: "India", country_code: "IN", continent: "Asia", timezone: "Asia/Kolkata", currency: "INR", dial_code: "+91", postal_prefix: "560" },
    GeoPlace { macro_region: 2, city: "Mumbai", state_region: "Maharashtra", country: "India", country_code: "IN", continent: "Asia", timezone: "Asia/Kolkata", currency: "INR", dial_code: "+91", postal_prefix: "400" },
    GeoPlace { macro_region: 2, city: "Taipei", state_region: "Taipei", country: "Taiwan", country_code: "TW", continent: "Asia", timezone: "Asia/Taipei", currency: "TWD", dial_code: "+886", postal_prefix: "110" },
    GeoPlace { macro_region: 2, city: "Bangkok", state_region: "Bangkok", country: "Thailand", country_code: "TH", continent: "Asia", timezone: "Asia/Bangkok", currency: "THB", dial_code: "+66", postal_prefix: "101" },
    GeoPlace { macro_region: 2, city: "Kuala Lumpur", state_region: "Federal Territory", country: "Malaysia", country_code: "MY", continent: "Asia", timezone: "Asia/Kuala_Lumpur", currency: "MYR", dial_code: "+60", postal_prefix: "504" },
    GeoPlace { macro_region: 2, city: "Jakarta", state_region: "DKI Jakarta", country: "Indonesia", country_code: "ID", continent: "Asia", timezone: "Asia/Jakarta", currency: "IDR", dial_code: "+62", postal_prefix: "101" },

    // 3: Middle East (10)
    GeoPlace { macro_region: 3, city: "Abu Dhabi", state_region: "Abu Dhabi", country: "United Arab Emirates", country_code: "AE", continent: "Asia", timezone: "Asia/Dubai", currency: "AED", dial_code: "+971", postal_prefix: "001" },
    GeoPlace { macro_region: 3, city: "Dubai", state_region: "Dubai", country: "United Arab Emirates", country_code: "AE", continent: "Asia", timezone: "Asia/Dubai", currency: "AED", dial_code: "+971", postal_prefix: "002" },
    GeoPlace { macro_region: 3, city: "Manama", state_region: "Capital Governorate", country: "Bahrain", country_code: "BH", continent: "Asia", timezone: "Asia/Bahrain", currency: "BHD", dial_code: "+973", postal_prefix: "301" },
    GeoPlace { macro_region: 3, city: "Jeddah", state_region: "Makkah", country: "Saudi Arabia", country_code: "SA", continent: "Asia", timezone: "Asia/Riyadh", currency: "SAR", dial_code: "+966", postal_prefix: "214" },
    GeoPlace { macro_region: 3, city: "Riyadh", state_region: "Riyadh", country: "Saudi Arabia", country_code: "SA", continent: "Asia", timezone: "Asia/Riyadh", currency: "SAR", dial_code: "+966", postal_prefix: "115" },
    GeoPlace { macro_region: 3, city: "Doha", state_region: "Ad Dawhah", country: "Qatar", country_code: "QA", continent: "Asia", timezone: "Asia/Qatar", currency: "QAR", dial_code: "+974", postal_prefix: "003" },
    GeoPlace { macro_region: 3, city: "Lusail", state_region: "Al Daayen", country: "Qatar", country_code: "QA", continent: "Asia", timezone: "Asia/Qatar", currency: "QAR", dial_code: "+974", postal_prefix: "004" },
    GeoPlace { macro_region: 3, city: "Muscat", state_region: "Muscat", country: "Oman", country_code: "OM", continent: "Asia", timezone: "Asia/Muscat", currency: "OMR", dial_code: "+968", postal_prefix: "100" },
    GeoPlace { macro_region: 3, city: "Amman", state_region: "Amman", country: "Jordan", country_code: "JO", continent: "Asia", timezone: "Asia/Amman", currency: "JOD", dial_code: "+962", postal_prefix: "111" },
    GeoPlace { macro_region: 3, city: "Tel Aviv", state_region: "Tel Aviv District", country: "Israel", country_code: "IL", continent: "Asia", timezone: "Asia/Jerusalem", currency: "ILS", dial_code: "+972", postal_prefix: "610" },

    // 4: South America (8)
    GeoPlace { macro_region: 4, city: "Sao Paulo", state_region: "Sao Paulo", country: "Brazil", country_code: "BR", continent: "South America", timezone: "America/Sao_Paulo", currency: "BRL", dial_code: "+55", postal_prefix: "013" },
    GeoPlace { macro_region: 4, city: "Rio de Janeiro", state_region: "Rio de Janeiro", country: "Brazil", country_code: "BR", continent: "South America", timezone: "America/Sao_Paulo", currency: "BRL", dial_code: "+55", postal_prefix: "200" },
    GeoPlace { macro_region: 4, city: "Buenos Aires", state_region: "Buenos Aires", country: "Argentina", country_code: "AR", continent: "South America", timezone: "America/Argentina/Buenos_Aires", currency: "ARS", dial_code: "+54", postal_prefix: "C10" },
    GeoPlace { macro_region: 4, city: "Santiago", state_region: "Santiago Metropolitan", country: "Chile", country_code: "CL", continent: "South America", timezone: "America/Santiago", currency: "CLP", dial_code: "+56", postal_prefix: "832" },
    GeoPlace { macro_region: 4, city: "Bogota", state_region: "Cundinamarca", country: "Colombia", country_code: "CO", continent: "South America", timezone: "America/Bogota", currency: "COP", dial_code: "+57", postal_prefix: "110" },
    GeoPlace { macro_region: 4, city: "Lima", state_region: "Lima", country: "Peru", country_code: "PE", continent: "South America", timezone: "America/Lima", currency: "PEN", dial_code: "+51", postal_prefix: "150" },
    GeoPlace { macro_region: 4, city: "Medellin", state_region: "Antioquia", country: "Colombia", country_code: "CO", continent: "South America", timezone: "America/Bogota", currency: "COP", dial_code: "+57", postal_prefix: "050" },
    GeoPlace { macro_region: 4, city: "Montevideo", state_region: "Montevideo", country: "Uruguay", country_code: "UY", continent: "South America", timezone: "America/Montevideo", currency: "UYU", dial_code: "+598", postal_prefix: "111" },

    // 5: Oceania & Africa (10)
    GeoPlace { macro_region: 5, city: "Melbourne", state_region: "Victoria", country: "Australia", country_code: "AU", continent: "Oceania", timezone: "Australia/Melbourne", currency: "AUD", dial_code: "+61", postal_prefix: "300" },
    GeoPlace { macro_region: 5, city: "Sydney", state_region: "New South Wales", country: "Australia", country_code: "AU", continent: "Oceania", timezone: "Australia/Sydney", currency: "AUD", dial_code: "+61", postal_prefix: "200" },
    GeoPlace { macro_region: 5, city: "Brisbane", state_region: "Queensland", country: "Australia", country_code: "AU", continent: "Oceania", timezone: "Australia/Brisbane", currency: "AUD", dial_code: "+61", postal_prefix: "400" },
    GeoPlace { macro_region: 5, city: "Perth", state_region: "Western Australia", country: "Australia", country_code: "AU", continent: "Oceania", timezone: "Australia/Perth", currency: "AUD", dial_code: "+61", postal_prefix: "600" },
    GeoPlace { macro_region: 5, city: "Auckland", state_region: "Auckland", country: "New Zealand", country_code: "NZ", continent: "Oceania", timezone: "Pacific/Auckland", currency: "NZD", dial_code: "+64", postal_prefix: "101" },
    GeoPlace { macro_region: 5, city: "Cape Town", state_region: "Western Cape", country: "South Africa", country_code: "ZA", continent: "Africa", timezone: "Africa/Johannesburg", currency: "ZAR", dial_code: "+27", postal_prefix: "800" },
    GeoPlace { macro_region: 5, city: "Johannesburg", state_region: "Gauteng", country: "South Africa", country_code: "ZA", continent: "Africa", timezone: "Africa/Johannesburg", currency: "ZAR", dial_code: "+27", postal_prefix: "200" },
    GeoPlace { macro_region: 5, city: "Nairobi", state_region: "Nairobi County", country: "Kenya", country_code: "KE", continent: "Africa", timezone: "Africa/Nairobi", currency: "KES", dial_code: "+254", postal_prefix: "001" },
    GeoPlace { macro_region: 5, city: "Casablanca", state_region: "Casablanca-Settat", country: "Morocco", country_code: "MA", continent: "Africa", timezone: "Africa/Casablanca", currency: "MAD", dial_code: "+212", postal_prefix: "200" },
    GeoPlace { macro_region: 5, city: "Lagos", state_region: "Lagos", country: "Nigeria", country_code: "NG", continent: "Africa", timezone: "Africa/Lagos", currency: "NGN", dial_code: "+234", postal_prefix: "100" },
];

#[rustfmt::skip]
const FIRST_NAMES: &[&str] = &[
    "Elena", "Marcus", "Priya", "Lucas", "Hannah", "Mateo", "Sofia", "Daniel", "Amina", "Liam",
    "Chloe", "Kenji", "Nadia", "Owen", "Maya", "Carlos", "Freya", "Noah", "Zara", "Julian",
    "Mei", "Samuel", "Clara", "Rafael", "Ingrid", "David", "Yuki", "Tessa", "Tariq", "Grace",
    "Leo", "Ananya", "Victor", "Mila", "Henrik", "Camila", "Ethan", "Layla", "Oliver", "Sora",
    "Isabella", "Gabriel", "Rohan", "Nora", "Felix", "Audrey", "Adrian", "Fatima", "Theo", "Linnea",
    "Sebastian", "Aria", "Kieran", "Valeria", "Jonas", "Naomi", "Diego", "Eleanor", "Arjun", "Beatrice",
    "Caleb", "Maren", "Hugo", "Sienna", "Koji", "Rachel", "Luka", "Amara", "Vincent", "Celine",
    "Nathan", "Talia", "Oscar", "Keiko", "Declan", "Paloma", "Simon", "Helena", "Ibrahim", "Esther",
];

#[rustfmt::skip]
const LAST_NAMES: &[&str] = &[
    "Vargas", "Chen", "Patel", "Lindqvist", "Okafor", "Moretti", "Nakamura", "Sullivan", "Kowalski", "Alvarez",
    "Bauer", "Mensah", "Dubois", "Sato", "Haddad", "Fernandez", "Novak", "Richter", "Kim", "Bennett",
    "Conti", "Silva", "Johansson", "Mehta", "Olsen", "Gomez", "Keller", "Tanaka", "Hassan", "Murphy",
    "Rossi", "Park", "Weber", "Castillo", "Larsen", "Gupta", "Fischer", "Reyes", "Muller", "Brooks",
    "Ferrari", "Ito", "Hansen", "Cruz", "Berg", "Nair", "Schneider", "Torres", "Schmidt", "Hayes",
    "Romano", "Watanabe", "Nilsen", "Morales", "Holm", "Desai", "Hoffmann", "Ortega", "Vogel", "Price",
    "Bianchi", "Kobayashi", "Eriksen", "Delgado", "Strand", "Iyer", "Krause", "Navarro", "Braun", "Foster",
    "Esposito", "Yamamoto", "Solberg", "Mendoza", "Dahl", "Rao", "Lehmann", "Herrera", "Frank", "Perry",
];

#[rustfmt::skip]
const ORG_PREFIXES: &[&str] = &[
    "Northstar", "Apex", "Cascade", "Meridian", "Vanguard", "Summit", "Cobalt", "Harbor", "Crestview", "Redwood",
    "Solstice", "Ironwood", "Bluewater", "Clearpath", "Keystone", "Stratos", "Pinnacle", "Alder", "Horizon", "Silverline",
    "Veridian", "Bridgeport", "Highland", "Vector", "Catalyst", "Oakridge", "Foundry", "Granite", "Beacon", "Sunbelt",
    "Riverbend", "Aether", "Cinder", "Kestrel", "Boreal", "Valence", "Monarch", "Waypoint", "Lumen", "Tidewater",
];

#[rustfmt::skip]
const ORG_ROOTS: &[&str] = &[
    "Systems", "Logistics", "Dynamics", "Analytics", "Ventures", "Industries", "Mobility", "Operations", "Solutions", "Labs",
    "Networks", "Studios", "Resources", "Commerce", "Supply", "Energy", "Engineering", "Capital", "Technologies", "Services",
    "Health", "Agritech", "Freight", "Cloud", "Materials", "Works", "Marine", "Aviation", "Motors", "Direct",
    "Retail", "Media", "Foods", "Bio", "Finance", "Digital", "Global", "Pacific", "Atlantic", "Continental",
];

#[rustfmt::skip]
const ORG_SUFFIXES: &[&str] = &[
    "Inc", "LLC", "Group", "Corp", "Co", "Holdings", "Partners", "Ltd",
    "GmbH", "BV", "SA", "AG", "PLC", "Enterprises", "Collective", "International",
];

const DOMAIN_TLDS: &[&str] = &["com", "io", "co", "net", "org", "ai", "tech", "eu"];

#[rustfmt::skip]
const STREET_NAMES: &[&str] = &[
    "Oakridge", "Maple", "Cedar", "Harborview", "Parkside", "Highland", "Riverfront", "Meadowbrook", "Pinecrest", "Lakeview",
    "Sycamore", "Willow", "Birchwood", "Chestnut", "Walnut", "Elmwood", "Spruce", "Hawthorn", "Laurel", "Magnolia",
    "Mercer", "Fremont", "Kensington", "Victoria", "Wellington", "Regent", "Belmont", "Claremont", "Ashford", "Alder",
    "Summit", "Prospect", "Franklin", "Madison", "Lincoln", "Jefferson", "Lexington", "Beacon", "Broad", "Market",
    "Commerce", "Exchange", "Foundry", "Station", "Bridge", "Harbor", "Bayview", "Sunset", "Canyon", "Valley",
];

const STREET_TYPES: &[&str] = &["St", "Ave", "Blvd", "Rd", "Ln", "Way", "Dr", "Pl", "Pkwy", "Ct"];

#[rustfmt::skip]
const JOB_TITLES: &[&str] = &[
    "Operations Manager", "Data Engineer", "Account Executive", "Product Manager", "Site Director",
    "Supply Chain Analyst", "Finance Controller", "Solutions Architect", "Customer Success Lead", "Quality Engineer",
    "Regional Director", "Staff Engineer", "Operations Analyst", "Compliance Specialist", "Logistics Coordinator",
    "Revenue Operations Lead", "Technical Program Manager", "Procurement Manager", "Analytics Manager", "Field Supervisor",
    "VP of Operations", "Head of Partnerships", "Senior Account Manager", "Platform Engineer", "Risk Analyst",
    "Territory Manager", "Clinical Coordinator", "Fleet Manager", "Inventory Planner", "Business Systems Analyst",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geo_macro_region_ranges_cover_dataset() {
        let mut cursor = 0;
        for (region, &(start, len)) in MACRO_REGION_RANGES.iter().enumerate() {
            assert_eq!(start, cursor);
            assert!(len >= 8);
            for place in &GEO_PLACES[start..start + len] {
                assert_eq!(place.macro_region, region);
            }
            cursor += len;
        }
        assert_eq!(cursor, GEO_PLACES.len());
    }

    #[test]
    fn row_context_is_coherent_and_block_aligned() {
        let ctx = RowContext::for_row(42, "entity_1", 7, Some(0), 3);
        let city =
            StringGenerator::Semantic { semantic: SemanticKind::City }.render(&ctx, "city", None, false, 0);
        let country = StringGenerator::Semantic { semantic: SemanticKind::Country }
            .render(&ctx, "country", None, false, 0);
        let location = StringGenerator::Semantic { semantic: SemanticKind::Location }
            .render(&ctx, "location", None, false, 0);
        assert_eq!(location, format!("{city}, {country}"));

        let first = StringGenerator::Semantic { semantic: SemanticKind::FirstName }
            .render(&ctx, "first", None, false, 0);
        let last = StringGenerator::Semantic { semantic: SemanticKind::LastName }
            .render(&ctx, "last", None, false, 0);
        let email =
            StringGenerator::Semantic { semantic: SemanticKind::Email }.render(&ctx, "email", None, false, 0);
        assert!(email.starts_with(&format!("{}.{}@", ascii_slug(&first), ascii_slug(&last))));

        // All rows in the same top_block land in the same macro-region, and different blocks differ.
        let b0: HashSet<usize> =
            (1..=30).map(|r| RowContext::for_row(42, "entity_1", r, Some(0), 3).geo().macro_region).collect();
        let b1: HashSet<usize> =
            (1..=30).map(|r| RowContext::for_row(42, "entity_1", r, Some(1), 3).geo().macro_region).collect();
        assert_eq!(b0.len(), 1);
        assert_eq!(b1.len(), 1);
        assert_ne!(b0, b1);
    }

    #[test]
    fn all_generator_variants_render_and_validate() {
        let ctx = RowContext::for_row(9, "activity_1", 12, None, 1);

        let pat = StringGenerator::Pattern { template: "INV-{A}{A}-{N}".to_owned() };
        let mut errs = Vec::new();
        pat.validate("pat", &mut errs);
        assert!(errs.is_empty(), "{errs:?}");
        let rendered_pat = pat.render(&ctx, "inv", Some(42), false, 0);
        assert!(rendered_pat.starts_with("INV-") && rendered_pat.ends_with("-0042"), "{rendered_pat}");

        let pool = StringGenerator::Pool {
            values: vec!["Silverstone".to_owned(), "Monza".to_owned(), "Suzuka".to_owned()],
        };
        pool.validate("pool", &mut errs);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(pool.render(&ctx, "circuit", Some(2), false, 0), "Monza");
        assert_eq!(pool.render(&ctx, "circuit", None, true, 0), "Suzuka #4");

        let grammar = StringGenerator::Grammar {
            template: "{city} {venue}".to_owned(),
            slots: BTreeMap::from([(
                "venue".to_owned(),
                vec!["Grand Prix".to_owned(), "Circuit".to_owned()],
            )]),
        };
        grammar.validate("grammar", &mut errs);
        assert!(errs.is_empty(), "{errs:?}");
        let rendered_grammar = grammar.render(&ctx, "event_name", None, true, 0);
        assert!(rendered_grammar.starts_with(ctx.geo().city), "{rendered_grammar}");
        assert!(
            rendered_grammar.ends_with("Grand Prix") || rendered_grammar.ends_with("Circuit"),
            "{rendered_grammar}"
        );
    }

    #[test]
    fn validator_rejects_bad_generators() {
        let mut errs = Vec::new();
        StringGenerator::Pattern { template: "NO_PLACEHOLDER".to_owned() }.validate("p", &mut errs);
        assert!(!errs.is_empty());

        errs.clear();
        StringGenerator::Grammar { template: "{missing_slot}".to_owned(), slots: BTreeMap::new() }
            .validate("g", &mut errs);
        assert!(!errs.is_empty());

        errs.clear();
        StringGenerator::Pool { values: vec!["only_one".to_owned()] }.validate("pool", &mut errs);
        assert!(!errs.is_empty());
    }

    #[test]
    fn generators_deserialize_from_llm_json() {
        let parse = |raw: &str| serde_json::from_str::<StringGenerator>(raw);
        assert_eq!(
            parse(r#"{"kind": "semantic", "type": "email"}"#).unwrap(),
            StringGenerator::Semantic { semantic: SemanticKind::Email }
        );
        assert_eq!(
            parse(r#"{"kind": "grammar", "template": "{city} Hub"}"#).unwrap(),
            StringGenerator::Grammar { template: "{city} Hub".to_owned(), slots: BTreeMap::new() }
        );
        assert!(parse(r#"{"kind": "semantic", "semantic": "not_a_kind"}"#).is_err());
        assert!(parse(r#"{"kind": "faker"}"#).is_err());
    }
}
