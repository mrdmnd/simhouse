//! One-call world generation: seed -> warehouse structure + dynamics (+ names & narrative) -> event log.

use serde_json::json;

use crate::error::{Result, invalid};
use crate::naming::{
    NameMap, NameMode, Namer, apply_naming, named_map, neutral_map, pick_hint, rename_result,
};
use crate::narrative::{
    NarrativeMode, NarrativeOutcome, NarrativePlanner, NarrativeStats, NarrativeTimeline,
    compile_timeline_from_public, render_timeline_public,
};
use crate::rng::{Rng, Stream};
use crate::sim::RandomSimulator;
use crate::store::result::SimulationResult;
use crate::time::Ts;
use crate::warehouse::prior::WorldPrior;
use crate::warehouse::{RandomWorldSpec, sample_random_spec_with_evolution};

#[must_use]
pub fn default_start() -> Ts {
    Ts::from_ymd(2024, 1, 1)
}

/// Everything [`generate`] needs besides the seed.
pub struct GenerateOptions<'a> {
    pub n_tables: Option<usize>,
    pub prior: Option<WorldPrior>,
    pub namer: Option<&'a dyn Namer>,
    pub names: NameMode,
    pub narrative_mode: NarrativeMode,
    pub narrative_planner: Option<&'a dyn NarrativePlanner>,
    /// Optional explicit narrative timeline (overrides `narrative_mode` when provided).
    pub narrative_timeline: Option<NarrativeTimeline>,
    pub start: Ts,
    pub days: f64,
}

impl Default for GenerateOptions<'_> {
    fn default() -> Self {
        GenerateOptions {
            n_tables: None,
            prior: None,
            namer: None,
            names: NameMode::Neutral,
            narrative_mode: NarrativeMode::Off,
            narrative_planner: None,
            narrative_timeline: None,
            start: default_start(),
            days: 365.0,
        }
    }
}

fn narrative_config_json(
    outcome: &NarrativeOutcome,
    spec: &RandomWorldSpec,
    names: &NameMap,
    start: Ts,
    stats: &NarrativeStats,
) -> serde_json::Value {
    let mut rendered = render_timeline_public(&outcome.timeline, spec, names);
    if let Some(beats) = rendered.get_mut("beats").and_then(serde_json::Value::as_array_mut) {
        for (beat_json, beat) in beats.iter_mut().zip(&outcome.timeline.beats) {
            if let Some(obj) = beat_json.as_object_mut() {
                obj.insert("occurred_at".to_owned(), json!(start.plus_days(beat.day).to_iso()));
            }
        }
    }
    json!({
        "mode": outcome.mode,
        "model": outcome.model,
        "attempts": outcome.attempts,
        "arcs": rendered["arcs"],
        "beats": rendered["beats"],
        "stats": stats,
    })
}

/// Sample a warehouse world from `seed` and simulate `days` of history.
///
/// With a `namer`, an LLM names the schema and sets value ranges; `names` picks the rendering
/// (`named` or `neutral` — identical underlying events, different labels).
///
/// Structure, dynamics, calibration, naming, narrative, and event randomness use independent
/// streams of `seed`, so changing `days` never changes the world or any earlier event.
pub fn generate(seed: u64, options: &GenerateOptions<'_>) -> Result<SimulationResult> {
    if !(options.days.is_finite() && options.days >= 0.0) {
        return invalid("days must be a non-negative number");
    }
    if options.names != NameMode::Neutral && options.namer.is_none() {
        return invalid(format!("names={} needs a namer", options.names));
    }

    let mut structure_rng = Rng::new(seed, Stream::Structure);
    let mut params_rng = Rng::new(seed, Stream::Params);
    let start = options.start;
    let end = start.plus_days(options.days);

    let prior = options.prior.clone().unwrap_or_default();
    let mut naming_rng = Rng::new(seed, Stream::Naming);
    let include_evolution =
        options.narrative_mode == NarrativeMode::Planned && options.narrative_timeline.is_none();
    let mut spec = sample_random_spec_with_evolution(
        &mut structure_rng,
        &mut params_rng,
        &prior,
        options.n_tables,
        include_evolution,
    )?;
    let outcome = match options.namer {
        Some(namer) => {
            let outcome = namer.name(&spec, pick_hint(&mut naming_rng))?;
            spec = apply_naming(&spec, &outcome.naming)?;
            Some(outcome)
        }
        None => None,
    };
    let spec = spec.calibrate(&mut Rng::new(seed, Stream::Calibration), prior.calibration_samples)?;
    let planning_names = match &outcome {
        Some(o) => named_map(&spec, &o.naming)?,
        None => neutral_map(&spec)?,
    };
    let final_names = match (&outcome, options.names) {
        (None, _) | (_, NameMode::Neutral) => neutral_map(&spec)?,
        (Some(_), NameMode::Named) => planning_names.clone(),
    };
    let mut config = json!({
        "prior": prior,
        "spec": spec,
        "naming": outcome.as_ref().map(crate::naming::NamingOutcome::to_json),
    });

    let planned = if let Some(custom_tl) = &options.narrative_timeline {
        let compiled = compile_timeline_from_public(custom_tl, &spec, &planning_names, options.days)
            .map_err(|errs| crate::error::Error::Narrative(errs.join("; ")))?;
        Some(NarrativeOutcome {
            mode: NarrativeMode::Planned,
            model: "custom".to_owned(),
            timeline: compiled,
            attempts: 1,
        })
    } else {
        match options.narrative_mode {
            NarrativeMode::Off => None,
            NarrativeMode::Planned => {
                let Some(planner) = options.narrative_planner else {
                    return invalid("narrative=planned needs a narrative_planner");
                };
                let mut plan_rng = Rng::new(seed, Stream::Narrative);
                Some(planner.plan(&spec, &planning_names, options.days, &mut plan_rng)?)
            }
        }
    };

    let mut sim = RandomSimulator::new(spec.clone(), seed, start, None)?;
    if let Some(planned) = &planned {
        sim.load_timeline(&planned.timeline)?;
    }
    sim.step_until(end)?;
    if let Some(planned) = &planned
        && let serde_json::Value::Object(ref mut map) = config
    {
        map.insert(
            "narrative".to_owned(),
            narrative_config_json(planned, &spec, &final_names, start, sim.narrative_stats()),
        );
    }
    sim.set_config(config);
    let result = sim.finish(end)?;
    rename_result(result, &spec, &final_names)
}
