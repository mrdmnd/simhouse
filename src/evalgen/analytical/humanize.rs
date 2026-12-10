//! LLM question humanizer for compiled analytical tasks.
//!
//! Sits between deterministic IR compilation (`compiler`) and Solvability Audit (`audit`).
//! Rewrites each compiler-generated canonical specification into a short, natural stakeholder
//! question while enforcing a strict information barrier:
//!
//! - The humanizer **never** sees `gold_sql`, `elicited_beat_ids`, `intervention_types`,
//!   warehouse table names, or the narrative dossier, so it cannot leak planted traps.
//! - The original compiler wording is preserved in `canonical_question` for inspection.
//! - Downstream Solvability Audit verifies that the rewritten question still uniquely specifies
//!   `gold_df`.

use std::fmt::Write as _;
use std::path::PathBuf;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::error::{Error, Result};
use crate::llm::{ChatModel, DiskCache, ReasoningEffort, retry_validated};

use super::AnalyticalTaskProposal;

const HUMANIZER_CACHE_VERSION: &str = "analytical_humanizer_v2";

const HUMANIZER_SYSTEM_PROMPT: &str = "\
You rewrite formal analytics specifications into short, natural questions that a real business \
stakeholder (VP, PM, finance lead, or ops manager) would ask an analyst in Slack or email.

Style guidelines:
- Write 1 short, natural sentence. Sound like a human stakeholder, NOT a SQL spec.
- Avoid robotic phrasing like 'From 2024-01-01 through 2024-09-12 (UTC)', 'For each UTC calendar \
month', or 'divided by'. Instead, use natural business phrasing ('monthly', 'per reservation', \
'quoted nightly rate', 'fulfillment rate').
- Omit the default full-history date range and '(UTC)' — the analyst already knows to cover all \
available history in UTC unless a narrower window (like a specific cutoff date, H1 vs H2, or \
30-day window) is part of the question.
- Keep it unambiguous without spelling out SQL mechanics:
  - Preserve any narrow/custom date cutoff, numeric threshold, or cohort window.
  - Preserve single-quoted literal labels verbatim (e.g. 'Unassigned', 'fulfilled').
  - Preserve key semantic qualifiers like 'current' (never replace 'current' with 'all'), \
'point-in-time', 'resolved', or 'median vs mean'.
- Do NOT include output formatting, column lists, rounding, or sorting instructions.
- Do NOT mention SQL, database tables, migrations, duplicates, or data quality caveats.

Examples:
- Spec: \"From 2024-01-01 through 2024-09-12 (UTC), what was the monthly ratio of total evaluated \
nightly rate usd (rate plan quote events) divided by room reservations count?\"
  Good: \"How has total quoted nightly rate per room reservation trended month over month?\"
- Spec: \"Which rate plans inventory guarantee tier had the highest average evaluated nightly rate \
usd for rate plan quote events?\"
  Good: \"Which inventory guarantee tier is getting quoted the highest nightly rates on average?\"
- Spec: \"Which calendar month had the lowest 'fulfilled' rate among resolved room upgrade requests?\"
  Good: \"Which month had our lowest 'fulfilled' rate on resolved room upgrade requests?\"
- Spec: \"As of 2024-09-12 (UTC), what is our current total instant book allotment count across \
rate plans by inventory guarantee tier?\"
  Good: \"What's our current total instant-book allotment by inventory guarantee tier?\"

Respond with a single JSON object: {\"question\": \"...\"}.";

/// Configuration for the analytical question humanizer.
#[derive(Clone, Debug)]
pub struct HumanizeConfig {
    pub reasoning_effort: Option<ReasoningEffort>,
    pub max_attempts: usize,
    pub cache_dir: Option<PathBuf>,
}

impl Default for HumanizeConfig {
    fn default() -> Self {
        HumanizeConfig {
            reasoning_effort: Some(ReasoningEffort::Low),
            max_attempts: 3,
            cache_dir: None,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct HumanizedPayload {
    question: String,
}

/// Extract single-quoted literal tokens (e.g. `'Unassigned'`, `'completed'`) from a spec string.
fn extract_single_quoted_literals(text: &str) -> Vec<String> {
    let mut literals = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            // Ignore possessives/contractions (e.g., "record's") before scanning for a closing quote.
            let preceded_by_ident = i > 0 && bytes[i - 1].is_ascii_alphanumeric();
            if preceded_by_ident {
                i += 1;
                continue;
            }
            if let Some(rel_end) = text[i + 1..].find('\'') {
                let end = i + 1 + rel_end;
                let inner = &text[i + 1..end];
                if !inner.is_empty() && inner.len() <= 48 && !inner.contains(' ') {
                    let quoted = format!("'{inner}'");
                    if !literals.contains(&quoted) {
                        literals.push(quoted);
                    }
                }
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }
    literals
}

fn validate_humanized_question(
    raw: &Json,
    canonical: &str,
) -> std::result::Result<String, Vec<String>> {
    let Some(q) = raw.get("question").and_then(Json::as_str).map(str::trim) else {
        return Err(vec!["response JSON must contain a string field `question`".to_owned()]);
    };

    let mut errors = Vec::new();
    if q.len() < 15 {
        errors.push("`question` is too short (< 15 chars)".to_owned());
    }
    if q.len() > 600 {
        errors.push("`question` is too long (> 600 chars); keep it to 1-2 short sentences".to_owned());
    }

    let lower = q.to_ascii_lowercase();
    for forbidden in [
        "select ",
        "return one row",
        "return a single",
        "ordered chronologically",
        "ordered alphabetically",
        "rounded to ",
    ] {
        if lower.contains(forbidden) {
            errors.push(format!(
                "remove formatting/SQL phrasing `{forbidden}` — output format is supplied separately"
            ));
        }
    }

    for lit in extract_single_quoted_literals(canonical) {
        if !q.contains(&lit) {
            errors.push(format!("preserve the exact literal {lit} from the specification"));
        }
    }

    if errors.is_empty() {
        Ok(q.to_owned())
    } else {
        Err(errors)
    }
}

fn build_humanize_prompt(
    domain: &str,
    task: &AnalyticalTaskProposal,
    canonical: &str,
    feedback: &[String],
) -> String {
    let mut prompt = String::new();
    let _ = writeln!(prompt, "Business domain: {domain}");
    let _ = writeln!(prompt, "Task style: {:?}", task.task_style);
    let _ = writeln!(prompt, "Canonical specification:\n{canonical}");
    let _ = writeln!(
        prompt,
        "\nExpected output contract (for context only — do NOT repeat formatting/sorting rules in the question):\n{}",
        serde_json::to_string_pretty(&task.output_contract).unwrap_or_default()
    );
    if !feedback.is_empty() {
        let _ = writeln!(prompt, "\nFix the following issues from your previous attempt:");
        for err in feedback {
            let _ = writeln!(prompt, "- {err}");
        }
    }
    let _ = writeln!(prompt, "\nReturn JSON: {{\"question\": \"...\"}}");
    prompt
}

/// Humanize a single analytical task's question while preserving its canonical spec in
/// [`AnalyticalTaskProposal::canonical_question`].
pub fn humanize_analytical_task(
    domain: &str,
    task: &AnalyticalTaskProposal,
    chat: &dyn ChatModel,
    cfg: &HumanizeConfig,
) -> Result<AnalyticalTaskProposal> {
    let canonical = task.canonical_question.as_deref().unwrap_or(&task.question);
    let cache_key = json!({
        "version": HUMANIZER_CACHE_VERSION,
        "model": chat.identity(),
        "domain": domain,
        "task_style": task.task_style,
        "canonical_question": canonical,
        "output_contract": &task.output_contract,
    });

    let payload: HumanizedPayload = DiskCache::get_or_compute(
        cfg.cache_dir.as_deref(),
        &cache_key,
        Error::EvalGen,
        || {
            let (question, _attempts) = retry_validated(
                chat,
                HUMANIZER_SYSTEM_PROMPT,
                cfg.reasoning_effort,
                cfg.max_attempts,
                |feedback| build_humanize_prompt(domain, task, canonical, feedback),
                |raw| validate_humanized_question(&raw, canonical),
                |errs| {
                    Error::EvalGen(format!(
                        "humanizer failed validation for {}: {}",
                        task.task_id,
                        errs.join("; ")
                    ))
                },
            )?;
            Ok(HumanizedPayload { question })
        },
    )?;

    let mut out = task.clone();
    out.canonical_question = Some(canonical.to_owned());
    out.question = payload.question;
    Ok(out)
}

/// Humanize a batch of analytical tasks in parallel.
pub fn humanize_analytical_batch(
    domain: &str,
    tasks: &[AnalyticalTaskProposal],
    chat: &dyn ChatModel,
    cfg: &HumanizeConfig,
) -> Result<Vec<AnalyticalTaskProposal>> {
    tasks
        .par_iter()
        .map(|task| humanize_analytical_task(domain, task, chat, cfg))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::evalgen::analytical::{ColumnRoleSpec, OutputContract, TaskStyle};
    use crate::time::Ts;

    struct MockChat {
        replies: Mutex<Vec<Json>>,
        seen_prompts: Mutex<Vec<String>>,
    }

    impl MockChat {
        fn new(replies: Vec<Json>) -> Self {
            MockChat { replies: Mutex::new(replies), seen_prompts: Mutex::new(Vec::new()) }
        }
    }

    impl ChatModel for MockChat {
        fn identity(&self) -> String {
            "mock-humanizer".to_owned()
        }

        fn complete_json(&self, _system: &str, user: &str) -> Result<Json> {
            self.seen_prompts.lock().expect("lock").push(user.to_owned());
            let mut guard = self.replies.lock().expect("lock");
            if guard.is_empty() {
                return Err(Error::Llm("mock exhausted".to_owned()));
            }
            Ok(guard.remove(0))
        }
    }

    fn sample_task() -> AnalyticalTaskProposal {
        AnalyticalTaskProposal {
            task_id: "ir_001".to_owned(),
            task_style: TaskStyle::KpiRollup,
            snapshot_ids: vec!["s000".to_owned()],
            anchor: Ts(1_767_225_600),
            question: "From 2026-01-01 through 2026-11-06 (UTC), how many total orders occurred for each customer tier (labeling unattributed records as 'Unassigned')?".to_owned(),
            canonical_question: None,
            output_contract: OutputContract {
                grain: "one row per tier".to_owned(),
                columns: vec![
                    ColumnRoleSpec { role: "tier".to_owned(), dtype: "string".to_owned(), description: String::new() },
                    ColumnRoleSpec { role: "total_count".to_owned(), dtype: "int".to_owned(), description: String::new() },
                ],
                ordered: true,
                order_by_roles: vec!["tier".to_owned()],
                rtol: 1e-3,
                atol: 1e-6,
                allow_percent_scale: false,
            },
            gold_sql: "SELECT SECRET_TRAP_CTE FROM orders_v2".to_owned(),
            gold_row_count: 4,
            gold_columns: vec!["tier".to_owned(), "total_count".to_owned()],
            elicited_beat_ids: vec!["b_secret_fk_outage".to_owned()],
            intervention_types: vec!["fk_outage".to_owned()],
            trap_count: 1,
        }
    }

    #[test]
    fn humanizer_rewrites_hides_traps_and_retries_validation() {
        let task = sample_task();
        let chat = MockChat::new(vec![
            // First attempt drops 'Unassigned' and includes formatting instruction -> rejected.
            json!({
                "question": "How many orders came from each customer tier from Jan 1 through Nov 6, 2026 (UTC)? Return one row per tier."
            }),
            // Second attempt is clean and preserves 'Unassigned'.
            json!({
                "question": "How do total orders break down by customer tier from Jan 1 through Nov 6, 2026 (UTC), grouping unattributed orders under 'Unassigned'?"
            }),
        ]);

        let out = humanize_analytical_task("ecommerce", &task, &chat, &HumanizeConfig::default())
            .expect("humanize succeeds on retry");

        assert_eq!(out.canonical_question.as_deref(), Some(task.question.as_str()));
        assert!(out.question.contains("'Unassigned'"));
        assert!(!out.question.to_ascii_lowercase().contains("return one row"));

        // Verify strict information barrier: gold_sql and beat metadata were never sent.
        let prompts = chat.seen_prompts.lock().expect("lock");
        assert_eq!(prompts.len(), 2);
        for p in prompts.iter() {
            assert!(!p.contains("SECRET_TRAP_CTE"));
            assert!(!p.contains("b_secret_fk_outage"));
            assert!(!p.contains("fk_outage"));
            assert!(!p.contains("orders_v2"));
        }
    }

    #[test]
    fn extract_quoted_literals_ignores_possessives() {
        let lits = extract_single_quoted_literals(
            "What was the 'completed' rate for each record's cohort (labeling missing as 'Unassigned')?",
        );
        assert_eq!(lits, vec!["'completed'".to_owned(), "'Unassigned'".to_owned()]);
    }
}
