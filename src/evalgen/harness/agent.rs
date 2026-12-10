//! The shared multi-turn warehouse exploration loop and its `sql` / `python` tools.

use std::time::Instant;

use serde_json::{Value as Json, json};

use crate::error::Error;
use crate::llm::{ChatMessage, ReasoningEffort, ToolChatModel, ToolDef};

use super::{
    MontySandboxConfig, SnapshotMount, SqlExecutor, ToolStatus, TraceEvent, TraceSink, run_monty_python,
    truncate_chars,
};

pub(crate) struct AgentLoopOpts<'a> {
    pub system_prompt: &'a str,
    pub user_prompt: String,
    pub empty_nudge: &'a str,
    pub submit_tool: ToolDef,
    pub enable_python: bool,
    pub max_turns: usize,
    pub max_sql_rows: usize,
    pub max_sql_chars: usize,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Optional observer that receives every prompt, assistant turn, and tool result.
    pub trace: Option<TraceSink<'a>>,
}

pub(crate) enum AgentStop<T> {
    Submitted { value: T, turns: usize, sql_queries: usize, python_calls: usize },
    Exhausted { turns: usize, sql_queries: usize },
    LlmError { error: Error, turns: usize, sql_queries: usize },
}

/// Shared multi-turn warehouse exploration & validated-submission loop used by both Track 1
/// (`ForecastProposer`) and Track 2 (`run_sql_solver` / Solvability Audit verifier).
pub(crate) fn run_warehouse_agent<T>(
    chat: &dyn ToolChatModel,
    snapshots: &[SnapshotMount],
    sql: &dyn SqlExecutor,
    opts: AgentLoopOpts<'_>,
    mut on_submit: impl FnMut(&Json) -> std::result::Result<T, String>,
) -> AgentStop<T> {
    let submit_name = opts.submit_tool.name.clone();
    let mut tools = vec![sql_tool_def()];
    if opts.enable_python {
        tools.push(python_tool_def());
    }
    tools.push(opts.submit_tool);
    let available_names: String = tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", ");

    let emit = |event: TraceEvent| {
        if let Some(sink) = opts.trace {
            sink(&event);
        }
    };
    emit(TraceEvent::Prompt {
        system: opts.system_prompt.to_owned(),
        user: opts.user_prompt.clone(),
        tools: tools.iter().map(|t| t.name.clone()).collect(),
    });

    let mut messages =
        vec![ChatMessage::System(opts.system_prompt.to_owned()), ChatMessage::User(opts.user_prompt.clone())];
    let max_turns = opts.max_turns.max(1);
    let mut sql_queries = 0usize;
    let mut python_calls = 0usize;

    for turn in 1..=max_turns {
        let started = Instant::now();
        let reply = match chat.complete_tools(&messages, &tools, opts.reasoning_effort) {
            Ok(r) => r,
            Err(error) => {
                emit(TraceEvent::LlmError { turn, message: error.to_string() });
                return AgentStop::LlmError { error, turns: turn, sql_queries };
            }
        };
        emit(TraceEvent::Assistant {
            turn,
            content: reply.content.clone(),
            reasoning: reply.reasoning.clone(),
            reasoning_tokens: reply.reasoning_tokens,
            tool_calls: reply.tool_calls.clone(),
            elapsed_ms: elapsed_ms(started),
        });
        let calls = reply.tool_calls.clone();
        messages.push(ChatMessage::Assistant { content: reply.content, tool_calls: reply.tool_calls });

        if calls.is_empty() {
            emit(TraceEvent::Nudge { turn, content: opts.empty_nudge.to_owned() });
            messages.push(ChatMessage::User(opts.empty_nudge.to_owned()));
            continue;
        }

        for call in calls {
            let tool_started = Instant::now();
            let (content, status) = match call.name.as_str() {
                "sql" => {
                    sql_queries += 1;
                    let query = call.arguments.get("query").and_then(Json::as_str).unwrap_or("");
                    match sql.execute(snapshots, query, opts.max_sql_rows) {
                        Ok(res) => (res.render_table(opts.max_sql_chars), ToolStatus::Ok),
                        Err(e) => (truncate_chars(&e.to_string(), opts.max_sql_chars), ToolStatus::Error),
                    }
                }
                "python" if opts.enable_python => {
                    python_calls += 1;
                    let code = call.arguments.get("code").and_then(Json::as_str).unwrap_or("");
                    let out = run_monty_python(
                        snapshots,
                        sql,
                        code,
                        &MontySandboxConfig {
                            max_output_chars: opts.max_sql_chars,
                            ..MontySandboxConfig::default()
                        },
                    );
                    (out, ToolStatus::Ok)
                }
                name if name == submit_name => match on_submit(&call.arguments) {
                    Ok(value) => {
                        emit(TraceEvent::ToolResult {
                            turn,
                            tool_call_id: call.id,
                            name: call.name,
                            status: ToolStatus::Submitted,
                            content: "Submission accepted.".to_owned(),
                            elapsed_ms: elapsed_ms(tool_started),
                        });
                        return AgentStop::Submitted { value, turns: turn, sql_queries, python_calls };
                    }
                    Err(feedback) => (feedback, ToolStatus::Rejected),
                },
                other => (
                    format!("Unknown tool '{other}'. Available tools: {available_names}."),
                    ToolStatus::Error,
                ),
            };
            emit(TraceEvent::ToolResult {
                turn,
                tool_call_id: call.id.clone(),
                name: call.name.clone(),
                status,
                content: content.clone(),
                elapsed_ms: elapsed_ms(tool_started),
            });
            messages.push(ChatMessage::Tool { tool_call_id: call.id, name: call.name, content });
        }
    }

    AgentStop::Exhausted { turns: max_turns, sql_queries }
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Shared `sql(query)` tool definition exposed to both Forecast and Analytical proposer agents.
pub(crate) fn sql_tool_def() -> ToolDef {
    ToolDef {
        name: "sql".to_owned(),
        description: "Run a single read-only DuckDB SELECT/WITH/DESCRIBE/SUMMARIZE query against \
            the current production warehouse snapshot (`main` / bare table names, UTC session \
            timezone, plus `timestamps`)."
            .to_owned(),
        parameters: json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Single read-only DuckDB SQL query."
                }
            },
            "required": ["query"]
        }),
    }
}

/// Sandboxed `python(code)` tool backed by Pydantic Monty (pure-Rust Python VM with zero host
/// filesystem/network/env access) exposed to proposer agents (Forecast & Analytical).
pub(crate) fn python_tool_def() -> ToolDef {
    ToolDef {
        name: "python".to_owned(),
        description: "Run a pure-Python snippet inside a secure Monty sandbox (no filesystem, no \
            network, no pandas/numpy; 10s CPU limit, max 32 SQL calls). Pre-bound globals: \
            `query(sql, max_rows=200) -> list[dict]` (runs read-only DuckDB SQL against the \
            current snapshot in UTC), `tables: list[str]`, and `anchor: str`. Standard library \
            modules like `math`, `json`, `re`, `statistics`, `datetime`, `collections`, and \
            `itertools` are available. Use `print(...)` to output results."
            .to_owned(),
        parameters: json!({
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Pure-Python code to execute in the Monty sandbox. Use `query(sql)` for DuckDB aggregations and `print(...)` to inspect results."
                }
            },
            "required": ["code"]
        }),
    }
}
