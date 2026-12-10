//! Structured, serializable events describing one run of the warehouse agent loop.
//!
//! The loop in [`super::agent`] emits one event per prompt, assistant turn, and tool result so a
//! caller (e.g. `simhouse run` feeding the browser) can render a full transcript as it happens.

use serde::Serialize;

use crate::llm::ToolCall;

/// Outcome category of a single tool invocation inside the agent loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolStatus {
    /// The tool ran and returned output.
    Ok,
    /// The tool failed (SQL error, unknown tool, ...); the error text is the content.
    Error,
    /// A submission was rejected by validation; the content is the feedback sent to the model.
    Rejected,
    /// A submission was accepted and the episode ends.
    Submitted,
}

/// One event in an agent run transcript.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TraceEvent {
    /// The initial system and user prompts and the names of the tools exposed to the model.
    Prompt { system: String, user: String, tools: Vec<String> },
    /// One assistant reply: free text, optional chain-of-thought reasoning, and/or tool calls.
    Assistant {
        turn: usize,
        content: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        reasoning: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        reasoning_tokens: Option<u64>,
        tool_calls: Vec<ToolCall>,
        elapsed_ms: u64,
    },
    /// The result of executing one tool call.
    ToolResult {
        turn: usize,
        tool_call_id: String,
        name: String,
        status: ToolStatus,
        content: String,
        elapsed_ms: u64,
    },
    /// A harness-injected user message nudging the model when it replied without a tool call.
    Nudge { turn: usize, content: String },
    /// The model call itself failed (HTTP error, bad JSON, ...), ending the run.
    LlmError { turn: usize, message: String },
}

/// Callback receiving each [`TraceEvent`] as it is produced.
pub type TraceSink<'a> = &'a dyn Fn(&TraceEvent);
