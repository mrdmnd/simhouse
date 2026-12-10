//! Shared LLM JSON-completion client, on-disk SHA-256 cache, and validation-retry helper.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};
pub use crate::io::write_atomic_json;

pub const DEFAULT_MODEL: &str = "openai/gpt-6-luna";
pub const OPENROUTER_URL: &str = "https://openrouter.ai/api/v1";
pub const LLM_MODEL_ENV: &str = "SIMHOUSE_LLM_MODEL";
pub const API_KEY_ENV: &str = "OPENROUTER_API_KEY";
pub const CACHE_DIR_ENV: &str = "SIMHOUSE_CACHE_DIR";

const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_TRANSIENT_RETRIES: usize = 5;
/// Explicit output token cap so `OpenRouter` does not reserve the entire model
/// context window against the account's in-flight budget ceiling on parallel calls.
const DEFAULT_MAX_TOKENS: u32 = 8192;

fn is_transient_status(code: u16) -> bool {
    matches!(code, 429 | 500 | 502 | 503 | 504)
}

fn is_transient_json_error(error: &Json) -> bool {
    error.get("code").and_then(Json::as_u64).is_some_and(|c| u16::try_from(c).is_ok_and(is_transient_status))
}

fn transient_backoff(attempt: usize) -> Duration {
    Duration::from_secs(2u64.saturating_pow(attempt as u32).min(20))
}

/// Requested reasoning effort for a single LLM call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::None => "none",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
        }
    }

    fn step_down(self) -> Option<Self> {
        match self {
            ReasoningEffort::None => Some(ReasoningEffort::Low),
            ReasoningEffort::Low | ReasoningEffort::Medium | ReasoningEffort::High => None,
        }
    }
}

/// A chat model that answers with a JSON object. Must be `Send + Sync` so parallel per-table
/// naming stages and multi-seed batch runs can share one client.
pub trait ChatModel: Send + Sync {
    /// Identifies the model in cache keys and saved metadata.
    fn identity(&self) -> String;
    fn complete_json(&self, system: &str, user: &str) -> Result<Json>;
    /// Optional reasoning-effort hint for reasoning-capable models; defaults to [`Self::complete_json`].
    fn complete_json_with_effort(
        &self,
        system: &str,
        user: &str,
        _effort: Option<ReasoningEffort>,
    ) -> Result<Json> {
        self.complete_json(system, user)
    }
}

/// Whether `OPENROUTER_API_KEY` is currently set to a non-empty value.
#[must_use]
pub fn has_api_key() -> bool {
    std::env::var(API_KEY_ENV).is_ok_and(|k| !k.is_empty())
}

/// Minimal `OpenRouter` `/chat/completions` client with JSON-object replies.
///
/// Configure with `OPENROUTER_API_KEY` and `SIMHOUSE_LLM_MODEL` (an `OpenRouter` model slug
/// such as `openai/gpt-6-luna`).
pub struct OpenRouterChat {
    pub model: String,
    api_key: String,
    agent: ureq::Agent,
}

impl OpenRouterChat {
    /// A client for `model` (default: `$SIMHOUSE_LLM_MODEL`, then [`DEFAULT_MODEL`]),
    /// keyed by `$OPENROUTER_API_KEY`.
    pub fn new(model: Option<String>) -> Result<Self> {
        Self::with_key(model, std::env::var(API_KEY_ENV).ok())
    }

    /// Like [`OpenRouterChat::new`], with the API key given explicitly.
    pub fn with_key(model: Option<String>, api_key: Option<String>) -> Result<Self> {
        let Some(api_key) = api_key.filter(|k| !k.is_empty()) else {
            return Err(Error::Llm(format!("Set {API_KEY_ENV} to enable LLM calls")));
        };
        let model = model
            .or_else(|| std::env::var(LLM_MODEL_ENV).ok().filter(|m| !m.is_empty()))
            .unwrap_or_else(|| DEFAULT_MODEL.to_owned());
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(REQUEST_TIMEOUT))
            .http_status_as_error(false)
            .build();
        Ok(OpenRouterChat { model, api_key, agent: ureq::Agent::new_with_config(config) })
    }

    fn send_chat(
        &self,
        mut body: Json,
        mut effort: Option<ReasoningEffort>,
        require_params_without_effort: bool,
    ) -> Result<Json> {
        let failed = |e: ureq::Error| Error::Llm(e.to_string());
        loop {
            if let Some(obj) = body.as_object_mut() {
                obj.remove("reasoning");
                obj.remove("provider");
            }
            if let Some(eff) = effort {
                body["reasoning"] = match eff {
                    ReasoningEffort::None => json!({"effort": eff.as_str()}),
                    _ => json!({"effort": eff.as_str(), "exclude": false}),
                };
            } else if require_params_without_effort {
                body["provider"] = json!({"require_parameters": true});
            }

            let mut stepped_down = false;
            for attempt in 0..=MAX_TRANSIENT_RETRIES {
                let mut resp = self
                    .agent
                    .post(format!("{OPENROUTER_URL}/chat/completions"))
                    .header("Authorization", format!("Bearer {}", self.api_key))
                    .header("X-Title", "simhouse")
                    .send_json(&body)
                    .map_err(failed)?;
                let status = resp.status();
                let code = status.as_u16();
                if is_transient_status(code) && attempt < MAX_TRANSIENT_RETRIES {
                    let _ = resp.body_mut().read_to_string();
                    std::thread::sleep(transient_backoff(attempt));
                    continue;
                }
                if !status.is_success() {
                    let detail = resp.body_mut().read_to_string().unwrap_or_default();
                    if let Some(current) = effort
                        && matches!(code, 400 | 404 | 422)
                    {
                        effort = current.step_down();
                        stepped_down = true;
                        break;
                    }
                    let detail: String = detail.chars().take(500).collect();
                    return Err(Error::Llm(format!("HTTP {status}: {detail}")));
                }
                let payload: Json = resp.body_mut().read_json().map_err(failed)?;
                if let Some(error) = payload.get("error") {
                    if is_transient_json_error(error) && attempt < MAX_TRANSIENT_RETRIES {
                        std::thread::sleep(transient_backoff(attempt));
                        continue;
                    }
                    return Err(Error::Llm(error.to_string()));
                }
                return Ok(payload);
            }
            if !stepped_down {
                return Err(Error::Llm("transient HTTP failure".to_owned()));
            }
        }
    }

    fn post_json(&self, system: &str, user: &str, effort: Option<ReasoningEffort>) -> Result<Json> {
        let body = json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": DEFAULT_MAX_TOKENS,
            "response_format": {"type": "json_object"},
        });
        let payload = self.send_chat(body, effort, true)?;
        let Some(content) = payload.pointer("/choices/0/message/content").and_then(Json::as_str) else {
            return Err(Error::Llm("reply had no message content".to_owned()));
        };
        let content = content.trim();
        let content =
            content.strip_prefix("```json").or_else(|| content.strip_prefix("```")).unwrap_or(content);
        let content = content.strip_suffix("```").unwrap_or(content);
        let parsed: Json = serde_json::from_str(content).map_err(|_| {
            Error::Llm(format!("reply was not JSON: {}", content.chars().take(500).collect::<String>()))
        })?;
        if !parsed.is_object() {
            return Err(Error::Llm("reply was not a JSON object".to_owned()));
        }
        Ok(parsed)
    }

    fn post_tools(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDef],
        effort: Option<ReasoningEffort>,
    ) -> Result<ToolChatResponse> {
        let mut body = json!({
            "model": self.model,
            "messages": messages.iter().map(ChatMessage::to_openai_json).collect::<Vec<_>>(),
            "max_tokens": DEFAULT_MAX_TOKENS,
        });
        if !tools.is_empty() {
            body["tools"] = Json::Array(tools.iter().map(ToolDef::to_openai_json).collect());
            body["tool_choice"] = json!("auto");
        }
        let payload = self.send_chat(body, effort, false)?;
        let Some(msg) = payload.pointer("/choices/0/message") else {
            return Err(Error::Llm("reply had no choices[0].message".to_owned()));
        };
        let content = msg.get("content").and_then(Json::as_str).map(str::to_owned);
        let reasoning = extract_reasoning(msg);
        let reasoning_tokens = payload
            .pointer("/usage/completion_tokens_details/reasoning_tokens")
            .and_then(Json::as_u64)
            .filter(|&n| n > 0);
        let mut tool_calls = Vec::new();
        if let Some(arr) = msg.get("tool_calls").and_then(Json::as_array) {
            for (idx, tc) in arr.iter().enumerate() {
                let id =
                    tc.get("id").and_then(Json::as_str).map_or_else(|| format!("call_{idx}"), str::to_owned);
                let Some(name) = tc.pointer("/function/name").and_then(Json::as_str) else {
                    return Err(Error::Llm(format!("tool call #{idx} missing function.name")));
                };
                let args_val = tc.pointer("/function/arguments");
                let arguments = match args_val {
                    Some(Json::String(s)) => serde_json::from_str::<Json>(s).map_err(|e| {
                        Error::Llm(format!("tool call '{name}' arguments were not valid JSON: {e}"))
                    })?,
                    Some(other) => other.clone(),
                    None => json!({}),
                };
                tool_calls.push(ToolCall { id, name: name.to_owned(), arguments });
            }
        }
        Ok(ToolChatResponse { content, reasoning, reasoning_tokens, tool_calls })
    }
}

impl ChatModel for OpenRouterChat {
    fn identity(&self) -> String {
        format!("openrouter|{}", self.model)
    }

    fn complete_json(&self, system: &str, user: &str) -> Result<Json> {
        self.post_json(system, user, None)
    }

    fn complete_json_with_effort(
        &self,
        system: &str,
        user: &str,
        effort: Option<ReasoningEffort>,
    ) -> Result<Json> {
        self.post_json(system, user, effort)
    }
}

// ---- multi-turn tool-calling chat ---------------------------------------------------------------

/// JSON-schema definition of one function tool exposed to a [`ToolChatModel`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters: Json,
}

impl ToolDef {
    #[must_use]
    pub fn to_openai_json(&self) -> Json {
        json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        })
    }
}

/// One tool invocation returned by the assistant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Json,
}

/// One message in a multi-turn tool-calling conversation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ChatMessage {
    System(String),
    User(String),
    Assistant { content: Option<String>, tool_calls: Vec<ToolCall> },
    Tool { tool_call_id: String, name: String, content: String },
}

impl ChatMessage {
    #[must_use]
    pub fn to_openai_json(&self) -> Json {
        match self {
            ChatMessage::System(content) => json!({"role": "system", "content": content}),
            ChatMessage::User(content) => json!({"role": "user", "content": content}),
            ChatMessage::Assistant { content, tool_calls } => {
                let mut msg = json!({"role": "assistant"});
                if let Some(text) = content {
                    msg["content"] = json!(text);
                } else {
                    msg["content"] = Json::Null;
                }
                if !tool_calls.is_empty() {
                    let calls: Vec<Json> = tool_calls
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments.to_string(),
                                }
                            })
                        })
                        .collect();
                    msg["tool_calls"] = Json::Array(calls);
                }
                msg
            }
            ChatMessage::Tool { tool_call_id, name, content } => json!({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": name,
                "content": content,
            }),
        }
    }
}

/// Single assistant turn returned by [`ToolChatModel::complete_tools`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolChatResponse {
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u64>,
    pub tool_calls: Vec<ToolCall>,
}

/// Extract plain-text chain-of-thought reasoning from an `OpenRouter` / `OpenAI`-compatible
/// `choices[0].message` object.
///
/// Checks `reasoning`, then `reasoning_content`, then joins any `text` / `summary` entries in
/// `reasoning_details`.
fn extract_reasoning(msg: &Json) -> Option<String> {
    for key in ["reasoning", "reasoning_content"] {
        if let Some(text) = msg.get(key).and_then(Json::as_str).map(str::trim)
            && !text.is_empty()
        {
            return Some(text.to_owned());
        }
    }
    let details = msg.get("reasoning_details").and_then(Json::as_array)?;
    let parts: Vec<&str> = details
        .iter()
        .filter_map(|item| {
            item.get("text")
                .or_else(|| item.get("summary"))
                .and_then(Json::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .collect();
    if parts.is_empty() { None } else { Some(parts.join("\n\n")) }
}

/// Multi-turn tool-calling chat model (e.g. for agentic SQL exploration and task authoring).
pub trait ToolChatModel: Send + Sync {
    fn identity(&self) -> String;
    fn complete_tools(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDef],
        effort: Option<ReasoningEffort>,
    ) -> Result<ToolChatResponse>;
}

impl ToolChatModel for OpenRouterChat {
    fn identity(&self) -> String {
        format!("openrouter|{}", self.model)
    }

    fn complete_tools(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDef],
        effort: Option<ReasoningEffort>,
    ) -> Result<ToolChatResponse> {
        self.post_tools(messages, tools, effort)
    }
}

/// Default on-disk cache directory for a `simhouse` subsystem (`"naming"`, `"narrative"`).
#[must_use]
pub fn default_cache_dir(subdir: &str) -> PathBuf {
    if let Some(root) = std::env::var_os(CACHE_DIR_ENV).filter(|r| !r.is_empty()) {
        return PathBuf::from(root).join(subdir);
    }
    let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
    home.join(".cache").join("simhouse").join(subdir)
}

/// Hex-encoded SHA-256 digest.
#[must_use]
pub fn sha256_hex(input: &str) -> String {
    let digest = Sha256::digest(input.as_bytes());
    let mut out = String::with_capacity(2 * digest.len());
    for byte in &digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Content-addressed JSON cache on disk with pid+tid atomic rename so concurrent workers are safe.
#[derive(Clone, Debug)]
pub struct DiskCache {
    dir: PathBuf,
}

impl DiskCache {
    #[must_use]
    pub fn new(dir: PathBuf) -> Self {
        DiskCache { dir }
    }

    #[must_use]
    pub fn path_for(&self, key: &Json) -> PathBuf {
        self.dir.join(format!("{}.json", sha256_hex(&key.to_string())))
    }

    pub fn load<T: DeserializeOwned>(&self, key: &Json) -> Result<Option<T>> {
        let path = self.path_for(key);
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path)?;
        let value = serde_json::from_str(&text)?;
        Ok(Some(value))
    }

    pub fn save<T: Serialize>(&self, key: &Json, value: &T) -> Result<PathBuf> {
        let path = self.path_for(key);
        write_atomic_json(&path, value)?;
        Ok(path)
    }

    /// Load a cached entry if present; otherwise run `compute`, persist the result, and return it.
    pub fn get_or_try_init<T, E>(
        &self,
        key: &Json,
        map_err: E,
        compute: impl FnOnce() -> Result<T>,
    ) -> Result<T>
    where
        T: Serialize + DeserializeOwned,
        E: Fn(String) -> Error,
    {
        if let Some(cached) = self
            .load::<T>(key)
            .map_err(|e| map_err(format!("Failed to read cache {}: {e}", self.path_for(key).display())))?
        {
            return Ok(cached);
        }
        let value = compute()?;
        self.save(key, &value)
            .map_err(|e| map_err(format!("Failed to write cache {}: {e}", self.path_for(key).display())))?;
        Ok(value)
    }

    /// Run `compute` directly when `cache_dir` is `None`, or serve/populate [`DiskCache`] when `Some`.
    pub fn get_or_compute<T, E>(
        cache_dir: Option<&Path>,
        key: &Json,
        map_err: E,
        compute: impl FnOnce() -> Result<T>,
    ) -> Result<T>
    where
        T: Serialize + DeserializeOwned,
        E: Fn(String) -> Error,
    {
        match cache_dir {
            Some(dir) => Self::new(dir.to_owned()).get_or_try_init(key, map_err, compute),
            None => compute(),
        }
    }
}

/// Repeatedly ask `chat` for a JSON reply, validate it, and feed back validation errors until it
/// succeeds or `max_attempts` is exhausted.
pub fn retry_validated<T>(
    chat: &dyn ChatModel,
    system: &str,
    effort: Option<ReasoningEffort>,
    max_attempts: usize,
    mut build_prompt: impl FnMut(&[String]) -> String,
    mut parse: impl FnMut(Json) -> std::result::Result<T, Vec<String>>,
    on_fail: impl FnOnce(&[String]) -> Error,
) -> Result<(T, usize)> {
    let mut feedback: Vec<String> = Vec::new();
    for attempt in 1..=max_attempts.max(1) {
        let raw = chat.complete_json_with_effort(system, &build_prompt(&feedback), effort)?;
        match parse(raw) {
            Ok(value) => return Ok((value, attempt)),
            Err(errors) => feedback = errors,
        }
    }
    Err(on_fail(&feedback))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_reasoning_prefers_reasoning_then_reasoning_content_then_details() {
        assert_eq!(
            extract_reasoning(&json!({"reasoning": "  step 1  ", "reasoning_content": "other"})).as_deref(),
            Some("step 1")
        );
        assert_eq!(
            extract_reasoning(&json!({"reasoning": "  ", "reasoning_content": "deepseek cot"})).as_deref(),
            Some("deepseek cot")
        );
        assert_eq!(
            extract_reasoning(&json!({
                "reasoning_details": [
                    {"type": "reasoning.encrypted", "data": "abc"},
                    {"type": "reasoning.summary", "summary": "First check tables."},
                    {"type": "reasoning.text", "text": "Then aggregate by month."}
                ]
            }))
            .as_deref(),
            Some("First check tables.\n\nThen aggregate by month.")
        );
        assert_eq!(extract_reasoning(&json!({"content": "hi"})), None);
        assert_eq!(
            extract_reasoning(&json!({"reasoning_details": [{"type": "reasoning.encrypted", "data": "x"}]})),
            None
        );
    }
}
