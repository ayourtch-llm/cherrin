//! `POST /v1/chat/completions`
use std::io;

use serde_json::{Value, json};

use super::{Finish, Out, Refusal, Request, SamplingDefaults, Sse, Stream, Usage};
use super::{arguments, limit_of, list_of, new_id, picture_of, sampling_of, text_of};
use crate::chat::{self, Content, Conversation, Event, Message, Part, Tool};

pub fn parse(body: &Value) -> Result<Request, Refusal> {
    parse_with(body, SamplingDefaults::default())
}

pub fn parse_with(body: &Value, defaults: SamplingDefaults) -> Result<Request, Refusal> {
    let mut messages = Vec::new();
    for message in list_of(body, "messages")? {
        messages.push(match text_of(message, "role")? {
            "system" | "developer" => Message::System(texts(&message["content"])?),
            "user" => Message::User(contents(&message["content"])?),
            "tool" => {
                let id = message["tool_call_id"].as_str().unwrap_or_default();
                let name = message["name"]
                    .as_str()
                    .or_else(|| called(body, id))
                    .unwrap_or_default();
                Message::ToolResult {
                    name: name.to_owned(),
                    content: contents(&message["content"])?,
                }
            }
            "assistant" => {
                let mut parts = Vec::new();
                if let Some(thinking) = message["reasoning_content"].as_str().filter(|t| !t.is_empty()) {
                    parts.push(Part::Thinking(thinking.to_owned()));
                }
                parts.extend(
                    texts(&message["content"])?
                        .into_iter()
                        .filter(|t| !t.is_empty())
                        .map(Part::Text),
                );
                for call in list_of(message, "tool_calls")? {
                    let function = &call["function"];
                    let args = match function["arguments"].as_str().map(str::trim) {
                        Some("") => Value::Null,
                        Some(text) => serde_json::from_str(text)
                            .map_err(|e| Refusal::bad(format!("tool arguments aren't valid JSON: {e}")))?,
                        None => function["arguments"].clone(),
                    };
                    let name = text_of(function, "name")?.to_owned();
                    parts.push(Part::Call {
                        name,
                        args: arguments(&args)?,
                    });
                }
                Message::Assistant(parts)
            }
            role => return Err(Refusal::bad(format!("unknown role {role}"))),
        });
    }
    if messages.is_empty() {
        return Err(Refusal::bad("messages is empty"));
    }
    let mut tools = Vec::new();
    for tool in list_of(body, "tools")? {
        if tool["type"] != "function" {
            return Err(Refusal::bad("only tools of type function are supported"));
        }
        let function = &tool["function"];
        tools.push(Tool {
            name: text_of(function, "name")?.to_owned(),
            description: function["description"].as_str().unwrap_or_default().to_owned(),
            parameters: function.get("parameters").cloned().unwrap_or_else(|| json!({})),
        });
    }
    let forced_tool = match &body["tool_choice"] {
        Value::Null => None,
        Value::String(choice) if choice == "auto" => None,
        Value::String(choice) if choice == "none" => {
            tools.clear();
            None
        }
        Value::String(choice) if choice == "required" => match &tools[..] {
            [only] => Some(only.name.clone()),
            _ => return Err(Refusal::bad("tool_choice required only works with a single tool")),
        },
        choice => Some(text_of(&choice["function"], "name")?.to_owned()),
    };
    if !matches!(body["response_format"]["type"].as_str(), None | Some("text")) {
        return Err(Refusal::bad(
            "response_format isn't supported; ask for JSON in the prompt",
        ));
    }
    if body["n"].as_u64().is_some_and(|n| n != 1) {
        return Err(Refusal::bad("only one choice (n = 1) is supported"));
    }
    let effort = match &body["reasoning_effort"] {
        Value::Null => chat::DEFAULT_EFFORT,
        level => level
            .as_str()
            .and_then(chat::effort)
            .ok_or_else(|| Refusal::bad(format!("unknown reasoning_effort {level}")))?,
    };
    let limit = match &body["max_completion_tokens"] {
        Value::Null => &body["max_tokens"],
        limit => limit,
    };
    let stop = match &body["stop"] {
        Value::String(stop) => vec![stop.clone()],
        _ => list_of(body, "stop")?
            .iter()
            .filter_map(|s| Some(s.as_str()?.to_owned()))
            .collect(),
    };
    Ok(Request {
        chat: Conversation {
            tools,
            messages,
            effort,
            forced_tool,
        },
        limit: limit_of(limit)?,
        sampling: sampling_of(body, defaults)?,
        stop: stop.into_iter().filter(|s| !s.is_empty()).collect(),
        stream: body["stream"] == true,
        stream_usage: body["stream_options"]["include_usage"] == true,
    })
}

/// The name of the tool that a result belongs to.
fn called<'v>(body: &'v Value, id: &str) -> Option<&'v str> {
    let calls = body["messages"]
        .as_array()?
        .iter()
        .filter_map(|m| m["tool_calls"].as_array())
        .flatten();
    { calls }.find(|call| call["id"] == id)?["function"]["name"].as_str()
}

fn contents(content: &Value) -> Result<Vec<Content>, Refusal> {
    let Value::Array(parts) = content else {
        return Ok(texts(content)?.into_iter().map(Content::Text).collect());
    };
    let content = |part: &Value| {
        if !matches!(part["type"].as_str(), Some("image_url" | "input_image")) {
            return Ok(Content::Text(text_part(part)?));
        }
        let url = &part["image_url"];
        let url = url.as_str().or_else(|| url["url"].as_str()).unwrap_or_default();
        let data = url.strip_prefix("data:").and_then(|url| url.split_once(";base64,"));
        let (_, data) = data.ok_or_else(|| Refusal::bad("pictures must be data: URLs in base64, not links"))?;
        picture_of(data)
    };
    parts.iter().map(content).collect()
}

fn texts(content: &Value) -> Result<Vec<String>, Refusal> {
    match content {
        Value::Null => Ok(Vec::new()),
        Value::String(text) => Ok(vec![text.clone()]),
        Value::Array(parts) => parts.iter().map(text_part).collect(),
        _ => Err(Refusal::bad("content must be a string or a list")),
    }
}

fn text_part(part: &Value) -> Result<String, Refusal> {
    match part["type"].as_str() {
        Some("text" | "input_text") => Ok(text_of(part, "text")?.to_owned()),
        kind => Err(Refusal::bad(format!(
            "content of type {} isn't supported here",
            kind.unwrap_or("?")
        ))),
    }
}

pub fn error(status: u16, message: &str) -> Value {
    let kind = if status < 500 {
        "invalid_request_error"
    } else {
        "server_error"
    };
    json!({"error": {"message": message, "type": kind, "param": null, "code": null}})
}

fn reason(finish: &Finish) -> &'static str {
    match finish {
        Finish::Complete | Finish::Stop(_) => "stop",
        Finish::Limit => "length",
        Finish::ToolCalls => "tool_calls",
    }
}

fn usage_json(usage: Usage) -> Value {
    json!({
        "prompt_tokens": usage.prompt,
        "completion_tokens": usage.reply,
        "total_tokens": usage.prompt + usage.reply,
        "prompt_tokens_details": {"cached_tokens": usage.cached},
    })
}

fn call_json(name: &str, args: &serde_json::Map<String, Value>) -> Value {
    let arguments = Value::Object(args.clone()).to_string();
    json!({"id": new_id("call_"), "type": "function", "function": {"name": name, "arguments": arguments}})
}

fn now() -> u64 {
    std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_secs())
}

pub fn reply(model: &str, parts: Vec<Part>, finish: &Finish, usage: Usage) -> Value {
    let (mut text, mut thinking, mut calls) = (Vec::new(), Vec::new(), Vec::new());
    for part in parts {
        match part {
            Part::Text(t) => text.push(t),
            Part::Thinking(t) => thinking.push(t),
            Part::Call { name, args } => calls.push(call_json(&name, &args)),
        }
    }
    let mut message = json!({"role": "assistant", "content": null});
    if !text.is_empty() {
        message["content"] = text.join("\n\n").into();
    }
    if !thinking.is_empty() {
        message["reasoning_content"] = thinking.join("\n\n").into();
    }
    if !calls.is_empty() {
        message["tool_calls"] = calls.into();
    }
    json!({
        "id": new_id("chatcmpl-"), "object": "chat.completion", "created": now(), "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": reason(finish)}],
        "usage": usage_json(usage),
    })
}

/// A streamed reply.
pub(super) struct Chunks {
    id: String,
    model: String,
    created: u64,
    with_usage: bool,
    calls: usize,
    /// Texts so far, and whether the last one is complete.
    texts: usize,
    between: bool,
}

impl Chunks {
    pub(super) fn new(model: String, with_usage: bool) -> Self {
        Self {
            id: new_id("chatcmpl-"),
            model,
            created: now(),
            with_usage,
            calls: 0,
            texts: 0,
            between: true,
        }
    }

    fn chunk(&self, choices: Value) -> Value {
        json!({
            "id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
            "choices": choices,
        })
    }

    fn delta(&self, delta: Value, finish: Option<&str>) -> Value {
        self.chunk(json!([{"index": 0, "delta": delta, "finish_reason": finish}]))
    }
}

impl Stream for Chunks {
    fn start(&mut self, to: &mut Sse, _: Usage) -> io::Result<()> {
        to.data(&self.delta(json!({"role": "assistant", "content": ""}), None))
    }

    fn write(&mut self, to: &mut Sse, out: Out) -> io::Result<()> {
        match out {
            // A comment, which clients skip.
            Out::Ping => to.raw(": still working\n\n"),
            Out::Event(Event::Thinking(text)) => to.data(&self.delta(json!({"reasoning_content": text}), None)),
            Out::Event(Event::Text(mut text)) => {
                if std::mem::take(&mut self.between) {
                    // This API has a single text, so keep separate ones apart.
                    if self.texts > 0 {
                        text.insert_str(0, "\n\n");
                    }
                    self.texts += 1;
                }
                to.data(&self.delta(json!({"content": text}), None))
            }
            Out::Event(Event::Call { name, args }) => {
                let mut call = call_json(&name, &args);
                call["index"] = self.calls.into();
                self.calls += 1;
                to.data(&self.delta(json!({"tool_calls": [call]}), None))
            }
            Out::Event(Event::End) => {
                self.between = true;
                Ok(())
            }
            Out::Finish(finish, usage) => {
                to.data(&self.delta(json!({}), Some(reason(&finish))))?;
                if self.with_usage {
                    let mut last = self.chunk(json!([]));
                    last["usage"] = usage_json(usage);
                    to.data(&last)?;
                }
                to.raw("data: [DONE]\n\n")
            }
            Out::Failed(message) => to.data(&error(500, &message)),
        }
    }
}
