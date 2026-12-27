//! `POST /v1/messages` and `/v1/messages/count_tokens`
use std::{collections::HashMap, io};

use serde_json::{Value, json};

use super::{Finish, Out, Refusal, Request, SamplingDefaults, Sse, Stream, Usage};
use super::{arguments, limit_of, list_of, new_id, picture_of, sampling_of, text_of};
use crate::chat::{self, Content, Conversation, Event, Message, Part, Tool};

/// Clients send thinking back with its signature. We don't need one, but some expect it.
const SIGNATURE: &str = "local";

pub fn parse(body: &Value) -> Result<Request, Refusal> {
    parse_with(body, SamplingDefaults::default())
}

pub fn parse_with(body: &Value, defaults: SamplingDefaults) -> Result<Request, Refusal> {
    let mut messages = Vec::new();
    let system = texts(&body["system"])?;
    if !system.is_empty() {
        messages.push(Message::System(system));
    }
    // Results only have the call's id, but the model wants the tool's name.
    let mut names: HashMap<&str, &str> = HashMap::new();
    let given = list_of(body, "messages")?;
    if given.is_empty() {
        return Err(Refusal::bad("messages is empty"));
    }
    for message in given {
        let content = &message["content"];
        match text_of(message, "role")? {
            "system" => messages.push(Message::System(texts(content)?)),
            "user" => {
                let mut user = Vec::new();
                for block in blocks(content)? {
                    if block["type"] == "tool_result" {
                        if !user.is_empty() {
                            messages.push(Message::User(std::mem::take(&mut user)));
                        }
                        let name = names.get(text_of(block, "tool_use_id")?).copied().unwrap_or_default();
                        let mut content: Vec<Content> = blocks(&block["content"])?
                            .iter()
                            .map(content_block)
                            .collect::<Result<_, _>>()?;
                        if content.is_empty() {
                            content.push("".into());
                        }
                        if block["is_error"] == true {
                            match &mut content[0] {
                                Content::Text(text) => text.insert_str(0, "Error: "),
                                Content::Picture(_) => content.insert(0, "Error".into()),
                            }
                        }
                        messages.push(Message::ToolResult {
                            name: name.to_owned(),
                            content,
                        });
                    } else {
                        user.push(content_block(block)?);
                    }
                }
                if !user.is_empty() {
                    messages.push(Message::User(user));
                }
            }
            "assistant" => {
                let mut parts = Vec::new();
                for block in blocks(content)? {
                    match block["type"].as_str() {
                        Some("thinking") => match text_of(block, "thinking")? {
                            "" => {}
                            text => parts.push(Part::Thinking(text.to_owned())),
                        },
                        // Another model's, so we can't read it.
                        Some("redacted_thinking") => {}
                        Some("tool_use") => {
                            let name = text_of(block, "name")?;
                            names.insert(text_of(block, "id")?, name);
                            parts.push(Part::Call {
                                name: name.to_owned(),
                                args: arguments(&block["input"])?,
                            });
                        }
                        _ => parts.push(Part::Text(text_block(block)?)),
                    }
                }
                messages.push(Message::Assistant(parts));
            }
            role => return Err(Refusal::bad(format!("unknown role {role}"))),
        }
    }
    let mut tools = Vec::new();
    for tool in list_of(body, "tools")? {
        let name = text_of(tool, "name")?.to_owned();
        if !tool["input_schema"].is_object() {
            return Err(Refusal::bad(format!(
                "tool {name} runs on Anthropic's servers, so it isn't available here"
            )));
        }
        let description = tool["description"].as_str().unwrap_or_default().to_owned();
        tools.push(Tool {
            name,
            description,
            parameters: tool["input_schema"].clone(),
        });
    }
    let forced_tool = match body["tool_choice"]["type"].as_str() {
        None | Some("auto") => None,
        Some("none") => {
            tools.clear();
            None
        }
        Some("tool") => Some(text_of(&body["tool_choice"], "name")?.to_owned()),
        Some("any") if tools.len() == 1 => Some(tools[0].name.clone()),
        Some(other) => {
            return Err(Refusal::bad(format!(
                "tool_choice {other} only works with a single tool"
            )));
        }
    };
    if !body["output_config"]["format"].is_null() || !body["output_format"].is_null() {
        return Err(Refusal::bad(
            "structured outputs aren't supported; ask for JSON in the prompt",
        ));
    }
    let effort = match (body["thinking"]["type"].as_str(), &body["output_config"]["effort"]) {
        (Some("disabled"), _) => 0.0,
        (_, Value::Null) => chat::DEFAULT_EFFORT,
        (_, level) => level
            .as_str()
            .and_then(chat::effort)
            .ok_or_else(|| Refusal::bad(format!("unknown effort {level}")))?,
    };
    let stop = list_of(body, "stop_sequences")?
        .iter()
        .filter_map(Value::as_str)
        .filter(|s| !s.is_empty());
    Ok(Request {
        chat: Conversation {
            tools,
            messages,
            effort,
            forced_tool,
        },
        limit: limit_of(&body["max_tokens"])?,
        sampling: sampling_of(body, defaults)?,
        stop: stop.map(str::to_owned).collect(),
        stream: body["stream"] == true,
        stream_usage: false,
    })
}

fn content_block(block: &Value) -> Result<Content, Refusal> {
    if block["type"] != "image" {
        return Ok(Content::Text(text_block(block)?));
    }
    let source = &block["source"];
    if source["type"] != "base64" {
        return Err(Refusal::bad("pictures must be sent in base64, not as links or files"));
    }
    picture_of(text_of(source, "data")?)
}

fn text_block(block: &Value) -> Result<String, Refusal> {
    match block {
        Value::String(text) => Ok(text.clone()),
        _ if block["type"] == "text" => Ok(text_of(block, "text")?.to_owned()),
        _ => Err(Refusal::bad(format!(
            "content of type {} isn't supported",
            block["type"]
        ))),
    }
}

/// Content is a string or a list of blocks.
fn blocks(content: &Value) -> Result<&[Value], Refusal> {
    match content {
        Value::Null => Ok(&[]),
        Value::String(_) => Ok(std::slice::from_ref(content)),
        Value::Array(blocks) => Ok(blocks),
        _ => Err(Refusal::bad("content must be a string or a list")),
    }
}

fn texts(content: &Value) -> Result<Vec<String>, Refusal> {
    blocks(content)?.iter().map(text_block).collect()
}

pub fn error(status: u16, message: &str) -> Value {
    let kind = match status {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        400..500 => "invalid_request_error",
        _ => "api_error",
    };
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

/// Stop reason and stop sequence.
fn stop(finish: &Finish) -> (&'static str, Option<&str>) {
    match finish {
        Finish::Complete => ("end_turn", None),
        Finish::Limit => ("max_tokens", None),
        Finish::ToolCalls => ("tool_use", None),
        Finish::Stop(text) => ("stop_sequence", Some(text)),
    }
}

fn usage_json(usage: Usage) -> Value {
    json!({
        "input_tokens": usage.prompt - usage.cached,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": usage.cached,
        "output_tokens": usage.reply,
    })
}

pub fn reply(model: &str, parts: Vec<Part>, finish: &Finish, usage: Usage) -> Value {
    let block = |part| match part {
        Part::Thinking(text) => json!({"type": "thinking", "thinking": text, "signature": SIGNATURE}),
        Part::Text(text) => json!({"type": "text", "text": text}),
        Part::Call { name, args } => json!({"type": "tool_use", "id": new_id("toolu_"), "name": name, "input": args}),
    };
    let (reason, sequence) = stop(finish);
    json!({
        "id": new_id("msg_"), "type": "message", "role": "assistant", "model": model,
        "content": parts.into_iter().map(block).collect::<Vec<_>>(),
        "stop_reason": reason, "stop_sequence": sequence, "usage": usage_json(usage),
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Block {
    Thinking,
    Text,
}

/// A streamed reply.
pub(super) struct Events {
    model: String,
    index: usize,
    open: Option<Block>,
}

impl Events {
    pub(super) fn new(model: String) -> Self {
        Self {
            model,
            index: 0,
            open: None,
        }
    }
    fn open(&mut self, to: &mut Sse, block: &Value) -> io::Result<()> {
        to.event(&json!({"type": "content_block_start", "index": self.index, "content_block": block}))
    }

    fn delta(&mut self, to: &mut Sse, delta: &Value) -> io::Result<()> {
        to.event(&json!({"type": "content_block_delta", "index": self.index, "delta": delta}))
    }

    fn close(&mut self, to: &mut Sse) -> io::Result<()> {
        let stop = json!({"type": "content_block_stop", "index": self.index});
        self.index += 1;
        to.event(&stop)
    }

    fn close_text(&mut self, to: &mut Sse) -> io::Result<()> {
        match self.open.take() {
            None => return Ok(()),
            Some(Block::Text) => {}
            Some(Block::Thinking) => self.delta(to, &json!({"type": "signature_delta", "signature": SIGNATURE}))?,
        }
        self.close(to)
    }

    fn add(&mut self, to: &mut Sse, block: Block, start: &Value, delta: &Value) -> io::Result<()> {
        if self.open != Some(block) {
            self.close_text(to)?;
            self.open(to, start)?;
            self.open = Some(block);
        }
        self.delta(to, delta)
    }
}

impl Stream for Events {
    fn start(&mut self, to: &mut Sse, usage: Usage) -> io::Result<()> {
        to.event(&json!({"type": "message_start", "message": {
            "id": new_id("msg_"), "type": "message", "role": "assistant", "model": self.model, "content": [],
            "stop_reason": null, "stop_sequence": null, "usage": usage_json(usage),
        }}))
    }

    fn write(&mut self, to: &mut Sse, out: Out) -> io::Result<()> {
        match out {
            Out::Ping => to.event(&json!({"type": "ping"})),
            Out::Event(Event::Thinking(text)) => {
                let start = json!({"type": "thinking", "thinking": "", "signature": ""});
                self.add(
                    to,
                    Block::Thinking,
                    &start,
                    &json!({"type": "thinking_delta", "thinking": text}),
                )
            }
            Out::Event(Event::Text(text)) => {
                let start = json!({"type": "text", "text": ""});
                self.add(to, Block::Text, &start, &json!({"type": "text_delta", "text": text}))
            }
            Out::Event(Event::End) => self.close_text(to),
            Out::Event(Event::Call { name, args }) => {
                self.close_text(to)?;
                self.open(
                    to,
                    &json!({"type": "tool_use", "id": new_id("toolu_"), "name": name, "input": {}}),
                )?;
                let input = Value::Object(args).to_string();
                self.delta(to, &json!({"type": "input_json_delta", "partial_json": input}))?;
                self.close(to)
            }
            Out::Finish(finish, usage) => {
                self.close_text(to)?;
                let (reason, sequence) = stop(&finish);
                let delta = json!({"stop_reason": reason, "stop_sequence": sequence});
                to.event(&json!({"type": "message_delta", "delta": delta, "usage": usage_json(usage)}))?;
                to.event(&json!({"type": "message_stop"}))
            }
            Out::Failed(message) => to.event(&error(500, &message)),
        }
    }
}
