//! Asks a server with OpenAI's API (chat completions) instead of the model here.
use std::{
    io::{BufRead, BufReader},
    thread,
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use ureq::Agent;

use super::{Model, Printer};
use crate::{
    chat::{Content, Conversation, Event, MALFORMED, Message, Part},
    server::{MODEL_NAME, SamplingDefaults},
};

type Config = ureq::config::ConfigBuilder<ureq::typestate::AgentScope>;

/// Times to try again when a server is busy.
const RETRIES: u32 = 3;

pub struct Remote {
    /// Such as `http://127.0.0.1:8080/v1`.
    pub url: String,
    pub key: Option<String>,
    pub model: String,
    /// Optional penalties forwarded when non-zero.
    pub sampling_defaults: SamplingDefaults,
    /// What the server calls thinking, which it gets back under the same name.
    thinking: &'static str,
    agent: Agent,
}

/// A tool call, as far as it has arrived.
#[derive(Default)]
struct Call {
    name: String,
    args: String,
}

impl Remote {
    pub fn new(url: &str, key: Option<String>, model: Option<String>) -> Result<Self> {
        ensure!(
            url.starts_with("http://") || url.starts_with("https://"),
            "OPENAI_BASE_URL must start with http:// or https://, such as http://127.0.0.1:8080/v1"
        );
        let mut config = Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(20)))
            // The key is only for this server, and its errors say what's wrong.
            .max_redirects(0)
            .http_status_as_error(false);
        if url.starts_with("https://") {
            config = encrypted(config)?;
        }
        Ok(Self {
            url: url.trim_end_matches('/').to_owned(),
            key,
            model: model.unwrap_or_else(|| MODEL_NAME.to_owned()),
            sampling_defaults: SamplingDefaults::default(),
            thinking: "reasoning_content",
            agent: config.build().into(),
        })
    }

    /// The server to use, if `OPENAI_BASE_URL` is set. A key alone isn't enough: many have one set for other programs,
    /// and wouldn't expect their files to be sent somewhere.
    pub fn from_env() -> Result<Option<Self>> {
        let get = |name| std::env::var(name).ok().filter(|value| !value.is_empty());
        let Some(url) = get("OPENAI_BASE_URL") else {
            return Ok(None);
        };
        Self::new(&url, get("OPENAI_API_KEY"), get("OPENAI_MODEL")).map(Some)
    }

    fn request(&self, chat: &Conversation) -> Result<Value> {
        let mut messages = Vec::new();
        // Results come in the order of their calls, which have no names of their own here.
        let (mut calls, mut results) = (0, 0);
        for message in &chat.messages {
            messages.push(match message {
                Message::System(texts) => json!({"role": "system", "content": texts.join("\n\n")}),
                Message::User(content) => json!({"role": "user", "content": text(content)?}),
                Message::ToolResult { content, .. } => {
                    results += 1;
                    json!({"role": "tool", "tool_call_id": format!("call_{results}"), "content": text(content)?})
                }
                Message::Assistant(parts) => {
                    let (mut texts, mut thinking, mut tools) = (Vec::new(), Vec::new(), Vec::new());
                    for part in parts {
                        match part {
                            Part::Text(text) => texts.push(text.as_str()),
                            Part::Thinking(text) => thinking.push(text.as_str()),
                            Part::Call { name, args } => {
                                calls += 1;
                                let args = serde_json::to_string(args)?;
                                tools.push(json!({
                                    "id": format!("call_{calls}"), "type": "function",
                                    "function": {"name": name, "arguments": args},
                                }));
                            }
                        }
                    }
                    let mut message = json!({"role": "assistant", "content": texts.join("\n\n")});
                    if !thinking.is_empty() {
                        message[self.thinking] = thinking.join("\n\n").into();
                    }
                    if !tools.is_empty() {
                        message["tool_calls"] = tools.into();
                    }
                    message
                }
            });
        }
        let tool = |tool: &crate::chat::Tool| {
            json!({"type": "function", "function": {
                "name": tool.name, "description": tool.description, "parameters": tool.parameters,
            }})
        };
        let tools: Vec<Value> = chat.tools.iter().map(tool).collect();
        // The server knows best which temperature, effort and length suit its model.
        let mut body = json!({"model": self.model, "messages": messages, "tools": tools, "stream": true});
        if self.sampling_defaults.presence_penalty != 0.0 {
            body["presence_penalty"] = json!(self.sampling_defaults.presence_penalty);
        }
        if self.sampling_defaults.frequency_penalty != 0.0 {
            body["frequency_penalty"] = json!(self.sampling_defaults.frequency_penalty);
        }
        Ok(body)
    }
}

fn text(content: &[Content]) -> Result<String> {
    let text = |part: &Content| match part {
        Content::Text(text) => Ok(text.clone()),
        _ => bail!("pictures can't be sent to a server"),
    };
    Ok(content.iter().map(text).collect::<Result<Vec<_>>>()?.join("\n\n"))
}

#[cfg(all(feature = "https", any(target_arch = "x86_64", target_arch = "aarch64")))]
fn encrypted(config: Config) -> Result<Config> {
    // Graviola stops the program if one is missing. This can't be decided when building, as that may be on another machine.
    #[cfg(target_arch = "x86_64")]
    let able = is_x86_feature_detected!("aes")
        && is_x86_feature_detected!("pclmulqdq")
        && is_x86_feature_detected!("ssse3")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("adx");
    #[cfg(target_arch = "aarch64")]
    let able = std::arch::is_aarch64_feature_detected!("aes")
        && std::arch::is_aarch64_feature_detected!("pmull")
        && std::arch::is_aarch64_feature_detected!("sha2");
    ensure!(
        able,
        "https doesn't work on this processor, which lacks some instructions (often ADX), so use a server with http://"
    );
    let provider = std::sync::Arc::new(rustls_graviola::default_provider());
    let tls = ureq::tls::TlsConfig::builder().unversioned_rustls_crypto_provider(provider);
    Ok(config.tls_config(tls.build()))
}

#[cfg(not(all(feature = "https", any(target_arch = "x86_64", target_arch = "aarch64"))))]
fn encrypted(_: Config) -> Result<Config> {
    bail!("this build of cherrin has no https support, so use a server with http://")
}

/// The error in a server's answer.
fn problem(body: &str) -> String {
    let value: Value = serde_json::from_str(body).unwrap_or_default();
    let error = &value["error"];
    let message = error["message"].as_str().or(error.as_str()).unwrap_or(body);
    super::visible(message.trim()).chars().take(1000).collect()
}

impl Model for Remote {
    fn reply(&mut self, chat: &Conversation, printer: &mut Printer) -> Result<bool> {
        let body = self.request(chat)?.to_string();
        let mut tries = 0;
        let mut response = loop {
            let mut request = self.agent.post(format!("{}/chat/completions", self.url));
            request = request.header("Content-Type", "application/json");
            if let Some(key) = &self.key {
                request = request.header("Authorization", format!("Bearer {key}"));
            }
            let response = request.send(&body).with_context(|| format!("asking {}", self.url))?;
            // Too many requests, or too busy.
            if tries == RETRIES || !matches!(response.status().as_u16(), 429 | 502 | 503 | 504 | 529) {
                break response;
            }
            let wait = response
                .headers()
                .get("retry-after")
                .and_then(|wait| wait.to_str().ok()?.parse().ok());
            let wait = wait.unwrap_or(1 << tries).min(60);
            eprintln!(
                "[the server is busy ({}), trying again in {wait} s]",
                response.status().as_u16()
            );
            thread::sleep(Duration::from_secs(wait));
            tries += 1;
        };
        if !response.status().is_success() {
            let said = response.body_mut().read_to_string().unwrap_or_default();
            bail!("{} answered {}: {}", self.url, response.status(), problem(&said));
        }
        let (complete, other) = self.read(BufReader::new(response.into_body().into_reader()), printer)?;
        complete.with_context(|| {
            let said = if other.trim().is_empty() {
                "it ended early".into()
            } else {
                problem(&other)
            };
            format!("no complete reply from {}: {said}", self.url)
        })
    }
}

impl Remote {
    /// Read a streamed reply. Returns whether it's complete, if it has ended properly, and lines that aren't part of it.
    fn read(&mut self, from: impl BufRead, printer: &mut Printer) -> Result<(Option<bool>, String)> {
        let (mut calls, mut complete, mut other) = (Vec::<Call>::new(), None, String::new());
        // What's being written: thinking or text.
        let mut now = None;
        for line in from.lines() {
            let line = line.context("reading the reply")?;
            let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                // Comments start with a colon.
                if !line.starts_with(':') && !line.starts_with("event:") {
                    other += &line;
                    other.push('\n');
                }
                continue;
            };
            if data == "[DONE]" {
                break;
            }
            let chunk: Value = serde_json::from_str(data).context("the server sent something that isn't JSON")?;
            if !chunk["error"].is_null() {
                bail!("the server failed: {}", problem(data));
            }
            let choice = &chunk["choices"][0];
            let delta = &choice["delta"];
            for field in ["reasoning_content", "reasoning", "content"] {
                let Some(text) = delta[field].as_str().filter(|text| !text.is_empty()) else {
                    continue;
                };
                let thinking = field != "content";
                // Some servers send thinking under both names.
                if field == "reasoning" && delta["reasoning_content"].is_string() {
                    continue;
                }
                if thinking {
                    self.thinking = field;
                }
                if now.is_some_and(|now| now != thinking) {
                    printer.add(vec![Event::End])?;
                }
                now = Some(thinking);
                let event = if thinking { Event::Thinking } else { Event::Text };
                printer.add(vec![event(text.to_owned())])?;
            }
            for part in delta["tool_calls"].as_array().into_iter().flatten() {
                let index = part["index"].as_u64().map_or(calls.len(), |index| index as usize);
                // They're numbered in order.
                ensure!(index <= calls.len(), "the server skipped a tool call");
                if index == calls.len() {
                    calls.push(Call::default());
                }
                let function = &part["function"];
                calls[index].name += function["name"].as_str().unwrap_or_default();
                calls[index].args += function["arguments"].as_str().unwrap_or_default();
            }
            match choice["finish_reason"].as_str() {
                None => {}
                Some("content_filter") => bail!("the server's filter stopped the reply"),
                Some(reason) => complete = Some(reason != "length"),
            }
        }
        if now.is_some() {
            printer.add(vec![Event::End])?;
        }
        if complete.is_some() {
            for Call { name, args } in calls {
                let event = match serde_json::from_str(if args.trim().is_empty() { "{}" } else { &args }) {
                    Ok(Value::Object(args)) => Event::Call { name, args },
                    _ => Event::Text(format!("{MALFORMED} {name}] {args}")),
                };
                printer.add(vec![event, Event::End])?;
            }
        }
        Ok((complete, other))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io::{Read, Write},
        net::TcpListener,
    };

    use super::*;
    use crate::{agent::TOOL, chat::Tool, server::tests::serve};

    fn conversation(messages: Vec<Message>) -> Conversation {
        Conversation {
            tools: vec![Tool {
                name: TOOL.into(),
                description: "Run".into(),
                parameters: json!({"type": "object"}),
            }],
            messages,
            effort: 0.45,
            forced_tool: None,
        }
    }

    fn call(command: &str) -> Part {
        let args = json!({"command": command}).as_object().unwrap().clone();
        Part::Call {
            name: TOOL.into(),
            args,
        }
    }

    fn ask(url: &str, key: Option<&str>, chat: &Conversation) -> Result<(Vec<Part>, bool)> {
        let mut printer = Printer::default();
        let complete = Remote::new(url, key.map(Into::into), None)?.reply(chat, &mut printer)?;
        Ok((printer.whole.parts, complete))
    }

    /// Answers one request with this. Returns the address, and what was asked.
    fn once(status: &str, body: &str) -> (String, thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1/", listener.local_addr().unwrap());
        let answer = format!("HTTP/1.1 {status}\r\nConnection: close\r\n\r\n{body}");
        let asked = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut from = BufReader::new(stream);
            let (mut head, mut length) = (String::new(), 0);
            while !head.ends_with("\r\n\r\n") {
                let mut line = String::new();
                from.read_line(&mut line).unwrap();
                if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
                head += &line;
            }
            let mut body = vec![0; length];
            from.read_exact(&mut body).unwrap();
            from.get_mut().write_all(answer.as_bytes()).unwrap();
            head + std::str::from_utf8(&body).unwrap()
        });
        (url, asked)
    }

    fn stream(chunks: &[Value]) -> String {
        chunks.iter().map(|chunk| format!("data: {chunk}\n\n")).collect()
    }

    #[test]
    fn our_own_server_is_understood() {
        let said = vec![
            Part::Thinking("Look \"there\" \\ first.\nThen é".into()),
            Part::Text("One moment.".into()),
            call("ls \"a b\"\necho '\\n' $HOME"),
        ];
        let url = format!("http://{}/v1", serve(said.clone(), Some("secret")));
        let chat = conversation(vec![
            Message::System(vec!["Be brief.".into()]),
            Message::User(vec!["Hi [1-3] {a,b}".into()]),
            Message::Assistant(said.clone()),
            Message::ToolResult {
                name: TOOL.into(),
                content: vec!["a \"b\"\tc\r\n[exit code 0]".into()],
            },
        ]);
        assert_eq!(ask(&url, Some("secret"), &chat).unwrap(), (said, true));
        let error = ask(&url, Some("guess"), &chat).unwrap_err().to_string();
        assert!(error.contains("401") && !error.contains("guess"), "{error}");
    }

    #[test]
    fn other_servers_are_understood() {
        let piece = |delta: Value| json!({"choices": [{"index": 0, "delta": delta, "finish_reason": null}]});
        let end = |reason: &str| json!({"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]});
        let args =
            |index: u64, args: &str| piece(json!({"tool_calls": [{"index": index, "function": {"arguments": args}}]}));
        let named =
            |index: u64| piece(json!({"tool_calls": [{"index": index, "id": "x", "function": {"name": TOOL}}]}));
        let chunks = [
            piece(json!({"role": "assistant", "content": null, "reasoning": "Hm"})),
            piece(json!({"reasoning": "m."})),
            piece(json!({"content": "Now"})),
            named(0),
            args(0, "{\"comm"),
            args(0, "and\": \"ls\"}"),
            named(1),
            args(1, "{\"command\": "),
            end("tool_calls"),
            json!({"choices": [], "usage": {"total_tokens": 9}}),
        ];
        let body = format!(": hello\n\n{}data: [DONE]\n\n", stream(&chunks));
        let (url, asked) = once("200 OK", &body);
        let mut remote = Remote::new(&url, Some("k".into()), Some("other".into())).unwrap();
        let mut chat = conversation(vec![Message::User(vec!["Hi".into()])]);
        let mut printer = Printer::default();
        assert!(remote.reply(&chat, &mut printer).unwrap());
        let parts = printer.whole.parts;
        assert_eq!(parts[..2], [Part::Thinking("Hmm.".into()), Part::Text("Now".into())]);
        assert_eq!(parts[2], call("ls"));
        assert!(matches!(&parts[3], Part::Text(text) if text.starts_with(MALFORMED)));
        let asked = asked.join().unwrap();
        assert!(asked.starts_with("POST /v1/chat/completions "));
        assert!(asked.to_lowercase().contains("authorization: bearer k\r\n"));
        let body: Value = serde_json::from_str(asked.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert!(body["model"] == "other" && body["tools"][0]["function"]["name"] == TOOL);
        // Its thinking goes back under its own name, and results belong to their calls.
        let result = |text: &str| Message::ToolResult {
            name: TOOL.into(),
            content: vec![text.into()],
        };
        chat.messages.extend([
            Message::Assistant(vec![parts[0].clone(), call("a"), call("b")]),
            result("A"),
            result("B"),
        ]);
        let sent = remote.request(&chat).unwrap()["messages"].clone();
        assert_eq!(sent[1]["reasoning"], "Hmm.");
        assert_eq!(sent[1]["tool_calls"][1]["id"], sent[3]["tool_call_id"]);
        assert_ne!(sent[2]["tool_call_id"], sent[3]["tool_call_id"]);
    }

    #[test]
    fn broken_answers_are_errors() {
        let chat = conversation(vec![Message::User(vec!["Hi".into()])]);
        let start = json!({"choices": [{"delta": {"content": "Let"}}]});
        let long = json!({"choices": [{"delta": {}, "finish_reason": "length"}]});
        let (url, _) = once("200 OK", &stream(&[start.clone(), long]));
        assert_eq!(ask(&url, None, &chat).unwrap(), (vec![Part::Text("Let".into())], false));
        let refused = r#"{"error": {"message": "no such model"}}"#;
        for (status, body, expected) in [
            ("200 OK", stream(std::slice::from_ref(&start)), "ended early"),
            (
                "200 OK",
                stream(&[start, json!({"error": {"message": "too hot"}})]),
                "too hot",
            ),
            ("200 OK", refused.into(), "no such model"),
            ("404 Not Found", refused.into(), "no such model"),
            ("400 Bad Request", "nonsense".into(), "nonsense"),
            // The key mustn't go to another server.
            (
                "307 Temporary Redirect\r\nLocation: http://127.0.0.1:9/",
                String::new(),
                "307",
            ),
        ] {
            let (url, _) = once(status, &body);
            let error = ask(&url, None, &chat).unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
        assert!(Remote::new("127.0.0.1:8080/v1", None, None).is_err());
        // Refused at the start if it can't work.
        if cfg!(not(feature = "https")) {
            assert!(Remote::new("https://127.0.0.1:9/v1", None, None).is_err());
        }
        assert!(ask("http://127.0.0.1:9/v1", Some("a\nurl = b"), &chat).is_err());
    }
}
