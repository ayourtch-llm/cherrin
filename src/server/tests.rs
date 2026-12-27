//! Real HTTP, with a scripted model.
use std::{io::BufRead, net::TcpStream, sync::mpsc::Receiver};

use super::{worker::Worker, *};
use crate::chat::{Message, tests::codec};

/// Start a server whose model always gives this reply. Returns its address.
pub(crate) fn serve(reply: Vec<Part>, key: Option<&str>) -> String {
    serve_with(reply, key, true)
}

fn serve_with(reply: Vec<Part>, key: Option<&str>, sees: bool) -> String {
    let codec = codec();
    // The reply as tokens, without the end marker.
    let chat = |messages| Conversation {
        tools: vec![],
        messages,
        effort: 0.45,
        forced_tool: None,
    };
    let mut script = codec.prompt(&chat(vec![Message::Assistant(reply)])).unwrap();
    script.tokens.pop();
    let script = script.tokens.split_off(script.shared);
    let run = move |queue: Receiver<Job>| {
        let mut worker = Worker::new(
            worker::tests::Fake {
                script,
                ..Default::default()
            },
            None,
        );
        queue.into_iter().for_each(|job| worker.run(&job));
    };
    listen(run, key, sees, PING_EVERY)
}

/// Start a server that gives its jobs to `run`. Returns its address.
fn listen(
    run: impl FnOnce(Receiver<Job>) + Send + 'static,
    key: Option<&str>,
    sees: bool,
    ping_every: Duration,
) -> String {
    listen_configured(
        run,
        key,
        sees,
        ping_every,
        MAX_CONNECTIONS,
        Arc::new(AtomicBool::new(false)),
    )
}

fn listen_configured(
    run: impl FnOnce(Receiver<Job>) + Send + 'static,
    key: Option<&str>,
    sees: bool,
    ping_every: Duration,
    max_connections: usize,
    shutdown: Arc<AtomicBool>,
) -> String {
    let codec = codec();
    let listener = tiny_http::Server::http("127.0.0.1:0").unwrap();
    let address = listener.server_addr().to_string();
    let (jobs, queue) = channel();
    std::thread::spawn(move || run(queue));
    let server = Server {
        codec,
        jobs,
        engram_learn: None,
        model: MODEL_NAME.into(),
        display_name: "Neutrino-2".into(),
        context: 1000,
        forget: None,
        sees,
        key: key.map(Into::into),
        ping_every,
        sampling_defaults: SamplingDefaults::default(),
        health: HealthInfo {
            device: "test-gpu".into(),
            kv_bits: 8,
            slots: 2,
            vision: if sees { "gpu" } else { "off" },
            draft: true,
        },
        max_connections,
        shutdown,
        metrics: Metrics::new(),
    };
    std::thread::spawn(move || server.listen(&listener));
    address
}

/// Returns the status, raw response headers (lowercased), and body.
fn send_full(address: &str, method: &str, path: &str, headers: &str, body: &str) -> (u16, String, String) {
    let mut stream = TcpStream::connect(address).unwrap();
    let length = body.len();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: x\r\n{headers}Content-Length: {length}\r\n\r\n{body}"
    )
    .unwrap();
    let mut from = io::BufReader::new(stream);
    let mut line = || {
        let mut line = String::new();
        from.read_line(&mut line).unwrap();
        line.trim_end().to_owned()
    };
    let status = line().split(' ').nth(1).unwrap().parse().unwrap();
    let (mut length, mut chunked) = (0, false);
    let mut raw_headers = String::new();
    loop {
        let header = line().to_lowercase();
        if header.is_empty() {
            break;
        }
        raw_headers.push_str(&header);
        raw_headers.push('\n');
        if let Some(n) = header.strip_prefix("content-length: ") {
            length = n.parse().unwrap();
        }
        chunked |= header == "transfer-encoding: chunked";
    }
    let mut body = Vec::new();
    if chunked {
        loop {
            let mut size = String::new();
            from.read_line(&mut size).unwrap();
            let size = usize::from_str_radix(size.trim(), 16).unwrap();
            let start = body.len();
            body.resize(start + size + 2, 0);
            from.read_exact(&mut body[start..]).unwrap();
            body.truncate(start + size);
            if size == 0 {
                break;
            }
        }
    } else {
        body.resize(length, 0);
        from.read_exact(&mut body).unwrap();
    }
    (status, raw_headers, String::from_utf8(body).unwrap())
}

/// Returns the status and body.
fn send(address: &str, method: &str, path: &str, headers: &str, body: &str) -> (u16, String) {
    let (status, _, body) = send_full(address, method, path, headers, body);
    (status, body)
}

fn post(address: &str, path: &str, body: &Value) -> (u16, Value) {
    let (status, body) = send(address, "POST", path, "", &body.to_string());
    (status, serde_json::from_str(&body).unwrap())
}

/// The JSON of each event in a stream.
fn events(address: &str, path: &str, body: &Value) -> Vec<Value> {
    let (status, body) = send(address, "POST", path, "", &body.to_string());
    assert_eq!(status, 200, "{body}");
    let data = body.lines().filter_map(|l| l.strip_prefix("data: "));
    data.filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect()
}

/// While a long prompt is read, streams get pings, and clients that leave are noticed.
#[test]
fn long_prompts_send_pings() {
    let (left, noticed) = channel();
    let read = move |queue: Receiver<Job>| {
        // The first client waits for its reply, and the second one leaves.
        for (job, batches) in queue.into_iter().zip([40, 1000]) {
            let reads = (0..batches).all(|_| {
                std::thread::sleep(Duration::from_millis(10));
                job.steps.send(Step::Reading { cached: 0 }).is_ok()
            });
            if reads {
                let _ = job.steps.send(Step::Done { complete: true });
            }
            left.send(!reads).unwrap();
        }
    };
    let ping_every = Duration::from_millis(50);
    let address = listen(read, None, true, ping_every);
    let body = json!({"max_tokens": 9, "stream": true, "messages": [{"role": "user", "content": "Hi"}]}).to_string();
    let started = Instant::now();
    let (_, reply) = send(&address, "POST", "/v1/messages", "", &body);
    let elapsed = started.elapsed();
    let pings = reply.matches("event: ping").count();
    let most = (elapsed.as_millis() / ping_every.as_millis()) as usize + 2;
    assert!(
        (2..=most).contains(&pings),
        "{pings} pings during 40 batches in {} ms",
        elapsed.as_millis()
    );
    assert!(!noticed.recv().unwrap());
    let mut stream = TcpStream::connect(&address).unwrap();
    let length = body.len();
    write!(
        stream,
        "POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: {length}\r\n\r\n{body}"
    )
    .unwrap();
    std::thread::sleep(Duration::from_millis(100));
    drop(stream);
    assert!(
        noticed.recv().unwrap(),
        "read the whole prompt for a client that had left"
    );
}

fn thoughtful() -> Vec<Part> {
    let args = json!({"path": "/tmp/ü"}).as_object().unwrap().clone();
    vec![
        Part::Thinking("Hmm, a file 🪿".into()),
        Part::Text("I'll look.".into()),
        Part::Call {
            name: "read".into(),
            args,
        },
    ]
}

#[test]
fn openai_replies() {
    let address = serve(thoughtful(), None);
    let mut request = json!({"model": "any", "messages": [{"role": "user", "content": "Read it"}]});
    let (status, reply) = post(&address, "/v1/chat/completions", &request);
    assert_eq!(status, 200, "{reply}");
    let choice = &reply["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], "I'll look.");
    assert_eq!(choice["message"]["reasoning_content"], "Hmm, a file 🪿");
    let function = &choice["message"]["tool_calls"][0]["function"];
    assert_eq!(*function, json!({"name": "read", "arguments": r#"{"path":"/tmp/ü"}"#}));

    request["stream"] = true.into();
    request["stream_options"] = json!({"include_usage": true});
    let events = events(&address, "/v1/chat/completions", &request);
    let joined = |key: &str| -> String {
        { events.iter() }
            .filter_map(|e| e["choices"][0]["delta"][key].as_str())
            .collect()
    };
    assert_eq!(joined("content"), "I'll look.");
    assert_eq!(joined("reasoning_content"), "Hmm, a file 🪿");
    let calls: Vec<_> = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"].get("tool_calls"))
        .collect();
    assert_eq!(calls.len(), 1);
    assert_eq!((&calls[0][0]["index"], &calls[0][0]["function"]), (&json!(0), function));
    let [.., end, usage] = &events[..] else {
        panic!("too short")
    };
    assert_eq!(end["choices"][0]["finish_reason"], "tool_calls");
    // The second request had the same prompt.
    assert!(usage["usage"]["completion_tokens"].as_u64().unwrap() > 10);
}

#[test]
fn anthropic_replies() {
    let address = serve(thoughtful(), None);
    let mut request = json!({"model": "any", "max_tokens": 500, "messages": [{"role": "user", "content": "Read it"}]});
    let (status, reply) = post(&address, "/v1/messages?beta=true", &request);
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["stop_reason"], "tool_use");
    let [thinking, text, call] = &reply["content"].as_array().unwrap()[..] else {
        panic!("{reply}")
    };
    assert_eq!(
        (&thinking["type"], &thinking["thinking"]),
        (&json!("thinking"), &json!("Hmm, a file 🪿"))
    );
    assert_eq!(*text, json!({"type": "text", "text": "I'll look."}));
    assert_eq!(
        (&call["name"], &call["input"]),
        (&json!("read"), &json!({"path": "/tmp/ü"}))
    );

    request["stream"] = true.into();
    let events = events(&address, "/v1/messages", &request);
    // Leave out repeats, to see the shape.
    let mut shape: Vec<String> = Vec::new();
    for event in &events {
        let detail = ["delta", "content_block"]
            .iter()
            .find_map(|k| event[k]["type"].as_str())
            .unwrap_or_default();
        let step = format!("{} {} {detail}", event["type"].as_str().unwrap(), event["index"]);
        if shape.last() != Some(&step) {
            shape.push(step);
        }
    }
    let want = [
        "message_start null ",
        "content_block_start 0 thinking",
        "content_block_delta 0 thinking_delta",
        "content_block_delta 0 signature_delta",
        "content_block_stop 0 ",
        "content_block_start 1 text",
        "content_block_delta 1 text_delta",
        "content_block_stop 1 ",
        "content_block_start 2 tool_use",
        "content_block_delta 2 input_json_delta",
        "content_block_stop 2 ",
        "message_delta null ",
        "message_stop null ",
    ];
    assert_eq!(shape, want);
    let input = events.iter().find_map(|e| e["delta"]["partial_json"].as_str()).unwrap();
    assert_eq!(serde_json::from_str::<Value>(input).unwrap(), json!({"path": "/tmp/ü"}));
}

#[test]
fn both_apis_make_the_same_prompt() {
    let schema = json!({"type": "object", "properties": {"path": {"type": "string"}}});
    let ours = anthropic::parse(&json!({
        "system": [{"type": "text", "text": "Be brief."}],
        "tools": [{"name": "read", "description": "Reads", "input_schema": schema}],
        "messages": [
            {"role": "user", "content": "Go"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "OK", "signature": "x"},
                {"type": "tool_use", "id": "a", "name": "read", "input": {"path": "f"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": [{"type": "text", "text": "hi"}]},
                {"type": "text", "text": "And?"},
            ]},
        ],
    }))
    .unwrap();
    let theirs = openai::parse(&json!({
        "tools": [{"type": "function", "function": {"name": "read", "description": "Reads", "parameters": schema}}],
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Go"},
            {"role": "assistant", "content": null, "reasoning_content": "OK", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"f\"}"}},
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "hi"},
            {"role": "user", "content": "And?"},
        ],
    }))
    .unwrap();
    assert_eq!(ours.chat.messages, theirs.chat.messages);
    assert_eq!(ours.chat.tools, theirs.chat.tools);
}

#[test]
fn stop_texts_and_limits() {
    let address = serve(vec![Part::Text("one two three four".into())], None);
    let ask = |extra: Value| {
        let mut request = json!({"max_tokens": 100, "messages": [{"role": "user", "content": "Count"}]});
        request
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        post(&address, "/v1/messages", &request).1
    };
    let reply = ask(json!({"stop_sequences": ["zzz", "o three"]}));
    assert_eq!(
        (&reply["stop_reason"], &reply["stop_sequence"]),
        (&json!("stop_sequence"), &json!("o three"))
    );
    assert_eq!(reply["content"], json!([{"type": "text", "text": "one tw"}]));
    // Held back at the end, but not a stop after all.
    let reply = ask(json!({"stop_sequences": ["four!"]}));
    assert_eq!(
        (&reply["stop_reason"], &reply["content"][0]["text"]),
        (&json!("end_turn"), &json!("one two three four"))
    );
    // Two tokens start the text, so two are left for its words.
    let reply = ask(json!({"max_tokens": 4}));
    assert_eq!(
        (&reply["stop_reason"], &reply["usage"]["output_tokens"]),
        (&json!("max_tokens"), &json!(4))
    );
    assert_eq!(reply["content"][0]["text"], "one two");
}

/// A PNG of 1x1 pixels.
const DOT: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

#[test]
fn pictures_in_both_apis() {
    let source = json!({"type": "base64", "media_type": "image/png", "data": DOT});
    let image = json!({"type": "image", "source": source});
    let ours = json!({"messages": [
        {"role": "user", "content": [{"type": "text", "text": "Look"}, image]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "see", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "is_error": true, "content": [image]}]},
    ]});
    let theirs = json!({"messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "Look"},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{DOT}")}},
        ]},
    ]});
    let ours_parsed = anthropic::parse(&ours).unwrap().chat;
    let theirs_parsed = openai::parse(&theirs).unwrap().chat;
    let picture = Content::Picture(Arc::new(Picture::new(1, 1, vec![255, 0, 0]).unwrap()));
    assert_eq!(
        ours_parsed.messages[0],
        Message::User(vec!["Look".into(), picture.clone()])
    );
    assert_eq!(theirs_parsed.messages[0], ours_parsed.messages[0]);
    let result = Message::ToolResult {
        name: "see".into(),
        content: vec!["Error".into(), picture],
    };
    assert_eq!(ours_parsed.messages[2], result);

    let (ours, theirs) = (ours.to_string(), theirs.to_string());
    let address = serve(vec![Part::Text("A dot".into())], None);
    let (code, body) = send(&address, "POST", "/v1/messages", "", &ours);
    assert!(code == 200 && body.contains("A dot"), "{body}");
    assert_eq!(send(&address, "POST", "/v1/chat/completions", "", &theirs).0, 200);
    let broken = ours.replace("iVBOR", "iVBOO");
    let (code, body) = send(&address, "POST", "/v1/messages", "", &broken);
    assert!(code == 400 && body.contains("can't read a picture"), "{body}");
    let blind = serve_with(vec![Part::Text("Hi".into())], None, false);
    let (code, body) = send(&blind, "POST", "/v1/messages", "", &ours);
    assert!(code == 400 && body.contains("vision weights"), "{body}");
}

#[test]
fn sampling_has_defaults() {
    let sampling = |body: Value, defaults: SamplingDefaults| {
        sampling_of(&body, defaults)
            .map(|s| (s.temperature, s.top_p, s.presence_penalty, s.frequency_penalty))
            .unwrap()
    };
    let zero = SamplingDefaults::default();
    assert_eq!(sampling(json!({}), zero), (0.6, 0.95, 0.0, 0.0));
    assert_eq!(
        sampling(
            json!({"temperature": 0, "top_p": 1, "presence_penalty": 0.8, "frequency_penalty": -0.5}),
            zero
        ),
        (0.0, 1.0, 0.8, -0.5)
    );
    let custom = SamplingDefaults {
        presence_penalty: 0.8,
        frequency_penalty: 0.25,
    };
    assert_eq!(sampling(json!({}), custom), (0.6, 0.95, 0.8, 0.25));
    assert_eq!(
        sampling(json!({"presence_penalty": 0.0}), custom),
        (0.6, 0.95, 0.0, 0.25)
    );
    assert!(sampling_of(&json!({"temperature": 3}), zero).is_err());
    assert!(sampling_of(&json!({"presence_penalty": 2.5}), zero).is_err());
    assert!(sampling_of(&json!({"presence_penalty": -2.5}), zero).is_err());
    assert!(sampling_of(&json!({"frequency_penalty": "high"}), zero).is_err());
}

#[test]
fn base64_is_decoded() {
    for (text, bytes) in [("", ""), ("Zw==", "g"), ("Z28=", "go"), ("Z29v\r\nc2U", "goose")] {
        assert_eq!(decode_base64(text).as_deref(), Some(bytes.as_bytes()));
    }
    assert_eq!(decode_base64("_-8="), decode_base64("/+8="));
    assert!(decode_base64("Z").is_none() && decode_base64("Zw!=").is_none());
}

#[test]
fn refuses_what_it_cannot_do() {
    let address = serve(vec![Part::Text("Hi".into())], Some("secret"));
    let hi = json!({"messages": [{"role": "user", "content": "Hi"}]}).to_string();
    let status = |headers: &str, path: &str, body: &str| send(&address, "POST", path, headers, body).0;
    let key = "x-api-key: secret\r\n";
    assert_eq!(status("", "/v1/messages", &hi), 401);
    assert_eq!(status("x-api-key: secreT\r\n", "/v1/messages", &hi), 401);
    assert_eq!(status(key, "/v1/messages", &hi), 200);
    assert_eq!(
        status("Authorization: Bearer secret\r\n", "/v1/chat/completions", &hi),
        200
    );
    let from = |origin: &str| status(&format!("{key}Origin: {origin}\r\n"), "/v1/messages", &hi);
    assert_eq!(from("https://evil.example"), 403);
    assert_eq!(from("http://localhost.evil.example:80"), 403);
    assert_eq!(from("http://localhost:3000"), 200);
    assert_eq!(status(key, "/v1/embeddings", &hi), 404);
    assert_eq!(status(key, "/v1/messages", "{oops"), 400);
    assert_eq!(status(key, "/v1/messages", r#"{"messages": []}"#), 400);
    let source = json!({"type": "url", "url": "https://goose.example/a.png"});
    let link = json!({"messages": [{"role": "user", "content": [{"type": "image", "source": source}]}]});
    assert_eq!(status(key, "/v1/messages", &link.to_string()), 400);
    let part = json!({"type": "image_url", "image_url": {"url": "https://goose.example/a.png"}});
    let link = json!({"messages": [{"role": "user", "content": [part]}]});
    assert_eq!(status(key, "/v1/chat/completions", &link.to_string()), 400);
    let long = json!({"messages": [{"role": "user", "content": "goose ".repeat(1000)}]}).to_string();
    let (code, body) = send(&address, "POST", "/v1/messages", key, &long);
    assert!(code == 400 && body.contains("prompt is too long"), "{body}");
    let (code, body) = send(&address, "POST", "/v1/messages/count_tokens", key, &hi);
    assert!(code == 200 && body.starts_with(r#"{"input_tokens":"#), "{body}");
    assert_eq!(code, 200);
    assert!(send(&address, "GET", "/v1/models", key, "").1.contains(MODEL_NAME));
}

#[test]
fn health_reports_status_and_metrics() {
    let shutdown = Arc::new(AtomicBool::new(false));
    let codec = codec();
    let chat = Conversation {
        tools: vec![],
        messages: vec![Message::Assistant(vec![Part::Text("Hello!".into())])],
        effort: 0.45,
        forced_tool: None,
    };
    let mut script = codec.prompt(&chat).unwrap();
    script.tokens.pop();
    let script = script.tokens.split_off(script.shared);
    let address = listen_configured(
        move |queue| {
            let mut worker = Worker::new(
                worker::tests::Fake {
                    script,
                    ..Default::default()
                },
                None,
            );
            queue.into_iter().for_each(|job| worker.run(&job));
        },
        None,
        true,
        PING_EVERY,
        MAX_CONNECTIONS,
        Arc::clone(&shutdown),
    );
    let (code, body) = send(&address, "GET", "/health", "", "");
    assert_eq!(code, 200, "{body}");
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["model"], MODEL_NAME);
    assert_eq!(health["device"], "test-gpu");
    assert_eq!(health["kv_bits"], 8);
    assert_eq!(health["slots"], 2);
    assert_eq!(health["vision"], "gpu");
    assert_eq!(health["draft"], true);
    assert_eq!(health["requests"]["total"], 0);
    assert_eq!(health["guesses"]["tried"], 0);
    assert_eq!(health["guesses"]["accepted"], 0);
    assert_eq!(health["guesses"]["steps"], 0);

    let req = json!({"messages": [{"role": "user", "content": "Hi"}]});
    assert_eq!(post(&address, "/v1/chat/completions", &req).0, 200);

    let (code, body) = send(&address, "GET", "/healthz", "", "");
    assert_eq!(code, 200, "{body}");
    let after: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(after["requests"]["total"], 1);
    assert_eq!(after["requests"]["active"], 0);
    assert_eq!(after["requests"]["failed"], 0);
    assert!(after["tokens"]["prompt"].as_u64().unwrap() > 0);
    assert!(after["tokens"]["reply"].as_u64().unwrap() > 0);

    // During shutdown, health reports 503 draining and new generation jobs get 503.
    shutdown.store(true, Ordering::Relaxed);
    let (code, body) = send(&address, "GET", "/health", "", "");
    assert_eq!(code, 503, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["status"], "draining");
    let (code, headers, _) = send_full(&address, "POST", "/v1/chat/completions", "", &req.to_string());
    assert_eq!(code, 503);
    assert!(headers.contains("retry-after: 5"), "{headers}");
}

#[test]
fn cors_preflight_allows_local_and_blocks_remote() {
    let address = serve(vec![Part::Text("Hi".into())], Some("secret"));
    // Preflight carries no API key and must succeed for local origins.
    let (code, headers, body) = send_full(
        &address,
        "OPTIONS",
        "/v1/chat/completions",
        "Origin: http://localhost:3000\r\n",
        "",
    );
    assert_eq!(code, 204, "{body}");
    assert!(
        headers.contains("access-control-allow-origin: http://localhost:3000"),
        "{headers}"
    );
    assert!(headers.contains("access-control-allow-headers:"), "{headers}");
    // Remote origins are still blocked on preflight.
    let (code, _, _) = send_full(
        &address,
        "OPTIONS",
        "/v1/chat/completions",
        "Origin: https://evil.example\r\n",
        "",
    );
    assert_eq!(code, 403);
    // Normal POST echoes Access-Control-Allow-Origin for admitted local origins.
    let hi = json!({"messages": [{"role": "user", "content": "Hi"}]}).to_string();
    let (code, headers, _) = send_full(
        &address,
        "POST",
        "/v1/chat/completions",
        "Authorization: Bearer secret\r\nOrigin: http://127.0.0.1:5173\r\n",
        &hi,
    );
    assert_eq!(code, 200);
    assert!(
        headers.contains("access-control-allow-origin: http://127.0.0.1:5173"),
        "{headers}"
    );
}

#[test]
fn overload_returns_503_with_retry_after() {
    let (started_tx, started_rx) = channel();
    let (release_tx, release_rx) = channel();
    let address = listen_configured(
        move |queue| {
            let mut first = true;
            for job in queue {
                if first {
                    first = false;
                    let _ = started_tx.send(());
                    let _ = release_rx.recv();
                }
                let _ = job.steps.send(Step::Done { complete: true });
            }
        },
        None,
        true,
        PING_EVERY,
        1,
        Arc::new(AtomicBool::new(false)),
    );
    let req = json!({"messages": [{"role": "user", "content": "Hi"}]}).to_string();
    let addr1 = address.clone();
    let req1 = req.clone();
    let first = std::thread::spawn(move || send(&addr1, "POST", "/v1/chat/completions", "", &req1).0);
    started_rx.recv().unwrap();

    // The single connection slot is occupied; a second request gets 503 immediately.
    let (code, headers, body) = send_full(&address, "POST", "/v1/chat/completions", "", &req);
    assert_eq!(code, 503, "{body}");
    assert!(headers.contains("retry-after: 5"), "{headers}");

    release_tx.send(()).unwrap();
    assert_eq!(first.join().unwrap(), 200);

    // After the first connection finishes, the guard released its slot and requests work again.
    let (code, _) = send(&address, "GET", "/health", "", "");
    assert_eq!(code, 200);
}
