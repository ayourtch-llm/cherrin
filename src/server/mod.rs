//! A local server that speaks the OpenAI and Anthropic APIs.
//!
//! Connection threads translate requests and write replies. A single [`worker`] owns the model.
use std::{
    cell::Cell,
    io::{self, Read, Write},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc::{RecvTimeoutError, Sender, channel},
    },
    time::{Duration, Instant},
};

use anyhow::Result;
use serde_json::{Map, Value, json};
use tiny_http::{Header, Method, Response};

use crate::{
    chat::{Codec, Content, Conversation, Event, Part},
    vision::Picture,
};

pub mod anthropic;
mod loops;
pub mod openai;
mod status;
pub mod store;
pub mod worker;

use worker::{Job, Sampling, Step};

pub const MODEL_NAME: &str = "majorana-1";
/// Used unless a request says otherwise. They're the defaults of Fermion's own runtime for this model. Always taking
/// the most likely token makes it repeat itself.
pub(crate) const TEMPERATURE: f64 = 0.6;
pub(crate) const TOP_P: f64 = 0.95;
const MAX_BODY: u64 = 64 << 20;
/// Cap on simultaneous HTTP connection threads before returning `503 Service Unavailable`.
pub const MAX_CONNECTIONS: usize = 256;
/// Sent while nothing else is, so that clients don't give up during long prompts, and to notice those that left.
pub const PING_EVERY: Duration = Duration::from_secs(5);

/// A problem with a request: an HTTP status and an explanation.
#[derive(Debug)]
pub struct Refusal(pub u16, pub String);

impl Refusal {
    fn bad(message: impl Into<String>) -> Self {
        Self(400, message.into())
    }
}

/// A request for a reply, in either API.
#[derive(Debug)]
pub struct Request {
    pub chat: Conversation,
    pub limit: Option<usize>,
    pub sampling: Sampling,
    pub stop: Vec<String>,
    pub stream: bool,
    /// OpenAI only: end the stream with token counts.
    pub stream_usage: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Usage {
    pub prompt: usize,
    /// How much of the prompt was already known.
    pub cached: usize,
    pub reply: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Finish {
    Complete,
    Limit,
    ToolCalls,
    /// One of the request's stop texts.
    Stop(String),
}

/// What happens during a reply, for an API to put in its own words.
#[derive(Debug)]
pub enum Out {
    Ping,
    Event(Event),
    Finish(Finish, Usage),
    Failed(String),
}

/// Writes one API's stream.
trait Stream {
    fn start(&mut self, to: &mut Sse, usage: Usage) -> io::Result<()>;
    fn write(&mut self, to: &mut Sse, out: Out) -> io::Result<()>;
}

#[derive(Clone, Copy, PartialEq)]
enum Api {
    OpenAi,
    Anthropic,
}

/// Server-wide sampling defaults, used when a request omits those fields.
#[derive(Clone, Copy, Debug, Default)]
pub struct SamplingDefaults {
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

/// Static server configuration reported by `GET /health` and `GET /healthz`.
#[derive(Clone, Debug)]
pub struct HealthInfo {
    pub device: String,
    pub kv_bits: u8,
    pub slots: usize,
    pub vision: &'static str,
    pub draft: bool,
}

impl Default for HealthInfo {
    fn default() -> Self {
        Self {
            device: "unknown".into(),
            kv_bits: 16,
            slots: 1,
            vision: "off",
            draft: false,
        }
    }
}

/// Lock-free server counters exposed via `GET /health`. Only sizes and counts, never content.
pub struct Metrics {
    started: Instant,
    active_connections: AtomicUsize,
    requests_active: AtomicUsize,
    requests_total: AtomicU64,
    requests_failed: AtomicU64,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    reply_tokens: AtomicU64,
    pub guesses: Arc<worker::GuessMetrics>,
}

impl Metrics {
    pub fn new() -> Self {
        Self {
            started: Instant::now(),
            active_connections: AtomicUsize::new(0),
            requests_active: AtomicUsize::new(0),
            requests_total: AtomicU64::new(0),
            requests_failed: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
            reply_tokens: AtomicU64::new(0),
            guesses: Arc::new(worker::GuessMetrics::default()),
        }
    }

    fn record_usage(&self, usage: Usage) {
        self.prompt_tokens.fetch_add(usage.prompt as u64, Ordering::Relaxed);
        self.cached_tokens.fetch_add(usage.cached as u64, Ordering::Relaxed);
        self.reply_tokens.fetch_add(usage.reply as u64, Ordering::Relaxed);
    }
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Decrements an atomic gauge when dropped so panics or early returns never leak counts.
struct CounterGuard<'a>(&'a AtomicUsize);

impl Drop for CounterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Wake-time live Engram learning request routed to the GPU thread when `--engram-learn` is enabled.
pub struct EngramLearnJob {
    pub entry: crate::engram::BuildEntry,
    /// Returns `(insertions, populated_slots)` once applied and persisted.
    pub reply: Sender<Result<(usize, usize)>>,
}

pub struct Server {
    pub codec: Codec,
    pub jobs: Sender<Job>,
    /// Optional channel for live wake-time `POST /v1/engram/learn` updates (`--engram-learn`).
    pub engram_learn: Option<Sender<EngramLearnJob>>,
    /// Model id reported by `/v1/models` and in API replies (e.g. `"neutrino-2"` or `"majorana-1"`).
    pub model: String,
    /// Human-readable model name for `/v1/models`.
    pub display_name: String,
    /// Most tokens in a prompt and its reply.
    pub context: usize,
    /// About how many tokens are kept in view, if the oldest are forgotten.
    pub forget: Option<usize>,
    /// Whether there are weights for pictures.
    pub sees: bool,
    /// Required from clients if set.
    pub key: Option<String>,
    /// Usually [`PING_EVERY`].
    pub ping_every: Duration,
    /// Default repetition penalties when omitted by a request.
    pub sampling_defaults: SamplingDefaults,
    /// Static runtime capabilities reported by `/health`.
    pub health: HealthInfo,
    /// Maximum simultaneous connection threads (`0` falls back to [`MAX_CONNECTIONS`]).
    pub max_connections: usize,
    /// Flipped to `true` during graceful shutdown so `/health` reports draining and new jobs get `503`.
    pub shutdown: Arc<AtomicBool>,
    /// Live atomic request and token counters.
    pub metrics: Metrics,
}

impl Server {
    /// Answer requests until the listener stops.
    pub fn listen(self, listener: &tiny_http::Server) {
        let server = Arc::new(self);
        let cap = if server.max_connections == 0 {
            MAX_CONNECTIONS
        } else {
            server.max_connections
        };
        for request in listener.incoming_requests() {
            let admitted = {
                let mut cur = server.metrics.active_connections.load(Ordering::Acquire);
                loop {
                    if cur >= cap {
                        break false;
                    }
                    match server.metrics.active_connections.compare_exchange_weak(
                        cur,
                        cur + 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break true,
                        Err(actual) => cur = actual,
                    }
                }
            };
            if !admitted {
                server.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
                let api = api_of(request.url());
                let body = error_body(api, 503, "server is busy, too many open connections");
                let retry = Header::from_bytes("Retry-After", "5").expect("a valid header");
                let _ = respond_with(request, 503, &body, None, &[retry]);
                continue;
            }
            let server = Arc::clone(&server);
            std::thread::spawn(move || {
                let _conn = CounterGuard(&server.metrics.active_connections);
                if let Err(error) = server.answer(request) {
                    status::line(&format!("[connection ended: {error}]"));
                }
            });
        }
    }

    fn answer(&self, mut request: tiny_http::Request) -> io::Result<()> {
        let path = request
            .url()
            .split('?')
            .next()
            .unwrap_or_default()
            .trim_end_matches('/')
            .to_owned();
        let api = api_of(&path);
        let refuse = |request: tiny_http::Request, Refusal(status, message): Refusal, origin: Option<&str>| {
            if status >= 500 {
                self.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
            }
            let body = error_body(api, status, &message);
            respond_with(request, status, &body, origin, &[])
        };
        if *request.method() == Method::Options {
            let origin = match origin_of(&request) {
                Ok(origin) => origin,
                Err(refusal) => return refuse(request, refusal, None),
            };
            return respond_preflight(request, origin.as_deref());
        }
        let origin = match self.admit(&request) {
            Ok(origin) => origin,
            Err(refusal) => return refuse(request, refusal, None),
        };
        match (request.method(), path.as_str()) {
            (Method::Get | Method::Head, "") => {
                return respond_with(request, 200, &json!({"status": "ok"}), origin.as_deref(), &[]);
            }
            (Method::Get | Method::Head, "/health" | "/healthz") => {
                let draining = self.shutdown.load(Ordering::Relaxed);
                let status = if draining { 503 } else { 200 };
                return respond_with(request, status, &self.health_json(draining), origin.as_deref(), &[]);
            }
            (Method::Get, "/v1/models") => {
                return respond_with(request, 200, &self.models(), origin.as_deref(), &[]);
            }
            (Method::Get, _) if path.starts_with("/v1/models/") => {
                return respond_with(request, 200, &self.models()["data"][0], origin.as_deref(), &[]);
            }
            (Method::Post, "/v1/engram/learn") => {
                let Some(tx) = &self.engram_learn else {
                    return refuse(
                        request,
                        Refusal::bad("live Engram learning isn't enabled; start the server with --engram-learn FILE"),
                        origin.as_deref(),
                    );
                };
                if self.shutdown.load(Ordering::Relaxed) {
                    return refuse(
                        request,
                        Refusal(503, "server is shutting down".into()),
                        origin.as_deref(),
                    );
                }
                let mut body = Vec::new();
                request.as_reader().take(MAX_BODY + 1).read_to_end(&mut body)?;
                if body.len() as u64 > MAX_BODY {
                    return refuse(
                        request,
                        Refusal(413, "the request is too large".into()),
                        origin.as_deref(),
                    );
                }
                let entry: crate::engram::BuildEntry = match serde_json::from_slice(&body) {
                    Ok(e) => e,
                    Err(e) => return refuse(request, Refusal::bad(format!("invalid JSON: {e}")), origin.as_deref()),
                };
                if entry.fact.is_empty() || entry.prompt.is_empty() {
                    return refuse(
                        request,
                        Refusal::bad("`fact` and `prompt` must be non-empty strings"),
                        origin.as_deref(),
                    );
                }
                let (reply_tx, reply_rx) = channel();
                if tx.send(EngramLearnJob { entry, reply: reply_tx }).is_err() {
                    return refuse(request, Refusal(503, "worker stopped".into()), origin.as_deref());
                }
                return match reply_rx.recv() {
                    Ok(Ok((inserted, populated))) => respond_with(
                        request,
                        200,
                        &json!({"status": "ok", "inserted": inserted, "populated_slots": populated}),
                        origin.as_deref(),
                        &[],
                    ),
                    Ok(Err(e)) => refuse(request, Refusal::bad(format!("{e}")), origin.as_deref()),
                    Err(_) => refuse(request, Refusal(503, "worker dropped reply".into()), origin.as_deref()),
                };
            }
            (Method::Post, "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens") => {}
            _ => {
                let message = format!("{} {} isn't supported", request.method(), request.url());
                return refuse(request, Refusal(404, message), origin.as_deref());
            }
        }
        let mut body = Vec::new();
        request.as_reader().take(MAX_BODY + 1).read_to_end(&mut body)?;
        let parsed = if body.len() as u64 > MAX_BODY {
            Err(Refusal(413, "the request is too large".into()))
        } else {
            serde_json::from_slice(&body)
                .map_err(|e| Refusal::bad(format!("invalid JSON: {e}")))
                .and_then(|body| match api {
                    Api::OpenAi => openai::parse_with(&body, self.sampling_defaults),
                    Api::Anthropic => anthropic::parse_with(&body, self.sampling_defaults),
                })
        };
        let started = parsed.and_then(|parsed| {
            if !self.sees && parsed.chat.has_pictures() {
                return Err(Refusal::bad("pictures need the vision weights, see README.md"));
            }
            let prompt = self
                .codec
                .prompt(&parsed.chat)
                .map_err(|e| Refusal(500, format!("{e:#}")))?;
            Ok((parsed, prompt))
        });
        let (parsed, prompt) = match started {
            Ok(started) => started,
            Err(refusal) => return refuse(request, refusal, origin.as_deref()),
        };
        let length = prompt.tokens.len();
        if path.ends_with("/count_tokens") {
            return respond_with(request, 200, &json!({"input_tokens": length}), origin.as_deref(), &[]);
        }
        if self.shutdown.load(Ordering::Relaxed) {
            self.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
            let body = error_body(api, 503, "server is shutting down");
            let retry = Header::from_bytes("Retry-After", "5").expect("a valid header");
            return respond_with(request, 503, &body, origin.as_deref(), &[retry]);
        }
        if length >= self.context {
            let message = format!("prompt is too long: {length} tokens > {} maximum", self.context - 1);
            return refuse(request, Refusal(400, message), origin.as_deref());
        }
        if let Err(error) = worker::check_shared(prompt.shared, self.forget) {
            return refuse(request, Refusal::bad(error.to_string()), origin.as_deref());
        }

        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        self.metrics.requests_active.fetch_add(1, Ordering::Relaxed);
        let _active = CounterGuard(&self.metrics.requests_active);

        if !parsed.stream {
            let mut whole = Whole::default();
            self.run(&parsed, prompt, |out| {
                whole.add(out);
                Ok(())
            })?;
            return match (whole.failed, whole.finish) {
                (None, Some((finish, usage))) => {
                    let body = match api {
                        Api::OpenAi => openai::reply(&self.model, whole.parts, &finish, usage),
                        Api::Anthropic => anthropic::reply(&self.model, whole.parts, &finish, usage),
                    };
                    respond_with(request, 200, &body, origin.as_deref(), &[])
                }
                (failed, _) => refuse(
                    request,
                    Refusal(500, failed.unwrap_or_else(|| "no reply".into())),
                    origin.as_deref(),
                ),
            };
        }
        let mut to = Sse::start(request.into_writer(), origin.as_deref())?;
        let mut stream: Box<dyn Stream> = match api {
            Api::OpenAi => Box::new(openai::Chunks::new(self.model.clone(), parsed.stream_usage)),
            Api::Anthropic => Box::new(anthropic::Events::new(self.model.clone())),
        };
        stream.start(
            &mut to,
            Usage {
                prompt: length,
                ..Usage::default()
            },
        )?;
        let result = self.run(&parsed, prompt, |out| stream.write(&mut to, out));
        if result.is_err() {
            self.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
            return result;
        }
        to.end()
    }

    /// Check who's asking. Returns the validated local `Origin`, if present.
    fn admit(&self, request: &tiny_http::Request) -> Result<Option<String>, Refusal> {
        let origin = origin_of(request)?;
        let Some(key) = &self.key else { return Ok(origin) };
        let header = |name: &'static str| {
            let found = request.headers().iter().find(|h| h.field.equiv(name));
            found.map(|h| h.value.as_str())
        };
        let given = header("x-api-key").or_else(|| header("Authorization")?.strip_prefix("Bearer "));
        // Takes the same time wherever the first difference is.
        let same = |a: &[u8], b: &[u8]| a.len() == b.len() && a.iter().zip(b).fold(0, |d, (a, b)| d | (a ^ b)) == 0;
        if given.is_some_and(|given| same(given.as_bytes(), key.as_bytes())) {
            Ok(origin)
        } else {
            Err(Refusal(401, "wrong or missing API key".into()))
        }
    }

    fn health_json(&self, draining: bool) -> Value {
        json!({
            "status": if draining { "draining" } else { "ok" },
            "model": self.model,
            "display_name": self.display_name,
            "device": self.health.device,
            "context": self.context,
            "kv_bits": self.health.kv_bits,
            "slots": self.health.slots,
            "vision": self.health.vision,
            "draft": self.health.draft,
            "forget": self.forget,
            "uptime_secs": self.metrics.started.elapsed().as_secs(),
            "requests": {
                "active": self.metrics.requests_active.load(Ordering::Relaxed),
                "total": self.metrics.requests_total.load(Ordering::Relaxed),
                "failed": self.metrics.requests_failed.load(Ordering::Relaxed),
            },
            "tokens": {
                "prompt": self.metrics.prompt_tokens.load(Ordering::Relaxed),
                "cached": self.metrics.cached_tokens.load(Ordering::Relaxed),
                "reply": self.metrics.reply_tokens.load(Ordering::Relaxed),
            },
            "guesses": {
                "tried": self.metrics.guesses.tried.load(Ordering::Relaxed),
                "accepted": self.metrics.guesses.accepted.load(Ordering::Relaxed),
                "steps": self.metrics.guesses.steps.load(Ordering::Relaxed),
            },
        })
    }

    /// Has the fields of both APIs.
    fn models(&self) -> Value {
        json!({
            "object": "list",
            "data": [{
                "id": self.model, "object": "model", "created": 0, "owned_by": "fermion-research",
                "type": "model", "display_name": self.display_name, "created_at": "1970-01-01T00:00:00Z",
                "max_input_tokens": self.context, "max_tokens": self.context,
            }],
            "has_more": false, "first_id": self.model, "last_id": self.model,
        })
    }

    /// Queue a request and pass on what happens. An error from `out` cancels it.
    fn run(
        &self,
        request: &Request,
        prompt: crate::chat::Prompt,
        mut out: impl FnMut(Out) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut usage = Usage {
            prompt: prompt.tokens.len(),
            ..Usage::default()
        };
        let mut reply = self.codec.reply(&prompt).map_err(io::Error::other)?;
        let (steps, received) = channel();
        let limit = request.limit.unwrap_or(usize::MAX);
        let job = Job {
            prompt,
            limit,
            sampling: request.sampling,
            steps,
        };
        if self.jobs.send(job).is_err() {
            return out(Out::Failed("the model has stopped".into()));
        }
        let mut stop = StopFilter::new(&request.stop);
        let mut called = false;
        let mut pass_on =
            |events: Vec<Event>, out: &mut dyn FnMut(Out) -> io::Result<()>| -> io::Result<Option<String>> {
                for event in events {
                    called |= matches!(event, Event::Call { .. });
                    let (events, hit) = stop.filter(event);
                    for event in events {
                        out(Out::Event(event))?;
                    }
                    if hit.is_some() {
                        return Ok(hit);
                    }
                }
                Ok(None)
            };
        // Not all that the model does can be passed on, such as reading the prompt or half of a tool call.
        let last = Cell::new(Instant::now());
        let mut out = |what| {
            last.set(Instant::now());
            out(what)
        };
        let finish = loop {
            let quiet = last.get().elapsed();
            if quiet >= self.ping_every {
                out(Out::Ping)?;
            }
            match received.recv_timeout(self.ping_every.saturating_sub(quiet)) {
                Ok(Step::Reading { cached }) => usage.cached = cached,
                Ok(Step::Token(token)) => {
                    usage.reply += 1;
                    let events = reply.push(token).map_err(io::Error::other)?;
                    if let Some(text) = pass_on(events, &mut out)? {
                        break Finish::Stop(text);
                    }
                }
                Ok(Step::Done { complete }) => {
                    let events = reply.cut().map_err(io::Error::other)?;
                    let hit = pass_on(events, &mut out)?;
                    break match hit {
                        Some(text) => Finish::Stop(text),
                        None if !complete => Finish::Limit,
                        None if called => Finish::ToolCalls,
                        None => Finish::Complete,
                    };
                }
                Ok(Step::Failed(message)) => {
                    self.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
                    return out(Out::Failed(message));
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    self.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
                    return out(Out::Failed("the model has stopped".into()));
                }
            }
        };
        self.metrics.record_usage(usage);
        out(Out::Finish(finish, usage))
    }
}

/// Collects a reply that isn't streamed.
#[derive(Default)]
pub(crate) struct Whole {
    pub parts: Vec<Part>,
    /// The last part can still grow.
    open: bool,
    finish: Option<(Finish, Usage)>,
    failed: Option<String>,
}

impl Whole {
    pub fn add(&mut self, out: Out) {
        match out {
            Out::Ping => {}
            Out::Event(Event::End) => self.open = false,
            Out::Event(Event::Call { name, args }) => self.parts.push(Part::Call { name, args }),
            Out::Event(Event::Thinking(new)) => match self.parts.last_mut() {
                Some(Part::Thinking(text)) if self.open => text.push_str(&new),
                _ => {
                    self.parts.push(Part::Thinking(new));
                    self.open = true;
                }
            },
            Out::Event(Event::Text(new)) => match self.parts.last_mut() {
                Some(Part::Text(text)) if self.open => text.push_str(&new),
                _ => {
                    self.parts.push(Part::Text(new));
                    self.open = true;
                }
            },
            Out::Finish(finish, usage) => self.finish = Some((finish, usage)),
            Out::Failed(message) => self.failed = Some(message),
        }
    }
}

/// Ends the answer at any of the given texts, which aren't part of it.
struct StopFilter<'a> {
    stops: &'a [String],
    /// Might be the start of a stop text.
    held: String,
}

impl<'a> StopFilter<'a> {
    fn new(stops: &'a [String]) -> Self {
        Self {
            stops,
            held: String::new(),
        }
    }

    fn filter(&mut self, event: Event) -> (Vec<Event>, Option<String>) {
        match event {
            Event::Text(text) if !self.stops.is_empty() => {
                self.held.push_str(&text);
                let hits = self.stops.iter().filter_map(|s| Some((self.held.find(s)?, s)));
                if let Some((at, stop)) = hits.min_by_key(|hit| hit.0) {
                    self.held.truncate(at);
                    return (
                        vec![Event::Text(std::mem::take(&mut self.held)), Event::End],
                        Some(stop.clone()),
                    );
                }
                // Hold back the longest ending that a stop text could start with.
                let starts = self.held.char_indices().map(|(i, _)| i);
                let keep = |&i: &usize| self.stops.iter().any(|s| s.starts_with(&self.held[i..]));
                let from = { starts }.find(keep).unwrap_or(self.held.len());
                let held = self.held.split_off(from);
                let text = std::mem::replace(&mut self.held, held);
                (
                    if text.is_empty() {
                        vec![]
                    } else {
                        vec![Event::Text(text)]
                    },
                    None,
                )
            }
            Event::End if !self.held.is_empty() => {
                (vec![Event::Text(std::mem::take(&mut self.held)), Event::End], None)
            }
            event => (vec![event], None),
        }
    }
}

/// Server-sent events, in HTTP chunks so that the connection can be used again.
pub struct Sse(Box<dyn Write + Send>);

impl Sse {
    fn start(mut to: Box<dyn Write + Send>, origin: Option<&str>) -> io::Result<Self> {
        to.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\
              Transfer-Encoding: chunked\r\n",
        )?;
        if let Some(origin) = origin {
            write!(to, "Access-Control-Allow-Origin: {origin}\r\nVary: Origin\r\n")?;
        }
        to.write_all(b"\r\n")?;
        to.flush()?;
        Ok(Self(to))
    }

    fn raw(&mut self, text: &str) -> io::Result<()> {
        write!(self.0, "{:x}\r\n{text}\r\n", text.len())?;
        self.0.flush()
    }

    /// An event without a name.
    fn data(&mut self, data: &Value) -> io::Result<()> {
        self.raw(&format!("data: {data}\n\n"))
    }

    /// An event named after its `type`.
    fn event(&mut self, data: &Value) -> io::Result<()> {
        let name = data["type"].as_str().unwrap_or_default();
        self.raw(&format!("event: {name}\ndata: {data}\n\n"))
    }

    fn end(mut self) -> io::Result<()> {
        self.0.write_all(b"0\r\n\r\n")?;
        self.0.flush()
    }
}

fn api_of(url: &str) -> Api {
    let path = url.split('?').next().unwrap_or_default();
    if path.starts_with("/v1/messages") {
        Api::Anthropic
    } else {
        Api::OpenAi
    }
}

fn error_body(api: Api, status: u16, message: &str) -> Value {
    match api {
        Api::OpenAi => openai::error(status, message),
        Api::Anthropic => anthropic::error(status, message),
    }
}

/// Validates the browser `Origin` header, allowing only loopback hosts.
fn origin_of(request: &tiny_http::Request) -> Result<Option<String>, Refusal> {
    let origin = request
        .headers()
        .iter()
        .find(|h| h.field.equiv("Origin"))
        .map(|h| h.value.as_str());
    let Some(origin) = origin else { return Ok(None) };
    if origin.contains(['\r', '\n']) {
        return Err(Refusal(403, "invalid Origin header".into()));
    }
    // Web pages can send requests to local servers. Browsers say which page it was.
    let host = origin.split("://").last().unwrap_or_default();
    let host = host.rsplit_once(':').map_or(host, |(host, _)| host);
    if !["localhost", "127.0.0.1", "[::1]"].contains(&host) {
        return Err(Refusal(403, format!("requests from {origin} aren't allowed")));
    }
    Ok(Some(origin.to_owned()))
}

fn respond_with(
    request: tiny_http::Request,
    status: u16,
    body: &Value,
    origin: Option<&str>,
    extra: &[Header],
) -> io::Result<()> {
    let json = Header::from_bytes("Content-Type", "application/json").expect("a valid header");
    let mut response = Response::from_string(body.to_string())
        .with_status_code(status)
        .with_header(json);
    if let Some(origin) = origin
        && let Ok(allow) = Header::from_bytes("Access-Control-Allow-Origin", origin)
    {
        response = response
            .with_header(allow)
            .with_header(Header::from_bytes("Vary", "Origin").expect("a valid header"));
    }
    for header in extra {
        response = response.with_header(header.clone());
    }
    request.respond(response)
}

fn respond_preflight(request: tiny_http::Request, origin: Option<&str>) -> io::Result<()> {
    let mut response = Response::empty(204)
        .with_header(Header::from_bytes("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS").expect("valid"))
        .with_header(
            Header::from_bytes(
                "Access-Control-Allow-Headers",
                "Content-Type, Authorization, x-api-key, anthropic-version",
            )
            .expect("valid"),
        )
        .with_header(Header::from_bytes("Access-Control-Max-Age", "600").expect("valid"));
    if let Some(origin) = origin
        && let Ok(allow) = Header::from_bytes("Access-Control-Allow-Origin", origin)
    {
        response = response
            .with_header(allow)
            .with_header(Header::from_bytes("Vary", "Origin").expect("valid"));
    }
    request.respond(response)
}

/// An identifier that's different every time.
fn new_id(prefix: &str) -> String {
    use std::hash::{BuildHasher, RandomState};
    format!("{prefix}{:016x}", RandomState::new().hash_one(prefix))
}

fn random_seed() -> u64 {
    use std::hash::{BuildHasher, RandomState};
    RandomState::new().hash_one(0)
}

// ---- Reading JSON

fn text_of<'v>(value: &'v Value, key: &str) -> Result<&'v str, Refusal> {
    value[key]
        .as_str()
        .ok_or_else(|| Refusal::bad(format!("{key} must be a string")))
}

/// A picture in base64. Links aren't followed, since that would let requests reach other machines.
fn picture_of(base64: &str) -> Result<Content, Refusal> {
    let picture = decode_base64(base64)
        .ok_or_else(|| anyhow::anyhow!("invalid base64"))
        .and_then(|file| Picture::decode(&file));
    let picture = picture.map_err(|e| Refusal::bad(format!("can't read a picture: {e:#}")))?;
    Ok(Content::Picture(Arc::new(picture)))
}

fn decode_base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut bits, mut count) = (0u32, 0);
    // Some clients break it into lines.
    let text = text.trim_end().trim_end_matches('=');
    for c in text.bytes().filter(|c| !matches!(c, b'\r' | b'\n')) {
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        (bits, count) = (bits << 6 | u32::from(value), count + 6);
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
    }
    // A single character left over has too few bits for a byte.
    (count < 6).then_some(out)
}

fn list_of<'v>(value: &'v Value, key: &str) -> Result<&'v [Value], Refusal> {
    match &value[key] {
        Value::Null => Ok(&[]),
        Value::Array(list) => Ok(list),
        _ => Err(Refusal::bad(format!("{key} must be a list"))),
    }
}

fn sampling_of(body: &Value, defaults: SamplingDefaults) -> Result<Sampling, Refusal> {
    let number = |key: &str, default: f64, min: f64, max: f64| match &body[key] {
        Value::Null => Ok(default),
        value => value
            .as_f64()
            .filter(|n| (min..=max).contains(n))
            .ok_or_else(|| Refusal::bad(format!("{key} must be from {min} to {max}"))),
    };
    Ok(Sampling {
        temperature: number("temperature", TEMPERATURE, 0.0, 2.0)? as f32,
        top_p: number("top_p", TOP_P, 0.0, 1.0)? as f32,
        presence_penalty: number("presence_penalty", f64::from(defaults.presence_penalty), -2.0, 2.0)? as f32,
        frequency_penalty: number("frequency_penalty", f64::from(defaults.frequency_penalty), -2.0, 2.0)? as f32,
        seed: body["seed"].as_u64().unwrap_or_else(random_seed),
    })
}

fn limit_of(value: &Value) -> Result<Option<usize>, Refusal> {
    match value {
        Value::Null => Ok(None),
        value => match value.as_u64() {
            Some(n) if n > 0 => Ok(Some(n as usize)),
            _ => Err(Refusal::bad("the token limit must be a positive number")),
        },
    }
}

fn arguments(value: &Value) -> Result<Map<String, Value>, Refusal> {
    match value {
        Value::Null => Ok(Map::new()),
        Value::Object(map) => Ok(map.clone()),
        _ => Err(Refusal::bad("tool arguments must be an object")),
    }
}

#[cfg(test)]
pub(crate) mod tests;
