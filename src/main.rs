#[cfg(any(target_os = "macos", target_os = "linux"))]
use std::{
    cell::RefCell,
    net::IpAddr,
    rc::Rc,
    sync::{
        Arc,
        mpsc::{RecvTimeoutError, channel},
    },
    time::Duration,
};
use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
#[cfg(any(target_os = "macos", target_os = "linux"))]
use cherrin::adapter::{DistillExample, DistillTarget, Target, TeacherDist};
use cherrin::{
    adapter::{self, Cartridge},
    chat,
    container::Container,
    download::{self, DownloadOptions},
    engram::{self, EngramBuilder, EngramConfig},
    expert,
    gguf::Gguf,
    guess::{self, CpuDrafter},
    lua_vm::{self, LuaRuntime},
    model::{Model, Session, Weights, majorana::MajoranaModel},
    models::{self, DEFAULT_MODELS_DIR, DRAFT_REL, KnownModel, VISION_REL},
    pick,
    pick::Candidate,
    reference::Reference,
    suffix_mem::{DEFAULT_DIR_MAX_BYTES, SuffixDrafter},
};
#[cfg(any(target_os = "macos", target_os = "linux"))]
use cherrin::{
    agent::{Local, Terminal, remote::Remote},
    chat::Codec,
    model::gpu::{Checkpoint, GpuModel, GpuSession, KvFormat},
    model::pieces,
    server::{self, SamplingDefaults},
    vision::{Picture, Vision},
};
use clap::{Args, Parser, Subcommand, ValueEnum};
use tokenizers::Tokenizer;

const EOS: u32 = 200_006;
/// How long the server waits for more before it saves a conversation.
#[cfg(any(target_os = "macos", target_os = "linux"))]
const IDLE: Duration = Duration::from_secs(20);
/// What Neutrino-2 was released for. Its base model takes up to 1,048,576 tokens, so more is allowed, with a warning.
#[cfg(any(target_os = "macos", target_os = "linux"))]
const RELEASED_CONTEXT: usize = 131_072;
#[cfg(any(target_os = "macos", target_os = "linux"))]
const BASE_CONTEXT: usize = 1_048_576;
/// Prompt tokens processed together.
const BATCH: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Device {
    Gpu,
    Cpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ExpertPart {
    #[value(name = "gate-up")]
    GateUp,
    Down,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum DownloadModel {
    #[value(name = "cherrin-big")]
    CherrinBig,
    #[value(name = "cherrin-a2-p1", alias = "cherrin-a2")]
    CherrinA2P1,
    #[value(name = "cherrin-a1", alias = "cherrin")]
    CherrinA1,
    #[value(name = "majorana-1", alias = "majorana")]
    Majorana1,
    #[value(name = "majorana-1-1.5bpw", aliases = ["majorana-1.5bpw", "majorana-1.5"])]
    Majorana1_15Bpw,
    #[value(name = "neutrino-2", alias = "neutrino")]
    Neutrino2,
}

impl From<DownloadModel> for KnownModel {
    fn from(model: DownloadModel) -> Self {
        match model {
            DownloadModel::CherrinBig => Self::CherrinBig,
            DownloadModel::CherrinA2P1 => Self::CherrinA2P1,
            DownloadModel::CherrinA1 => Self::CherrinA1,
            DownloadModel::Neutrino2 => Self::Neutrino2,
            DownloadModel::Majorana1 => Self::Majorana1,
            DownloadModel::Majorana1_15Bpw => Self::Majorana1_15Bpw,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvChoice {
    Bits16,
    Bits8,
    Bits8All,
    Bits4,
}

impl KvChoice {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn to_format(self) -> KvFormat {
        match self {
            Self::Bits16 | Self::Bits4 => KvFormat::Bits16,
            Self::Bits8 => KvFormat::Bits8,
            Self::Bits8All => KvFormat::Bits8All,
        }
    }
}

fn parse_kv_bits(s: &str) -> std::result::Result<KvChoice, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "16" => Ok(KvChoice::Bits16),
        "8" => Ok(KvChoice::Bits8),
        "8-all" | "8all" | "all8" => Ok(KvChoice::Bits8All),
        "4" => Ok(KvChoice::Bits4),
        _ => Err("keys and values can be 16, 8, 8-all, or 4".into()),
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn parse_penalty(s: &str) -> std::result::Result<f32, String> {
    let value: f32 = s.parse().map_err(|_| format!("invalid penalty {s}"))?;
    if (-2.0..=2.0).contains(&value) {
        Ok(value)
    } else {
        Err("penalty must be from -2.0 to 2.0".into())
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn parse_slots(s: &str) -> std::result::Result<usize, String> {
    match s.parse::<usize>() {
        Ok(n) if (1..=16).contains(&n) => Ok(n),
        _ => Err("there can be 1 to 16 slots".into()),
    }
}

fn parse_effort(s: &str) -> std::result::Result<f32, String> {
    if let Some(level) = chat::effort(s) {
        return Ok(level);
    }
    match s.parse::<f32>() {
        Ok(value) if (0.0..=1.0).contains(&value) => Ok(value),
        _ => Err("effort must be none, minimal, low, medium, high, xhigh, max, or 0.0 to 1.0".into()),
    }
}

/// Inference engine for Majorana-1 and Neutrino-2.
#[derive(Parser, Debug)]
#[command(name = "cherrin", version, about = "Inference engine for Majorana-1 and Neutrino-2")]
struct Cli {
    /// Model name (cherrin-big, cherrin-a1, majorana-1, majorana-1-1.5bpw, neutrino-2) or weight file path.
    /// Defaults to majorana-1 (or the first installed model in --models-dir) unless --no-auto is set.
    #[arg(short, long, global = true, env = "CHERRIN_MODEL", value_name = "NAME|FILE")]
    model: Option<String>,

    /// Root folder for downloaded models and shared components (tokenizer, draft/MTP, vision).
    #[arg(
        long,
        global = true,
        env = "CHERRIN_MODELS_DIR",
        default_value = DEFAULT_MODELS_DIR,
        value_name = "DIR"
    )]
    models_dir: PathBuf,

    /// Disable automatic discovery of the default model and optional components (draft/MTP, vision);
    /// only load what is explicitly specified via CLI flags or environment variables.
    #[arg(long, alias = "explicit", global = true)]
    no_auto: bool,

    /// Tokenizer JSON file (defaults to models/tokenizer.json or alongside --model).
    #[arg(long, global = true, env = "CHERRIN_TOKENIZER", value_name = "FILE")]
    tokenizer: Option<PathBuf>,

    /// KV cache precision: 16 (FP16), 8 (8-bit full layers), 8-all (8-bit all 48 layers), or 4 (data-free Hadamard-128 int4 full layers).
    #[arg(long, global = true, value_parser = parse_kv_bits, value_name = "16|8|8-all|4")]
    kv_bits: Option<KvChoice>,

    /// Clean-room `CHRKVC1` cross-layer int4 KV codec file for full-attention layers.
    #[arg(long, global = true, env = "CHERRIN_KV_CODEC", value_name = "FILE")]
    kv_codec: Option<PathBuf>,

    /// Override exact FP16 recent window for `--kv-bits 4` / `--kv-codec` (`128..=512`, default: codec header / 128).
    #[arg(long, global = true, value_name = "TOKENS")]
    kv_recent: Option<usize>,

    /// Speculative draft / MTP head weights, or `off` to disable.
    #[arg(long, alias = "mtp", global = true, env = "CHERRIN_DRAFT", value_name = "FILE|off")]
    draft: Option<OsString>,

    /// HashMem rolling-suffix corpus drafter (`.csm` index, source directory/file, or `off`).
    #[arg(long, global = true, env = "CHERRIN_CORPUS_DRAFT", value_name = "PATH|off")]
    corpus_draft: Option<OsString>,

    /// LoRA adapter cartridge (`CHRLORA1`) to compose additively, optionally with `:SCALE` (repeatable).
    #[arg(long = "adapter", global = true, value_name = "FILE[:SCALE]")]
    adapters: Vec<String>,

    /// CPU-`mmap` Engram memory cartridge (`CHRENGR1`), optionally with `:SCALE` (repeatable).
    #[arg(long = "engram", global = true, value_name = "FILE[:SCALE]")]
    engrams: Vec<String>,

    /// Enable the inline zero-reset sandboxed Lua 5.4 coprocessor (`<|lua|>...<|/lua|>`).
    #[arg(long, global = true)]
    lua: bool,

    /// Execution device (gpu or cpu).
    #[arg(
        long,
        global = true,
        env = "CHERRIN_DEVICE",
        value_enum,
        default_value_t = Device::Gpu
    )]
    device: Device,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Download a model and its components (tokenizer, draft/MTP, vision) into ./models.
    Download(DownloadArgs),

    /// Inspect model weights and layout.
    Inspect,

    /// Serve the OpenAI (/v1) and Anthropic (/v1/messages) APIs.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Serve(ServeArgs),

    /// Answer a single chat message greedily, optionally with one or more images.
    Chat(ChatArgs),

    /// Continue raw text without chat formatting.
    Generate {
        /// Prompt text to continue.
        prompt: String,
        /// Maximum new tokens to generate.
        #[arg(default_value_t = 32)]
        limit: usize,
    },

    /// Read a document into a saved session to ask about later.
    Read {
        /// Continue from an existing saved session.
        #[arg(long, value_name = "FILE")]
        session: Option<PathBuf>,
        /// Destination session file.
        #[arg(long, required = true, value_name = "FILE")]
        save: PathBuf,
        /// Text file to read.
        path: PathBuf,
    },

    /// Solve a task with shell commands using the local model or OPENAI_BASE_URL.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Agent(AgentArgs),

    /// Compare next-token predictions against reference JSON files.
    Compare {
        /// Reference JSON files from tools/capture_reference.py.
        #[arg(required = true, value_name = "REFERENCE")]
        paths: Vec<PathBuf>,
    },

    /// Report cross-entropy loss (nats/token) on a text file.
    Score {
        /// Text file to score.
        path: PathBuf,
        /// Starting token offset.
        start: usize,
        /// Number of tokens to score.
        count: usize,
    },

    /// Benchmark raw GPU matrix products (Neutrino-2).
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    GpuBench,

    /// Compare GPU and CPU layer-by-layer activations on a prompt.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    GpuCheck {
        /// Prompt text to compare.
        prompt: String,
    },

    /// Write one decoded Neutrino-2 expert matrix as raw little-endian f32.
    DumpExpert {
        layer: usize,
        index: usize,
        #[arg(value_enum)]
        part: ExpertPart,
        out: PathBuf,
    },

    /// Inspect, compose/SVD-compress, or context-distill `CHRLORA1` LoRA adapter cartridges.
    #[command(subcommand)]
    Adapter(AdapterCommand),

    /// Inspect or build `CHRENGR1` CPU-`mmap` Engram memory cartridges.
    #[command(subcommand)]
    Engram(EngramCommand),

    /// Build or inspect `CHRCSM01` HashMem rolling-suffix corpus drafter indexes.
    #[command(subcommand)]
    SuffixIndex(SuffixIndexCommand),

    /// Inspect `CHRKVC1` cross-layer int4 KV codec files.
    #[command(subcommand)]
    KvCodec(KvCodecCommand),
}

#[derive(Subcommand, Debug)]
enum KvCodecCommand {
    /// Print header, group ranks, footprint, and calibration metadata of a `CHRKVC1` codec file.
    Inspect {
        /// Path to the `.codec` file.
        path: PathBuf,
    },
}

#[derive(Subcommand, Debug)]
enum SuffixIndexCommand {
    /// Build a `CHRCSM01` suffix-drafter index from one or more source files or directories.
    Build {
        /// Output `.csm` index path.
        #[arg(short, long, value_name = "FILE")]
        out: PathBuf,
        /// Maximum source bytes to index (default: 32 MiB).
        #[arg(long, default_value_t = 32 * 1024 * 1024)]
        max_bytes: usize,
        /// Input text/source files or directories to index.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
    },

    /// Inspect a `CHRCSM01` suffix-drafter index.
    Inspect {
        /// Path to the `.csm` index file.
        path: PathBuf,
    },
}

#[derive(Subcommand, Debug)]
enum EngramCommand {
    /// Inspect a `CHRENGR1` Engram cartridge's configuration, occupancy, and norms.
    Inspect {
        /// Path to the `.weights` Engram cartridge.
        path: PathBuf,
    },

    /// Build a `CHRENGR1` Engram cartridge in one forward pass per fact/prompt pair (zero backprop).
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Build(EngramBuildArgs),

    /// Online wake-time `< 1 s` update: contrast one fact/prompt pair and persist into a `CHRENGR1` cartridge.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Learn(EngramLearnArgs),

    /// Offline sleep consolidation: prune dead slots, clip outliers, compact buckets, and check replay drift.
    Sleep(EngramSleepArgs),
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[derive(Args, Debug)]
struct EngramBuildArgs {
    /// JSONL file of `{"fact": "...", "prompt": "...", "response": "...", "tail_tokens": 4}` entries.
    #[arg(long, value_name = "FILE")]
    data: PathBuf,

    /// Optional shared context document (up to 256K tokens) prefetched once via KV checkpoint reuse.
    #[arg(long, value_name = "FILE")]
    context: Option<PathBuf>,

    /// Optional existing `CHRENGR1` file to append/merge new entries into.
    #[arg(long, value_name = "FILE")]
    base: Option<PathBuf>,

    /// Output `CHRENGR1` file path.
    #[arg(short, long, value_name = "FILE")]
    out: PathBuf,

    /// Layer run boundary to inject at (`0` = embedding, `42` = post-loop, `48` = post-L23, default: 48).
    #[arg(long, default_value_t = 48)]
    inject_run: usize,

    /// Minimum N-gram length (`1..=4`, default: 2).
    #[arg(long, default_value_t = 2)]
    ngram_min: usize,

    /// Maximum N-gram length (`ngram_min..=4`, default: 4).
    #[arg(long, default_value_t = 4)]
    ngram_max: usize,

    /// Initial hash table capacity (rounded up to a power of two; grows automatically).
    #[arg(long, default_value_t = 1024)]
    buckets: usize,

    /// Cosine-similarity context gate temperature (default: 12.0).
    #[arg(long, default_value_t = 12.0)]
    gate_temp: f32,

    /// Cosine-similarity context gate bias (default: -6.0).
    #[arg(long, default_value_t = -6.0, allow_hyphen_values = true)]
    gate_bias: f32,
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[derive(Args, Debug)]
struct EngramLearnArgs {
    /// Path to the `CHRENGR1` cartridge to update (created if it does not exist).
    #[arg(short, long, value_name = "FILE")]
    file: PathBuf,

    /// Fact/context text to remember.
    #[arg(long)]
    fact: String,

    /// Prompt/query trigger text.
    #[arg(long)]
    prompt: String,

    /// Optional answer continuation so multi-token replies stay guided.
    #[arg(long, default_value = "")]
    response: String,

    /// Number of trailing prompt tokens to anchor N-grams on (default: 4).
    #[arg(long, default_value_t = 4)]
    tail_tokens: usize,
}

#[derive(Args, Debug)]
struct EngramSleepArgs {
    /// Input `CHRENGR1` cartridge path.
    input: PathBuf,

    /// Output consolidated `CHRENGR1` path (may equal input for atomic in-place consolidation).
    #[arg(short, long, value_name = "FILE")]
    out: PathBuf,

    /// Drop slots with `||value||_2` below this threshold (default: 0.5).
    #[arg(long, default_value_t = 0.5)]
    min_norm: f32,

    /// Clip slots with `||value||_2` above this threshold (default: 150.0).
    #[arg(long, default_value_t = 150.0)]
    max_norm: f32,

    /// Optional general-text replay file to verify zero regression before writing (requires GPU/model).
    #[arg(long, value_name = "FILE")]
    replay: Option<PathBuf>,

    /// Maximum allowed mean cross-entropy drift (nats/token) on `--replay` (default: 0.05).
    #[arg(long, default_value_t = 0.05)]
    max_drift: f64,
}

#[derive(Subcommand, Debug)]
enum AdapterCommand {
    /// Inspect a `CHRLORA1` LoRA cartridge's layers, ranks, and norms.
    Inspect {
        /// Path to the `.weights` LoRA cartridge.
        path: PathBuf,
    },

    /// Compose, blend, subtract (`FILE:-SCALE`), or SVD-compress `CHRLORA1` cartridges.
    Compose {
        /// Output `CHRLORA1` file path.
        #[arg(short, long, value_name = "FILE")]
        out: PathBuf,
        /// Optional target rank for exact thin-QR + SVD compression.
        #[arg(long, value_name = "RANK")]
        rank: Option<usize>,
        /// Input cartridges (`FILE` or `FILE:SCALE`, repeatable).
        #[arg(required = true, value_name = "FILE[:SCALE]")]
        inputs: Vec<String>,
    },

    /// Distill in-context knowledge (docs, system prompts, or prior sessions) into a `CHRLORA1` LoRA cartridge ("Sleep").
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Distill(AdapterDistillArgs),
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[derive(Args, Debug)]
struct AdapterDistillArgs {
    /// JSONL of `{"context", "query", "response"}` pairs, or plain UTF-8 text (when paired with `--context`).
    #[arg(long, value_name = "FILE")]
    data: PathBuf,

    /// Optional shared context file (document, system prompt, or prior session) seen only by the frozen teacher.
    #[arg(long, value_name = "FILE")]
    context: Option<PathBuf>,

    /// Output `CHRLORA1` file path.
    #[arg(short, long, value_name = "FILE")]
    out: PathBuf,

    /// Relative ridge regularization for closed-form Woodbury solve (default: 1e-2).
    #[arg(long, default_value_t = 1e-2)]
    ridge: f64,

    /// Optional per-layer Frobenius norm cap `||dW||_F` enforced via adaptive ridge damping.
    #[arg(long, value_name = "NORM")]
    max_norm: Option<f64>,

    /// Optional general-text replay anchor file to suppress drift and prevent catastrophic forgetting.
    #[arg(long, value_name = "FILE")]
    replay: Option<PathBuf>,

    /// Weight of the replay-anchor null-space penalty (default: 1.0 when `--replay` is set).
    #[arg(long, default_value_t = 1.0)]
    replay_weight: f64,

    /// Maximum tokens read from `--replay` (default: 64).
    #[arg(long, default_value_t = 64)]
    replay_tokens: usize,

    /// Greedy tokens for the frozen teacher to generate when a JSONL entry omits `"response"` (default: 0).
    #[arg(long, default_value_t = 0)]
    generate_tokens: usize,

    /// Number of top teacher probabilities retained per position for KL reporting (default: 64).
    #[arg(long, default_value_t = 64)]
    top_k: usize,

    /// Softmax temperature for KL reporting (default: 1.0).
    #[arg(long, default_value_t = 1.0)]
    temperature: f32,

    /// LoRA rank (default: 8).
    #[arg(long, default_value_t = 8)]
    rank: usize,

    /// Target layers, e.g. `20..24`, `18..24`, or `22,23` (default: `20..24`).
    #[arg(long, default_value = "20..24")]
    layers: String,
}

#[derive(Args, Debug)]
struct DownloadArgs {
    /// Model to download (cherrin-big, cherrin-a1, majorana-1, majorana-1-1.5bpw, or neutrino-2; defaults to majorana-1).
    #[arg(
        id = "target",
        value_name = "MODEL",
        value_enum,
        default_value_t = DownloadModel::Majorana1
    )]
    target: DownloadModel,

    /// Skip downloading the speculative draft / MTP head (138 MB).
    #[arg(long, alias = "no-mtp")]
    no_draft: bool,

    /// Skip downloading the Inkling-2-Mini vision encoder (637 MB).
    #[arg(long)]
    no_vision: bool,
}

#[derive(Args, Debug)]
struct ChatArgs {
    /// Continue from a saved session file.
    #[arg(long, value_name = "FILE")]
    session: Option<PathBuf>,

    /// Save the session after replying.
    #[arg(long, value_name = "FILE")]
    save: Option<PathBuf>,

    /// Image file(s) to include with the prompt (PNG, JPEG, GIF, or WebP; repeatable).
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[arg(short, long = "image", value_name = "FILE")]
    images: Vec<PathBuf>,

    /// Vision encoder safetensors file (defaults to models/vision/inkling-2-mini-vision.safetensors).
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[arg(long, env = "CHERRIN_VISION", value_name = "FILE")]
    vision: Option<OsString>,

    /// Device for vision encoding (gpu or cpu).
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[arg(
        long,
        env = "CHERRIN_VISION_DEVICE",
        value_enum,
        default_value_t = Device::Gpu
    )]
    vision_device: Device,

    /// Thinking effort level (none, minimal, low, medium, high, xhigh, max, or 0.0 to 1.0).
    #[arg(long, default_value = "medium", value_parser = parse_effort)]
    effort: f32,

    /// Optional system prompt (ignored when continuing a --session).
    #[arg(long, value_name = "TEXT")]
    system: Option<String>,

    /// User message to send.
    message: String,

    /// Maximum new tokens to generate.
    #[arg(default_value_t = 1000)]
    limit: usize,
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[derive(Args, Debug)]
struct ServeArgs {
    /// IP address to listen on (non-loopback requires --api-key / CHERRIN_API_KEY).
    #[arg(long, default_value = "127.0.0.1", value_name = "IP")]
    host: IpAddr,

    /// TCP port to listen on.
    #[arg(short, long, default_value_t = 8080)]
    port: u16,

    /// Maximum tokens in a prompt and its reply.
    #[arg(short, long, default_value_t = 32_768, value_name = "TOKENS")]
    context: usize,

    /// Keep roughly this many tokens in view and drop older pieces.
    #[arg(long, value_name = "TOKENS")]
    forget: Option<usize>,

    /// Number of concurrent conversation slots (1 to 16).
    #[arg(long, default_value_t = 1, value_parser = parse_slots)]
    slots: usize,

    /// Folder for saving and reusing prompt prefixes on disk.
    #[arg(long, value_name = "DIR")]
    cache: Option<PathBuf>,

    /// Maximum disk cache size in gigabytes.
    #[arg(long, default_value_t = 10.0, value_name = "GB")]
    cache_size: f64,

    /// API key required from clients (mandatory for non-loopback --host).
    #[arg(long, env = "CHERRIN_API_KEY", hide_env_values = true)]
    api_key: Option<String>,

    /// Vision encoder safetensors file, or `off` to disable pictures.
    #[arg(long, env = "CHERRIN_VISION", value_name = "FILE|off")]
    vision: Option<OsString>,

    /// Device for vision encoding (gpu or cpu).
    #[arg(
        long,
        env = "CHERRIN_VISION_DEVICE",
        value_enum,
        default_value_t = Device::Gpu
    )]
    vision_device: Device,

    /// Model ID reported in /v1/models and API replies (defaults to majorana-1 or neutrino-2).
    #[arg(long, value_name = "NAME")]
    model_name: Option<String>,

    /// Default presence_penalty (-2.0 to 2.0) when omitted by a request.
    #[arg(
        long,
        default_value_t = 0.0,
        allow_hyphen_values = true,
        value_parser = parse_penalty
    )]
    presence_penalty: f32,

    /// Default frequency_penalty (-2.0 to 2.0) when omitted by a request.
    #[arg(
        long,
        default_value_t = 0.0,
        allow_hyphen_values = true,
        value_parser = parse_penalty
    )]
    frequency_penalty: f32,

    /// Disable thinking-loop detection and wrap-up.
    #[arg(long)]
    no_loop_guard: bool,

    /// Enable live wake-time Engram learning (`POST /v1/engram/learn`) backed by this `CHRENGR1` file.
    #[arg(long, value_name = "FILE")]
    engram_learn: Option<PathBuf>,
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[derive(Args, Debug)]
struct AgentArgs {
    /// Working directory where shell commands start.
    #[arg(long, default_value = ".", value_name = "DIR")]
    dir: PathBuf,

    /// Ask for confirmation before running each shell command.
    #[arg(long)]
    ask: bool,

    /// Maximum tokens in the conversation (local model only; default 65536).
    #[arg(short, long, value_name = "TOKENS")]
    context: Option<usize>,

    /// Keep roughly this many tokens in view and forget older pieces (local model only).
    #[arg(long, value_name = "TOKENS")]
    forget: Option<usize>,

    /// Folder for saving and reusing prompt prefixes on disk (local model only).
    #[arg(long, value_name = "DIR")]
    cache: Option<PathBuf>,

    /// Maximum disk cache size in gigabytes (local model only).
    #[arg(long, default_value_t = 10.0, value_name = "GB")]
    cache_size: f64,

    /// Maximum model turns for the task.
    #[arg(long, default_value_t = 50)]
    steps: usize,

    /// Per-command timeout in seconds.
    #[arg(long, default_value_t = 120, value_name = "SECONDS")]
    timeout: u64,

    /// Thinking effort level (none, minimal, low, medium, high, xhigh, max, or 0.0 to 1.0).
    #[arg(long, default_value = "medium", value_parser = parse_effort)]
    effort: f32,

    /// Presence penalty (-2.0 to 2.0) applied to each reply.
    #[arg(
        long,
        default_value_t = 0.0,
        allow_hyphen_values = true,
        value_parser = parse_penalty
    )]
    presence_penalty: f32,

    /// Frequency penalty (-2.0 to 2.0) applied to each reply.
    #[arg(
        long,
        default_value_t = 0.0,
        allow_hyphen_values = true,
        value_parser = parse_penalty
    )]
    frequency_penalty: f32,

    /// Sampling temperature for local agent turns (0.0 = greedy; default 0.6).
    #[arg(long, default_value_t = 0.6, value_name = "TEMP")]
    temperature: f32,

    /// Optional fixed RNG seed for reproducible local agent sampling.
    #[arg(long, value_name = "SEED")]
    seed: Option<u64>,

    /// Disable thinking-loop detection and wrap-up (local model only).
    #[arg(long)]
    no_loop_guard: bool,

    /// Remote OpenAI-compatible server base URL (e.g. http://127.0.0.1:8080/v1).
    #[arg(long, env = "OPENAI_BASE_URL", value_name = "URL")]
    url: Option<String>,

    /// API key for the remote server.
    #[arg(long, env = "OPENAI_API_KEY", hide_env_values = true)]
    api_key: Option<String>,

    /// Model name to request from the remote server.
    #[arg(long, env = "OPENAI_MODEL", value_name = "NAME")]
    model_name: Option<String>,

    /// Task description to solve.
    task: String,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let command = cli.command.unwrap_or(Command::Inspect);

    if let Command::Download(ref args) = command {
        let opts = DownloadOptions {
            models_dir: cli.models_dir.clone(),
            with_draft: !args.no_draft,
            with_vision: !args.no_vision,
        };
        return download::download_model(args.target.into(), &opts);
    }

    // `adapter inspect/compose` and `engram inspect` operate purely on cartridge files (no base model needed).
    match &command {
        Command::Adapter(AdapterCommand::Inspect { path }) => return adapter_inspect(path),
        Command::Adapter(AdapterCommand::Compose { out, rank, inputs }) => {
            return adapter_compose(out, *rank, inputs);
        }
        Command::Engram(EngramCommand::Inspect { path }) => return engram_inspect(path),
        Command::Engram(EngramCommand::Sleep(args)) if args.replay.is_none() => {
            return engram_sleep_offline(args);
        }
        Command::SuffixIndex(SuffixIndexCommand::Inspect { path }) => return suffix_index_inspect(path),
        Command::KvCodec(KvCodecCommand::Inspect { path }) => return cherrin::kv_codec::inspect(path),
        Command::SuffixIndex(SuffixIndexCommand::Build { out, max_bytes, inputs }) => {
            let tok_path = cli.tokenizer.clone().unwrap_or_else(|| {
                let p = cli.models_dir.join(models::TOKENIZER_REL);
                if p.is_file() {
                    p
                } else {
                    PathBuf::from(models::LEGACY_MODELS_DIR).join(models::TOKENIZER_REL)
                }
            });
            return suffix_index_build(&tok_path, out, *max_bytes, inputs);
        }
        _ => {}
    }

    // A remote server's model needs no local weights.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if let Command::Agent(ref args) = command
        && let Some(url) = args.url.as_deref().filter(|u| !u.is_empty())
    {
        ensure!(
            cli.kv_bits.is_none()
                && cli.kv_codec.is_none()
                && cli.kv_recent.is_none()
                && cli.draft.is_none()
                && cli.adapters.is_empty()
                && cli.engrams.is_empty()
                && !cli.lua,
            "--kv-bits, --kv-codec, --draft, --adapter, --engram and --lua are for the model here, but a remote server URL is set"
        );
        let key = args.api_key.clone().filter(|k| !k.is_empty());
        let model = args.model_name.clone().filter(|m| !m.is_empty());
        let mut remote = Remote::new(url, key, model)?;
        remote.sampling_defaults = SamplingDefaults {
            presence_penalty: args.presence_penalty,
            frequency_penalty: args.frequency_penalty,
        };
        return agent(Err(remote), args);
    }

    if cli.lua {
        ensure!(
            lua_vm::compiled_in(),
            "--lua requires building cherrin with the `lua` feature enabled"
        );
    }
    let auto_discover = !cli.no_auto;
    let model_path = models::resolve_model(cli.model.as_deref(), &cli.models_dir, auto_discover)?;
    let weights = Weights::open(&model_path)?;
    let draft_path = models::resolve_optional(
        cli.draft.as_deref(),
        DRAFT_REL,
        &model_path,
        &cli.models_dir,
        auto_discover,
    );
    let draft = draft_path
        .as_deref()
        .map(|path| Container::open(path).with_context(|| format!("opening draft model {}", path.display())))
        .transpose()?;
    let adapters: Vec<(PathBuf, Container, f32)> = cli
        .adapters
        .iter()
        .map(|spec| {
            let (path, scale) = adapter::parse_spec(spec)?;
            let container = Container::open(&path).with_context(|| format!("opening adapter {}", path.display()))?;
            Ok((path, container, scale))
        })
        .collect::<Result<_>>()?;
    let engrams: Vec<(PathBuf, Container, f32)> = cli
        .engrams
        .iter()
        .map(|spec| {
            let (path, scale) = adapter::parse_spec(spec)?;
            let container = Container::open(&path).with_context(|| format!("opening engram {}", path.display()))?;
            Ok((path, container, scale))
        })
        .collect::<Result<_>>()?;
    let tokenizer_path = models::resolve_tokenizer(cli.tokenizer.as_deref(), &model_path, &cli.models_dir);
    let kv_codec = if cli.kv_bits == Some(KvChoice::Bits4) {
        ensure!(
            cli.kv_codec.is_none(),
            "cannot combine --kv-bits 4 with --kv-codec (choose either built-in 4-bit Hadamard or a custom .codec file)"
        );
        let mut codec = cherrin::kv_codec::KvCodec::hadamard_universal();
        if let Some(recent) = cli.kv_recent {
            codec = codec.with_recent(recent)?;
        }
        Some((PathBuf::from("built-in:hadamard-128"), codec))
    } else if let Some(p) = cli.kv_codec.as_ref() {
        let mut loaded = cherrin::kv_codec::KvCodec::load(p)?;
        if let Some(recent) = cli.kv_recent {
            loaded = loaded.with_recent(recent)?;
        }
        Some((p.clone(), loaded))
    } else {
        ensure!(
            cli.kv_recent.is_none(),
            "--kv-recent only applies to --kv-bits 4 or --kv-codec"
        );
        None
    };
    if kv_codec.is_some() {
        ensure!(
            cli.device == Device::Gpu,
            "--kv-bits 4 / --kv-codec currently requires GPU execution (--device gpu)"
        );
    }

    let setup = Setup {
        weights: &weights,
        model_path: &model_path,
        models_dir: &cli.models_dir,
        auto_discover,
        tokenizer_path: &tokenizer_path,
        draft: draft.as_ref(),
        draft_path: draft_path.as_deref(),
        adapters: &adapters,
        engrams: &engrams,
        lua: cli.lua,
        corpus_draft: cli.corpus_draft.as_deref(),
        kv_bits: cli.kv_bits,
        kv_codec: kv_codec.as_ref().map(|(p, c)| (p.as_path(), c)),
        device: cli.device,
        forget: None,
    };

    match command {
        Command::Download(_) => unreachable!("handled above"),
        Command::Inspect => inspect(&weights),
        Command::DumpExpert {
            layer,
            index,
            part,
            out,
        } => {
            let c = setup.neutrino()?;
            let expert = expert::load(c, layer)?
                .into_iter()
                .nth(index)
                .context("no such expert")?;
            let matrix = match part {
                ExpertPart::GateUp => expert.gate_up,
                ExpertPart::Down => expert.down,
            };
            let weights = matrix.to_dense(&expert::codebook(c)?);
            std::fs::write(&out, weights.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
            Ok(())
        }
        Command::Generate { prompt, limit } => generate(setup, &prompt, limit),
        Command::Chat(args) => chat_command(setup, &args),
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Command::Serve(args) => serve(setup, &args),
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Command::Agent(args) => agent(Ok(setup), &args),
        Command::Read { session, save, path } => {
            let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
            chat_text(
                setup,
                &text,
                0,
                chat::DEFAULT_EFFORT,
                None,
                Files {
                    session: session.as_deref(),
                    save: Some(&save),
                },
            )
        }
        Command::Compare { paths } => compare(setup, &paths),
        #[cfg(target_os = "macos")]
        Command::GpuBench => cherrin::gpu::bench(setup.neutrino()?),
        #[cfg(target_os = "linux")]
        Command::GpuBench => cherrin::cuda::bench(setup.neutrino()?),
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Command::GpuCheck { prompt } => gpu_check(setup, &prompt),
        Command::Score { path, start, count } => score(setup, &path, start, count),
        Command::Adapter(AdapterCommand::Inspect { .. } | AdapterCommand::Compose { .. })
        | Command::Engram(EngramCommand::Inspect { .. })
        | Command::SuffixIndex(_)
        | Command::KvCodec(_) => {
            unreachable!("handled above")
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Command::Adapter(AdapterCommand::Distill(args)) => adapter_distill(setup, &args),
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Command::Engram(EngramCommand::Build(args)) => engram_build(setup, &args),
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Command::Engram(EngramCommand::Learn(args)) => engram_learn(setup, &args),
        Command::Engram(EngramCommand::Sleep(args)) => engram_sleep_with_replay(setup, &args),
    }
}

/// The weights, and how to run them.
#[derive(Clone, Copy)]
struct Setup<'a> {
    weights: &'a Weights,
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
    model_path: &'a Path,
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
    models_dir: &'a Path,
    /// Whether optional components (draft/MTP, vision) are auto-discovered.
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
    auto_discover: bool,
    tokenizer_path: &'a Path,
    /// The draft model, if any.
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
    draft: Option<&'a Container>,
    /// Path of the loaded draft / MTP head, if any.
    draft_path: Option<&'a Path>,
    /// Composable LoRA cartridges (`CHRLORA1`) and their CLI scales.
    adapters: &'a [(PathBuf, Container, f32)],
    /// CPU-`mmap` Engram cartridges (`CHRENGR1`) and their CLI scales.
    engrams: &'a [(PathBuf, Container, f32)],
    /// Whether the inline sandboxed Lua 5.4 coprocessor (`--lua`) is enabled.
    lua: bool,
    /// Optional HashMem rolling-suffix corpus drafter (`--corpus-draft <PATH|off>`).
    corpus_draft: Option<&'a OsStr>,
    /// Requested KV cache format, if given.
    kv_bits: Option<KvChoice>,
    /// Optional `CHRKVC1` cross-layer int4 KV codec for full-attention layers.
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
    kv_codec: Option<(&'a Path, &'a cherrin::kv_codec::KvCodec)>,
    /// Requested execution device.
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
    device: Device,
    /// How many tokens full layers keep in view, if they are to forget the rest.
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
    forget: Option<usize>,
}

impl<'a> Setup<'a> {
    fn neutrino(self) -> Result<&'a Container> {
        match self.weights {
            Weights::Neutrino(c) => Ok(c),
            Weights::Majorana(_) => bail!("this command currently requires a Neutrino-2 weight container"),
        }
    }

    fn load_neutrino(self, draft: Option<&'a Container>) -> Result<Model<'a>> {
        let mut model = Model::with_draft(self.neutrino()?, draft)?;
        for (path, adapter, scale) in self.adapters {
            model
                .apply_adapter(adapter, *scale)
                .with_context(|| format!("applying adapter {}", path.display()))?;
        }
        for (path, engram, scale) in self.engrams {
            model
                .attach_engram(engram, *scale)
                .with_context(|| format!("attaching engram {}", path.display()))?;
        }
        Ok(model)
    }

    fn reject_majorana_adapters(self) -> Result<()> {
        ensure!(
            self.adapters.is_empty(),
            "--adapter currently requires a Neutrino-2 / Cherrin weight container"
        );
        Ok(())
    }

    fn tokenizer(self) -> Result<Tokenizer> {
        Tokenizer::from_file(self.tokenizer_path)
            .map_err(|e| anyhow!("loading tokenizer {}: {e}", self.tokenizer_path.display()))
    }

    /// Print the exact component file paths being loaded at startup.
    fn print_loaded(self, vision: Option<Option<(&Path, bool)>>) {
        eprintln!("[loading] model:     {}", self.model_path.display());
        eprintln!("[loading] tokenizer: {}", self.tokenizer_path.display());
        match self.draft_path {
            Some(path) => eprintln!("[loading] draft/MTP: {}", path.display()),
            None => eprintln!("[loading] draft/MTP: off"),
        }
        for (path, _, scale) in self.adapters {
            eprintln!("[loading] adapter:   {} (scale={scale})", path.display());
        }
        for (path, _, scale) in self.engrams {
            eprintln!("[loading] engram:    {} (scale={scale})", path.display());
        }
        if self.lua {
            eprintln!("[loading] lua:       sandboxed Lua 5.4 (inline <|lua|>)");
        }
        if let Some((path, codec)) = self.kv_codec {
            eprintln!("[loading] kv-codec:  {} ({})", path.display(), codec.summary());
        }
        if let Some(vision) = vision {
            match vision {
                Some((path, on_gpu)) => {
                    let dev = if on_gpu { "GPU" } else { "CPU" };
                    eprintln!("[loading] vision:    {} ({dev})", path.display());
                }
                None => eprintln!("[loading] vision:    off"),
            }
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
impl<'a> Setup<'a> {
    fn gpu(self, model: &'a Model<'a>) -> Result<GpuModel<'a>> {
        let mut gpu = GpuModel::with_draft(self.neutrino()?, model, self.draft)?;
        if let Some(choice) = self.kv_bits {
            gpu.kv_format = choice.to_format();
        }
        if let Some((_, codec)) = self.kv_codec {
            gpu.set_kv_codec(codec)?;
        }
        gpu.forget = self.forget;
        Ok(gpu)
    }

    fn gpu_majorana(self, g: &'a Gguf, model: &'a MajoranaModel<'a>) -> Result<GpuModel<'a>> {
        let mut gpu = GpuModel::with_majorana_draft(g, model, self.draft)?;
        for (path, engram, scale) in self.engrams {
            gpu.attach_engram(engram, *scale)
                .with_context(|| format!("attaching engram {}", path.display()))?;
        }
        if let Some(choice) = self.kv_bits {
            gpu.kv_format = choice.to_format();
        }
        if let Some((_, codec)) = self.kv_codec {
            gpu.set_kv_codec(codec)?;
        }
        gpu.forget = self.forget;
        Ok(gpu)
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn open_vision(choice: Option<&OsStr>, setup: Setup) -> Result<Option<(PathBuf, Vision)>> {
    let Some(path) = models::resolve_optional(
        choice,
        VISION_REL,
        setup.model_path,
        setup.models_dir,
        setup.auto_discover,
    ) else {
        return Ok(None);
    };
    Ok(Some((path.clone(), Vision::open(&path)?)))
}

/// Where to continue from, and where to save the result.
#[derive(Clone, Copy, Default)]
struct Files<'a> {
    session: Option<&'a Path>,
    save: Option<&'a Path>,
}

/// Runs on the GPU if there is one. `CHERRIN_DEVICE=cpu` turns that off.
enum Engine<'a> {
    Cpu(&'a Model<'a>, Session),
    MajoranaCpu(&'a MajoranaModel<'a>, Session),
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Gpu(&'a GpuModel<'a>, Box<GpuSession>),
}

impl Engine<'_> {
    fn save(&self, path: &Path) -> Result<()> {
        match self {
            Self::Cpu(..) | Self::MajoranaCpu(..) => bail!("saving {} needs the GPU", path.display()),
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Self::Gpu(model, session) => model.save(session, path),
        }
    }

    fn position(&self) -> usize {
        match self {
            Self::Cpu(_, session) | Self::MajoranaCpu(_, session) => session.position(),
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Self::Gpu(_, session) => session.position(),
        }
    }

    /// Process consecutive tokens. Returns logits for what follows the last one, if asked for.
    fn forward(&mut self, tokens: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        match self {
            Self::Cpu(model, session) => model.forward(session, tokens, want_logits),
            Self::MajoranaCpu(model, session) => model.forward(session, tokens, want_logits),
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Self::Gpu(model, session) => model.forward(session, tokens, want_logits),
        }
    }

    /// Read a few tokens, and return those that may follow each, see [`pick::near`].
    fn forward_near(&mut self, tokens: &[u32], margin: f32) -> Result<Vec<Vec<Candidate>>> {
        match self {
            Self::Cpu(model, session) => {
                let all = model.forward_all(session, tokens)?;
                Ok(all.iter().map(|scores| pick::near(scores, margin)).collect())
            }
            Self::MajoranaCpu(model, session) => {
                let all = model.forward_all(session, tokens)?;
                Ok(all.iter().map(|scores| pick::near(scores, margin)).collect())
            }
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Self::Gpu(model, session) => model.forward_near(session, tokens, margin),
        }
    }

    /// Like [`forward`](Self::forward), but returns the logits after every token.
    fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Cpu(model, session) => model.forward_all(session, tokens),
            Self::MajoranaCpu(model, session) => model.forward_all(session, tokens),
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Self::Gpu(model, session) => model.forward_all(session, tokens),
        }
    }

    /// Guess what follows `tokens`, of which the last hasn't been read yet.
    fn guess(&mut self, tokens: &[u32], most: usize, corpora: &[&dyn CpuDrafter]) -> Result<Vec<u32>> {
        match self {
            Self::Cpu(model, session) => guess::next_on_cpu_with_corpus(tokens, most, corpora, |next, most, sure| {
                model.draft(session, next, most, sure)
            }),
            Self::MajoranaCpu(..) => guess::next_on_cpu_with_corpus(tokens, most, corpora, |_, _, _| Ok(None)),
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Self::Gpu(model, session) => guess::next_with_corpus(tokens, most, corpora, |next, most, sure| {
                model.draft(session, next, most, sure)
            }),
        }
    }

    /// Forget the last tokens of the latest `forward_near`, but not its first.
    fn undo(&mut self, count: usize) {
        match self {
            Self::Cpu(model, session) => model.undo(session, count),
            Self::MajoranaCpu(model, session) => model.undo(session, count),
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Self::Gpu(model, session) => model.undo(session, count),
        }
    }

    /// Encode and register a picture at `at` in the session.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn show(&mut self, at: usize, picture: &Picture, vision: &Vision, vision_on_gpu: bool) -> Result<()> {
        match self {
            Self::Cpu(..) | Self::MajoranaCpu(..) => bail!("pictures in chat need the GPU"),
            Self::Gpu(model, session) => {
                let vectors = if vision_on_gpu {
                    model.encode_picture(vision, picture)?
                } else {
                    vision.encode(picture)?
                };
                session.show(at, picture.token_ids(), vectors)
            }
        }
    }
}

/// `--device cpu` / `CHERRIN_DEVICE=cpu` chooses the CPU, as does having no GPU that CUDA can use.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn use_gpu(device: Device) -> bool {
    if device == Device::Cpu {
        return false;
    }
    #[cfg(target_os = "linux")]
    if !cherrin::cuda::available() {
        eprintln!("[no NVIDIA GPU found, so using the CPU]");
        return false;
    }
    true
}

/// Starts a session with room for a number of new tokens, after those of a saved session if given.
type Start<'s, 'm> = &'s dyn Fn(Option<&Path>, usize) -> Result<Engine<'m>>;

/// Load the model and pass `run` a function that starts sessions.
fn with_model(setup: Setup, run: impl for<'s, 'm> FnOnce(Start<'s, 'm>) -> Result<()>) -> Result<()> {
    setup.print_loaded(None);
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    let on_gpu = use_gpu(setup.device);
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let on_gpu = false;
    if let Weights::Majorana(g) = setup.weights {
        setup.reject_majorana_adapters()?;
        let model = MajoranaModel::load(g)?;
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if on_gpu {
            let gpu = setup.gpu_majorana(g, &model)?;
            return run(&|saved, tokens| {
                let session = match saved {
                    Some(path) => {
                        let session = gpu.load(path, tokens)?;
                        let format = session.kv_format();
                        ensure!(
                            setup.kv_bits.is_none_or(|wanted| wanted.to_format() == format),
                            "{} has {} KV",
                            path.display(),
                            format.label()
                        );
                        session
                    }
                    None => gpu.session(tokens)?,
                };
                Ok(Engine::Gpu(&gpu, Box::new(session)))
            });
        }
        return run(&|saved, _| {
            ensure!(saved.is_none(), "saved sessions need the GPU");
            ensure!(setup.kv_bits.is_none(), "--kv-bits needs the GPU");
            ensure!(
                setup.engrams.is_empty(),
                "--engram on Majorana-1 currently needs the GPU"
            );
            Ok(Engine::MajoranaCpu(&model, model.session()))
        });
    }
    // The GPU versions have a draft model of their own.
    let model = setup.load_neutrino(setup.draft.filter(|_| !on_gpu))?;
    let on_cpu = |saved: Option<&Path>, _| {
        ensure!(saved.is_none(), "saved sessions need the GPU");
        ensure!(setup.kv_bits.is_none(), "--kv-bits needs the GPU");
        Ok(Engine::Cpu(&model, model.session()))
    };
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if !on_gpu {
        run(&on_cpu)
    } else {
        let gpu = setup.gpu(&model)?;
        run(&|saved, tokens| {
            let session = match saved {
                Some(path) => {
                    let session = gpu.load(path, tokens)?;
                    // Its keys and values stay as they are, so don't ignore a request for others.
                    let format = session.kv_format();
                    ensure!(
                        setup.kv_bits.is_none_or(|wanted| wanted.to_format() == format),
                        "{} has {} KV",
                        path.display(),
                        format.label()
                    );
                    session
                }
                None => gpu.session(tokens)?,
            };
            Ok(Engine::Gpu(&gpu, Box::new(session)))
        })
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    run(&on_cpu)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
struct GpuState<'a> {
    gpu: &'a GpuModel<'a>,
    session: GpuSession,
    vision: Option<&'a Vision>,
    vision_on_gpu: bool,
    context: usize,
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
impl server::worker::Session for GpuState<'_> {
    type Checkpoint = Checkpoint;

    fn context(&self) -> usize {
        self.context
    }

    fn forgets(&self) -> Option<usize> {
        // Whole pieces.
        self.gpu.forget.map(|tokens| tokens / pieces::PIECE * pieces::PIECE)
    }

    fn pin(&mut self, tokens: usize) -> bool {
        self.session.pin(tokens)
    }

    fn can_rewind(&self, to: &Checkpoint) -> bool {
        self.session.can_go_back_to(to.position())
    }

    fn can_save(&self, at: &Checkpoint) -> bool {
        self.session.can_save_at(at.position())
    }

    fn forward(&mut self, tokens: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        self.gpu.forward(&mut self.session, tokens, want_logits)
    }

    fn forward_near(&mut self, tokens: &[u32], margin: f32) -> Result<Vec<Vec<Candidate>>> {
        self.gpu.forward_near(&mut self.session, tokens, margin)
    }

    fn show(&mut self, at: usize, picture: &Picture) -> Result<()> {
        let vision = self.vision.context("there are no weights for pictures")?;
        let vectors = if self.vision_on_gpu {
            self.gpu.encode_picture(vision, picture)?
        } else {
            vision.encode(picture)?
        };
        self.session.show(at, picture.token_ids(), vectors)
    }

    fn draft(&mut self, next: u32, most: usize, sure: f32) -> Result<Option<Vec<u32>>> {
        self.gpu.draft(&mut self.session, next, most, sure)
    }

    fn undo(&mut self, count: usize) {
        self.gpu.undo(&mut self.session, count);
    }

    fn checkpoint(&self) -> Checkpoint {
        self.gpu.checkpoint(&self.session)
    }

    fn rewind(&mut self, to: &Checkpoint) {
        self.gpu.rewind(&mut self.session, to);
    }

    fn restart(&mut self) {
        self.gpu.restart(&mut self.session);
    }

    fn save(&self, at: &Checkpoint, path: &Path) -> Result<()> {
        self.gpu.save_at(&self.session, at, path)
    }

    fn check(&self, path: &Path) -> Result<()> {
        self.gpu.check(&self.session, path)
    }

    fn load(&mut self, path: &Path) -> Result<()> {
        self.gpu.load_into(&mut self.session, path)
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
static SHUTDOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(any(target_os = "macos", target_os = "linux"))]
extern "C" fn handle_shutdown(_sig: std::ffi::c_int) {
    SHUTDOWN.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn install_shutdown_handlers() {
    const SIGINT: std::ffi::c_int = 2;
    const SIGTERM: std::ffi::c_int = 15;
    unsafe extern "C" {
        fn signal(sig: std::ffi::c_int, handler: extern "C" fn(std::ffi::c_int)) -> usize;
    }
    // SAFETY: `handle_shutdown` only performs a lock-free atomic store (async-signal-safe)
    // and never unwinds; SIGINT (2) and SIGTERM (15) are POSIX signal numbers on macOS and Linux.
    unsafe {
        signal(SIGINT, handle_shutdown);
        signal(SIGTERM, handle_shutdown);
    }
}

/// Serve the OpenAI and Anthropic APIs.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn serve(setup: Setup, args: &ServeArgs) -> Result<()> {
    ensure!(use_gpu(setup.device), "serve needs the GPU");
    check_context(args.context, 1)?;
    let longest = longest_text(args.context, args.forget)?;
    let setup = Setup {
        forget: args.forget,
        ..setup
    };
    let key = args.api_key.clone().filter(|key| !key.is_empty());
    ensure!(
        args.host.is_loopback() || key.is_some(),
        "set --api-key or CHERRIN_API_KEY to accept requests from other machines"
    );
    // Claim the port before the slow part.
    let listener = Arc::new(
        tiny_http::Server::http((args.host, args.port))
            .map_err(|e| anyhow!("listening on {}:{}: {e}", args.host, args.port))?,
    );
    SHUTDOWN.store(false, std::sync::atomic::Ordering::SeqCst);
    install_shutdown_handlers();
    let tokenizer = setup.tokenizer()?;
    let lua_runtime = setup.lua.then(|| LuaRuntime::new(Arc::new(tokenizer.clone())));
    let store = args
        .cache
        .as_deref()
        .map(|dir| server::store::Store::open(dir, (args.cache_size * 1e9) as u64))
        .transpose()?
        .map(|store| Rc::new(RefCell::new(store)));
    let vision = open_vision(args.vision.as_deref(), setup)?;
    let vision_on_gpu = args.vision_device == Device::Gpu;
    setup.print_loaded(Some(vision.as_ref().map(|(path, _)| (path.as_path(), vision_on_gpu))));
    let sampling_defaults = SamplingDefaults {
        presence_penalty: args.presence_penalty,
        frequency_penalty: args.frequency_penalty,
    };
    let (default_id, default_display) = match setup.weights {
        Weights::Neutrino(_) => ("neutrino-2", "Neutrino-2"),
        Weights::Majorana(_) => ("majorana-1", "Majorana-1"),
    };
    let model_id = args.model_name.clone().unwrap_or_else(|| default_id.to_owned());
    let display_name = args.model_name.clone().unwrap_or_else(|| default_display.to_owned());
    let live_engram = match &args.engram_learn {
        Some(path) => {
            let builder = if path.exists() {
                EngramBuilder::from_file(path).with_context(|| format!("loading live engram {}", path.display()))?
            } else {
                EngramBuilder::new(EngramConfig {
                    buckets: 4096,
                    ..EngramConfig::default()
                })?
            };
            Some((path.clone(), Arc::new(std::sync::RwLock::new(builder))))
        }
        None => None,
    };
    let tokenizer_for_learn = tokenizer.clone();
    let (corpus_drafter, session_draft_enabled) = resolve_corpus_drafter(setup.corpus_draft, None, &tokenizer)?;
    let run_server = |gpu: &GpuModel| -> Result<()> {
        let sees = vision.is_some();
        let worker = |_| {
            let session = gpu
                .session(args.context)
                .context("no memory for the session, try a smaller --context, fewer --slots or --kv-bits 8")?;
            let state = GpuState {
                gpu,
                session,
                vision: vision.as_ref().map(|(_, v)| v),
                vision_on_gpu,
                context: args.context,
            };
            anyhow::Ok(
                server::worker::Worker::new(state, store.clone())
                    .with_loop_guard(!args.no_loop_guard)
                    .with_lua(lua_runtime.clone())
                    .with_session_draft(session_draft_enabled)
                    .with_corpus_drafter(corpus_drafter.clone()),
            )
        };
        let metrics = server::Metrics::new();
        let mut slots = server::worker::Slots::new((0..args.slots).map(worker).collect::<Result<_>>()?)
            .with_guesses(Arc::clone(&metrics.guesses));
        let (jobs, queue) = channel::<server::worker::Job>();
        let (learn_tx, learn_rx) = if live_engram.is_some() {
            let (tx, rx) = channel::<server::EngramLearnJob>();
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        let kv_bits = if setup.kv_codec.is_some() {
            4
        } else {
            gpu.kv_format.bits() as u8
        };
        let vision_mode = if !sees {
            "off"
        } else if vision_on_gpu {
            "gpu"
        } else {
            "cpu"
        };
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let server = server::Server {
            codec: Codec::new(tokenizer)?,
            jobs,
            engram_learn: learn_tx,
            model: model_id.clone(),
            display_name: display_name.clone(),
            sees,
            context: longest,
            forget: args.forget,
            key,
            ping_every: server::PING_EVERY,
            sampling_defaults,
            health: server::HealthInfo {
                device: gpu.gpu_name(),
                kv_bits,
                slots: args.slots,
                vision: vision_mode,
                draft: setup.draft.is_some(),
            },
            max_connections: server::MAX_CONNECTIONS,
            shutdown: Arc::clone(&shutdown),
            metrics,
        };
        let http_listener = Arc::clone(&listener);
        let http_thread = std::thread::spawn(move || server.listen(&http_listener));
        let shown = std::net::SocketAddr::new(args.host, args.port);
        let kv_label = if setup.kv_codec.is_some() {
            "4"
        } else {
            gpu.kv_format.label()
        };
        let draft = if setup.draft.is_some() { "on" } else { "off" };
        println!(
            "Serving {display_name} ({model_id}) on {} with a context of {} tokens ({kv_label} KV, draft {draft}, {} slot{}):",
            gpu.gpu_name(),
            args.context,
            args.slots,
            if args.slots == 1 { "" } else { "s" }
        );
        if let Some(forget) = args.forget {
            println!("  (longer conversations forget their oldest part, and keep about {forget} tokens)");
        }
        if sampling_defaults.presence_penalty != 0.0 || sampling_defaults.frequency_penalty != 0.0 {
            println!(
                "  Default penalties: presence {}, frequency {}",
                sampling_defaults.presence_penalty, sampling_defaults.frequency_penalty
            );
        }
        println!("  OpenAI API:    http://{shown}/v1");
        println!("  Anthropic API: http://{shown}");
        println!("  Health:        http://{shown}/health");
        for (path, _, scale) in setup.adapters {
            println!("  Adapter:       {} (scale={scale})", path.display());
        }
        for (path, _, scale) in setup.engrams {
            println!("  Engram:        {} (scale={scale})", path.display());
        }
        if let Some((path, live)) = &live_engram {
            let n = live.read().expect("engram lock").len();
            println!(
                "  Engram learn:  {} ({n} slots, POST http://{shown}/v1/engram/learn)",
                path.display()
            );
        }
        if setup.lua {
            println!("  Lua:           sandboxed Lua 5.4 (<|lua|>...<|/lua|>)");
        }
        if let Some((path, _)) = &vision {
            println!(
                "  Vision:        {} ({})",
                path.display(),
                if vision_on_gpu { "GPU" } else { "CPU" }
            );
        } else if args.vision.as_deref() == Some(OsStr::new("off")) {
            println!("  Vision:        disabled (--vision off)");
        } else if !setup.auto_discover {
            println!("  Vision:        disabled (--no-auto; pass --vision FILE to enable)");
        } else {
            println!(
                "  Vision:        disabled (not found; run `cherrin download {}`)",
                default_id
            );
        }
        let poll = if learn_rx.is_some() {
            Duration::from_millis(50)
        } else {
            Duration::from_millis(250)
        };
        let mut idle_since = Instant::now();
        let mut kept = true;
        let process_learn = |slots: &mut server::worker::Slots<GpuState>| {
            let (Some(rx), Some((path, live))) = (&learn_rx, &live_engram) else {
                return;
            };
            while let Ok(job) = rx.try_recv() {
                let res = engram_apply_entry(gpu, &tokenizer_for_learn, live, path, &job.entry);
                if let Ok((inserted, populated)) = &res {
                    slots.invalidate();
                    eprintln!("[engram learn: +{inserted} insertions, {populated} total slots]");
                }
                let _ = job.reply.send(res);
            }
        };
        loop {
            if SHUTDOWN.load(std::sync::atomic::Ordering::Relaxed) {
                shutdown.store(true, std::sync::atomic::Ordering::Relaxed);
                listener.unblock();
                if let Some((path, live)) = &live_engram {
                    let guard = live.read().expect("engram lock");
                    if !guard.is_empty() {
                        let _ = guard.write(path);
                    }
                }
                if store.is_some() {
                    eprintln!("\n[shutting down: saving cached sessions]");
                    slots.keep();
                } else {
                    eprintln!("\n[shutting down]");
                }
                break;
            }
            if slots.is_idle() {
                process_learn(&mut slots);
                match queue.recv_timeout(poll) {
                    Ok(job) => {
                        slots.add(job);
                        kept = false;
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        process_learn(&mut slots);
                        if !kept && idle_since.elapsed() >= IDLE {
                            slots.keep();
                            kept = true;
                        }
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            queue.try_iter().for_each(|job| {
                slots.add(job);
                kept = false;
            });
            slots.advance();
            if slots.is_idle() {
                idle_since = Instant::now();
            }
        }
        drop(slots);
        drop(queue);
        let _ = http_thread.join();
        Ok(())
    };
    match setup.weights {
        Weights::Neutrino(_) => {
            let model = setup.load_neutrino(None)?;
            let mut gpu = setup.gpu(&model)?;
            if let Some((_, live)) = &live_engram {
                gpu.attach_live_engram(Arc::clone(live), 1.0)?;
            }
            run_server(&gpu)
        }
        Weights::Majorana(g) => {
            setup.reject_majorana_adapters()?;
            let model = MajoranaModel::load(g)?;
            let mut gpu = setup.gpu_majorana(g, &model)?;
            if let Some((_, live)) = &live_engram {
                gpu.attach_live_engram(Arc::clone(live), 1.0)?;
            }
            run_server(&gpu)
        }
    }
}

/// Refuses a context that's too small, and warns about one that's larger than the model was released for. How much
/// fits is for the session to say.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn check_context(context: usize, least: usize) -> Result<()> {
    ensure!(context >= least, "the context can't be smaller than {least}");
    if context > RELEASED_CONTEXT {
        eprintln!(
            "[a context of {context} tokens is more than the {RELEASED_CONTEXT} that Neutrino-2 was released for: untested]"
        );
    }
    Ok(())
}

/// How long a conversation can get. Without forgetting that's the context. Fails if there's too little to keep in view,
/// or no room for going back.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn longest_text(context: usize, forget: Option<usize>) -> Result<usize> {
    let Some(forget) = forget else { return Ok(context) };
    ensure!(
        pieces::most_pinned(forget) > 0,
        "--forget is too small: the latest 2048 tokens always stay, and the system prompt has to fit too. Try 8192."
    );
    ensure!(
        forget + 1024 <= context,
        "--forget must be at least 1024 below the context of {context} tokens, for going back in a conversation"
    );
    Ok(BASE_CONTEXT)
}

/// Solve a task with shell commands, using the model here or a server's.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn agent(model: Result<Setup, Remote>, args: &AgentArgs) -> Result<()> {
    let options = cherrin::agent::Options {
        dir: std::fs::canonicalize(&args.dir).with_context(|| format!("opening {}", args.dir.display()))?,
        ask: args.ask,
        steps: args.steps,
        timeout: Duration::from_secs(args.timeout),
        effort: args.effort,
    };
    ensure!(options.dir.is_dir(), "{} isn't a folder", args.dir.display());
    eprintln!("[working in {}]", options.dir.display());
    if !args.ask {
        eprintln!("[commands run without asking, and can do whatever you can; --ask changes that]");
    }
    let setup = match model {
        Ok(setup) => setup,
        Err(model) => {
            ensure!(
                args.context.is_none() && args.forget.is_none() && args.cache.is_none(),
                "--context, --forget and --cache are for the model here, but a remote server URL is set"
            );
            eprintln!("[sending the conversation to {}, for {}]", model.url, model.model);
            return cherrin::agent::run(&mut Terminal { model, stay: true }, &args.task, &options);
        }
    };
    let context = args.context.unwrap_or(65_536);
    check_context(context, 4096)?;
    let longest = longest_text(context, args.forget)?;
    let setup = Setup {
        forget: args.forget,
        ..setup
    };
    ensure!(
        use_gpu(setup.device),
        "the agent needs the GPU, or a server in --url / OPENAI_BASE_URL"
    );
    setup.print_loaded(None);
    let tokenizer = setup.tokenizer()?;
    let lua_runtime = setup.lua.then(|| LuaRuntime::new(Arc::new(tokenizer.clone())));
    let auto_dir = setup.auto_discover.then_some(args.dir.as_path());
    let (corpus_drafter, session_draft_enabled) = resolve_corpus_drafter(setup.corpus_draft, auto_dir, &tokenizer)?;
    let codec = Codec::new(tokenizer)?;
    let store = args
        .cache
        .as_deref()
        .map(|dir| server::store::Store::open(dir, (args.cache_size * 1e9) as u64))
        .transpose()?
        .map(|store| Rc::new(RefCell::new(store)));
    let sampling_defaults = SamplingDefaults {
        presence_penalty: args.presence_penalty,
        frequency_penalty: args.frequency_penalty,
    };
    let model_name = match setup.weights {
        Weights::Neutrino(_) => "Neutrino-2",
        Weights::Majorana(_) => "Majorana-1",
    };
    let run_agent = |gpu: &GpuModel| -> Result<()> {
        let draft = if setup.draft.is_some() { "on" } else { "off" };
        let kv_label = if setup.kv_codec.is_some() {
            "4"
        } else {
            gpu.kv_format.label()
        };
        eprintln!(
            "[using {model_name} on {}, context {context}, {kv_label} KV, draft {draft}]",
            gpu.gpu_name(),
        );
        let state = GpuState {
            gpu,
            session: gpu
                .session(context)
                .context("no memory for the session, try a smaller --context or --kv-bits 8")?,
            vision: None,
            vision_on_gpu: false,
            context,
        };
        let model = Local {
            worker: server::worker::Worker::new(state, store.clone())
                .with_loop_guard(!args.no_loop_guard)
                .with_lua(lua_runtime.clone())
                .with_session_draft(session_draft_enabled)
                .with_corpus_drafter(corpus_drafter.clone()),
            codec: &codec,
            context: longest,
            sampling_defaults,
            temperature: args.temperature,
            seed: args.seed,
        };
        cherrin::agent::run(&mut Terminal { model, stay: true }, &args.task, &options)
    };
    match setup.weights {
        Weights::Neutrino(_) => {
            let model = setup.load_neutrino(None)?;
            let gpu = setup.gpu(&model)?;
            run_agent(&gpu)
        }
        Weights::Majorana(g) => {
            setup.reject_majorana_adapters()?;
            let model = MajoranaModel::load(g)?;
            let gpu = setup.gpu_majorana(g, &model)?;
            run_agent(&gpu)
        }
    }
}

/// Continue raw text, without the chat format.
fn generate(setup: Setup, prompt: &str, count: usize) -> Result<()> {
    print!("{prompt}");
    run(setup, prompt, count, Files::default())
}

/// Answer one chat message, optionally with one or more images.
fn chat_command(setup: Setup, args: &ChatArgs) -> Result<()> {
    let files = Files {
        session: args.session.as_deref(),
        save: args.save.as_deref(),
    };
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if !args.images.is_empty() {
        let mut pictures = Vec::with_capacity(args.images.len());
        for path in &args.images {
            let bytes = std::fs::read(path).with_context(|| format!("reading image {}", path.display()))?;
            let picture = Picture::decode(&bytes).with_context(|| format!("decoding image {}", path.display()))?;
            pictures.push(picture);
        }
        let (vision_path, vision) = open_vision(args.vision.as_deref(), setup)?.with_context(|| {
            if !setup.auto_discover {
                "pictures need --vision FILE when --no-auto is set".to_owned()
            } else {
                format!(
                    "pictures need vision weights (run `cherrin download majorana-1` or pass --vision; looked in {})",
                    setup.models_dir.join(VISION_REL).display()
                )
            }
        })?;
        let vision_on_gpu = args.vision_device == Device::Gpu;
        eprintln!(
            "[loading] vision:    {} ({})",
            vision_path.display(),
            if vision_on_gpu { "GPU" } else { "CPU" }
        );
        let tokenizer = setup.tokenizer()?;
        let special = |name: &str| {
            tokenizer
                .token_to_id(name)
                .with_context(|| format!("tokenizer has no {name}"))
        };
        let encode = |text: &str| -> Result<Vec<u32>> {
            Ok(tokenizer
                .encode(text, false)
                .map_err(|e| anyhow!("encoding prompt: {e}"))?
                .get_ids()
                .to_vec())
        };
        let (user_tok, img_tok, end_tok) = (
            special("<|message_user|>")?,
            special("<|content_image|>")?,
            special("<|end_message|>")?,
        );
        let mut prompt_tokens = Vec::new();
        if files.session.is_none() {
            let system = chat_system_prompt(args.system.as_deref(), setup.lua);
            let header = format!(
                "<|message_system|><|content_text|>{system}<|end_message|>\
                 <|message_system|><|content_text|>Thinking effort level: {}<|end_message|>",
                args.effort
            );
            prompt_tokens.extend(encode(&header)?);
        }
        let mut placements: Vec<(usize, &Picture)> = Vec::with_capacity(pictures.len());
        for picture in &pictures {
            prompt_tokens.push(user_tok);
            prompt_tokens.push(img_tok);
            placements.push((prompt_tokens.len(), picture));
            prompt_tokens.extend(picture.token_ids());
            prompt_tokens.push(end_tok);
        }
        let text_turn = format!("<|message_user|><|content_text|>{}<|end_message|>", args.message);
        prompt_tokens.extend(encode(&text_turn)?);

        let (corpus_drafter, _) = resolve_corpus_drafter(setup.corpus_draft, None, &tokenizer)?;
        return with_model(setup, |start| {
            generate_token_ids(
                start,
                &tokenizer,
                &prompt_tokens,
                #[cfg(any(target_os = "macos", target_os = "linux"))]
                &placements,
                #[cfg(any(target_os = "macos", target_os = "linux"))]
                Some((&vision, vision_on_gpu)),
                setup.lua,
                corpus_drafter.as_deref(),
                args.limit,
                files,
            )
        });
    }
    chat_text(
        setup,
        &args.message,
        args.limit,
        args.effort,
        args.system.as_deref(),
        files,
    )
}

fn chat_system_prompt(custom: Option<&str>, lua: bool) -> String {
    let base = custom.unwrap_or("You are Neutrino-2, an AI assistant by Fermion Research.");
    if lua && !base.contains(lua_vm::OPEN_TAG) {
        format!("{base}\n{}", lua_vm::SYSTEM_HINT)
    } else {
        base.to_owned()
    }
}

/// Answer one text-only message, using the model's chat format with its default system prompt and effort.
/// With a saved session, this is the next message.
fn chat_text(setup: Setup, message: &str, count: usize, effort: f32, system: Option<&str>, files: Files) -> Result<()> {
    let start = if files.session.is_some() {
        String::new()
    } else {
        let system = chat_system_prompt(system, setup.lua);
        format!(
            "<|message_system|><|content_text|>{system}<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        )
    };
    let prompt = format!("{start}<|message_user|><|content_text|>{message}<|end_message|>");
    run(setup, &prompt, count, files)
}

/// Generate greedily, printing text as it arrives.
fn run(setup: Setup, prompt: &str, count: usize, files: Files) -> Result<()> {
    let tokenizer = setup.tokenizer()?;
    let encoded = tokenizer
        .encode(prompt, false)
        .map_err(|e| anyhow!("encoding prompt: {e}"))?;
    with_model(setup, |start| {
        let (corpus_drafter, _) = resolve_corpus_drafter(setup.corpus_draft, None, &tokenizer)?;
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            generate_token_ids(
                start,
                &tokenizer,
                encoded.get_ids(),
                &[],
                None,
                setup.lua,
                corpus_drafter.as_deref(),
                count,
                files,
            )
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            generate_token_ids(
                start,
                &tokenizer,
                encoded.get_ids(),
                setup.lua,
                corpus_drafter.as_deref(),
                count,
                files,
            )
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn generate_token_ids(
    new_session: Start,
    tokenizer: &Tokenizer,
    prompt: &[u32],
    #[cfg(any(target_os = "macos", target_os = "linux"))] pictures: &[(usize, &Picture)],
    #[cfg(any(target_os = "macos", target_os = "linux"))] vision: Option<(&Vision, bool)>,
    lua_enabled: bool,
    corpus_drafter: Option<&dyn CpuDrafter>,
    count: usize,
    files: Files,
) -> Result<()> {
    let special = |name: &str| {
        tokenizer
            .token_to_id(name)
            .with_context(|| format!("tokenizer has no {name}"))
    };
    let (thinking, text) = (special("<|content_thinking|>")?, special("<|content_text|>")?);
    // Saving adds up to two tokens that end the reply.
    let mut engine = new_session(files.session, prompt.len() + count + 2)?;
    let base_position = engine.position();
    if files.session.is_some() {
        eprintln!("[continuing after {base_position} tokens]");
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if let Some((vision, on_gpu)) = vision {
        let device = if on_gpu { "GPU" } else { "CPU" };
        for &(offset, picture) in pictures {
            let t0 = Instant::now();
            engine.show(base_position + offset, picture, vision, on_gpu)?;
            eprintln!(
                "[encoded image ({} tokens) on {device} in {:.2} s]",
                picture.tokens(),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    let mut done = 0;

    let start = Instant::now();
    let mut logits = None;
    for batch in prompt.chunks(BATCH) {
        eprint!("\r[reading prompt: {}/{}]", done, prompt.len());
        done += batch.len();
        logits = engine.forward(batch, done == prompt.len())?;
    }
    eprint!("\r\x1b[K");
    let reading = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let (mut section, mut printed, mut made) = (Vec::new(), 0, 0);
    let (mut token, mut stopped) = (0, false);
    let mut known = prompt.to_vec();
    let (mut guesses, mut near) = (Vec::new(), Vec::from_iter(logits.map(|l| pick::near(&l, 0.0))));
    ensure!(count == 0 || !near.is_empty(), "the prompt is empty");
    let mut picked = Vec::new().into_iter();
    let corpora_vec: Vec<&dyn CpuDrafter> = corpus_drafter.into_iter().collect();
    let mut lua = lua_enabled.then(|| LuaRuntime::new(Arc::new(tokenizer.clone())).interceptor());
    while made < count && !stopped {
        token = match picked.next() {
            Some(token) => token,
            None => {
                if made > 0 {
                    guesses = engine.guess(&known, count - made - 1, &corpora_vec)?;
                    near = engine.forward_near(&[&[token], &guesses[..]].concat(), 0.0)?;
                }
                let right = guess::check(&guesses, &near, |near| pick::best(near).0);
                engine.undo(guesses.len() + 1 - right.len());
                known.extend(&right);
                picked = right.into_iter();
                picked.next().context("no logits")?
            }
        };
        made += 1;
        stopped = token == EOS;
        if token == thinking || token == text {
            // A new section starts; decode it separately from the previous one.
            print!(
                "{}",
                if token == thinking {
                    "[thinking]\n"
                } else {
                    "\n\n[answer]\n"
                }
            );
            (section, printed) = (Vec::new(), 0);
            if let Some(l) = &mut lua {
                l.reset_section();
            }
        } else {
            section.push(token);
            let decoded = tokenizer.decode(&section, true).map_err(|e| anyhow!("decoding: {e}"))?;
            // Hold back characters whose bytes are still split across tokens.
            if !decoded.ends_with('\u{FFFD}') {
                print!("{}", decoded.get(printed..).unwrap_or_default());
                printed = decoded.len();
            }
            if let Some(l) = &mut lua
                && let Some(result_tokens) = l.push(token)?
                && count - made > result_tokens.len() + 1
            {
                // Roll back any already-read speculative tokens past the closing `<|/lua|>` token.
                let rem = picked.len();
                let mut to_feed = Vec::with_capacity(result_tokens.len() + 1);
                if rem == 0 {
                    // `token` itself hasn't been read by the engine yet.
                    to_feed.push(token);
                } else {
                    // `token` is already read; undo any speculative tokens after it.
                    if rem > 1 {
                        engine.undo(rem - 1);
                    }
                    known.truncate(known.len() - rem);
                }
                to_feed.extend_from_slice(&result_tokens);
                known.extend_from_slice(&result_tokens);
                section.extend_from_slice(&result_tokens);
                made += result_tokens.len();
                let decoded = tokenizer.decode(&section, true).map_err(|e| anyhow!("decoding: {e}"))?;
                if !decoded.ends_with('\u{FFFD}') {
                    print!("{}", decoded.get(printed..).unwrap_or_default());
                    printed = decoded.len();
                }
                std::io::stdout().flush()?;
                let next_logits = engine.forward(&to_feed, true)?.context("no logits")?;
                let next_tok = pick::best(&pick::near(&next_logits, 0.0)).0;
                known.push(next_tok);
                picked = vec![next_tok].into_iter();
                continue;
            }
        }
        std::io::stdout().flush()?;
    }
    if made > 0 {
        println!();
    }
    if !stopped && count > 0 {
        eprintln!("[stopped at the {count}-token limit]");
    }
    let writing = start.elapsed().as_secs_f64() / (made.max(2) - 1) as f64;
    eprintln!(
        "[{} prompt tokens in {reading:.1} s; {made} new tokens at {writing:.3} s each]",
        prompt.len()
    );
    if let Some(path) = files.save {
        // The next message can only follow a finished reply. The last token hasn't been read yet.
        let end = [token, special("<|end_message|>")?, EOS];
        match (made, stopped) {
            (0, _) => {}
            (_, true) => drop(engine.forward(&[EOS], false)?),
            (_, false) => drop(engine.forward(&end, false)?),
        }
        let clock = Instant::now();
        engine.save(path)?;
        eprintln!(
            "[saved {} tokens to {} in {:.1} s]",
            engine.position(),
            path.display(),
            clock.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// Compare next-token predictions with a reference model on the same tokens.
fn compare(setup: Setup, paths: &[PathBuf]) -> Result<()> {
    with_model(setup, |start| compare_files(start, paths))
}

fn compare_files(new_session: Start, paths: &[PathBuf]) -> Result<()> {
    println!(
        "{:>7} {:>6} {:>9} {:>10} {:>10} {:>8}  file",
        "prompt", "steps", "same top", "median gap", "worst gap", "KL"
    );
    for path in paths {
        let reference = Reference::open(path)?;
        let (prompt, inputs) = reference.inputs();
        let mut engine = new_session(None, prompt.len() + inputs.len())?;
        for batch in prompt.chunks(BATCH) {
            engine.forward(batch, false)?;
        }
        let mut logits = Vec::new();
        for batch in inputs.chunks(BATCH) {
            logits.extend(engine.forward_all(batch)?);
        }
        let a = reference.compare(&logits)?;
        println!(
            "{:7} {:6} {:8.1}% {:10.4} {:10.3} {:8.4}  {}",
            reference.prompt.len(),
            a.steps,
            100.0 * a.same as f64 / a.steps as f64,
            a.median_gap,
            a.worst_gap,
            a.divergence,
            path.display()
        );
    }
    Ok(())
}

/// Report how well the model predicts a text file, in nats per token (lower is better).
///
/// Uses `count` tokens from `start` on; the model sees nothing before `start`.
fn score(setup: Setup, path: &Path, start: usize, count: usize) -> Result<()> {
    let tokenizer = setup.tokenizer()?;
    with_model(setup, |new_session| {
        score_text(new_session, &tokenizer, path, start, count)
    })
}

fn score_text(new_session: Start, tokenizer: &Tokenizer, path: &Path, start: usize, count: usize) -> Result<()> {
    const BUCKET: usize = 128;
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let encoded = tokenizer.encode(text, false).map_err(|e| anyhow!("encoding: {e}"))?;
    let tokens = encoded.get_ids();
    let tokens = &tokens[start.min(tokens.len())..(start + count).min(tokens.len())];
    let mut engine = new_session(None, tokens.len())?;
    let mut first = 0;
    let mut losses = Vec::new();
    let clock = Instant::now();
    for batch in tokens.chunks(BATCH) {
        for (i, logits) in engine.forward_all(batch)?.iter().enumerate() {
            if let Some(&next) = tokens.get(first + i + 1) {
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let log_sum = logits.iter().map(|x| f64::from(x - max).exp()).sum::<f64>().ln();
                losses.push(log_sum - f64::from(logits[next as usize] - max));
            }
        }
        first += batch.len();
    }
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len().max(1) as f64;
    for (i, bucket) in losses.chunks(BUCKET).enumerate() {
        println!("{:6} {:.3}", start + i * BUCKET, mean(bucket));
    }
    println!(
        "mean {:.3} over {} tokens in {:.0} s",
        mean(&losses),
        losses.len(),
        clock.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Compare the GPU with the CPU after every layer.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn gpu_check(setup: Setup, prompt: &str) -> Result<()> {
    let tokenizer = setup.tokenizer()?;
    let encoded = tokenizer
        .encode(prompt, false)
        .map_err(|e| anyhow!("encoding prompt: {e}"))?;
    let show = |gpu: &GpuModel| -> Result<()> {
        for (t, token) in gpu.compare_with_cpu(encoded.get_ids())?.iter().enumerate() {
            let runs: Vec<String> = token
                .layers
                .iter()
                .step_by(6)
                .chain(token.layers.last())
                .map(|d| format!("{d:.0e}"))
                .collect();
            let worst = token.layers.iter().copied().fold(0.0, f32::max);
            let swaps = token.expert_regrets.iter().filter(|r| **r > 0.0).count();
            let regret = token.expert_regrets.iter().copied().fold(0.0, f32::max);
            println!(
                "token {t}: every 6th layer run {} | worst {worst:.0e} | logits {:.0e} | {swaps} expert ties, {regret:.0e} apart",
                runs.join(" "),
                token.logits
            );
        }
        Ok(())
    };
    match setup.weights {
        Weights::Neutrino(_) => {
            let model = setup.load_neutrino(None)?;
            let gpu = setup.gpu(&model)?;
            show(&gpu)
        }
        Weights::Majorana(g) => {
            setup.reject_majorana_adapters()?;
            let model = MajoranaModel::load(g)?;
            let gpu = setup.gpu_majorana(g, &model)?;
            show(&gpu)
        }
    }
}

fn adapter_inspect(path: &Path) -> Result<()> {
    let r = adapter::inspect(path)?;
    println!(
        "{}: {:.2} MB, rank={}, alpha={} (scale={:.4}), {} targets, {:.2}M params",
        path.display(),
        r.file_bytes as f64 / 1e6,
        r.rank,
        r.alpha,
        r.alpha / r.rank as f32,
        r.targets.len(),
        r.params as f64 / 1e6,
    );
    println!(
        "  {:>5}  {:>4}  {:>4}  {:>10}  {:>10}  {:>12}",
        "layer", "proj", "rank", "||A||_F", "||B||_F", "||s*A*B||_F"
    );
    for t in &r.targets {
        println!(
            "  L{:02}    {:>4}  {:>4}  {:>10.4}  {:>10.4}  {:>12.4}",
            t.layer,
            t.target.name(),
            t.rank,
            t.norm_a,
            t.norm_b,
            t.norm_delta,
        );
    }
    Ok(())
}

fn adapter_compose(out: &Path, max_rank: Option<usize>, specs: &[String]) -> Result<()> {
    let mut loaded = Vec::with_capacity(specs.len());
    for spec in specs {
        let (path, scale) = adapter::parse_spec(spec)?;
        let cart = Cartridge::open(&path)?;
        loaded.push((cart, scale));
    }
    let t0 = Instant::now();
    let (composed, stats) = adapter::compose(&loaded, max_rank)?;
    composed.write(out)?;
    let size_mb = std::fs::metadata(out).map(|m| m.len() as f64 / 1e6).unwrap_or(0.0);
    println!(
        "Wrote {} ({size_mb:.2} MB) in {:.2}s: {} inputs -> {} targets, max rank {} -> {}, retained energy {:.3}%",
        out.display(),
        t0.elapsed().as_secs_f64(),
        stats.input_count,
        stats.target_count,
        stats.max_input_rank_sum,
        stats.max_output_rank,
        stats.retained_energy * 100.0,
    );
    Ok(())
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn adapter_distill(setup: Setup, args: &AdapterDistillArgs) -> Result<()> {
    ensure!(use_gpu(setup.device), "adapter distill needs a GPU (Metal or CUDA)");
    setup.print_loaded(None);
    let _ = setup.neutrino()?;
    let tokenizer = setup.tokenizer()?;
    let encode = |text: &str, label: &str| -> Result<Vec<u32>> {
        Ok(tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("tokenizing {label}: {e}"))?
            .get_ids()
            .to_vec())
    };

    let default_context = args
        .context
        .as_deref()
        .map(|p| std::fs::read_to_string(p).with_context(|| format!("reading context {}", p.display())))
        .transpose()?;
    let raw_data = std::fs::read_to_string(&args.data)
        .with_context(|| format!("reading distillation data {}", args.data.display()))?;
    let examples = if raw_data.trim_start().starts_with('{') {
        adapter::parse_distill_jsonl(&raw_data, default_context.as_deref())?
    } else {
        let context = default_context
            .clone()
            .context("plain-text --data requires --context FILE (or pass JSONL with \"context\" per line)")?;
        ensure!(!context.is_empty(), "--context file cannot be empty");
        vec![DistillExample {
            context,
            query: String::new(),
            response: raw_data,
        }]
    };

    let layers = adapter::parse_layers(&args.layers)?;
    let target_runs: Vec<usize> = layers
        .iter()
        .map(|&l| adapter::last_run_of_layer(l))
        .collect::<Result<_>>()?;

    // Tokenize shared `--context` at most once (important for 100K-256K documents).
    let default_ctx_ids = match default_context.as_deref() {
        Some(ctx) => Some(encode(ctx, "shared context")?),
        None => None,
    };

    let mut tok_examples: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)> = Vec::with_capacity(examples.len());
    let mut max_teacher_ctx = 64usize;
    let mut max_student_ctx = 64usize;
    for (idx, ex) in examples.iter().enumerate() {
        let ctx_ids = if default_context.as_deref() == Some(ex.context.as_str()) {
            default_ctx_ids.clone().expect("default context tokenized")
        } else {
            encode(&ex.context, &format!("example {} context", idx + 1))?
        };
        let q_ids = encode(&ex.query, &format!("example {} query", idx + 1))?;
        let r_ids = encode(&ex.response, &format!("example {} response", idx + 1))?;
        ensure!(!ctx_ids.is_empty(), "example {} context produced 0 tokens", idx + 1);
        let extra_gen = if r_ids.is_empty() { args.generate_tokens } else { 0 };
        max_teacher_ctx = max_teacher_ctx.max(ctx_ids.len() + q_ids.len() + r_ids.len() + extra_gen);
        max_student_ctx = max_student_ctx.max(q_ids.len() + r_ids.len() + extra_gen);
        tok_examples.push((ctx_ids, q_ids, r_ids));
    }

    let replay_ids = match &args.replay {
        Some(path) => {
            let text =
                std::fs::read_to_string(path).with_context(|| format!("reading replay anchor {}", path.display()))?;
            let mut ids = encode(&text, "replay anchor")?;
            ids.truncate(args.replay_tokens.max(2));
            ensure!(
                ids.len() >= 2,
                "replay anchor {} produced fewer than 2 tokens",
                path.display()
            );
            max_student_ctx = max_student_ctx.max(ids.len());
            Some(ids)
        }
        None => None,
    };

    // Load frozen base model with a zero-delta `CHRLORA1` slot on `Target::O` for in-place progressive updates.
    let mut cart = Cartridge::zeros(args.rank, &layers, &[Target::O])?;
    let mut model = setup.load_neutrino(None)?;
    let base_snapshots: Vec<_> = layers
        .iter()
        .map(|&layer| (layer, model.low_rank_base_a(layer, Target::O)))
        .collect();
    model.apply_cartridge(&cart, 1.0)?;

    let gpu = setup.gpu(&model)?;
    let mut stop_ids = vec![chat::END_OF_REPLY];
    if let Some(eos) = tokenizer.token_to_id("<|endoftext|>") {
        stop_ids.push(eos);
    }

    // 1. Frozen-base teacher pass with shared-context KV checkpoint reuse:
    //    prefills each unique context (up to 256K tokens!) ONCE, then rewinds per example and
    //    captures both teacher logits and all target layers' post-attention residuals in one pass.
    let t_teacher = Instant::now();
    let mut targets: Vec<DistillTarget> = Vec::with_capacity(tok_examples.len());
    let mut teacher_res: Vec<Vec<Vec<Vec<f32>>>> = vec![Vec::with_capacity(tok_examples.len()); layers.len()];
    let mut supervised_positions = 0usize;
    {
        let mut teacher_session = gpu.session(max_teacher_ctx + 16)?;
        let mut cached_ctx: Option<(Vec<u32>, Checkpoint)> = None;
        for (ctx_ids, q_ids, mut r_ids) in tok_examples {
            let reuse = cached_ctx.as_ref().is_some_and(|(prev, _)| prev == &ctx_ids);
            if reuse {
                gpu.rewind(&mut teacher_session, &cached_ctx.as_ref().expect("cached").1);
            } else {
                drop(cached_ctx.take());
                gpu.restart(&mut teacher_session);
                let total = ctx_ids.len();
                let mut done = 0usize;
                let progress = total >= 1024;
                let t_ctx = Instant::now();
                for chunk in ctx_ids.chunks(1024) {
                    if progress {
                        eprint!("\r[distill: reading teacher context {done}/{total}]");
                        let _ = std::io::stderr().flush();
                    }
                    gpu.forward(&mut teacher_session, chunk, false)?;
                    done += chunk.len();
                }
                if progress {
                    eprintln!(
                        "\r[distill: read {total} teacher context tokens in {:.1}s]",
                        t_ctx.elapsed().as_secs_f64()
                    );
                }
                let cp = gpu.checkpoint(&teacher_session);
                cached_ctx = Some((ctx_ids.clone(), cp));
            }

            if r_ids.is_empty() && args.generate_tokens > 0 && !q_ids.is_empty() {
                let mut next_logits = gpu
                    .forward(&mut teacher_session, &q_ids, true)?
                    .context("empty teacher logits")?;
                for _ in 0..args.generate_tokens {
                    let next = next_logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i as u32)
                        .unwrap_or(0);
                    if stop_ids.contains(&next) {
                        break;
                    }
                    r_ids.push(next);
                    next_logits = gpu
                        .forward(&mut teacher_session, &[next], true)?
                        .context("empty teacher step logits")?;
                }
                gpu.rewind(&mut teacher_session, &cached_ctx.as_ref().expect("cached").1);
            }

            let aligned = adapter::align_distill_tokens(&ctx_ids, &q_ids, &r_ids)?;
            let (t_logits, t_res_layers) =
                gpu.forward_and_capture_residuals(&mut teacher_session, &aligned.student_tokens, &target_runs)?;
            let mut dists = Vec::with_capacity(aligned.target_tokens.len());
            for (offset, tgt) in aligned.target_tokens.into_iter().enumerate() {
                let row = &t_logits[aligned.start_pos + offset];
                dists.push(TeacherDist::from_logits(row, args.top_k, args.temperature, tgt)?);
            }
            supervised_positions += dists.len();
            for (l_idx, res) in t_res_layers.into_iter().enumerate() {
                teacher_res[l_idx].push(res);
            }
            targets.push(DistillTarget {
                student_tokens: aligned.student_tokens,
                start_pos: aligned.start_pos,
                dists,
            });
        }
        // `cached_ctx` and `teacher_session` drop here, freeing long-context KV cache VRAM before solving.
    }

    let mut student_session = gpu.session(max_student_ctx + 16)?;
    let replay_target = match replay_ids {
        Some(ids) => {
            let aligned = adapter::align_distill_tokens(&[], &[], &ids)?;
            gpu.restart(&mut student_session);
            let base_logits = gpu.forward_all(&mut student_session, &aligned.student_tokens)?;
            let mut dists = Vec::with_capacity(aligned.target_tokens.len());
            for (offset, tgt) in aligned.target_tokens.into_iter().enumerate() {
                dists.push(TeacherDist::from_logits(
                    &base_logits[aligned.start_pos + offset],
                    args.top_k,
                    args.temperature,
                    tgt,
                )?);
            }
            Some(DistillTarget {
                student_tokens: aligned.student_tokens,
                start_pos: aligned.start_pos,
                dists,
            })
        }
        None => None,
    };

    let eval_kl = |session: &mut GpuSession, target: &DistillTarget| -> Result<f64> {
        gpu.restart(session);
        let logits = gpu.forward_all(session, &target.student_tokens)?;
        Ok(adapter::kl_divergence(&logits, target, args.temperature))
    };
    let mut initial_kl = 0.0f64;
    for t in &targets {
        initial_kl += eval_kl(&mut student_session, t)?;
    }
    initial_kl /= targets.len() as f64;
    let initial_replay_kl = match &replay_target {
        Some(r) => eval_kl(&mut student_session, r)?,
        None => 0.0,
    };

    println!(
        "Distilling context -> CHRLORA1 on {} ({} examples, {} supervised tokens, replay={}, rank={}, layers={:?}, ridge={:.1e}, teacher cached in {:.1}s):",
        gpu.gpu_name(),
        targets.len(),
        supervised_positions,
        replay_target
            .as_ref()
            .map(|r| format!("{} tok @ w={}", r.dists.len(), args.replay_weight))
            .unwrap_or_else(|| "off".into()),
        cart.rank,
        layers,
        args.ridge,
        t_teacher.elapsed().as_secs_f64(),
    );

    // 2. Progressive layer-by-layer closed-form Woodbury ridge-SVD solve on `Target::O`.
    let t_solve = Instant::now();
    for (l_idx, &layer) in layers.iter().enumerate() {
        let at_run = target_runs[l_idx];
        let mut x_task = Vec::new();
        let mut dy_task = Vec::new();
        let mut x_null = Vec::new();
        for (e_idx, target) in targets.iter().enumerate() {
            let (xs, ys) = gpu.capture_o_probe(&target.student_tokens, at_run)?;
            let start = target.start_pos.min(xs.len());
            // Keep question-prefix tokens (`0..start`) in the null space so the adapter does not
            // corrupt prompt KV states or spend rank fitting long-context position shifts.
            if start > 0 {
                x_null.extend_from_slice(&xs[..start]);
            }
            let dy_post_ans: Vec<Vec<f32>> = teacher_res[l_idx][e_idx][start..]
                .iter()
                .zip(&ys[start..])
                .map(|(t, s)| t.iter().zip(s).map(|(&tv, &sv)| tv - sv).collect())
                .collect();
            let dx = adapter::deconvolve_attn_conv(&dy_post_ans, model.attn_conv(layer))?;
            x_task.extend_from_slice(&xs[start..]);
            dy_task.extend(dx);
        }
        let n_prefix = x_null.len();
        if let Some(r) = &replay_target
            && args.replay_weight > 0.0
        {
            x_null.extend(gpu.capture_o_probe(&r.student_tokens, at_run)?.0);
        }
        let n_replay = x_null.len() - n_prefix;

        let (mut pair, retained, eff_ridge) = adapter::solve_closed_form_lora_capped(
            &x_task,
            &dy_task,
            &x_null,
            args.replay_weight,
            args.ridge,
            args.max_norm,
            cart.rank,
            Target::O,
        )?;
        // Zero-pad columns/rows if K < cart.rank so in-place GPU rank matches exactly.
        if pair.rank < cart.rank {
            let (rows, cols, r_old, r_new) = (Target::O.rows(), Target::O.cols(), pair.rank, cart.rank);
            let mut a_pad = vec![0.0f32; rows * r_new];
            for row in 0..rows {
                a_pad[row * r_new..row * r_new + r_old].copy_from_slice(&pair.a[row * r_old..(row + 1) * r_old]);
            }
            let mut b_pad = vec![0.0f32; r_new * cols];
            b_pad[..r_old * cols].copy_from_slice(&pair.b);
            pair = cherrin::adapter::LoRaPair::new(a_pad, b_pad, rows, cols, r_new)?;
        }

        let snap = base_snapshots.iter().find(|(l, _)| *l == layer).map(|(_, s)| s);
        let (base_a, base_rank) = match snap {
            Some(Some((a, r))) => (Some(a.as_slice()), *r),
            _ => (None, 0),
        };
        let norm_delta = pair.effective_frobenius(Target::O.rows(), Target::O.cols(), 1.0);
        gpu.update_low_rank(layer, Target::O, base_a, base_rank, &pair, 1.0)?;
        cart.targets.insert((layer, Target::O), pair);
        let ridge_note = if eff_ridge > args.ridge * 1.01 {
            format!(" | ridge->{eff_ridge:.2e}")
        } else {
            String::new()
        };
        println!(
            "  L{layer:02}.attn.o (run {at_run:02}) | K={} ({} ans + {} prefix + {} replay) | retained {:.1}% | ||dW||_F {:.3}{ridge_note}",
            x_task.len() + x_null.len(),
            x_task.len(),
            n_prefix,
            n_replay,
            retained * 100.0,
            norm_delta,
        );
    }

    let mut final_kl = 0.0f64;
    for t in &targets {
        final_kl += eval_kl(&mut student_session, t)?;
    }
    final_kl /= targets.len() as f64;
    let final_replay_kl = match &replay_target {
        Some(r) => eval_kl(&mut student_session, r)?,
        None => 0.0,
    };
    cart.write(&args.out)?;
    if replay_target.is_some() {
        println!(
            "Done in {:.1}s: distill KL {:.4} -> {:.4} | replay KL {:.4} -> {:.4} (saved to {})",
            t_solve.elapsed().as_secs_f64(),
            initial_kl,
            final_kl,
            initial_replay_kl,
            final_replay_kl,
            args.out.display(),
        );
    } else {
        println!(
            "Done in {:.1}s: distill KL {:.4} -> {:.4} (saved to {})",
            t_solve.elapsed().as_secs_f64(),
            initial_kl,
            final_kl,
            args.out.display(),
        );
    }
    Ok(())
}

fn engram_inspect(path: &Path) -> Result<()> {
    let r = engram::inspect(path)?;
    let fill = 100.0 * r.populated as f64 / r.config.buckets.max(1) as f64;
    println!(
        "{}: {:.2} MB (host mmap, 0 MB VRAM), inject_run={}, ngrams={}..={}, slots={}/{} ({fill:.1}%), gate=sigmoid(cos*{}+{})",
        path.display(),
        r.file_bytes as f64 / 1e6,
        r.config.inject_run,
        r.config.ngram_min,
        r.config.ngram_max,
        r.populated,
        r.config.buckets,
        r.config.gate_temp,
        r.config.gate_bias,
    );
    println!(
        "  mean ||key||_F = {:.4}, mean ||value||_F = {:.4}",
        r.mean_key_norm, r.mean_value_norm
    );
    Ok(())
}

/// Apply one wake-time Engram contrast entry into a live `EngramBuilder` and persist atomically.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn engram_apply_entry(
    gpu: &GpuModel,
    tokenizer: &Tokenizer,
    live: &std::sync::RwLock<EngramBuilder>,
    save_path: &Path,
    entry: &engram::BuildEntry,
) -> Result<(usize, usize)> {
    let encode = |text: &str| -> Result<Vec<u32>> {
        Ok(tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("tokenizing: {e}"))?
            .get_ids()
            .to_vec())
    };
    let (inject_run, ngram_min) = {
        let g = live.read().expect("engram lock");
        (g.config.inject_run, g.config.ngram_min)
    };
    let fact_toks = encode(&format!("{}\n", entry.fact))?;
    let prompt_toks = encode(&entry.prompt)?;
    ensure!(
        prompt_toks.len() >= ngram_min,
        "prompt produced {} tokens (< ngram_min={ngram_min})",
        prompt_toks.len()
    );
    let resp_toks = if entry.response.is_empty() {
        Vec::new()
    } else {
        encode(&entry.response)?
    };
    let mut seq_toks = prompt_toks.clone();
    if resp_toks.len() > 1 {
        seq_toks.extend_from_slice(&resp_toks[..resp_toks.len() - 1]);
    }
    let mut full_toks = Vec::with_capacity(fact_toks.len() + seq_toks.len());
    full_toks.extend_from_slice(&fact_toks);
    full_toks.extend_from_slice(&seq_toks);

    let h_with_full = gpu.capture_hidden(&full_toks, inject_run)?;
    let h_with = &h_with_full[fact_toks.len()..];
    let h_base = gpu.capture_hidden(&seq_toks, inject_run)?;
    let tail = entry.tail_tokens.clamp(1, prompt_toks.len());
    let start = prompt_toks.len() - tail;

    let mut guard = live.write().expect("engram lock");
    let inserted = guard.insert_contrast(&seq_toks, &h_base, h_with, start)?;
    guard.write(save_path)?;
    Ok((inserted, guard.len()))
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn engram_build(setup: Setup, args: &EngramBuildArgs) -> Result<()> {
    ensure!(use_gpu(setup.device), "engram build needs a GPU (Metal or CUDA)");
    setup.print_loaded(None);
    let tokenizer = setup.tokenizer()?;
    let raw = std::fs::read_to_string(&args.data)
        .with_context(|| format!("reading build entries {}", args.data.display()))?;
    let default_context = args
        .context
        .as_deref()
        .map(|p| std::fs::read_to_string(p).with_context(|| format!("reading --context {}", p.display())))
        .transpose()?;
    let entries = engram::parse_build_jsonl_with_context(&raw, default_context.as_deref())?;
    let mut builder = match &args.base {
        Some(base) => EngramBuilder::from_file(base).with_context(|| format!("loading --base {}", base.display()))?,
        None => EngramBuilder::new(EngramConfig {
            inject_run: args.inject_run,
            ngram_min: args.ngram_min,
            ngram_max: args.ngram_max,
            buckets: args.buckets,
            gate_temp: args.gate_temp,
            gate_bias: args.gate_bias,
        })?,
    };
    let inject_run = builder.config.inject_run;
    let ngram_min = builder.config.ngram_min;
    let encode = |text: &str| -> Result<Vec<u32>> {
        Ok(tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("tokenizing: {e}"))?
            .get_ids()
            .to_vec())
    };
    let default_ctx_ids = match default_context.as_deref() {
        Some(ctx) => Some(encode(&format!("{ctx}\n"))?),
        None => None,
    };

    let mut tok_entries: Vec<(Vec<u32>, Vec<u32>, usize, usize)> = Vec::with_capacity(entries.len());
    let mut max_ctx = 64usize;
    for (idx, entry) in entries.iter().enumerate() {
        let fact_toks = if default_context.as_deref() == Some(entry.fact.as_str()) {
            default_ctx_ids.clone().expect("default context tokenized")
        } else {
            encode(&format!("{}\n", entry.fact))?
        };
        let prompt_toks = encode(&entry.prompt)?;
        ensure!(
            prompt_toks.len() >= ngram_min,
            "entry {}: prompt {:?} produced {} tokens (< ngram_min={ngram_min})",
            idx + 1,
            entry.prompt,
            prompt_toks.len()
        );
        let resp_toks = if entry.response.is_empty() {
            Vec::new()
        } else {
            encode(&entry.response)?
        };
        let mut seq_toks = prompt_toks.clone();
        if resp_toks.len() > 1 {
            seq_toks.extend_from_slice(&resp_toks[..resp_toks.len() - 1]);
        }
        let tail = entry.tail_tokens.clamp(1, prompt_toks.len());
        let start = prompt_toks.len() - tail;
        max_ctx = max_ctx.max(fact_toks.len() + seq_toks.len());
        tok_entries.push((fact_toks, seq_toks, start, prompt_toks.len()));
    }

    let t0 = Instant::now();
    let run_build = |gpu: &GpuModel| -> Result<()> {
        println!(
            "Building CHRENGR1 on {} ({} entries, inject_run={}, ngrams={}..={}):",
            gpu.gpu_name(),
            tok_entries.len(),
            inject_run,
            builder.config.ngram_min,
            builder.config.ngram_max,
        );
        let mut inserted = 0usize;
        let mut teacher_session = gpu.session_without_engrams(max_ctx + 16)?;
        let mut cached_ctx: Option<(Vec<u32>, Checkpoint)> = None;
        for (fact_toks, seq_toks, start, _) in tok_entries {
            let reuse = cached_ctx.as_ref().is_some_and(|(prev, _)| prev == &fact_toks);
            if reuse {
                gpu.rewind(&mut teacher_session, &cached_ctx.as_ref().expect("cached").1);
            } else {
                drop(cached_ctx.take());
                gpu.restart(&mut teacher_session);
                let total = fact_toks.len();
                let mut done = 0usize;
                let progress = total >= 1024;
                let t_ctx = Instant::now();
                for chunk in fact_toks.chunks(1024) {
                    if progress {
                        eprint!("\r[engram: reading context {done}/{total}]");
                        let _ = std::io::stderr().flush();
                    }
                    gpu.forward(&mut teacher_session, chunk, false)?;
                    done += chunk.len();
                }
                if progress {
                    eprintln!(
                        "\r[engram: read {total} context tokens in {:.1}s]",
                        t_ctx.elapsed().as_secs_f64()
                    );
                }
                let cp = gpu.checkpoint(&teacher_session);
                cached_ctx = Some((fact_toks, cp));
            }
            let h_with = gpu.capture_hidden_in_session(&mut teacher_session, &seq_toks, inject_run)?;
            let h_base = gpu.capture_hidden(&seq_toks, inject_run)?;
            inserted += builder.insert_contrast(&seq_toks, &h_base, &h_with, start)?;
        }
        drop(cached_ctx);
        drop(teacher_session);

        builder.write(&args.out)?;
        let size_mb = std::fs::metadata(&args.out)
            .map(|m| m.len() as f64 / 1e6)
            .unwrap_or(0.0);
        println!(
            "Wrote {} ({size_mb:.2} MB) in {:.2}s: {inserted} insertions -> {}/{} unique N-gram slots",
            args.out.display(),
            t0.elapsed().as_secs_f64(),
            builder.len(),
            builder.config.buckets,
        );
        Ok(())
    };

    match setup.weights {
        Weights::Neutrino(_) => {
            let model = setup.load_neutrino(None)?;
            let gpu = setup.gpu(&model)?;
            run_build(&gpu)
        }
        Weights::Majorana(g) => {
            setup.reject_majorana_adapters()?;
            let model = MajoranaModel::load(g)?;
            let gpu = setup.gpu_majorana(g, &model)?;
            run_build(&gpu)
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn engram_learn(setup: Setup, args: &EngramLearnArgs) -> Result<()> {
    ensure!(use_gpu(setup.device), "engram learn needs a GPU (Metal or CUDA)");
    setup.print_loaded(None);
    let tokenizer = setup.tokenizer()?;
    let builder = if args.file.exists() {
        EngramBuilder::from_file(&args.file).with_context(|| format!("loading {}", args.file.display()))?
    } else {
        EngramBuilder::new(EngramConfig {
            buckets: 4096,
            ..EngramConfig::default()
        })?
    };
    let live = std::sync::RwLock::new(builder);
    let entry = engram::BuildEntry {
        fact: args.fact.clone(),
        prompt: args.prompt.clone(),
        response: args.response.clone(),
        tail_tokens: args.tail_tokens,
    };
    let t0 = Instant::now();
    let run_learn = |gpu: &GpuModel| -> Result<()> {
        let (inserted, populated) = engram_apply_entry(gpu, &tokenizer, &live, &args.file, &entry)?;
        println!(
            "Learned into {} in {:.2}s: +{inserted} insertions -> {populated} unique slots",
            args.file.display(),
            t0.elapsed().as_secs_f64(),
        );
        Ok(())
    };
    match setup.weights {
        Weights::Neutrino(_) => {
            let model = setup.load_neutrino(None)?;
            let gpu = setup.gpu(&model)?;
            run_learn(&gpu)
        }
        Weights::Majorana(g) => {
            setup.reject_majorana_adapters()?;
            let model = MajoranaModel::load(g)?;
            let gpu = setup.gpu_majorana(g, &model)?;
            run_learn(&gpu)
        }
    }
}

fn engram_sleep_offline(args: &EngramSleepArgs) -> Result<()> {
    let mut builder =
        EngramBuilder::from_file(&args.input).with_context(|| format!("loading {}", args.input.display()))?;
    let stats = builder.consolidate(args.min_norm, args.max_norm)?;
    builder.write(&args.out)?;
    let size_mb = std::fs::metadata(&args.out)
        .map(|m| m.len() as f64 / 1e6)
        .unwrap_or(0.0);
    println!(
        "Sleep consolidated {} -> {} ({size_mb:.2} MB): slots {} -> {} (pruned {}, clipped {}), buckets {} -> {}",
        args.input.display(),
        args.out.display(),
        stats.before_slots,
        stats.after_slots,
        stats.pruned_small,
        stats.clipped_large,
        stats.before_buckets,
        stats.after_buckets,
    );
    Ok(())
}

fn engram_sleep_with_replay(setup: Setup, args: &EngramSleepArgs) -> Result<()> {
    let replay_path = args.replay.as_deref().expect("checked by caller");
    let mut builder =
        EngramBuilder::from_file(&args.input).with_context(|| format!("loading {}", args.input.display()))?;
    let stats = builder.consolidate(args.min_norm, args.max_norm)?;
    ensure!(
        !builder.is_empty(),
        "sleep consolidation pruned all slots (try a smaller --min-norm)"
    );

    let tokenizer = setup.tokenizer()?;
    let replay_text =
        std::fs::read_to_string(replay_path).with_context(|| format!("reading replay {}", replay_path.display()))?;
    let replay_ids = tokenizer
        .encode(replay_text, false)
        .map_err(|e| anyhow!("tokenizing replay: {e}"))?
        .get_ids()
        .to_vec();
    ensure!(replay_ids.len() >= 2, "replay text must have at least 2 tokens");

    let mean_ce = |logits: &[Vec<f32>]| -> f64 {
        let mut sum = 0.0f64;
        let mut n = 0usize;
        for (i, row) in logits.iter().enumerate() {
            if let Some(&next) = replay_ids.get(i + 1) {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = row.iter().map(|&x| f64::from(x - max).exp()).sum::<f64>().ln();
                sum += lse - f64::from(row[next as usize] - max);
                n += 1;
            }
        }
        sum / n.max(1) as f64
    };

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    let (base_ce, new_ce) = {
        ensure!(use_gpu(setup.device), "engram sleep --replay needs a GPU");
        let live = Arc::new(std::sync::RwLock::new(builder));
        let eval_gpu = |gpu: &GpuModel| -> Result<(f64, f64)> {
            let mut base_sess = gpu.session_without_engrams(replay_ids.len() + 16)?;
            let base_logits = gpu.forward_all(&mut base_sess, &replay_ids)?;
            let mut eng_sess = gpu.session(replay_ids.len() + 16)?;
            let eng_logits = gpu.forward_all(&mut eng_sess, &replay_ids)?;
            Ok((mean_ce(&base_logits), mean_ce(&eng_logits)))
        };
        let pair = match setup.weights {
            Weights::Neutrino(_) => {
                let model = setup.load_neutrino(None)?;
                let mut gpu = setup.gpu(&model)?;
                gpu.attach_live_engram(Arc::clone(&live), 1.0)?;
                eval_gpu(&gpu)?
            }
            Weights::Majorana(g) => {
                setup.reject_majorana_adapters()?;
                let model = MajoranaModel::load(g)?;
                let mut gpu = setup.gpu_majorana(g, &model)?;
                gpu.attach_live_engram(Arc::clone(&live), 1.0)?;
                eval_gpu(&gpu)?
            }
        };
        let drift = (pair.1 - pair.0).abs();
        ensure!(
            drift <= args.max_drift,
            "replay drift {drift:.4} nats/tok (base {:.4} -> engram {:.4}) exceeds --max-drift {:.4}; refusing to write {}",
            pair.0,
            pair.1,
            args.max_drift,
            args.out.display()
        );
        live.read().expect("engram lock").write(&args.out)?;
        pair
    };
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let (base_ce, new_ce) = {
        let _ = (setup, mean_ce);
        bail!("engram sleep --replay needs a GPU (Metal or CUDA)");
    };

    let size_mb = std::fs::metadata(&args.out)
        .map(|m| m.len() as f64 / 1e6)
        .unwrap_or(0.0);
    println!(
        "Sleep consolidated {} -> {} ({size_mb:.2} MB): slots {} -> {} (pruned {}, clipped {}), buckets {} -> {} | replay CE {:.4} -> {:.4} (drift {:+.4})",
        args.input.display(),
        args.out.display(),
        stats.before_slots,
        stats.after_slots,
        stats.pruned_small,
        stats.clipped_large,
        stats.before_buckets,
        stats.after_buckets,
        base_ce,
        new_ce,
        new_ce - base_ce,
    );
    Ok(())
}

fn inspect(weights: &Weights) -> Result<()> {
    match weights {
        Weights::Neutrino(c) => inspect_neutrino(c),
        Weights::Majorana(g) => inspect_majorana(g),
    }
}

fn inspect_majorana(g: &Gguf) -> Result<()> {
    println!(
        "GGUF v{}, {} tensors, {} bytes",
        g.version,
        g.tensors.len(),
        g.file_len()
    );
    println!("architecture: {}", g.meta_str("general.architecture").unwrap_or("?"));
    if let Some(name) = g.meta_str("general.name") {
        println!("model name:   {name}");
    }
    let mut groups: BTreeMap<&str, usize> = BTreeMap::new();
    for t in &g.tensors {
        let group = if t.name.contains("ffn_") && t.name.contains("exps") {
            "experts"
        } else if t.name.contains("attn_") {
            "attention"
        } else if t.name.starts_with("token_embd") {
            "embedding"
        } else if t.name.starts_with("output") {
            "output head"
        } else {
            "other"
        };
        *groups.entry(group).or_default() += t.nbytes;
    }
    for (group, bytes) in groups {
        println!("{group:>12}: {:8.1} MB", bytes as f64 / 1e6);
    }
    Ok(())
}

fn inspect_neutrino(c: &Container) -> Result<()> {
    let (have, need) = (c.file_len(), c.header.required_len());
    println!("{} tensors, {have} of {need} bytes present", c.header.entries.len());
    println!("model type: {}", c.header.config["model_type"]);

    let mut groups: BTreeMap<&str, usize> = BTreeMap::new();
    for e in &c.header.entries {
        let group = if e.name.contains(".moe.") {
            "experts"
        } else if e.name.contains(".attn.") {
            "attention"
        } else if e.name.starts_with("embed.") {
            "embedding"
        } else if e.name.starts_with("head.") {
            "output head"
        } else {
            "other"
        };
        *groups.entry(group).or_default() += e.nbytes;
    }
    for (group, bytes) in groups {
        println!("{group:>12}: {:8.1} MB", bytes as f64 / 1e6);
    }

    let (_, meta) = c.tensor("L00.moe.meta")?;
    println!("layer 0 experts [gate/up rate, down rate, gate/up offset, down offset]:");
    for (i, row) in meta.chunks_exact(16).take(4).enumerate() {
        let v: Vec<u32> = row
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        println!("  {i}: {v:?}");
    }
    let bits5 = c.header.attn_bits.values().filter(|&&b| b == 5).count();
    println!("attention matrices at 5 bits: {bits5} of {}", c.header.attn_bits.len());
    Ok(())
}

fn resolve_corpus_drafter(
    explicit: Option<&OsStr>,
    auto_dir: Option<&Path>,
    tokenizer: &Tokenizer,
) -> Result<(Option<Arc<dyn CpuDrafter>>, bool)> {
    if let Some(raw) = explicit {
        if raw.eq_ignore_ascii_case("off") || raw.eq_ignore_ascii_case("none") {
            return Ok((None, false));
        }
        let path = Path::new(raw);
        let t0 = Instant::now();
        let (drafter, stats) = SuffixDrafter::load_or_index(path, tokenizer, DEFAULT_DIR_MAX_BYTES * 8)?;
        eprintln!(
            "[loading] corpus:    {} ({} files, {} tokens, {:.2} s)",
            path.display(),
            stats.files,
            stats.tokens,
            t0.elapsed().as_secs_f64()
        );
        return Ok((Some(Arc::new(drafter) as Arc<dyn CpuDrafter>), true));
    }
    if let Some(dir) = auto_dir {
        let t0 = Instant::now();
        let (drafter, stats) = SuffixDrafter::load_or_index(dir, tokenizer, DEFAULT_DIR_MAX_BYTES)?;
        if !drafter.is_empty() {
            eprintln!(
                "[loading] corpus:    {} ({} files, {} tokens, {:.2} s)",
                dir.display(),
                stats.files,
                stats.tokens,
                t0.elapsed().as_secs_f64()
            );
            return Ok((Some(Arc::new(drafter) as Arc<dyn CpuDrafter>), true));
        }
    }
    Ok((None, true))
}

fn suffix_index_build(tok_path: &Path, out: &Path, max_bytes: usize, inputs: &[PathBuf]) -> Result<()> {
    let tokenizer =
        Tokenizer::from_file(tok_path).map_err(|e| anyhow!("loading tokenizer {}: {e}", tok_path.display()))?;
    let t0 = Instant::now();
    let mut drafter = SuffixDrafter::default();
    let mut files = 0usize;
    let mut bytes = 0usize;
    for input in inputs {
        if bytes >= max_bytes {
            break;
        }
        let s = drafter.ingest_path(input, &tokenizer, max_bytes - bytes)?;
        files += s.files;
        bytes += s.bytes;
    }
    drafter.save(out)?;
    eprintln!(
        "Built {} ({} files, {:.2} MiB source -> {} tokens, {} verbatim + {} stat entries) in {:.2} s",
        out.display(),
        files,
        bytes as f64 / (1024.0 * 1024.0),
        drafter.token_count(),
        drafter.verbatim_entries(),
        drafter.stat_entries(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn suffix_index_inspect(path: &Path) -> Result<()> {
    let d = SuffixDrafter::load(path)?;
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    println!("path:             {}", path.display());
    println!("file_bytes:       {size}");
    println!("indexed_tokens:   {}", d.token_count());
    println!("verbatim_entries: {}", d.verbatim_entries());
    println!("stat_entries:     {}", d.stat_entries());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_corpus_draft_and_suffix_index() {
        let a = Cli::try_parse_from(["cherrin", "--corpus-draft", "src/", "serve"]).unwrap();
        assert_eq!(a.corpus_draft.as_deref(), Some(OsStr::new("src/")));
        let b = Cli::try_parse_from(["cherrin", "suffix-index", "build", "-o", "repo.csm", "src"]).unwrap();
        assert!(matches!(
            b.command,
            Some(Command::SuffixIndex(SuffixIndexCommand::Build { .. }))
        ));
        let c = Cli::try_parse_from(["cherrin", "suffix-index", "inspect", "repo.csm"]).unwrap();
        assert!(matches!(
            c.command,
            Some(Command::SuffixIndex(SuffixIndexCommand::Inspect { .. }))
        ));
    }

    #[test]
    fn cli_defaults_to_inspect() {
        let cli = Cli::try_parse_from(["cherrin"]).unwrap();
        assert!(cli.command.is_none());
        assert!(cli.model.is_none());
        assert_eq!(cli.models_dir, PathBuf::from(DEFAULT_MODELS_DIR));
        assert!(!cli.no_auto);
        assert_eq!(cli.device, Device::Gpu);
        assert!(cli.kv_bits.is_none());
    }

    #[test]
    fn cli_parses_download_and_no_auto() {
        let dl = Cli::try_parse_from(["cherrin", "download", "majorana-1"]).unwrap();
        let Command::Download(args) = dl.command.unwrap() else {
            panic!("expected download");
        };
        assert_eq!(args.target, DownloadModel::Majorana1);
        assert!(!args.no_draft);
        assert!(!args.no_vision);

        let dl2 = Cli::try_parse_from([
            "cherrin",
            "--models-dir",
            "/tmp/m",
            "download",
            "neutrino-2",
            "--no-mtp",
            "--no-vision",
        ])
        .unwrap();
        assert_eq!(dl2.models_dir, PathBuf::from("/tmp/m"));
        let Command::Download(args) = dl2.command.unwrap() else {
            panic!("expected download");
        };
        assert_eq!(args.target, DownloadModel::Neutrino2);
        assert!(args.no_draft);
        assert!(args.no_vision);

        let dl_default = Cli::try_parse_from(["cherrin", "download"]).unwrap();
        let Command::Download(args) = dl_default.command.unwrap() else {
            panic!("expected download");
        };
        assert_eq!(args.target, DownloadModel::Majorana1);
        assert!(!args.no_draft && !args.no_vision);

        let explicit = Cli::try_parse_from([
            "cherrin",
            "--explicit",
            "--model",
            "majorana-1",
            "--mtp",
            "models/draft/neutrino-2-draft-mac-v4.weights",
            "generate",
            "hi",
        ])
        .unwrap();
        assert!(explicit.no_auto);
        assert_eq!(explicit.model.as_deref(), Some("majorana-1"));
        assert_eq!(
            explicit.draft.as_deref(),
            Some(OsStr::new("models/draft/neutrino-2-draft-mac-v4.weights"))
        );
    }

    #[test]
    fn cli_parses_global_flags_before_and_after_subcommand() {
        let a = Cli::try_parse_from([
            "cherrin",
            "--model",
            "models/majorana-1/Majorana-1.gguf",
            "--kv-bits",
            "8",
            "--draft",
            "off",
            "chat",
            "--session",
            "a.session",
            "--save",
            "b.session",
            "--image",
            "cat.png",
            "-i",
            "dog.jpg",
            "--effort",
            "high",
            "--vision-device",
            "cpu",
            "hello",
            "128",
        ])
        .unwrap();
        assert_eq!(a.model.as_deref(), Some("models/majorana-1/Majorana-1.gguf"));
        assert_eq!(a.kv_bits, Some(KvChoice::Bits8));
        assert_eq!(a.draft.as_deref(), Some(OsStr::new("off")));
        match a.command.unwrap() {
            Command::Chat(args) => {
                assert_eq!(args.session, Some(PathBuf::from("a.session")));
                assert_eq!(args.save, Some(PathBuf::from("b.session")));
                #[cfg(any(target_os = "macos", target_os = "linux"))]
                {
                    assert_eq!(args.images, vec![PathBuf::from("cat.png"), PathBuf::from("dog.jpg")]);
                    assert_eq!(args.vision_device, Device::Cpu);
                }
                assert!((args.effort - 0.8).abs() < 1e-6);
                assert_eq!(args.message, "hello");
                assert_eq!(args.limit, 128);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let b = Cli::try_parse_from(["cherrin", "generate", "hi", "--kv-bits", "16", "--device", "cpu"]).unwrap();
        assert_eq!(b.kv_bits, Some(KvChoice::Bits16));
        assert_eq!(b.device, Device::Cpu);
        let c = Cli::try_parse_from(["cherrin", "generate", "hi", "--kv-bits", "8-all"]).unwrap();
        assert_eq!(c.kv_bits, Some(KvChoice::Bits8All));
        let d = Cli::try_parse_from(["cherrin", "serve", "--kv-bits", "4", "--context", "524288"]).unwrap();
        assert_eq!(d.kv_bits, Some(KvChoice::Bits4));
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn cli_parses_serve_options_and_validates_bounds() {
        let cli = Cli::try_parse_from([
            "cherrin",
            "serve",
            "--model",
            "majorana-1",
            "--no-auto",
            "--host",
            "0.0.0.0",
            "--port",
            "9090",
            "--context",
            "65536",
            "--forget",
            "32768",
            "--slots",
            "4",
            "--kv-bits",
            "8",
            "--cache",
            "/tmp/cache",
            "--cache-size",
            "20.5",
            "--api-key",
            "secret",
            "--vision",
            "off",
            "--vision-device",
            "cpu",
            "--model-name",
            "my-majorana",
            "--presence-penalty",
            "0.8",
            "--frequency-penalty",
            "-0.2",
        ])
        .unwrap();
        assert_eq!(cli.model.as_deref(), Some("majorana-1"));
        assert!(cli.no_auto);
        assert_eq!(cli.kv_bits, Some(KvChoice::Bits8));
        let Command::Serve(args) = cli.command.unwrap() else {
            panic!("expected serve");
        };
        assert_eq!(args.host, IpAddr::from([0, 0, 0, 0]));
        assert_eq!(args.port, 9090);
        assert_eq!(args.context, 65_536);
        assert_eq!(args.forget, Some(32_768));
        assert_eq!(args.slots, 4);
        assert_eq!(args.cache, Some(PathBuf::from("/tmp/cache")));
        assert!((args.cache_size - 20.5).abs() < 1e-9);
        assert_eq!(args.api_key.as_deref(), Some("secret"));
        assert_eq!(args.vision.as_deref(), Some(OsStr::new("off")));
        assert_eq!(args.vision_device, Device::Cpu);
        assert_eq!(args.model_name.as_deref(), Some("my-majorana"));
        assert!((args.presence_penalty - 0.8).abs() < 1e-6);
        assert!((args.frequency_penalty + 0.2).abs() < 1e-6);

        assert!(Cli::try_parse_from(["cherrin", "serve", "--kv-bits", "3"]).is_err());
        assert!(Cli::try_parse_from(["cherrin", "serve", "--slots", "0"]).is_err());
        assert!(Cli::try_parse_from(["cherrin", "serve", "--slots", "17"]).is_err());
        assert!(Cli::try_parse_from(["cherrin", "serve", "--presence-penalty", "2.5"]).is_err());
        assert!(Cli::try_parse_from(["cherrin", "serve", "--frequency-penalty", "-2.5"]).is_err());
        let off = Cli::try_parse_from(["cherrin", "serve", "--no-loop-guard"]).unwrap();
        assert!(matches!(off.command, Some(Command::Serve(args)) if args.no_loop_guard));
        let recent = Cli::try_parse_from(["cherrin", "serve", "--kv-bits", "4", "--kv-recent", "512"]).unwrap();
        assert_eq!(recent.kv_bits, Some(KvChoice::Bits4));
        assert_eq!(recent.kv_recent, Some(512));
    }

    #[test]
    fn cli_requires_save_for_read() {
        assert!(Cli::try_parse_from(["cherrin", "read", "doc.txt"]).is_err());
        let ok = Cli::try_parse_from(["cherrin", "read", "--save", "doc.session", "doc.txt"]).unwrap();
        assert!(matches!(ok.command, Some(Command::Read { .. })));
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn cli_parses_agent_options() {
        let cli = Cli::try_parse_from([
            "cherrin",
            "agent",
            "--model",
            "model/Majorana-1.gguf",
            "--dir",
            "/tmp",
            "--ask",
            "--context",
            "32768",
            "--forget",
            "16384",
            "--cache",
            "/tmp/agent-cache",
            "--effort",
            "high",
            "--presence-penalty",
            "0.8",
            "--frequency-penalty",
            "0.1",
            "--steps",
            "25",
            "--timeout",
            "60",
            "--no-loop-guard",
            "Fix the failing test",
        ])
        .unwrap();
        let Command::Agent(args) = cli.command.unwrap() else {
            panic!("expected agent");
        };
        assert_eq!(args.dir, PathBuf::from("/tmp"));
        assert!(args.ask);
        assert_eq!(args.context, Some(32_768));
        assert_eq!(args.forget, Some(16_384));
        assert_eq!(args.cache, Some(PathBuf::from("/tmp/agent-cache")));
        assert!((args.effort - 0.8).abs() < 1e-6);
        assert!((args.presence_penalty - 0.8).abs() < 1e-6);
        assert!((args.frequency_penalty - 0.1).abs() < 1e-6);
        assert_eq!(args.steps, 25);
        assert_eq!(args.timeout, 60);
        assert!(args.no_loop_guard);
        assert_eq!(args.task, "Fix the failing test");

        let remote = Cli::try_parse_from([
            "cherrin",
            "agent",
            "--url",
            "http://127.0.0.1:8080/v1",
            "--model-name",
            "majorana-1",
            "List files",
        ])
        .unwrap();
        let Command::Agent(args) = remote.command.unwrap() else {
            panic!("expected agent");
        };
        assert_eq!(args.url.as_deref(), Some("http://127.0.0.1:8080/v1"));
        assert_eq!(args.model_name.as_deref(), Some("majorana-1"));

        assert!(Cli::try_parse_from(["cherrin", "agent", "--effort", "turbo", "hi"]).is_err());
        assert!(Cli::try_parse_from(["cherrin", "agent", "--presence-penalty", "3", "hi"]).is_err());
    }

    #[test]
    fn cli_parses_adapters_and_scales() {
        let before = Cli::try_parse_from([
            "cherrin",
            "--adapter",
            "code.lora",
            "--adapter",
            "style.lora:0.5",
            "generate",
            "hi",
        ])
        .unwrap();
        assert_eq!(before.adapters, vec!["code.lora", "style.lora:0.5"]);

        let after = Cli::try_parse_from([
            "cherrin",
            "generate",
            "hi",
            "--adapter",
            "style.lora:0.5",
            "--adapter",
            "/tmp/dir:v1/anti.lora:-0.25",
        ])
        .unwrap();
        assert_eq!(after.adapters, vec!["style.lora:0.5", "/tmp/dir:v1/anti.lora:-0.25"]);
        assert_eq!(
            adapter::parse_spec("code.lora").unwrap(),
            (PathBuf::from("code.lora"), 1.0)
        );
        assert_eq!(
            adapter::parse_spec("style.lora:0.5").unwrap(),
            (PathBuf::from("style.lora"), 0.5)
        );
        assert_eq!(
            adapter::parse_spec("/tmp/dir:v1/anti.lora:-0.25").unwrap(),
            (PathBuf::from("/tmp/dir:v1/anti.lora"), -0.25)
        );
        assert_eq!(
            adapter::parse_spec("/tmp/dir:v1/plain.lora").unwrap(),
            (PathBuf::from("/tmp/dir:v1/plain.lora"), 1.0)
        );
        assert!(adapter::parse_spec("").is_err());
        assert!(adapter::parse_spec("bad.lora:abc").is_err());
        assert!(adapter::parse_spec("bad.lora:NaN").is_err());

        let ins = Cli::try_parse_from(["cherrin", "adapter", "inspect", "a.weights"]).unwrap();
        assert!(matches!(
            ins.command,
            Some(Command::Adapter(AdapterCommand::Inspect { .. }))
        ));
        let comp = Cli::try_parse_from([
            "cherrin",
            "adapter",
            "compose",
            "-o",
            "merged.weights",
            "--rank",
            "16",
            "a.weights:0.8",
            "b.weights:-0.3",
        ])
        .unwrap();
        assert!(matches!(
            comp.command,
            Some(Command::Adapter(AdapterCommand::Compose { rank: Some(16), .. }))
        ));
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let ds = Cli::try_parse_from([
                "cherrin",
                "adapter",
                "distill",
                "--data",
                "sleep.jsonl",
                "--context",
                "spec.txt",
                "--replay",
                "general.txt",
                "-o",
                "sleep.lora",
                "--rank",
                "8",
                "--layers",
                "20..24",
                "--ridge",
                "1e-2",
            ])
            .unwrap();
            assert!(matches!(ds.command, Some(Command::Adapter(AdapterCommand::Distill(_)))));
        }

        let eng_cli = Cli::try_parse_from([
            "cherrin",
            "--lua",
            "--engram",
            "wiki.engram",
            "--engram",
            "rust.engram:0.8",
            "generate",
            "hi",
        ])
        .unwrap();
        assert!(eng_cli.lua);
        assert_eq!(eng_cli.engrams, vec!["wiki.engram", "rust.engram:0.8"]);
        let eng_ins = Cli::try_parse_from(["cherrin", "engram", "inspect", "wiki.engram"]).unwrap();
        assert!(matches!(
            eng_ins.command,
            Some(Command::Engram(EngramCommand::Inspect { .. }))
        ));
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let eng_bld = Cli::try_parse_from([
                "cherrin",
                "engram",
                "build",
                "--context",
                "doc.txt",
                "--base",
                "prev.engram",
                "--data",
                "facts.jsonl",
                "-o",
                "wiki.engram",
                "--inject-run",
                "42",
            ])
            .unwrap();
            assert!(matches!(
                eng_bld.command,
                Some(Command::Engram(EngramCommand::Build(_)))
            ));
            let eng_lrn = Cli::try_parse_from([
                "cherrin",
                "engram",
                "learn",
                "--file",
                "live.engram",
                "--fact",
                "Port 47192",
                "--prompt",
                "The port is",
                "--response",
                " 47192.",
            ])
            .unwrap();
            assert!(matches!(
                eng_lrn.command,
                Some(Command::Engram(EngramCommand::Learn(_)))
            ));
            let eng_slp = Cli::try_parse_from([
                "cherrin",
                "engram",
                "sleep",
                "live.engram",
                "-o",
                "clean.engram",
                "--min-norm",
                "0.5",
                "--max-norm",
                "30.0",
            ])
            .unwrap();
            assert!(matches!(
                eng_slp.command,
                Some(Command::Engram(EngramCommand::Sleep(_)))
            ));
            let srv_lrn = Cli::try_parse_from(["cherrin", "serve", "--engram-learn", "live.engram"]).unwrap();
            assert!(matches!(
                srv_lrn.command,
                Some(Command::Serve(args)) if args.engram_learn == Some(PathBuf::from("live.engram"))
            ));
        }
    }
}
