//! Runs requests one at a time, reusing what earlier ones already read.
use std::{
    cell::RefCell,
    collections::{HashMap, VecDeque},
    path::Path,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc::Sender,
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};

use super::{
    loops::Watch,
    status::{self, Status, rate},
    store::{Kind, Store},
};
use crate::{
    chat::{END, END_OF_REPLY, Prompt, TEXT, THINKING},
    guess::{self, CpuDrafter},
    model::pieces,
    pick::{self, Candidate, LEAST_WEIGHT},
    suffix_mem::SuffixDrafter,
    vision::Picture,
};

/// Prompt tokens read between checks that the client is still there.
const BATCH: usize = 128;
/// Saving or loading a session isn't worth it for fewer tokens than this.
const WORTH_SAVING: usize = 1024;
/// Recent turn checkpoints kept alongside `shared` so folding a repeated tool-call loop
/// (up to `LONGEST_CYCLE * (REPEATS - 1)` rounds) rewinds in memory instead of re-reading from `shared`.
const RECENT_TURNS: usize = crate::chat::LONGEST_CYCLE * (crate::chat::REPEATS - 1);

/// A model's state, which grows as it reads.
pub trait Session {
    type Checkpoint;
    fn context(&self) -> usize;
    /// About how many tokens it keeps in view, if it forgets the oldest ones. Then a text can be longer than the context.
    fn forgets(&self) -> Option<usize> {
        None
    }
    /// Never forget the first tokens. Returns false, and changes nothing, if it's too late for that.
    fn pin(&mut self, _tokens: usize) -> bool {
        true
    }
    /// Returns logits for what follows the last token, if asked for.
    fn forward(&mut self, tokens: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>>;
    /// Read up to [`guess::MOST`] + 1 tokens at once, and return those that may follow each, see [`pick::near`].
    fn forward_near(&mut self, tokens: &[u32], margin: f32) -> Result<Vec<Vec<Candidate>>>;
    /// Get ready to read a picture whose first token will be at a position.
    fn show(&mut self, at: usize, picture: &Picture) -> Result<()>;
    /// Guess what follows the next token, see [`guess::next`]. `None` without a draft model.
    fn draft(&mut self, _next: u32, _most: usize, _sure: f32) -> Result<Option<Vec<u32>>> {
        Ok(None)
    }
    /// Forget the last tokens, but not the first one, of the latest `forward_near`.
    fn undo(&mut self, count: usize);
    fn checkpoint(&self) -> Self::Checkpoint;
    /// Whether nothing that's needed there was overwritten.
    fn can_rewind(&self, _to: &Self::Checkpoint) -> bool {
        true
    }
    fn rewind(&mut self, to: &Self::Checkpoint);
    fn restart(&mut self);
    /// Whether nothing had been forgotten there.
    fn can_save(&self, _at: &Self::Checkpoint) -> bool {
        true
    }
    /// Save the session as it was at a checkpoint.
    fn save(&self, at: &Self::Checkpoint, path: &Path) -> Result<()>;
    /// Fails if a saved session can't be loaded, for example because of its format.
    fn check(&self, path: &Path) -> Result<()>;
    /// Replace everything with a saved session.
    fn load(&mut self, path: &Path) -> Result<()>;
}

/// Fails if the system messages and tools leave too little of what's kept in view for the conversation itself.
pub fn check_shared(shared: usize, forgets: Option<usize>) -> Result<()> {
    let most = forgets.map_or(usize::MAX, pieces::most_pinned);
    ensure!(
        shared <= most,
        "the system messages and tools have {shared} tokens, but only {most} fit with this --forget. A larger one allows more."
    );
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    /// 0 always takes the most likely token.
    pub temperature: f32,
    /// Only sample from the most likely tokens that add up to this probability.
    pub top_p: f32,
    /// Subtracted from the score of any token already generated in this reply.
    pub presence_penalty: f32,
    /// Subtracted once per prior occurrence in this reply.
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl Sampling {
    fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }

    /// How far below the raw top score a token can sit and still matter after penalties for up to `max_count` prior
    /// occurrences.
    fn margin(&self, max_count: u32) -> f32 {
        let base = pick::margin(self.temperature);
        if max_count == 0 || !self.has_penalties() {
            return base;
        }
        let first = self.presence_penalty + self.frequency_penalty;
        let most = self.presence_penalty + self.frequency_penalty * max_count as f32;
        let hi = 0.0f32.max(first).max(most);
        let lo = 0.0f32.min(first).min(most);
        base + (hi - lo) + 1e-3
    }
}

pub struct Job {
    pub prompt: Prompt,
    /// Most tokens to generate.
    pub limit: usize,
    pub sampling: Sampling,
    /// The job stops when the other end is dropped.
    pub steps: Sender<Step>,
}

#[derive(Debug, PartialEq)]
pub enum Step {
    /// Reading the prompt, of which this many tokens were already known.
    Reading {
        cached: usize,
    },
    Token(u32),
    /// The reply is complete, or reached the limit.
    Done {
        complete: bool,
    },
    Failed(String),
}

pub struct Worker<S: Session> {
    session: S,
    /// Everything the session has read.
    tokens: Vec<u32>,
    /// By position: after the tools and system messages, and just before the end of the latest prompt.
    checkpoints: Vec<(usize, S::Checkpoint)>,
    /// Shared by all slots.
    store: Option<Rc<RefCell<Store>>>,
    /// Where another slot needs a snapshot of the prompt that's being read.
    asked: Option<usize>,
    /// Whether thinking-loop detection and deterministic first-alarm wrap-up are enabled.
    loop_guard: bool,
    /// Optional inline sandboxed Lua 5.4 coprocessor (`--lua`).
    lua: Option<crate::lua_vm::LuaRuntime>,
    /// Private per-slot HashMem suffix drafter indexing past prompts, tool results, and replies.
    session_drafter: SuffixDrafter,
    /// How many tokens of `self.tokens` have already been ingested into `session_drafter`.
    ingested: usize,
    /// Whether per-slot live session drafting is enabled.
    session_draft_enabled: bool,
    /// Optional shared read-only CPU drafter (`--corpus-draft <FILE|DIR>` or custom [`CpuDrafter`]).
    corpus_drafter: Option<Arc<dyn CpuDrafter>>,
}

/// How far a job is.
#[derive(Default)]
pub enum Progress {
    #[default]
    New,
    Reading {
        cached: usize,
        /// Pictures that were shown to the model or are known.
        pictures: usize,
    },
    Writing(Box<Writing>),
}

/// How often each token has been generated in a reply, kept only when penalties are active.
#[derive(Default)]
struct Counts {
    by_token: HashMap<u32, u32>,
    max: u32,
}

impl Counts {
    fn record(&mut self, token: u32, track: bool) {
        if track {
            let count = self.by_token.entry(token).or_insert(0);
            *count += 1;
            self.max = self.max.max(*count);
        }
    }
}

/// Lock-free speculative-guessing counters shared between the worker loop and `/health`.
#[derive(Default)]
pub struct GuessMetrics {
    pub tried: AtomicU64,
    pub accepted: AtomicU64,
    pub steps: AtomicU64,
}

impl GuessMetrics {
    fn record(&self, tried: usize, accepted: usize, steps: usize) {
        self.tried.fetch_add(tried as u64, Ordering::Relaxed);
        self.accepted.fetch_add(accepted as u64, Ordering::Relaxed);
        self.steps.fetch_add(steps as u64, Ordering::Relaxed);
    }
}

pub struct Writing {
    random: Random,
    left: usize,
    /// What may follow the first token that wasn't checked yet, and each guess.
    near: Vec<Vec<Candidate>>,
    guesses: Vec<u32>,
    watch: Watch,
    wrapped_up: bool,
    /// Tokens sent so far.
    written: usize,
    guesses_tried: usize,
    guesses_accepted: usize,
    steps: usize,
    counts: Counts,
    lua: Option<crate::lua_vm::LuaInterceptor>,
}

impl<S: Session> Worker<S> {
    pub fn new(session: S, store: Option<Rc<RefCell<Store>>>) -> Self {
        Self {
            session,
            tokens: Vec::new(),
            checkpoints: Vec::new(),
            store,
            asked: None,
            loop_guard: true,
            lua: None,
            session_drafter: SuffixDrafter::new(1_000_000),
            ingested: 0,
            session_draft_enabled: true,
            corpus_drafter: None,
        }
    }

    pub fn with_loop_guard(mut self, enabled: bool) -> Self {
        self.loop_guard = enabled;
        self
    }

    pub fn with_lua(mut self, lua: Option<crate::lua_vm::LuaRuntime>) -> Self {
        self.lua = lua;
        self
    }

    pub fn with_session_draft(mut self, enabled: bool) -> Self {
        self.session_draft_enabled = enabled;
        self
    }

    pub fn with_corpus_drafter(mut self, corpus: Option<Arc<dyn CpuDrafter>>) -> Self {
        self.corpus_drafter = corpus;
        self
    }

    fn ingest_session(&mut self) {
        if !self.session_draft_enabled {
            return;
        }
        if self.tokens.len() > self.ingested {
            self.session_drafter.ingest(&self.tokens[self.ingested..]);
            self.ingested = self.tokens.len();
        }
    }

    pub fn run(&mut self, job: &Job) {
        let mut progress = Progress::New;
        while !self.advance(job, &mut progress) {}
    }

    /// Do a small part of a job: read a batch of its prompt, or write a few tokens. Returns whether that was the last.
    fn advance(&mut self, job: &Job, progress: &mut Progress) -> bool {
        self.try_advance(job, progress).unwrap_or_else(|error| {
            // The session may have stopped halfway.
            self.restart();
            let _ = job.steps.send(Step::Failed(format!("{error:#}")));
            true
        })
    }

    /// Save the conversation in case it continues later. Does nothing if that was already done.
    pub fn keep(&mut self) {
        if let Some(&(at, _)) = self.checkpoints.last() {
            self.save(self.checkpoints.len() - 1, at, Kind::Conversation);
        }
    }

    fn save(&mut self, checkpoint: usize, at: usize, kind: Kind) {
        let Some(store) = &self.store else { return };
        let mut store = store.borrow_mut();
        let tokens = &self.tokens[..at];
        if at < WORTH_SAVING || store.has(tokens) {
            return;
        }
        let checkpoint = &self.checkpoints[checkpoint].1;
        if !self.session.can_save(checkpoint) {
            return;
        }
        // The reply matters more than this.
        if let Err(error) = store.add(kind, tokens, |path| self.session.save(checkpoint, path)) {
            status::line(&format!("[not saved: {error:#}]"));
        }
    }

    /// Switch to a saved session if it knows much more of the prompt than what's in memory.
    fn load(&mut self, known: &[u32], in_memory: usize) -> bool {
        let known = self.loadable(known);
        let (path, tokens) = loop {
            let Some(store) = &self.store else { return false };
            let Some((path, tokens)) = store.borrow().find(known) else {
                return false;
            };
            if tokens.len() < in_memory + WORTH_SAVING {
                return false;
            }
            // Before giving up what's in memory. There may be a shorter one that works.
            let Err(error) = self.session.check(&path) else {
                break (path, tokens);
            };
            status::line(&format!("[not loaded: {error:#}]"));
            store.borrow_mut().forget(&tokens);
        };
        self.keep();
        // Keeping that may have deleted this one to make room.
        let loaded = self.session.load(&path);
        let Some(store) = &self.store else { return false };
        if let Err(error) = loaded {
            status::line(&format!("[not loaded: {error:#}]"));
            store.borrow_mut().forget(&tokens);
            self.restart();
            return true;
        }
        store.borrow_mut().touch(&tokens);
        self.checkpoints = vec![(tokens.len(), self.session.checkpoint())];
        self.tokens = tokens;
        true
    }

    /// A longer session, saved without forgetting, would differ from reading the same here.
    fn loadable<'a>(&self, known: &'a [u32]) -> &'a [u32] {
        &known[..known.len().min(self.session.forgets().unwrap_or(usize::MAX))]
    }

    fn restart(&mut self) {
        self.session.restart();
        self.tokens.clear();
        self.checkpoints.clear();
        self.ingested = 0;
    }

    fn read(&mut self, tokens: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        let logits = self.session.forward(tokens, want_logits)?;
        self.tokens.extend(tokens);
        Ok(logits)
    }

    /// How many tokens of a prompt can be kept from what's in memory, and how many are the same.
    fn in_memory(&self, prompt: &[u32]) -> (usize, usize) {
        // The last token has to be read again to get its logits.
        let known = &prompt[..prompt.len().saturating_sub(1)];
        let same = self.tokens.iter().zip(known).take_while(|(a, b)| a == b).count();
        if same == self.tokens.len() {
            return (same, same);
        }
        let usable = |c: &&(usize, S::Checkpoint)| c.0 <= same && self.session.can_rewind(&c.1);
        (self.checkpoints.iter().rev().find(usable).map_or(0, |c| c.0), same)
    }

    /// Save what another slot could use for a prompt, if that's worth it.
    fn share(&mut self, prompt: &[u32], in_other: usize) {
        let (_, same) = self.in_memory(prompt);
        let Some(i) = self.checkpoints.iter().rposition(|c| c.0 <= same) else {
            return;
        };
        let at = self.checkpoints[i].0;
        if at >= in_other + WORTH_SAVING {
            let last = i + 1 == self.checkpoints.len();
            self.save(i, at, if last { Kind::Conversation } else { Kind::Shared });
        }
    }

    /// Most tokens of a prompt that needn't be read, counting those on disk. `None` without a disk cache.
    fn known(&self, prompt: &[u32]) -> Option<usize> {
        let saved = self
            .store
            .as_ref()?
            .borrow()
            .find(self.loadable(&prompt[..prompt.len().saturating_sub(1)]));
        Some(self.in_memory(prompt).0.max(saved.map_or(0, |s| s.1.len())))
    }

    /// Where to take a snapshot for another prompt that starts like the one being read, if it's not too late.
    fn snapshot_for(&self, reading: &Prompt, other: &[u32]) -> Option<usize> {
        let (prompt, at) = (&reading.tokens, self.tokens.len());
        // Both have to read their last token again to get its logits.
        let ends = [prompt, other].map(|p| p.len().saturating_sub(1));
        let same = prompt[..ends[0]].iter().zip(&other[..ends[1]]);
        let same = same.take_while(|(a, b)| a == b).count();
        // What's longer can't be saved.
        let same = same.min(self.session.forgets().unwrap_or(usize::MAX));
        // One is taken after the shared start anyway.
        let near = at < reading.shared && (reading.shared..reading.shared + WORTH_SAVING).contains(&same);
        let stop = if near { reading.shared } else { same };
        (at < stop).then_some(stop)
    }

    /// Go back to where the prompt still matches, and return how many of its tokens are known.
    fn reuse(&mut self, prompt: &[u32]) -> usize {
        let (in_memory, same) = self.in_memory(prompt);
        let known = &prompt[..prompt.len() - 1];
        if self.load(known, in_memory) {
            return self.tokens.len();
        }
        if same < self.tokens.len() {
            if self.checkpoints.last().is_some_and(|&(at, _)| at > same) {
                // Another conversation is taking over.
                self.keep();
            }
            self.checkpoints
                .retain(|(at, checkpoint)| *at <= same && self.session.can_rewind(checkpoint));
            if let Some((at, checkpoint)) = self.checkpoints.last() {
                self.session.rewind(checkpoint);
                self.tokens.truncate(*at);
                self.ingested = self.ingested.min(self.tokens.len());
            } else {
                self.restart();
            }
        }
        self.tokens.len()
    }

    fn try_advance(&mut self, job: &Job, progress: &mut Progress) -> Result<bool> {
        let prompt = &job.prompt.tokens;
        if let Progress::New = progress {
            ensure!(!prompt.is_empty(), "empty prompt");
            let forgets = self.session.forgets();
            ensure!(
                forgets.is_some() || prompt.len() <= self.session.context(),
                "the prompt is too long"
            );
            let shared = job.prompt.shared;
            check_shared(shared, forgets)?;
            let mut cached = self.reuse(prompt);
            if !self.session.pin(shared) {
                // Something else was forgotten than if this prompt had come first.
                self.restart();
                cached = 0;
                ensure!(self.session.pin(shared), "nothing is forgotten at the start");
            }
            if let Some(times) = job.prompt.repeated {
                status::line(&format!(
                    "[the same tool calls {times} times in a row: shown once, with a note]"
                ));
            }
            *progress = Progress::Reading { cached, pictures: 0 };
        }
        let logits = match progress {
            Progress::Reading { cached, pictures } => {
                if job.steps.send(Step::Reading { cached: *cached }).is_err() {
                    return Ok(true);
                }
                self.read_some(job, pictures)?
            }
            Progress::Writing(writing) => return self.write_some(job, writing),
            Progress::New => unreachable!("it was replaced above"),
        };
        if self.tokens.len() < prompt.len() {
            return Ok(false);
        }
        self.ingest_session();
        let margin = job.sampling.margin(0);
        // Even when it forgets, a reply has to end some time.
        let context = self.session.context();
        let room = self
            .session
            .forgets()
            .map_or(context - prompt.len().min(context), |_| context);
        *progress = Progress::Writing(Box::new(Writing {
            random: Random(job.sampling.seed),
            left: job.limit.min(room),
            near: vec![pick::near(&logits.context("no logits")?, margin)],
            guesses: Vec::new(),
            watch: Watch::default(),
            wrapped_up: false,
            written: 0,
            guesses_tried: 0,
            guesses_accepted: 0,
            steps: 0,
            counts: Counts::default(),
            lua: self.lua.as_ref().map(crate::lua_vm::LuaRuntime::interceptor),
        }));
        Ok(false)
    }

    /// Read a batch of the prompt. Returns logits after the last one.
    fn read_some(&mut self, job: &Job, pictures: &mut usize) -> Result<Option<Vec<f32>>> {
        let prompt = &job.prompt.tokens;
        let at = self.tokens.len();
        let mut end = prompt.len().min(at + BATCH);
        // Stop where snapshots are taken. The last token is left out of the second one, because
        // asking for the same reply again needs its logits. So is what later prompts won't have.
        let turn = job.prompt.turn.min(prompt.len() - 1);
        for stop in [job.prompt.shared, self.asked.unwrap_or(0), turn] {
            if at < stop {
                end = end.min(stop);
            }
        }
        // Encoding pictures takes a while, so only do it for those that aren't known yet.
        while let Some((first, picture)) = job.prompt.pictures.get(*pictures).filter(|p| p.0 < end) {
            if first + picture.tokens() > at {
                self.session.show(*first, picture)?;
            }
            *pictures += 1;
        }
        let logits = self.read(&prompt[at..end], end == prompt.len())?;
        if end == job.prompt.shared || end == turn {
            // Drop checkpoints invalidated by forgetting, then keep `shared` plus a small ring of
            // recent turn checkpoints so short rewinds (e.g. `chat::circles` eliding a tool loop)
            // stay in memory instead of falling all the way back to `shared`.
            self.checkpoints
                .retain(|(_, checkpoint)| self.session.can_rewind(checkpoint));
            if !self.checkpoints.iter().any(|&(at, _)| at == end) {
                if end != job.prompt.shared {
                    // Evict before taking the new checkpoint so GPU-backed copies reuse the freed budget.
                    while self
                        .checkpoints
                        .iter()
                        .filter(|&&(at, _)| at != job.prompt.shared)
                        .count()
                        >= RECENT_TURNS
                    {
                        if let Some(oldest) = self.checkpoints.iter().position(|&(at, _)| at != job.prompt.shared) {
                            self.checkpoints.remove(oldest);
                        }
                    }
                }
                self.checkpoints.push((end, self.session.checkpoint()));
            }
            let idx = self
                .checkpoints
                .iter()
                .rposition(|&(at, _)| at == end)
                .expect("checkpoint at end was just ensured");
            if end == job.prompt.shared {
                self.save(idx, end, Kind::Shared);
            } else if self.asked == Some(end) {
                self.save(idx, end, Kind::Conversation);
            }
        } else if self.asked == Some(end) {
            // Only for the other slot, so it isn't kept in memory.
            self.checkpoints.push((end, self.session.checkpoint()));
            self.save(self.checkpoints.len() - 1, end, Kind::Shared);
            self.checkpoints.pop();
        }
        Ok(logits)
    }

    /// Write the next token, and guesses that were right. Returns whether the reply has ended.
    fn write_some(&mut self, job: &Job, w: &mut Writing) -> Result<bool> {
        if w.left > 0 {
            let track = job.sampling.has_penalties();
            let mut emitted = 0usize;
            let mut last = None;
            let mut stuck = false;
            let mut inject: Option<Vec<u32>> = None;
            let mut done = None;
            for (i, near) in w.near.iter().enumerate() {
                let token = sample(near, &job.sampling, &w.counts.by_token, w.random.next());
                emitted += 1;
                if token == END_OF_REPLY {
                    done = Some(true);
                    break;
                }
                w.counts.record(token, track);
                if job.steps.send(Step::Token(token)).is_err() {
                    done = Some(false);
                    break;
                }
                w.written += 1;
                last = Some(token);
                if let Some(lua) = &mut w.lua
                    && let Some(result_tokens) = lua.push(token)?
                    && w.left - emitted > result_tokens.len() + 1
                {
                    inject = Some(result_tokens);
                    break;
                }
                let alarm = self.loop_guard && w.watch.add(token, THINKING, END);
                // Act at the first eligible thinking alarm so speculative batching cannot alter what is emitted or
                // wrapped: roll back any accepted guesses past the alarm token and keep the alarm token unread.
                if alarm && w.left - emitted > job.prompt.wrap_up.len() + 1 {
                    stuck = true;
                    break;
                }
                if w.guesses.get(i) != Some(&token) {
                    break;
                }
            }
            let undo = w.guesses.len() + 1 - emitted;
            w.steps += 1;
            w.guesses_tried += w.guesses.len();
            w.guesses_accepted += emitted.saturating_sub(1);
            if undo > 0 {
                self.session.undo(undo);
                self.tokens.truncate(self.tokens.len() - undo);
                self.ingested = self.ingested.min(self.tokens.len());
            }
            if let Some(complete) = done {
                self.ingest_session();
                if complete {
                    let _ = job.steps.send(Step::Done { complete: true });
                }
                return Ok(true);
            }
            w.left -= emitted;
            if w.left > 0 {
                // The last one hasn't been read yet.
                self.tokens.extend(last);
                return self.read_on(job, w, stuck, inject);
            }
        }
        self.ingest_session();
        let _ = job.steps.send(Step::Done { complete: false });
        Ok(true)
    }

    /// Read the token that was just written, and guesses. Returns whether the reply has ended.
    fn read_on(&mut self, job: &Job, w: &mut Writing, stuck: bool, inject: Option<Vec<u32>>) -> Result<bool> {
        let track = job.sampling.has_penalties();
        if let Some(injected) = inject {
            for &token in &injected {
                w.watch.add(token, THINKING, END);
                w.counts.record(token, track);
                if job.steps.send(Step::Token(token)).is_err() {
                    self.tokens.pop();
                    return Ok(true);
                }
                w.written += 1;
            }
            w.left -= injected.len();
            let unread = self.tokens.len() - 1;
            self.tokens.extend(injected);
            w.guesses.clear();
            let margin = job.sampling.margin(w.counts.max);
            let logits = self.session.forward(&self.tokens[unread..], true)?;
            w.near = vec![pick::near(&logits.context("no logits")?, margin)];
            return Ok(false);
        }
        if stuck && w.left > job.prompt.wrap_up.len() + 1 {
            status::line("[ended thinking that went round in circles]");
            let mut end = job.prompt.wrap_up.clone();
            // With tools, it may choose to think again. Once is enough.
            if w.wrapped_up && end.last() != Some(&TEXT) {
                end.push(TEXT);
            }
            w.wrapped_up = true;
            for &token in &end {
                w.watch.add(token, THINKING, END);
                w.counts.record(token, track);
                if job.steps.send(Step::Token(token)).is_err() {
                    // The latest token wasn't read.
                    self.tokens.pop();
                    return Ok(true);
                }
                w.written += 1;
            }
            w.left -= end.len();
            let unread = self.tokens.len() - 1;
            self.tokens.extend(end);
            w.guesses.clear();
            let margin = job.sampling.margin(w.counts.max);
            let logits = self.session.forward(&self.tokens[unread..], true)?;
            w.near = vec![pick::near(&logits.context("no logits")?, margin)];
            return Ok(false);
        }
        let mut corpora: [&dyn CpuDrafter; 2] = [&self.session_drafter, &self.session_drafter];
        let mut n_corpora = 0;
        if self.session_draft_enabled && !self.session_drafter.is_empty() {
            corpora[n_corpora] = &self.session_drafter;
            n_corpora += 1;
        }
        if let Some(base) = self.corpus_drafter.as_deref() {
            corpora[n_corpora] = base;
            n_corpora += 1;
        }
        w.guesses = guess::next_with_corpus(&self.tokens, w.left - 1, &corpora[..n_corpora], |next, most, sure| {
            self.session.draft(next, most, sure)
        })?;
        self.tokens.extend(&w.guesses);
        let unread = self.tokens.len() - w.guesses.len() - 1;
        let margin = job.sampling.margin(w.counts.max.saturating_add(w.guesses.len() as u32));
        w.near = self.session.forward_near(&self.tokens[unread..], margin)?;
        Ok(false)
    }
}

/// A job in a slot.
struct Active {
    job: Job,
    progress: Progress,
    start: Instant,
    /// Time it had the model for, or would have had if it had started with the others.
    spent: Duration,
    stats: Stats,
}

/// What a job did, for the line that's printed when it ends. Only sizes and times, never content.
#[derive(Default)]
struct Stats {
    /// Prompt tokens that were already known.
    cached: usize,
    written: usize,
    guesses_tried: usize,
    guesses_accepted: usize,
    steps: usize,
    /// Time with the model for the prompt, and for the reply.
    reading: Duration,
    writing: Duration,
}

impl Stats {
    /// Such as "[900 prompt tokens, 100 of them new, read in 1.0 s (100 per s); 50 reply tokens in 2.0 s (25 per s);
    /// done in 3.1 s]", after the slot's number if given. Rates count the time a job had the model, which is less than
    /// the whole time if others had turns.
    fn line(&self, slot: Option<usize>, prompt: usize, whole: Duration) -> String {
        let slot = slot.map_or(String::new(), |slot| format!("slot {slot}: "));
        let took = |tokens: usize, time: Duration| format!("in {:.1} s{}", time.as_secs_f64(), rate(tokens, time));
        let new = prompt.saturating_sub(self.cached);
        let mut line = format!(
            "[{slot}{prompt} prompt tokens, {new} of them new, read {}",
            took(new, self.reading)
        );
        if self.written > 0 {
            line += &format!("; {} reply tokens {}", self.written, took(self.written, self.writing));
            if self.guesses_tried > 0 {
                let pct = 100.0 * self.guesses_accepted as f64 / self.guesses_tried as f64;
                let per_step = if self.steps > 0 {
                    self.written as f64 / self.steps as f64
                } else {
                    0.0
                };
                line += &format!(
                    ", guesses {}/{} ({pct:.0}%, {per_step:.2} tok/step)",
                    self.guesses_accepted, self.guesses_tried
                );
            }
        }
        line + &format!("; done in {:.1} s]", whole.as_secs_f64())
    }
}

/// Several conversations in memory that take turns, so that a short request needn't wait for a long one.
pub struct Slots<S: Session> {
    slots: Vec<(Worker<S>, Option<Active>)>,
    waiting: VecDeque<Job>,
    status: Status,
    guesses: Option<Arc<GuessMetrics>>,
}

impl<S: Session> Slots<S> {
    pub fn new(workers: Vec<Worker<S>>) -> Self {
        Self {
            slots: workers.into_iter().map(|worker| (worker, None)).collect(),
            waiting: VecDeque::new(),
            status: Status::new(),
            guesses: None,
        }
    }

    pub fn with_guesses(mut self, guesses: Arc<GuessMetrics>) -> Self {
        self.guesses = Some(guesses);
        self
    }

    pub fn add(&mut self, job: Job) {
        self.waiting.push_back(job);
        self.start_waiting();
    }

    pub fn is_idle(&self) -> bool {
        self.slots.iter().all(|slot| slot.1.is_none())
    }

    /// Save all conversations in case they continue later.
    pub fn keep(&mut self) {
        self.slots.iter_mut().for_each(|slot| slot.0.keep());
    }

    /// Clear cached KV states on all idle slots (used after a live Engram update).
    pub fn invalidate(&mut self) {
        for (worker, active) in &mut self.slots {
            if active.is_none() {
                worker.tokens.clear();
                worker.checkpoints.clear();
                worker.ingested = 0;
                worker.session.restart();
            }
        }
    }

    fn start_waiting(&mut self) {
        while !self.waiting.is_empty() {
            let prompt = &self.waiting[0].prompt.tokens;
            // Keep as much as possible, and give up as little as possible.
            let gain = |worker: &Worker<S>| {
                let kept = worker.in_memory(prompt).0;
                2 * kept as i64 - worker.tokens.len() as i64
            };
            let free = (0..self.slots.len()).filter(|&i| self.slots[i].1.is_none());
            let Some(best) = free.max_by_key(|&i| (gain(&self.slots[i].0), std::cmp::Reverse(i))) else {
                return;
            };
            let kept = self.slots[best].0.in_memory(prompt).0;
            for (worker, active) in &mut self.slots {
                if active.is_some() {
                    worker.share(prompt, kept);
                }
            }
            let running = self.slots.iter().filter_map(|slot| slot.1.as_ref());
            let spent = running.map(|active| active.spent).min().unwrap_or_default();
            self.slots[best].1 = self.waiting.pop_front().map(|job| Active {
                job,
                progress: Progress::New,
                start: Instant::now(),
                spent,
                stats: Stats::default(),
            });
        }
    }

    /// The slot that's reading most of what a job that hasn't started needs too, and where that ends.
    fn worth_waiting_for(&self, i: usize) -> Option<(usize, usize)> {
        let (worker, Some(active)) = &self.slots[i] else {
            return None;
        };
        let Progress::New = active.progress else { return None };
        let prompt = &active.job.prompt.tokens;
        let reading = self.slots.iter().enumerate().filter_map(|(n, (other, active))| {
            let active = active.as_ref()?;
            let Progress::Reading { .. } = active.progress else {
                return None;
            };
            Some((n, other.snapshot_for(&active.job.prompt, prompt)?))
        });
        let best = reading.max_by_key(|&(_, stop)| stop)?;
        (best.1 >= worker.known(prompt)? + WORTH_SAVING).then_some(best)
    }

    /// Continue the job that had the model for the shortest time. Those that start like a prompt that's being read wait
    /// for that part, and then load it. They only wait for jobs that are running, so some job always can.
    pub fn advance(&mut self) {
        let waits: Vec<_> = (0..self.slots.len()).map(|i| self.worth_waiting_for(i)).collect();
        self.slots.iter_mut().for_each(|slot| slot.0.asked = None);
        for (i, wait) in waits.iter().enumerate() {
            let Some((other, stop)) = *wait else { continue };
            let asked = &mut self.slots[other].0.asked;
            *asked = Some(asked.map_or(stop, |at| at.min(stop)));
            // Waiting doesn't earn it more turns later.
            let spent = self.slots[other].1.as_ref().map_or(Duration::ZERO, |a| a.spent);
            if let Some(active) = &mut self.slots[i].1 {
                active.spent = active.spent.max(spent);
            }
        }
        // Only worth saying if there are several.
        let several = self.slots.len() > 1;
        let ready = (1..)
            .zip(&mut self.slots)
            .zip(&waits)
            .filter(|((_, slot), wait)| slot.1.is_some() && wait.is_none());
        let next = ready.min_by_key(|((_, slot), _)| slot.1.as_ref().map(|active| active.spent));
        let Some(((number, (worker, slot)), _)) = next else {
            return;
        };
        let number = several.then_some(number);
        let Some(active) = slot else { return };
        let writing = matches!(active.progress, Progress::Writing(_));
        let clock = Instant::now();
        let ended = worker.advance(&active.job, &mut active.progress);
        let took = clock.elapsed();
        active.spent += took;
        let stats = &mut active.stats;
        *(if writing {
            &mut stats.writing
        } else {
            &mut stats.reading
        }) += took;
        match &active.progress {
            Progress::Reading { cached, .. } => stats.cached = *cached,
            Progress::Writing(writing) => {
                stats.written = writing.written;
                stats.guesses_tried = writing.guesses_tried;
                stats.guesses_accepted = writing.guesses_accepted;
                stats.steps = writing.steps;
            }
            Progress::New => {}
        }
        if ended {
            if let Some(guesses) = &self.guesses {
                guesses.record(stats.guesses_tried, stats.guesses_accepted, stats.steps);
            }
            status::line(&stats.line(number, active.job.prompt.tokens.len(), active.start.elapsed()));
            *slot = None;
            self.start_waiting();
        }
        if self.status.is_due()
            && let Some(progress) = self.progress()
        {
            self.status.show(&progress);
        }
    }

    /// What the requests in progress are doing, such as "[reading 256 of 1673 prompt tokens (118 per s)]". With several
    /// slots, each is named. Nothing if there are none.
    fn progress(&self) -> Option<String> {
        let describe = |(worker, active): &(Worker<S>, Option<Active>)| {
            let (active, stats) = (active.as_ref()?, &active.as_ref()?.stats);
            Some(match &active.progress {
                Progress::Writing(writing) => {
                    let (written, s) = (writing.written, if writing.written == 1 { "" } else { "s" });
                    format!("writing, {written} token{s} so far{}", rate(written, stats.writing))
                }
                _ => {
                    // What was known didn't have to be read.
                    let (prompt, at) = (active.job.prompt.tokens.len(), worker.tokens.len());
                    let speed = rate(at.saturating_sub(stats.cached), stats.reading);
                    format!("reading {} of {prompt} prompt tokens{speed}", at.min(prompt))
                }
            })
        };
        let jobs = (1..)
            .zip(&self.slots)
            .filter_map(|(n, slot)| Some((n, describe(slot)?)));
        let jobs: Vec<(usize, String)> = jobs.collect();
        let waiting = match self.waiting.len() {
            0 => String::new(),
            waiting => format!("; {waiting} waiting"),
        };
        match &jobs[..] {
            [] => None,
            [(_, only)] if self.slots.len() == 1 => Some(format!("[{only}{waiting}]")),
            jobs => {
                let jobs: Vec<String> = jobs.iter().map(|(n, job)| format!("slot {n}: {job}")).collect();
                Some(format!("[{}{waiting}]", jobs.join(" | ")))
            }
        }
    }
}

/// SplitMix64.
struct Random(u64);

impl Random {
    /// From 0 up to 1.
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Pick a token, using a random number from 0 up to 1.
fn sample(near: &[Candidate], sampling: &Sampling, counts: &HashMap<u32, u32>, random: f64) -> u32 {
    let penalized;
    let near = if sampling.has_penalties() && !counts.is_empty() {
        penalized = near
            .iter()
            .map(|&(token, score)| {
                let count = counts.get(&token).copied().unwrap_or(0);
                if count == 0 {
                    (token, score)
                } else {
                    (
                        token,
                        score - sampling.presence_penalty - sampling.frequency_penalty * count as f32,
                    )
                }
            })
            .collect::<Vec<_>>();
        &penalized[..]
    } else {
        near
    };
    let (best, top) = pick::best(near);
    if sampling.temperature <= 0.0 {
        return best;
    }
    let weight = |x: f32| f64::from((x - top) / sampling.temperature).exp();
    let mut choices: Vec<(u32, f64)> = near.iter().map(|&(token, x)| (token, weight(x))).collect();
    choices.retain(|c| c.1 > LEAST_WEIGHT);
    choices.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = choices.iter().map(|c| c.1).sum();
    let mut kept = 0.0;
    let enough = choices.iter().position(|c| {
        kept += c.1;
        kept >= total * f64::from(sampling.top_p)
    });
    choices.truncate(enough.map_or(choices.len(), |i| i + 1));
    let mut left = random * choices.iter().map(|c| c.1).sum::<f64>();
    for &(token, weight) in &choices {
        left -= weight;
        if left < 0.0 {
            return token;
        }
    }
    best
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::{Arc, mpsc::channel};

    use super::*;
    use crate::model::pieces::{PIECE, Pieces};

    /// Predicts from everything it has read, and counts the tokens.
    #[derive(Default)]
    pub(crate) struct Fake {
        pub seen: Vec<u32>,
        pub read: usize,
        /// Calls of `forward_near`, and what the last one can undo.
        pub batches: usize,
        pub undoable: usize,
        /// What to reply. If empty, tokens depend on `seen`.
        pub script: Vec<u32>,
        /// Where pictures were shown.
        pub shown: Vec<usize>,
        /// Length of the prompt, once it's all read.
        pub prompt: Option<usize>,
        /// Forgets like a real one, in a context of 6,144 tokens.
        pub pieces: Option<Pieces>,
    }

    const FORGET: usize = 4096;

    impl Fake {
        fn forgetful() -> Self {
            Self {
                pieces: Some(Pieces::new(6144, Some(FORGET)).unwrap()),
                ..Self::default()
            }
        }

        /// What it predicts from: everything that's in view.
        fn view(&self) -> Vec<u32> {
            let Some(pieces) = &self.pieces else {
                return self.seen.clone();
            };
            let list = pieces.lists(self.seen.len() - 1, 1).concat();
            let mut starts: Vec<usize> = list.iter().map(|p| p[0] as usize).collect();
            starts.sort();
            let piece = |start: usize| &self.seen[start..self.seen.len().min(start + PIECE)];
            starts.into_iter().flat_map(piece).copied().collect()
        }

        fn went_back_to_nothing(&mut self) {
            self.pieces = self.pieces.as_ref().map(Pieces::emptied);
        }

        fn went_back(&mut self) {
            if let Some(pieces) = &mut self.pieces {
                pieces.back_to(self.seen.len()).unwrap();
            }
        }
    }

    impl Session for Fake {
        type Checkpoint = Vec<u32>;
        fn context(&self) -> usize {
            if self.pieces.is_some() { 6144 } else { 10_000 }
        }
        fn forgets(&self) -> Option<usize> {
            self.pieces.as_ref().map(|_| FORGET)
        }
        fn pin(&mut self, tokens: usize) -> bool {
            let at = self.seen.len();
            self.pieces.as_mut().is_none_or(|p| p.pin(tokens, at))
        }
        fn can_rewind(&self, to: &Vec<u32>) -> bool {
            self.pieces.as_ref().is_none_or(|p| p.can_go_back_to(to.len()))
        }
        fn can_save(&self, at: &Vec<u32>) -> bool {
            self.pieces.as_ref().is_none_or(|p| p.is_whole(at.len()))
        }
        fn forward(&mut self, tokens: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
            if let Some(pieces) = &mut self.pieces {
                let new = self.seen.len()..self.seen.len() + tokens.len();
                for start in new.filter(|p| p.is_multiple_of(PIECE)) {
                    pieces.start(start)?;
                }
            }
            self.seen.extend(tokens);
            self.read += tokens.len();
            if !want_logits {
                self.prompt = None;
                return Ok(None);
            }
            let prompt = *self.prompt.get_or_insert(self.seen.len());
            let next = if self.script.is_empty() {
                self.view()
                    .iter()
                    .fold(7u32, |h, t| h.wrapping_mul(31).wrapping_add(*t))
                    % 1000
            } else {
                self.script
                    .get(self.seen.len() - prompt)
                    .copied()
                    .unwrap_or(END_OF_REPLY)
            };
            // So sure that sampling picks it too.
            let mut logits = vec![0.0; 200_058];
            logits[next as usize] = 100.0;
            Ok(Some(logits))
        }
        fn forward_near(&mut self, tokens: &[u32], margin: f32) -> Result<Vec<Vec<Candidate>>> {
            assert!(tokens.len() <= guess::MOST + 1);
            self.batches += 1;
            self.undoable = tokens.len() - 1;
            let mut out = Vec::new();
            for token in tokens {
                out.extend(self.forward(&[*token], true)?.map(|l| pick::near(&l, margin)));
            }
            Ok(out)
        }
        fn show(&mut self, at: usize, _: &Picture) -> Result<()> {
            // Before any of it is read, unless some was known.
            self.shown.push(at);
            Ok(())
        }
        fn undo(&mut self, count: usize) {
            assert!(count <= self.undoable);
            self.undoable -= count;
            self.seen.truncate(self.seen.len() - count);
            self.went_back();
        }
        fn checkpoint(&self) -> Vec<u32> {
            self.seen.clone()
        }
        fn rewind(&mut self, to: &Vec<u32>) {
            assert!(self.seen.starts_with(to), "went back to another text");
            self.seen.clone_from(to);
            self.went_back();
            self.prompt = None;
        }
        fn restart(&mut self) {
            self.seen.clear();
            self.went_back_to_nothing();
            self.prompt = None;
        }
        fn save(&self, at: &Vec<u32>, path: &Path) -> Result<()> {
            Ok(std::fs::write(path, serde_json::to_string(at)?)?)
        }
        fn check(&self, path: &Path) -> Result<()> {
            serde_json::from_str::<Vec<u32>>(&std::fs::read_to_string(path)?)?;
            Ok(())
        }
        fn load(&mut self, path: &Path) -> Result<()> {
            self.prompt = None;
            self.seen = serde_json::from_str(&std::fs::read_to_string(path)?)?;
            self.went_back_to_nothing();
            if let Some(pieces) = &mut self.pieces {
                (0..self.seen.len())
                    .step_by(PIECE)
                    .try_for_each(|start| pieces.start(start))?;
            }
            Ok(())
        }
    }

    const GREEDY: Sampling = Sampling {
        temperature: 0.0,
        top_p: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: 0,
    };

    /// Replies with text that was there before come sooner, but are the same.
    #[test]
    fn guesses_only_save_time() {
        let text: Vec<u32> = (100..160).collect();
        // Repeats the start, leaves it, comes back, and repeats something from the reply itself.
        let script = [
            &text[..30],
            &[7, 8, 9],
            &text[10..50],
            &[1, 2, 3, 4, 5],
            &text[50..],
            &[7, 8, 9],
            &text[10..20],
        ]
        .concat();
        for limit in [1, 2, 20, 31, 32, 60, 500] {
            for script in [&script, &script[..40].to_vec()] {
                let fake = Fake {
                    script: script.clone(),
                    ..Fake::default()
                };
                let mut worker = Worker::new(fake, None);
                let (steps, received) = channel();
                let prompt = Prompt {
                    tokens: text.clone(),
                    shared: 0,
                    turn: usize::MAX,
                    repeated: None,
                    begun: 0,
                    pictures: Vec::new(),
                    wrap_up: Vec::new(),
                };
                worker.run(&Job {
                    prompt,
                    limit,
                    sampling: GREEDY,
                    steps,
                });
                assert_eq!(worker.tokens, worker.session.seen);
                let steps: Vec<Step> = received.iter().filter(|s| !matches!(s, Step::Reading { .. })).collect();
                let mut want: Vec<Step> = script.iter().take(limit).map(|&t| Step::Token(t)).collect();
                want.push(Step::Done {
                    complete: limit > script.len(),
                });
                assert_eq!(steps, want, "limit {limit}");
                // Everything but the last token was read, and nothing after it.
                assert_eq!(worker.tokens[text.len()..], script[..limit.min(script.len() + 1) - 1]);
                if limit == 500 {
                    assert!(
                        worker.session.batches < script.len() * 2 / 3,
                        "{} batches",
                        worker.session.batches
                    );
                }
            }
        }
    }

    /// Returns the reply, and how many tokens were known and read.
    fn run(worker: &mut Worker<Fake>, tokens: &[u32], shared: usize) -> (Vec<u32>, usize, usize) {
        let (steps, received) = channel();
        let before = worker.session.read;
        let prompt = Prompt {
            tokens: tokens.to_vec(),
            shared,
            turn: usize::MAX,
            repeated: None,
            begun: 0,
            pictures: Vec::new(),
            wrap_up: Vec::new(),
        };
        worker.run(&Job {
            prompt,
            limit: 5,
            sampling: GREEDY,
            steps,
        });
        assert_eq!(worker.tokens, worker.session.seen);
        let (mut reply, mut known) = (Vec::new(), 0);
        for step in received {
            match step {
                Step::Token(t) => reply.push(t),
                Step::Reading { cached } => known = cached,
                Step::Done { complete } => assert!(!complete),
                Step::Failed(e) => panic!("{e}"),
            }
        }
        (reply, known, worker.session.read - before)
    }

    #[test]
    fn reuses_what_it_can_and_nothing_else() {
        let mut worker = Worker::new(Fake::default(), None);
        let first: Vec<u32> = (0..200).collect();
        let (reply, known, read) = run(&mut worker, &first, 100);
        assert_eq!((reply.len(), known, read), (5, 0, 204));
        // The whole reply comes back: only its last token and the new text are read.
        let next = [&first[..], &reply, &[1, 2, 3]].concat();
        assert_eq!(run(&mut worker, &next, 100).1, 204);
        // The reply comes back changed, for example without its thinking.
        let second = [&next[..], &[500, 501]].concat();
        let (want, known, _) = run(&mut worker, &second, 100);
        assert_eq!(known, next.len() - 1);
        // Another conversation with the same system prompt.
        let other = [&first[..100], &[900; 50]].concat();
        assert_eq!(run(&mut worker, &other, 100).1, 100);
        // Nothing in common.
        assert_eq!(run(&mut worker, &[5; 80], 10).1, 0);
        // However it got there, the reply is the same.
        assert_eq!(run(&mut Worker::new(Fake::default(), None), &second, 100).0, want);
        // The same prompt again: everything but the last token is known.
        let again = run(&mut worker, &[5; 80], 10);
        assert_eq!(again.1, 79);
        assert_eq!(again.0, run(&mut Worker::new(Fake::default(), None), &[5; 80], 10).0);
    }

    #[test]
    fn conversations_come_back_from_disk() {
        let folder = crate::server::store::tests::Folder::new("worker");
        let open = || Worker::new(Fake::default(), Some(store(&folder.0)));
        let mut worker = open();
        let system: Vec<u32> = (0..2000).collect();
        let chat = |id: u32| [&system[..], &[id; 1500]].concat();
        run(&mut worker, &chat(7), 2000);
        // A second conversation only shares the system prompt, which is still in memory.
        assert_eq!(run(&mut worker, &chat(8), 2000).1, 2000);
        // The first one was saved up to just before the end of its prompt.
        let more = [&chat(7)[..], &[1, 2, 3]].concat();
        let (reply, known, _) = run(&mut worker, &more, 2000);
        assert_eq!(known, 3499);
        assert_eq!(reply, run(&mut Worker::new(Fake::default(), None), &more, 2000).0);
        // Something unrelated, then a restart.
        run(&mut worker, &[5; 80], 10);
        let mut worker = open();
        assert_eq!(run(&mut worker, &[&more[..], &[4]].concat(), 2000).1, more.len() - 1);
        assert_eq!(run(&mut worker, &chat(9), 2000).1, 2000);
        // A damaged file only costs time.
        worker.keep();
        for file in std::fs::read_dir(&folder.0).unwrap() {
            let path = file.unwrap().path();
            if path.extension().is_some_and(|e| e == "session") {
                std::fs::write(path, "oops").unwrap();
            }
        }
        let mut worker = open();
        let (reply, known, _) = run(&mut worker, &more, 2000);
        assert_eq!(known, 0);
        assert_eq!(reply, run(&mut Worker::new(Fake::default(), None), &more, 2000).0);
    }

    /// With forgetting, a conversation can outgrow the context. However its requests reuse what's in memory or on disk,
    /// each reply is what it would be from reading everything again.
    #[test]
    fn forgetting_never_depends_on_earlier_requests() {
        let folder = crate::server::store::tests::Folder::new("forgetful");
        for with_store in [false, true] {
            let store = with_store.then(|| store(&folder.0));
            let mut worker = Worker::new(Fake::forgetful(), store);
            let fresh = |tokens: &[u32], shared| run(&mut Worker::new(Fake::forgetful(), None), tokens, shared).0;
            let system: Vec<u32> = (0..1500).collect();
            let mut chat = system.clone();
            for turn in 0..12u32 {
                chat.extend((0..900).map(|i| i * 7 + turn));
                let (reply, known, _) = run(&mut worker, &chat, 1500);
                assert_eq!(reply, fresh(&chat, 1500), "turn {turn}");
                assert!(turn == 0 || known >= chat.len() - 910, "turn {turn} knew {known}");
                // Sent back changed, as without its thinking.
                chat.extend(&reply[2..]);
            }
            assert!(chat.len() > 10_000);
            // The latest turns again, but different: too far back, so only the system prompt is known.
            let edited = [&chat[..6000], &[5; 300]].concat();
            let (reply, known, _) = run(&mut worker, &edited, 1500);
            assert_eq!((reply, known), (fresh(&edited, 1500), 1500));
            // Another conversation with the same system prompt.
            let other = [&system[..], &[9; 700]].concat();
            let (reply, known, _) = run(&mut worker, &other, 1500);
            assert_eq!((reply, known), (fresh(&other, 1500), 1500));
            // More of the start is to be kept than before, which is too late when it's gone.
            let longer = [&other[..], &[4; 4000]].concat();
            run(&mut worker, &longer, 1500);
            let longer = [&longer[..], &[3; 10]].concat();
            let (reply, known, _) = run(&mut worker, &longer, 2000);
            assert_eq!((reply, known), (fresh(&longer, 2000), 0));
        }
        // What was saved without forgetting is only used as far as nothing would have been forgotten.
        let chat: Vec<u32> = (0..5000).collect();
        let shared_store = store(&folder.0);
        let mut whole = Worker::new(Fake::default(), Some(shared_store.clone()));
        run(&mut whole, &chat, 3000);
        whole.keep();
        let mut worker = Worker::new(Fake::forgetful(), Some(shared_store));
        let (reply, known, _) = run(&mut worker, &chat, 1000);
        assert_eq!(known, 3000);
        assert_eq!(reply, run(&mut Worker::new(Fake::forgetful(), None), &chat, 1000).0);
    }

    #[test]
    fn too_long_system_prompts_are_refused_when_forgetting() {
        assert!(check_shared(1_000_000, None).is_ok());
        assert!(check_shared(2048, Some(FORGET)).is_ok());
        let error = check_shared(2049, Some(FORGET)).unwrap_err().to_string();
        assert!(error.contains("2049 tokens, but only 2048"), "{error}");
    }

    /// Such as one saved with another format.
    #[test]
    fn an_unusable_file_doesnt_hide_others() {
        let folder = crate::server::store::tests::Folder::new("unusable");
        let open = || Worker::new(Fake::default(), Some(store(&folder.0)));
        let system: Vec<u32> = (0..2000).collect();
        let chat = [&system[..], &[7; 1500]].concat();
        let mut worker = open();
        run(&mut worker, &chat, 2000);
        worker.keep();
        let (path, tokens) = worker.store.as_ref().unwrap().borrow().find(&chat).unwrap();
        assert_eq!(tokens.len(), 3499);
        std::fs::write(path, "oops").unwrap();
        // From disk, then from memory.
        let mut worker = open();
        assert_eq!(run(&mut worker, &chat, 2000).1, 2000);
        let mut worker = open();
        run(&mut worker, &[&system[..], &[8; 10]].concat(), 2000);
        assert_eq!(run(&mut worker, &chat, 2000).1, 2000);
    }

    fn store(path: &Path) -> Rc<RefCell<Store>> {
        Rc::new(RefCell::new(Store::open(path, 1 << 20).unwrap()))
    }

    fn slots(count: usize, store: Option<&Rc<RefCell<Store>>>) -> Slots<Fake> {
        Slots::new(
            (0..count)
                .map(|_| Worker::new(Fake::default(), store.cloned()))
                .collect(),
        )
    }

    fn add(slots: &mut Slots<Fake>, tokens: &[u32], shared: usize, limit: usize) -> std::sync::mpsc::Receiver<Step> {
        let (steps, received) = channel();
        slots.add(Job {
            prompt: Prompt {
                tokens: tokens.to_vec(),
                shared,
                turn: usize::MAX,
                repeated: None,
                begun: 0,
                pictures: Vec::new(),
                wrap_up: Vec::new(),
            },
            limit,
            sampling: GREEDY,
            steps,
        });
        received
    }

    /// The reply, and how many tokens of the prompt were known. Panics if it hasn't ended.
    fn ended(received: &std::sync::mpsc::Receiver<Step>) -> (Vec<u32>, usize) {
        let (mut reply, mut known, mut last) = (Vec::new(), 0, None);
        for step in received.try_iter() {
            match step {
                Step::Token(token) => reply.push(token),
                Step::Reading { cached } => known = cached,
                other => last = Some(other),
            }
        }
        assert_eq!(last, Some(Step::Done { complete: false }));
        (reply, known)
    }

    /// The same as each on its own, but a short reply is finished long before a longer one that began earlier.
    #[test]
    fn slots_take_turns() {
        let jobs = [(vec![1; 300], 300), (vec![2; 200], 20), (vec![3; 10], 5)];
        let alone = jobs.clone().map(|(tokens, limit)| {
            let mut slots = slots(1, None);
            let received = add(&mut slots, &tokens, 0, limit);
            while !slots.is_idle() {
                slots.advance();
            }
            ended(&received).0
        });
        for (count, short_first) in [(1, false), (2, true), (3, true)] {
            let mut slots = slots(count, None);
            let long = add(&mut slots, &jobs[0].0, 0, jobs[0].1);
            (0..10).for_each(|_| slots.advance());
            let others = [1, 2].map(|i| add(&mut slots, &jobs[i].0, 0, jobs[i].1));
            let runs = |slots: &Slots<Fake>, limit| {
                let active = slots.slots.iter().filter_map(|slot| slot.1.as_ref());
                active
                    .map(|a| &a.job)
                    .chain(&slots.waiting)
                    .any(|job| job.limit == limit)
            };
            while runs(&slots, jobs[1].1) {
                slots.advance();
            }
            assert_eq!(runs(&slots, jobs[0].1), short_first, "{count} slots");
            while !slots.is_idle() {
                slots.advance();
            }
            assert_eq!(ended(&long).0, alone[0]);
            assert_eq!(others.map(|o| ended(&o).0), [alone[1].clone(), alone[2].clone()]);
        }
    }

    #[test]
    fn conversations_stay_in_their_slots() {
        let mut slots = slots(2, None);
        let mut ask = |tokens: &[u32]| {
            let received = add(&mut slots, tokens, 0, 5);
            while !slots.is_idle() {
                slots.advance();
            }
            let (reply, known) = ended(&received);
            ([tokens, &reply[..], &[9, 9, 9]].concat(), known)
        };
        let (mut long, _) = ask(&[1; 3000]);
        let (mut short, _) = ask(&[2; 500]);
        for _ in 0..3 {
            let (more, known) = ask(&long);
            assert!(known >= long.len() - 10);
            long = more;
            let (more, known) = ask(&short);
            assert!(known >= short.len() - 10);
            short = more;
        }
        // Something new replaces the one that's quicker to read again.
        assert_eq!(ask(&[3; 100]).1, 0);
        assert!(ask(&long).1 >= long.len() - 10);
        assert_eq!(ask(&short).1, 0);
    }

    /// What another slot knows comes from there, by way of the disk, even while it's busy.
    #[test]
    fn slots_share_the_start_of_prompts() {
        let folder = crate::server::store::tests::Folder::new("slots");
        let system: Vec<u32> = (0..2000).collect();
        let chat = |id: u32| [&system[..], &[id; 1500]].concat();
        for with_store in [true, false] {
            let store = store(&folder.0);
            let mut slots = slots(2, with_store.then_some(&store));
            let first = add(&mut slots, &chat(7), 0, 100);
            // Nothing marks the system prompt here, so only the whole prompt was kept.
            while slots.slots[0].0.tokens.len() <= 3500 {
                slots.advance();
            }
            let more = [&chat(7)[..], &[1, 2, 3]].concat();
            let second = add(&mut slots, &more, 0, 5);
            assert!(slots.slots.iter().all(|slot| slot.1.is_some()));
            while !slots.is_idle() {
                slots.advance();
            }
            let (reply, known) = ended(&second);
            assert_eq!(known, if with_store { 3499 } else { 0 });
            assert_eq!(reply, run(&mut Worker::new(Fake::default(), None), &more, 0).0[..5]);
            assert_eq!(ended(&first).0.len(), 100);
        }
    }

    /// Requests that arrive together read what they share only once.
    #[test]
    fn prompts_that_start_alike_wait_for_each_other() {
        let system: Vec<u32> = (0..3000).collect();
        // The second and third share more with each other than with the first.
        let chat = |id: u32| [&system[..], &[id.min(8); 1500], &[id; 300]].concat();
        let prompts = [chat(7), chat(8), chat(9), chat(8), vec![5; 200]];
        // The system prompt's length isn't always known, and a mark can be far from where prompts part.
        for (shared, first_leaves) in [(0, false), (2990, false), (1100, false), (0, true)] {
            let folder = crate::server::store::tests::Folder::new("alike");
            let store = store(&folder.0);
            let mut slots = slots(5, Some(&store));
            let mut received: Vec<_> = prompts
                .iter()
                .map(|p| Some(add(&mut slots, p, shared.min(p.len()), 5)))
                .collect();
            if first_leaves {
                (0..5).for_each(|_| slots.advance());
                received[0] = None;
            }
            while !slots.is_idle() {
                slots.advance();
            }
            for (prompt, received) in prompts.iter().zip(&received) {
                let Some(received) = received else { continue };
                assert_eq!(
                    ended(received).0,
                    run(&mut Worker::new(Fake::default(), None), prompt, 0).0[..5]
                );
            }
            let read: usize = slots.slots.iter().map(|slot| slot.0.session.read).sum();
            let once = 3000 + 1800 + 1800 + 300 + 200;
            assert!(read < once + 1000, "read {read} instead of about {once}");
        }
    }

    #[test]
    fn endless_thinking_is_ended() {
        let end = vec![7, 8, END, 9, TEXT];
        // A 50-token verbatim cycle is caught early by exact-cycle detection (~160 tokens),
        // a 120-token cycle is caught once the 768-token novelty window fills, and non-thinking never wraps.
        for (period, thinks, expected) in [
            (50u32, true, Some(150..200)),
            (120u32, true, Some(700..1000)),
            (50u32, false, None),
        ] {
            let mut script = vec![if thinks { THINKING } else { TEXT }];
            script.extend((0..900u32).map(|i| 100 + i % period));
            let fake = Fake {
                script: script.clone(),
                ..Fake::default()
            };
            let mut worker = Worker::new(fake, None);
            let (steps, received) = channel();
            worker.run(&Job {
                prompt: Prompt {
                    tokens: vec![1, 2, 3],
                    shared: 0,
                    turn: usize::MAX,
                    repeated: None,
                    begun: 0,
                    pictures: Vec::new(),
                    wrap_up: end.clone(),
                },
                limit: 5000,
                sampling: GREEDY,
                steps,
            });
            let token = |step| if let Step::Token(t) = step { Some(t) } else { None };
            let reply: Vec<u32> = received.into_iter().filter_map(token).collect();
            // The model was told everything, and went on after it.
            assert_eq!(worker.session.seen[3..], reply);
            let at = reply.windows(end.len()).position(|w| w == end);
            assert_eq!(at.is_some(), expected.is_some());
            if let (Some(at), Some(range)) = (at, expected) {
                assert!(range.contains(&at), "period {period}: after {at} tokens");
                assert_eq!(reply[at + end.len()..], script[at + end.len()..]);
            } else {
                assert_eq!(reply, script);
            }
        }
    }

    /// Acting at the first eligible thinking alarm makes speculative decoding bit-identical to single-token decoding
    /// across D=0..=15 accepted tokens past the alarm, partial rejections, trailing END/EOS, and sampled penalties.
    #[test]
    fn thinking_alarm_rolls_back_speculative_batch_deterministically() {
        struct DraftScript {
            prompt_len: usize,
            /// Next token predicted after `seen.len() - prompt_len` generated tokens, plus post-wrap suffix.
            pre_wrap: Vec<u32>,
            wrap_up: Vec<u32>,
            post_wrap: Vec<u32>,
            seen: Vec<u32>,
            draft_len: usize,
            /// If set, corrupt guess at this index so the batch also exercises partial rejection.
            corrupt_at: Option<usize>,
        }

        impl DraftScript {
            fn next_token(&self) -> u32 {
                let reply = &self.seen[self.prompt_len..];
                if let Some(pos) = reply.windows(self.wrap_up.len()).position(|w| w == self.wrap_up) {
                    let after = reply.len() - (pos + self.wrap_up.len());
                    *self.post_wrap.get(after).unwrap_or(&END_OF_REPLY)
                } else {
                    *self.pre_wrap.get(reply.len()).unwrap_or(&END_OF_REPLY)
                }
            }
        }

        impl Session for DraftScript {
            type Checkpoint = Vec<u32>;
            fn context(&self) -> usize {
                4096
            }
            fn forward(&mut self, tokens: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
                self.seen.extend(tokens);
                if !want_logits {
                    return Ok(None);
                }
                let best = self.next_token();
                let mut logits = vec![-30.0f32; best as usize + 2];
                logits[best as usize] = 10.0;
                Ok(Some(logits))
            }
            fn forward_near(&mut self, tokens: &[u32], margin: f32) -> Result<Vec<Vec<Candidate>>> {
                let mut out = Vec::new();
                for &t in tokens {
                    out.push(pick::near(&self.forward(&[t], true)?.unwrap(), margin));
                }
                Ok(out)
            }
            fn show(&mut self, _: usize, _: &Picture) -> Result<()> {
                Ok(())
            }
            fn draft(&mut self, next: u32, most: usize, _: f32) -> Result<Option<Vec<u32>>> {
                if self.draft_len == 0 {
                    return Ok(None);
                }
                let mut sim = self.seen.clone();
                sim.push(next);
                let mut guesses = Vec::new();
                for idx in 0..self.draft_len.min(most) {
                    let reply = &sim[self.prompt_len..];
                    let tok = if let Some(pos) = reply.windows(self.wrap_up.len()).position(|w| w == self.wrap_up) {
                        let after = reply.len() - (pos + self.wrap_up.len());
                        *self.post_wrap.get(after).unwrap_or(&END_OF_REPLY)
                    } else {
                        *self.pre_wrap.get(reply.len()).unwrap_or(&END_OF_REPLY)
                    };
                    if tok == END_OF_REPLY {
                        break;
                    }
                    let tok = if self.corrupt_at == Some(idx) { tok + 999 } else { tok };
                    guesses.push(tok);
                    sim.push(tok);
                }
                Ok(Some(guesses))
            }
            fn undo(&mut self, count: usize) {
                self.seen.truncate(self.seen.len() - count);
            }
            fn checkpoint(&self) -> Vec<u32> {
                self.seen.clone()
            }
            fn rewind(&mut self, to: &Vec<u32>) {
                self.seen.clone_from(to);
            }
            fn restart(&mut self) {
                self.seen.clear();
            }
            fn save(&self, _: &Vec<u32>, _: &Path) -> Result<()> {
                Ok(())
            }
            fn check(&self, _: &Path) -> Result<()> {
                Ok(())
            }
            fn load(&mut self, _: &Path) -> Result<()> {
                Ok(())
            }
        }

        let wrap_up = vec![7, 8, END, 9, TEXT];
        let post_wrap = vec![500, 501, 502, END_OF_REPLY];
        let prompt_tokens = vec![1, 2, 3];

        // 128 identical tokens in thinking trigger exact_cycle right on thinking token #128 (index 128 in pre_wrap).
        // Put different tails right after the alarm: normal continuation, immediate END, and immediate END_OF_REPLY.
        for tail in [
            vec![42; 20],
            [vec![END, TEXT, 600], vec![601; 17]].concat(),
            vec![END_OF_REPLY],
        ] {
            let mut pre_wrap = vec![THINKING];
            pre_wrap.extend(std::iter::repeat_n(42u32, 128));
            pre_wrap.extend(&tail);

            let run_case = |draft_len: usize, corrupt_at: Option<usize>, loop_guard: bool, limit: usize| {
                let mut worker = Worker::new(
                    DraftScript {
                        prompt_len: prompt_tokens.len(),
                        pre_wrap: pre_wrap.clone(),
                        wrap_up: wrap_up.clone(),
                        post_wrap: post_wrap.clone(),
                        seen: Vec::new(),
                        draft_len,
                        corrupt_at,
                    },
                    None,
                )
                .with_loop_guard(loop_guard);
                let (steps, received) = channel();
                worker.run(&Job {
                    prompt: Prompt {
                        tokens: prompt_tokens.clone(),
                        shared: 0,
                        turn: usize::MAX,
                        repeated: None,
                        begun: 0,
                        pictures: Vec::new(),
                        wrap_up: wrap_up.clone(),
                    },
                    limit,
                    sampling: GREEDY,
                    steps,
                });
                let steps: Vec<Step> = received.into_iter().collect();
                (steps, worker.session.seen, worker.tokens)
            };

            let (ref_steps, ref_seen, ref_tokens) = run_case(0, None, true, 500);
            // Alarm must fire at thinking token #128 -> wrap_up starts at reply index 129, followed by post_wrap.
            let ref_reply: Vec<u32> = ref_steps
                .iter()
                .filter_map(|s| if let Step::Token(t) = *s { Some(t) } else { None })
                .collect();
            assert_eq!(&ref_reply[129..129 + wrap_up.len()], &wrap_up[..]);
            assert_eq!(&ref_reply[129 + wrap_up.len()..], &[500, 501, 502]);
            assert_eq!(ref_steps.last(), Some(&Step::Done { complete: true }));

            // Sweep speculative draft sizes 1..=15 (covering D=0..=15 accepted tokens past the alarm) and partial rejection.
            for draft_len in 1..=15 {
                let (got_steps, got_seen, got_tokens) = run_case(draft_len, None, true, 500);
                assert_eq!(got_steps, ref_steps, "draft_len={draft_len} diverged on steps");
                assert_eq!(got_seen, ref_seen, "draft_len={draft_len} diverged on session.seen");
                assert_eq!(
                    got_tokens, ref_tokens,
                    "draft_len={draft_len} diverged on worker.tokens"
                );
            }
            for corrupt_at in [0usize, 2, 5] {
                let (got_steps, got_seen, got_tokens) = run_case(8, Some(corrupt_at), true, 500);
                assert_eq!(got_steps, ref_steps, "corrupt_at={corrupt_at} diverged");
                assert_eq!(got_seen, ref_seen);
                assert_eq!(got_tokens, ref_tokens);
            }

            // Boundary check: remaining budget == wrap_up.len() + 1 must NOT wrap; wrap_up.len() + 2 MUST wrap.
            let alarm_emitted = 129usize;
            for (extra, should_wrap) in [(1usize, false), (2usize, true)] {
                let limit = alarm_emitted + wrap_up.len() + extra;
                let (s0, seen0, tok0) = run_case(0, None, true, limit);
                let (s8, seen8, tok8) = run_case(8, None, true, limit);
                assert_eq!(s8, s0, "boundary extra={extra} draft mismatch");
                assert_eq!(seen8, seen0);
                assert_eq!(tok8, tok0);
                let reply: Vec<u32> = s0
                    .iter()
                    .filter_map(|s| if let Step::Token(t) = *s { Some(t) } else { None })
                    .collect();
                assert_eq!(
                    reply.windows(wrap_up.len()).any(|w| w == wrap_up),
                    should_wrap,
                    "extra={extra} should_wrap={should_wrap}"
                );
            }

            // --no-loop-guard toggle disables wrapping completely.
            let (off_steps, _, _) = run_case(8, None, false, 500);
            let off_reply: Vec<u32> = off_steps
                .iter()
                .filter_map(|s| if let Step::Token(t) = *s { Some(t) } else { None })
                .collect();
            assert!(!off_reply.windows(wrap_up.len()).any(|w| w == wrap_up));
        }
    }

    /// Pictures are only encoded when some of their tokens are new, and never mistaken for each other.
    #[test]
    fn shows_only_new_pictures() {
        let picture = |shade: u8| Arc::new(Picture::new(400, 400, vec![shade; 480_000]).unwrap());
        let (first, second) = (picture(1), picture(2));
        let prompt = |pictures: &[&Arc<Picture>]| {
            let mut out = Prompt {
                tokens: vec![1; 50],
                shared: 10,
                turn: usize::MAX,
                repeated: None,
                begun: 0,
                pictures: Vec::new(),
                wrap_up: Vec::new(),
            };
            for picture in pictures {
                out.pictures.push((out.tokens.len(), Arc::clone(picture)));
                out.tokens.extend(picture.token_ids());
                out.tokens.extend([2; 20]);
            }
            out
        };
        let mut worker = Worker::new(Fake::default(), None);
        let mut shown = |pictures: &[&Arc<Picture>]| {
            let (steps, received) = channel();
            worker.run(&Job {
                prompt: prompt(pictures),
                limit: 1,
                sampling: GREEDY,
                steps,
            });
            assert!(!received.iter().any(|s| matches!(s, Step::Failed(_))));
            std::mem::take(&mut worker.session.shown)
        };
        assert_eq!(shown(&[&first]), [50]);
        // The first is known, and then so are both.
        assert_eq!(shown(&[&first, &second]), [170]);
        assert!(shown(&[&first, &second]).is_empty());
        assert_eq!(shown(&[&second]), [50]);
    }

    /// What's only in one prompt mustn't cost more later than those tokens.
    #[test]
    fn a_note_isnt_needed_later() {
        let mut worker = Worker::new(Fake::default(), None);
        let turn: Vec<u32> = (0..900).collect();
        let (steps, _received) = channel();
        worker.run(&Job {
            prompt: Prompt {
                tokens: [&turn[..], &[7; 30]].concat(),
                shared: 100,
                turn: 900,
                repeated: Some(3),
                begun: 0,
                pictures: Vec::new(),
                wrap_up: Vec::new(),
            },
            limit: 5,
            sampling: GREEDY,
            steps,
        });
        assert_eq!(run(&mut worker, &[&turn[..], &[8; 50]].concat(), 100).1, 900);
    }

    /// Folding a multi-round tool loop (up to `LONGEST_CYCLE * (REPEATS - 1)` rounds, including
    /// a follow-up repeat after the first note) rewinds to the pre-loop turn checkpoint instead of `shared`.
    #[test]
    fn folded_tool_loop_rewinds_to_turn_checkpoint() {
        let mut worker = Worker::new(Fake::default(), None);
        let shared = 100;
        let run_prompt = |worker: &mut Worker<Fake>, tokens: Vec<u32>, turn: usize, repeated: Option<usize>| {
            let (steps, received) = channel();
            worker.run(&Job {
                prompt: Prompt {
                    tokens,
                    shared,
                    turn,
                    repeated,
                    begun: 0,
                    pictures: Vec::new(),
                    wrap_up: Vec::new(),
                },
                limit: 5,
                sampling: GREEDY,
                steps,
            });
            let mut reply = Vec::new();
            let mut known = 0;
            for step in received {
                match step {
                    Step::Token(t) => reply.push(t),
                    Step::Reading { cached } => known = cached,
                    Step::Done { .. } => {}
                    Step::Failed(e) => panic!("{e}"),
                }
            }
            (reply, known)
        };

        // Grow a conversation well past `shared` so the checkpoint ring rolls over cleanly.
        let mut base: Vec<u32> = (0..1000).collect();
        for step in 0..3 {
            base.extend(std::iter::repeat_n(2000 + step, 100));
            let len = base.len();
            run_prompt(&mut worker, base.clone(), len, None);
            assert!(worker.checkpoints.len() <= 1 + RECENT_TURNS);
        }
        // End of copy #1 of a worst-case `LONGEST_CYCLE`-round tool loop (checkpoint at `base.len() - 1`).
        let pre_loop_len = base.len();
        let pre_loop_cp = pre_loop_len - 1;

        // Copies #2 and #3 add `RECENT_TURNS - 1` more prompts before the folded prompt arrives.
        let mut looped = base.clone();
        for step in 0..(RECENT_TURNS - 1) {
            looped.extend(std::iter::repeat_n(3000 + step as u32, 100));
            let len = looped.len();
            run_prompt(&mut worker, looped.clone(), len, None);
            assert!(worker.checkpoints.len() <= 1 + RECENT_TURNS);
        }

        // Repeat #3: `chat::circles` elides copies #2 and #3 back to `base`, adding a `way_out` note.
        let note3 = [&base[..], &[77; 30]].concat();
        let (reply3, known3) = run_prompt(&mut worker, note3.clone(), pre_loop_len, Some(3));
        assert_eq!(known3, pre_loop_cp, "should rewind to pre-loop turn, not shared");
        assert_eq!(reply3, run(&mut Worker::new(Fake::default(), None), &note3, shared).0);

        // Model repeats one more cycle before repeat #4 folds back to `base` again.
        let extra = [&base[..], &[88; 100]].concat();
        let extra_len = extra.len();
        let (_, known_extra) = run_prompt(&mut worker, extra, extra_len, None);
        assert_eq!(known_extra, pre_loop_len);

        let note4 = [&base[..], &[78; 30]].concat();
        let (reply4, known4) = run_prompt(&mut worker, note4.clone(), pre_loop_len, Some(4));
        assert_eq!(
            known4, pre_loop_len,
            "repeat #4 must still hit the pre-loop turn checkpoint"
        );
        assert_eq!(reply4, run(&mut Worker::new(Fake::default(), None), &note4, shared).0);
    }

    #[test]
    fn stops_when_the_client_leaves() {
        let mut worker = Worker::new(Fake::default(), None);
        let (steps, received) = channel();
        drop(received);
        let prompt = Prompt {
            tokens: vec![1; 500],
            shared: 0,
            turn: usize::MAX,
            repeated: None,
            begun: 0,
            pictures: Vec::new(),
            wrap_up: Vec::new(),
        };
        worker.run(&Job {
            prompt,
            limit: 5,
            sampling: GREEDY,
            steps,
        });
        assert_eq!(worker.session.read, 0);
    }

    #[test]
    fn sampling_follows_the_probabilities() {
        let near = [(0, 1.0f32.ln()), (1, 6.0f32.ln()), (2, 3.0f32.ln())];
        let empty = HashMap::new();
        let count = |temperature, top_p| {
            let (mut random, mut counts) = (Random(1), [0; 3]);
            for _ in 0..10_000 {
                counts[sample(
                    &near,
                    &Sampling {
                        temperature,
                        top_p,
                        presence_penalty: 0.0,
                        frequency_penalty: 0.0,
                        seed: 0,
                    },
                    &empty,
                    random.next(),
                ) as usize] += 1;
            }
            counts
        };
        let [a, b, c] = count(1.0, 1.0);
        assert!((900..1100).contains(&a) && (5800..6200).contains(&b) && (2800..3200).contains(&c));
        assert_eq!(count(1.0, 0.8)[0], 0);
        assert_eq!(count(1.0, 0.5), [0, 10_000, 0]);
        assert_eq!(count(0.0, 1.0), [0, 10_000, 0]);
    }

    #[test]
    fn penalties_adjust_scores_and_survive_guesses() {
        let near = [(0, 10.0), (1, 9.5), (2, 8.8)];
        let counts = HashMap::from([(0, 2), (1, 1)]);
        // Presence subtracts once regardless of count: 0 -> 9.0, 1 -> 8.5, 2 -> 8.8.
        let pres = Sampling {
            presence_penalty: 1.0,
            ..GREEDY
        };
        assert_eq!(sample(&near, &pres, &counts, 0.0), 0);
        let strong_pres = Sampling {
            presence_penalty: 1.5,
            ..GREEDY
        };
        assert_eq!(sample(&near, &strong_pres, &counts, 0.0), 2);
        // Frequency scales with count: 0 -> 8.0, 1 -> 8.5, 2 -> 8.8.
        let freq = Sampling {
            frequency_penalty: 1.0,
            ..GREEDY
        };
        assert_eq!(sample(&near, &freq, &counts, 0.0), 2);
        // Negative penalty boosts seen tokens.
        let boost = Sampling {
            presence_penalty: -2.0,
            ..GREEDY
        };
        assert_eq!(sample(&[(0, 8.5), (1, 10.0)], &boost, &HashMap::from([(0, 1)]), 0.0), 0);

        // Speculative decoding with penalties must match one-token-at-a-time decoding.
        struct Close {
            seen: Vec<u32>,
            allow_draft: bool,
        }
        impl Session for Close {
            type Checkpoint = Vec<u32>;
            fn context(&self) -> usize {
                1000
            }
            fn forward(&mut self, tokens: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
                self.seen.extend(tokens);
                if !want_logits {
                    return Ok(None);
                }
                // Narrow spread over tokens 10..18 so penalties repeatedly change the winner.
                let last = *self.seen.last().unwrap_or(&0);
                let mut logits = vec![-20.0; 32];
                for i in 0..8u32 {
                    logits[10 + i as usize] = 5.0 - (((i + last) % 8) as f32) * 0.25;
                }
                Ok(Some(logits))
            }
            fn forward_near(&mut self, tokens: &[u32], margin: f32) -> Result<Vec<Vec<Candidate>>> {
                let mut out = Vec::new();
                for &t in tokens {
                    out.push(pick::near(&self.forward(&[t], true)?.unwrap(), margin));
                }
                Ok(out)
            }
            fn show(&mut self, _: usize, _: &Picture) -> Result<()> {
                Ok(())
            }
            fn draft(&mut self, next: u32, most: usize, _: f32) -> Result<Option<Vec<u32>>> {
                Ok(self.allow_draft.then(|| vec![10 + (next % 8); most.min(4)]))
            }
            fn undo(&mut self, count: usize) {
                self.seen.truncate(self.seen.len() - count);
            }
            fn checkpoint(&self) -> Vec<u32> {
                self.seen.clone()
            }
            fn rewind(&mut self, to: &Vec<u32>) {
                self.seen.clone_from(to);
            }
            fn restart(&mut self) {
                self.seen.clear();
            }
            fn save(&self, _: &Vec<u32>, _: &Path) -> Result<()> {
                Ok(())
            }
            fn check(&self, _: &Path) -> Result<()> {
                Ok(())
            }
            fn load(&mut self, _: &Path) -> Result<()> {
                Ok(())
            }
        }

        let prompt_tokens: Vec<u32> = [10, 11, 12, 13, 14, 15, 10, 11, 12, 13, 14, 15].to_vec();
        for sampling in [
            Sampling {
                temperature: 0.0,
                top_p: 1.0,
                presence_penalty: 0.8,
                frequency_penalty: 0.2,
                seed: 7,
            },
            Sampling {
                temperature: 0.6,
                top_p: 0.95,
                presence_penalty: 0.8,
                frequency_penalty: 0.3,
                seed: 7,
            },
            Sampling {
                temperature: 0.6,
                top_p: 0.95,
                presence_penalty: -0.5,
                frequency_penalty: 0.25,
                seed: 7,
            },
        ] {
            let run_one = |allow_draft: bool| -> Vec<u32> {
                let mut worker = Worker::new(
                    Close {
                        seen: Vec::new(),
                        allow_draft,
                    },
                    None,
                );
                let (steps, received) = channel();
                worker.run(&Job {
                    prompt: Prompt {
                        tokens: prompt_tokens.clone(),
                        shared: 0,
                        turn: usize::MAX,
                        repeated: None,
                        begun: 0,
                        pictures: Vec::new(),
                        wrap_up: Vec::new(),
                    },
                    limit: 40,
                    sampling,
                    steps,
                });
                received
                    .into_iter()
                    .filter_map(|s| if let Step::Token(t) = s { Some(t) } else { None })
                    .collect()
            };
            assert_eq!(run_one(true), run_one(false), "sampling {sampling:?}");
        }
    }

    /// Leaving out tokens beforehand changes no choice, also with ties, flat scores, and penalties.
    #[test]
    fn near_tokens_are_enough_to_sample() {
        let mut random = Random(3);
        let penalties = [
            (0.0, 0.0),
            (0.8, 0.0),
            (0.0, 0.5),
            (1.2, 0.4),
            (-0.6, 0.3),
            (-1.0, -0.5),
        ];
        for round in 0..80 {
            let spread = [0.5, 5.0, 30.0, 60.0][round % 4];
            let scores: Vec<f32> = (0..2000)
                .map(|_| ((random.next() * 200.0).floor() / 200.0 * spread) as f32)
                .collect();
            let mut counts = HashMap::new();
            let mut max_count = 0u32;
            for _ in 0..40 {
                let token = (random.next() * scores.len() as f64) as u32;
                let c = counts.entry(token).or_insert(0);
                *c += 1;
                max_count = max_count.max(*c);
            }
            for temperature in [0.0, 0.01, 0.6, 1.0, 2.0] {
                let (presence_penalty, frequency_penalty) = penalties[round % penalties.len()];
                let sampling = Sampling {
                    temperature,
                    top_p: [0.95, 1.0][round / 4 % 2],
                    presence_penalty,
                    frequency_penalty,
                    seed: 0,
                };
                let at = random.next();
                let some = pick::near(&scores, sampling.margin(max_count));
                let all = pick::near(&scores, f32::INFINITY);
                assert_eq!(all.len(), scores.len());
                assert_eq!(
                    sample(&some, &sampling, &counts, at),
                    sample(&all, &sampling, &counts, at)
                );
            }
        }
    }
    /// The line for a finished request has sizes, times and rates, and nothing else.
    #[test]
    fn requests_are_summed_up() {
        let stats = Stats {
            cached: 800,
            written: 50,
            reading: Duration::from_millis(1000),
            writing: Duration::from_millis(2000),
            ..Stats::default()
        };
        assert_eq!(
            stats.line(None, 900, Duration::from_millis(3100)),
            "[900 prompt tokens, 100 of them new, read in 1.0 s (100 per s); 50 reply tokens in 2.0 s (25 per s); done in 3.1 s]"
        );
        // Nothing to read, nothing written, and no time to speak of.
        let stats = Stats {
            cached: 900,
            ..Stats::default()
        };
        assert_eq!(
            stats.line(Some(2), 900, Duration::ZERO),
            "[slot 2: 900 prompt tokens, 0 of them new, read in 0.0 s; done in 0.0 s]"
        );
        // When speculative guesses ran, acceptance rate and tokens/step are included.
        let guessed = Stats {
            cached: 800,
            written: 50,
            guesses_tried: 40,
            guesses_accepted: 30,
            steps: 20,
            reading: Duration::from_millis(1000),
            writing: Duration::from_millis(2000),
        };
        assert_eq!(
            guessed.line(None, 900, Duration::from_millis(3100)),
            "[900 prompt tokens, 100 of them new, read in 1.0 s (100 per s); 50 reply tokens in 2.0 s (25 per s), guesses 30/40 (75%, 2.50 tok/step); done in 3.1 s]"
        );
    }

    /// What's in progress is described by sizes alone.
    #[test]
    fn progress_is_described() {
        // Rates depend on the clock, so they're left out here.
        let plain = |slots: &Slots<Fake>| {
            let text = slots.progress()?;
            let mut out = String::new();
            for (n, part) in text.split(" (").enumerate() {
                out += if n == 0 {
                    part
                } else {
                    part.split_once(')').map_or("", |(_, rest)| rest)
                };
            }
            Some(out)
        };
        let mut one = slots(1, None);
        assert_eq!(plain(&one), None);
        let prompt: Vec<u32> = (1..=300).collect();
        let received = add(&mut one, &prompt, 0, 3);
        add(&mut one, &[5, 6], 0, 1);
        assert_eq!(plain(&one).unwrap(), "[reading 0 of 300 prompt tokens; 1 waiting]");
        one.advance();
        assert_eq!(plain(&one).unwrap(), "[reading 128 of 300 prompt tokens; 1 waiting]");
        // Twice more for the prompt, which stops before its last token for a checkpoint.
        for _ in 0..3 {
            one.advance();
        }
        assert_eq!(plain(&one).unwrap(), "[writing, 0 tokens so far; 1 waiting]");
        one.advance();
        assert_eq!(plain(&one).unwrap(), "[writing, 1 token so far; 1 waiting]");
        while !one.is_idle() {
            one.advance();
        }
        assert_eq!(ended(&received).0.len(), 3);
        assert_eq!(plain(&one), None);
        let mut two = slots(2, None);
        // Kept, as a job ends when nobody listens.
        let _listeners = [add(&mut two, &prompt, 0, 3), add(&mut two, &[900, 901, 902], 0, 3)];
        two.advance();
        two.advance();
        assert_eq!(
            plain(&two).unwrap(),
            "[slot 1: reading 128 of 300 prompt tokens | slot 2: reading 2 of 3 prompt tokens]"
        );
    }

    /// Slots count what each job knew and wrote.
    #[test]
    fn slots_count_tokens() {
        let mut slots = slots(1, None);
        // The reply's length and what was known, as the client sees them and as counted before the last turn.
        let mut counts = |tokens: &[u32], limit: usize| {
            let received = add(&mut slots, tokens, 0, limit);
            let mut last = (0, 0);
            while let Some(active) = &slots.slots[0].1 {
                last = (active.stats.written, active.stats.cached);
                slots.advance();
            }
            let (reply, known) = ended(&received);
            ((reply.len(), known), last)
        };
        // The last turn sends one more token.
        assert_eq!(counts(&[1, 2, 3, 4], 3), ((3, 0), (2, 0)));
        // The same start again: some of it is known.
        let (seen, counted) = counts(&[1, 2, 3, 4, 5, 6], 2);
        assert!(seen.1 > 0 && counted == (1, seen.1), "{seen:?} {counted:?}");
    }

    /// Inline `<|lua|>...<|/lua|>` injection must never reset the KV cache, must preserve
    /// persistent function definitions across blocks, and must stay bit-identical across
    /// speculative draft lengths D=0..=15.
    #[cfg(feature = "lua")]
    #[test]
    fn lua_coprocessor_rolls_back_speculative_batch_deterministically() {
        use std::sync::Arc;
        use tokenizers::Tokenizer;

        let tok = Arc::new(Tokenizer::from_file(crate::models::find_tokenizer()).unwrap());
        let enc = |s: &str| tok.encode(s, false).unwrap().get_ids().to_vec();

        let seg1 = enc("<|lua|>function f(n) return n * n + 1 end<|/lua|>");
        let res1 = enc("<|result|>ok<|/result|>");
        let seg2 = enc("<|lua|>f(12)<|/lua|>");
        let res2 = enc("<|result|>145<|/result|>");
        let seg3 = enc(" Answer: 145.");

        struct LuaScript {
            prompt_len: usize,
            seg1: Vec<u32>,
            res1: Vec<u32>,
            seg2: Vec<u32>,
            res2: Vec<u32>,
            seg3: Vec<u32>,
            seen: Vec<u32>,
            draft_len: usize,
            restarted: usize,
        }

        impl LuaScript {
            fn predict(&self, seen: &[u32]) -> u32 {
                let reply = &seen[self.prompt_len..];
                if let Some(p2) = reply.windows(self.res2.len()).position(|w| w == self.res2) {
                    let after = reply.len() - (p2 + self.res2.len());
                    *self.seg3.get(after).unwrap_or(&END_OF_REPLY)
                } else if let Some(p1) = reply.windows(self.res1.len()).position(|w| w == self.res1) {
                    let after = reply.len() - (p1 + self.res1.len());
                    // Past seg2, emit bogus continuation tokens that speculative drafting will overshoot into.
                    *self.seg2.get(after).unwrap_or(&42)
                } else {
                    *self.seg1.get(reply.len()).unwrap_or(&42)
                }
            }
        }

        impl Session for LuaScript {
            type Checkpoint = Vec<u32>;
            fn context(&self) -> usize {
                4096
            }
            fn forward(&mut self, tokens: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
                self.seen.extend(tokens);
                if !want_logits {
                    return Ok(None);
                }
                let best = self.predict(&self.seen);
                let mut logits = vec![-30.0f32; best as usize + 2];
                logits[best as usize] = 10.0;
                Ok(Some(logits))
            }
            fn forward_near(&mut self, tokens: &[u32], margin: f32) -> Result<Vec<Vec<Candidate>>> {
                let mut out = Vec::new();
                for &t in tokens {
                    out.push(pick::near(&self.forward(&[t], true)?.unwrap(), margin));
                }
                Ok(out)
            }
            fn show(&mut self, _: usize, _: &Picture) -> Result<()> {
                Ok(())
            }
            fn draft(&mut self, next: u32, most: usize, _: f32) -> Result<Option<Vec<u32>>> {
                if self.draft_len == 0 {
                    return Ok(None);
                }
                let mut sim = self.seen.clone();
                sim.push(next);
                let mut guesses = Vec::new();
                for _ in 0..self.draft_len.min(most) {
                    let t = self.predict(&sim);
                    if t == END_OF_REPLY {
                        break;
                    }
                    guesses.push(t);
                    sim.push(t);
                }
                Ok((!guesses.is_empty()).then_some(guesses))
            }
            fn undo(&mut self, count: usize) {
                self.seen.truncate(self.seen.len() - count);
            }
            fn checkpoint(&self) -> Vec<u32> {
                self.seen.clone()
            }
            fn rewind(&mut self, to: &Vec<u32>) {
                self.seen = to.clone();
            }
            fn restart(&mut self) {
                self.restarted += 1;
                self.seen.clear();
            }
            fn save(&self, _: &Vec<u32>, _: &Path) -> Result<()> {
                Ok(())
            }
            fn check(&self, _: &Path) -> Result<()> {
                Ok(())
            }
            fn load(&mut self, _: &Path) -> Result<()> {
                Ok(())
            }
        }

        let prompt = vec![10u32, 20, 30];
        let run = |draft_len: usize| {
            let script = LuaScript {
                prompt_len: prompt.len(),
                seg1: seg1.clone(),
                res1: res1.clone(),
                seg2: seg2.clone(),
                res2: res2.clone(),
                seg3: seg3.clone(),
                seen: Vec::new(),
                draft_len,
                restarted: 0,
            };
            let mut worker = Worker::new(script, None)
                .with_loop_guard(false)
                .with_lua(Some(crate::lua_vm::LuaRuntime::new(Arc::clone(&tok))));
            let (tx, rx) = channel();
            let job = Job {
                prompt: Prompt {
                    tokens: prompt.clone(),
                    pictures: Vec::new(),
                    shared: 0,
                    turn: 0,
                    wrap_up: Vec::new(),
                    begun: 0,
                    repeated: None,
                },
                sampling: Sampling {
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: 0,
                    presence_penalty: 0.0,
                    frequency_penalty: 0.0,
                },
                limit: 256,
                steps: tx,
            };
            worker.run(&job);
            assert_eq!(worker.session.restarted, 0, "inline Lua must never reset KV cache");
            let mut out = Vec::new();
            let mut complete = false;
            for step in rx.try_iter() {
                match step {
                    Step::Token(t) => out.push(t),
                    Step::Done { complete: c } => complete = c,
                    Step::Reading { .. } => {}
                    Step::Failed(e) => panic!("worker failed: {e}"),
                }
            }
            assert!(complete, "expected complete reply ending at END_OF_REPLY");
            out
        };

        let baseline = run(0);
        let decoded = tok.decode(&baseline, true).unwrap();
        assert!(
            decoded.contains("<|result|>ok<|/result|>")
                && decoded.contains("<|result|>145<|/result|>")
                && decoded.ends_with("Answer: 145."),
            "unexpected lua worker output: {decoded}"
        );
        for d in [1, 2, 3, 5, 8, 12, 15] {
            assert_eq!(run(d), baseline, "draft_len={d} diverged from draft_len=0");
        }
    }

    #[test]
    fn suffix_drafter_keeps_worker_bit_identical_and_saves_steps() {
        // Turn 1 teaches a long pattern (e.g. a past tool result); Turn 2 asks for it again without
        // the full sequence in prompt (simulating client compaction / --forget), plus a shared corpus.
        let mut corpus = SuffixDrafter::default();
        let snippet: Vec<u32> = (1000..1040).collect();
        corpus.ingest(&snippet);
        let corpus = Arc::new(corpus);

        // Model always generates `snippet` verbatim once prompted with its 12-token prefix.
        let prompt_prefix: Vec<u32> = (1000..1012).collect();
        let run_case = |with_corpus: bool| -> (Vec<u32>, usize) {
            let mut worker = Worker::new(Fake::default(), None)
                .with_session_draft(with_corpus)
                .with_corpus_drafter(with_corpus.then(|| Arc::clone(&corpus) as Arc<dyn CpuDrafter>));
            let (tx, rx) = channel();
            let job = Job {
                prompt: Prompt {
                    tokens: prompt_prefix.clone(),
                    shared: 0,
                    turn: prompt_prefix.len(),
                    begun: prompt_prefix.len(),
                    repeated: None,
                    pictures: Vec::new(),
                    wrap_up: Vec::new(),
                },
                sampling: Sampling {
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: 0,
                    presence_penalty: 0.0,
                    frequency_penalty: 0.0,
                },
                limit: 32,
                steps: tx,
            };
            let mut progress = Progress::New;
            let mut steps = 0usize;
            while !worker.advance(&job, &mut progress) {
                if matches!(progress, Progress::Writing(_)) {
                    steps += 1;
                }
            }
            let out: Vec<u32> = rx
                .try_iter()
                .filter_map(|s| match s {
                    Step::Token(t) => Some(t),
                    _ => None,
                })
                .collect();
            (out, steps)
        };

        let (off_out, _) = run_case(false);
        let (on_out, _) = run_case(true);
        assert_eq!(
            on_out, off_out,
            "corpus/session suffix drafting must never alter output tokens"
        );
    }
}
