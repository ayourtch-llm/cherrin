//! Lets the model solve a task with shell commands. One tool and a simple loop, after mini-swe-agent
//! (<https://github.com/SWE-agent/mini-swe-agent>).
use std::{
    collections::VecDeque,
    io::{self, BufRead, IsTerminal, Read, Write},
    path::PathBuf,
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        mpsc::{Receiver, channel},
    },
    thread,
    time::{Duration, Instant, SystemTime},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::json;

use crate::{
    chat::{Codec, Content, Conversation, Event, MALFORMED, Message, Part, Reply, Tool},
    server::{
        Out, SamplingDefaults, TOP_P, Whole,
        worker::{Job, Sampling, Session, Step, Worker},
    },
};

pub mod remote;

const TOOL: &str = "bash";
/// Bytes to keep of each end of a command's output.
const KEPT: usize = 5000;
/// Lines of output to show the user.
const SHOWN: usize = 12;
/// Tokens that must be left for a reply.
const ROOM: usize = 2048;
/// Tokens that take long enough to read to say so.
const SLOW: usize = 256;
/// Replies in a row that can't be used.
const MOST_BROKEN: usize = 3;

pub struct Options {
    /// Where commands run.
    pub dir: PathBuf,
    /// Ask the user before each command.
    pub ask: bool,
    /// Most replies for a task.
    pub steps: usize,
    /// Most time for a command.
    pub timeout: Duration,
    /// Thinking effort level (`0.0` to `1.0`).
    pub effort: f32,
}

/// What the user says to a command.
#[derive(Debug, PartialEq)]
pub enum Answer {
    Run,
    /// Don't, for this reason if given.
    Refuse(String),
    Stop,
}

/// The model and the user.
pub trait Front {
    /// The model's reply, and whether it's complete.
    fn reply(&mut self, chat: &Conversation) -> Result<(Vec<Part>, bool)>;
    /// Show a command that's about to run.
    fn announce(&mut self, command: &str);
    fn approve(&mut self, command: &str) -> Result<Answer>;
    fn show(&mut self, output: &str);
    /// What to do after a task, if anything.
    fn next_task(&mut self) -> Result<Option<String>>;
}

pub fn run(front: &mut impl Front, task: &str, options: &Options) -> Result<()> {
    let system = format!(
        "You solve tasks on the user's computer with the {TOOL} tool. The system is {}, and commands start in {}.\n\n\
         - Look at the relevant files first. Then make the change, and check that it works, for example by running tests. \
         Existing tests may miss things, so also try unusual cases of everything you changed.\n\
         - Every command runs in a new shell, so directories and variables don't carry over. It gets no input, and is \
         stopped after {} seconds.\n\
         - Only change what the task needs. Delete the temporary files that you made, and nothing else.\n\
         - The user may refuse a command, and say why. Don't work around that.\n\
         - When the task is done, or can't be done, reply without a tool call, and say briefly what you did and what you \
         checked.",
        std::env::consts::OS,
        options.dir.display(),
        options.timeout.as_secs(),
    );
    let mut chat = Conversation {
        tools: vec![Tool {
            name: TOOL.into(),
            description: "Run a shell command, and get its output and exit code.".into(),
            parameters: json!({
                "type": "object",
                "properties": {"command": {"type": "string", "description": "The command, which can have several lines"}},
                "required": ["command"],
            }),
        }],
        messages: vec![Message::System(vec![system]), Message::User(vec![task.into()])],
        effort: options.effort,
        forced_tool: None,
    };
    let (mut steps, mut broken) = (0, 0);
    loop {
        ensure!(
            steps < options.steps,
            "stopped after {steps} steps, more are possible with --steps"
        );
        steps += 1;
        let (parts, complete) = front.reply(&chat)?;
        let calls: Vec<_> = parts
            .iter()
            .filter_map(|part| match part {
                Part::Call { name, args } => Some((name.clone(), args.clone())),
                _ => None,
            })
            .collect();
        let malformed = parts
            .iter()
            .any(|part| matches!(part, Part::Text(text) if text.starts_with(MALFORMED)));
        chat.messages.push(Message::Assistant(parts));
        if calls.is_empty() && (malformed || !complete) {
            broken += 1;
            ensure!(broken < MOST_BROKEN, "the model made {broken} broken replies in a row");
            let problem = if complete {
                "That tool call wasn't valid JSON, so nothing was run. Please try again."
            } else {
                "Your reply was cut off, as it was too long. Please go on with a shorter one."
            };
            chat.messages.push(Message::User(vec![problem.into()]));
            continue;
        }
        broken = 0;
        if calls.is_empty() {
            let Some(task) = front.next_task()? else { return Ok(()) };
            chat.messages.push(Message::User(vec![Content::Text(task)]));
            steps = 0;
            continue;
        }
        for (name, args) in calls {
            let command = args.get("command").and_then(|c| c.as_str());
            let result = match command {
                Some(command) if name == TOOL => {
                    front.announce(command);
                    let answer = if options.ask {
                        front.approve(command)?
                    } else {
                        Answer::Run
                    };
                    match answer {
                        Answer::Run => {
                            let result = execute(command, options)?;
                            front.show(&result);
                            result
                        }
                        Answer::Refuse(why) if why.is_empty() => "The user refused this command. It wasn't run.".into(),
                        Answer::Refuse(why) => {
                            format!("The user refused this command. It wasn't run. They said: {why}")
                        }
                        Answer::Stop => return Ok(()),
                    }
                }
                _ => format!("Nothing was run: the only tool is {TOOL}, and it needs a \"command\"."),
            };
            chat.messages.push(Message::ToolResult {
                name,
                content: vec![Content::Text(result)],
            });
        }
    }
}

/// Both ends of a command's output. The rest is only counted, as there's no limit to it.
#[derive(Default)]
struct Output {
    start: Vec<u8>,
    end: VecDeque<u8>,
    left_out: usize,
}

impl Output {
    fn add(&mut self, bytes: &[u8]) {
        let (start, rest) = bytes.split_at(bytes.len().min(KEPT - self.start.len()));
        self.start.extend(start);
        self.end.extend(rest);
        let extra = self.end.len().saturating_sub(KEPT);
        self.end.drain(..extra);
        self.left_out += extra;
    }

    fn text(&self) -> String {
        let (a, b) = self.end.as_slices();
        if self.left_out == 0 {
            // In one piece, as a character may be on both sides.
            return String::from_utf8_lossy(&[&self.start, a, b].concat()).into_owned();
        }
        let (start, end) = (String::from_utf8_lossy(&self.start), [a, b].concat());
        let end = String::from_utf8_lossy(&end);
        format!("{start}\n[{} bytes left out]\n{end}", self.left_out)
    }
}

/// Run a command, and describe what happened.
fn execute(command: &str, options: &Options) -> Result<String> {
    let (mut from, to) = io::pipe()?;
    // It stays in our process group, so that Ctrl-C stops it too.
    let mut child = Command::new("bash")
        .args(["-c", command])
        .current_dir(&options.dir)
        .env("PAGER", "cat")
        .env("GIT_PAGER", "cat")
        .env("TERM", "dumb")
        .env_remove("CHERRIN_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .stdin(Stdio::null())
        .stdout(to.try_clone()?)
        .stderr(to)
        .spawn()
        .context("starting bash")?;
    let output = Arc::new(Mutex::new(Output::default()));
    let (done, ended) = channel::<()>();
    let filled = Arc::clone(&output);
    thread::spawn(move || {
        let _done = done;
        let mut buffer = [0; 1 << 16];
        while let Ok(count @ 1..) = from.read(&mut buffer) {
            filled.lock().unwrap().add(&buffer[..count]);
        }
    });
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if start.elapsed() > options.timeout {
            stop(child.id());
            child.wait()?;
            break None;
        }
        thread::sleep(Duration::from_millis(10));
    };
    // What it left running in the background may keep the output open forever.
    let _ = ended.recv_timeout(Duration::from_millis(300));
    let output = output.lock().unwrap().text();
    let result = match status {
        None => format!("stopped after {} seconds", options.timeout.as_secs()),
        Some(status) => match status.code() {
            Some(code) => format!("exit code {code}"),
            None => format!("{status}"),
        },
    };
    let line = if output.is_empty() || output.ends_with('\n') {
        ""
    } else {
        "\n"
    };
    Ok(format!("{output}{line}[{result}]"))
}

/// Kill a process and all that it started.
fn stop(process: u32) {
    let mut found = vec![process.to_string()];
    let list = Command::new("ps").args(["-axo", "pid=,ppid="]).output();
    let list = list
        .map(|l| String::from_utf8_lossy(&l.stdout).into_owned())
        .unwrap_or_default();
    let pairs: Vec<(&str, &str)> = list
        .lines()
        .filter_map(|l| l.trim().split_once(char::is_whitespace))
        .collect();
    let mut at = 0;
    while at < found.len() {
        let children = pairs.iter().filter(|(_, parent)| parent.trim() == found[at]);
        let children: Vec<String> = children.map(|(child, _)| child.to_string()).collect();
        found.extend(children);
        at += 1;
    }
    let _ = Command::new("kill")
        .arg("-KILL")
        .args(&found)
        .stderr(Stdio::null())
        .status();
}

/// Make characters visible that could hide or change what a terminal shows.
fn visible(text: &str) -> String {
    let hides = |c: char| {
        (c.is_control() && c != '\n' && c != '\t')
            || matches!(c, '\u{200B}'..='\u{200F}' | '\u{2028}'..='\u{202E}' | '\u{2060}'..='\u{206F}' | '\u{FEFF}')
    };
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if hides(c) {
            out.extend(c.escape_unicode());
        } else {
            out.push(c);
        }
    }
    out
}

/// What the user means by a line they typed. `None` if it isn't clear.
fn answer(line: &str) -> Option<Answer> {
    match line.trim() {
        // They may have pressed it before the question came.
        "" => None,
        "y" | "Y" | "yes" => Some(Answer::Run),
        "n" | "N" | "no" => Some(Answer::Refuse(String::new())),
        "q" | "quit" => Some(Answer::Stop),
        why => Some(Answer::Refuse(why.to_owned())),
    }
}

/// Prints a reply as it's written, and collects it.
#[derive(Default)]
pub struct Printer {
    whole: Whole,
    /// The kind of the last text, if it's unfinished.
    kind: Option<&'static str>,
}

impl Printer {
    fn add(&mut self, events: Vec<Event>) -> Result<()> {
        for event in events {
            let (kind, text) = match &event {
                Event::Thinking(text) => ("thinking", text.as_str()),
                Event::Text(text) => ("answer", text.as_str()),
                Event::Call { .. } | Event::End => ("", ""),
            };
            if self.kind != Some(kind) && !kind.is_empty() {
                print!("\n[{kind}]\n");
                self.kind = Some(kind);
            }
            print!("{}", visible(text));
            if event == Event::End {
                println!();
                self.kind = None;
            }
            io::stdout().flush()?;
            self.whole.add(Out::Event(event));
        }
        Ok(())
    }
}

/// Where replies come from.
pub trait Model {
    /// Returns whether the reply is complete.
    fn reply(&mut self, chat: &Conversation, printer: &mut Printer) -> Result<bool>;
}

/// The model in this process.
pub struct Local<'a, S: Session> {
    pub worker: Worker<S>,
    pub codec: &'a Codec,
    /// Most tokens in the whole conversation.
    pub context: usize,
    /// Sampling penalties applied to each reply.
    pub sampling_defaults: SamplingDefaults,
    /// Sampling temperature (0.0 = greedy; default 0.6).
    pub temperature: f32,
    /// Optional fixed RNG seed (uses wall-clock time when `None`).
    pub seed: Option<u64>,
}

impl<S: Session> Model for Local<'_, S> {
    fn reply(&mut self, chat: &Conversation, printer: &mut Printer) -> Result<bool> {
        let prompt = self.codec.prompt(chat)?;
        let length = prompt.tokens.len();
        ensure!(
            length + ROOM <= self.context,
            "the conversation has {length} tokens, which leaves too little of the context. A larger --context allows more."
        );
        let reply = self.codec.reply(&prompt)?;
        let (steps, received) = channel();
        let seed = match self.seed {
            Some(s) => s,
            None => SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?.as_nanos() as u64,
        };
        let job = Job {
            prompt,
            limit: usize::MAX,
            sampling: Sampling {
                temperature: self.temperature,
                top_p: TOP_P as f32,
                presence_penalty: self.sampling_defaults.presence_penalty,
                frequency_penalty: self.sampling_defaults.frequency_penalty,
                seed,
            },
            steps,
        };
        // The model has to stay on this thread.
        thread::scope(|scope| {
            let printer = scope.spawn(move || read(reply, &received, length, printer));
            self.worker.run(&job);
            drop(job);
            printer.join().map_err(|_| anyhow!("printing the reply failed"))?
        })
    }
}

/// Print the tokens of a reply. Returns whether it's complete.
fn read(mut reply: Reply, received: &Receiver<Step>, length: usize, printer: &mut Printer) -> Result<bool> {
    let mut told = false;
    let mut cached_tok = 0usize;
    let mut gen_tok = 0usize;
    let complete = loop {
        match received.recv().context("the model has stopped")? {
            Step::Reading { cached } if !told => {
                told = true;
                cached_tok = cached;
                if length - cached >= SLOW {
                    eprintln!("[reading {} tokens]", length - cached);
                }
            }
            Step::Reading { .. } => {}
            Step::Token(token) => {
                gen_tok += 1;
                printer.add(reply.push(token)?)?;
            }
            Step::Done { complete } => break complete,
            Step::Failed(message) => bail!(message),
        }
    };
    printer.add(reply.cut()?)?;
    eprintln!(
        "[turn: prompt={length} ({cached_tok} cached, {} new), generated={gen_tok}]",
        length.saturating_sub(cached_tok)
    );
    Ok(complete)
}

/// Talks to the user in the terminal.
pub struct Terminal<M: Model> {
    pub model: M,
    /// Whether to wait for another task after the first.
    pub stay: bool,
}

impl<M: Model> Terminal<M> {
    /// `None` at the end of the input.
    fn ask(&self, question: &str) -> Result<Option<String>> {
        print!("{question}");
        io::stdout().flush()?;
        let mut line = String::new();
        let count = io::stdin().lock().read_line(&mut line)?;
        Ok((count > 0).then_some(line))
    }
}

impl<M: Model> Front for Terminal<M> {
    fn reply(&mut self, chat: &Conversation) -> Result<(Vec<Part>, bool)> {
        let mut printer = Printer::default();
        let complete = self.model.reply(chat, &mut printer)?;
        Ok((printer.whole.parts, complete))
    }

    fn announce(&mut self, command: &str) {
        println!("\n$ {}", visible(command).replace('\n', "\n  "));
    }

    fn approve(&mut self, _: &str) -> Result<Answer> {
        loop {
            let Some(line) = self.ask("Run this? y, n, q to quit, or say what to do instead: ")? else {
                bail!("nobody is there to answer. Without --ask, commands run without questions");
            };
            if let Some(answer) = answer(&line) {
                return Ok(answer);
            }
        }
    }

    fn show(&mut self, output: &str) {
        let output = visible(output);
        let lines: Vec<&str> = output.lines().collect();
        let skipped = lines.len().saturating_sub(SHOWN);
        if skipped > 0 {
            println!("  [{skipped} more lines]");
        }
        lines[skipped..].iter().for_each(|line| println!("  {line}"));
    }

    fn next_task(&mut self) -> Result<Option<String>> {
        if !self.stay || !io::stdin().is_terminal() {
            return Ok(None);
        }
        let line = self.ask("\nAnything else? Enter to end: ")?.unwrap_or_default();
        Ok(Some(line.trim().to_owned()).filter(|line| !line.is_empty()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gives these replies and answers, and keeps what it was told.
    #[derive(Default)]
    struct Script {
        replies: VecDeque<(Vec<Part>, bool)>,
        answers: VecDeque<Answer>,
        tasks: VecDeque<String>,
        asked: Vec<String>,
        /// The last message before each reply.
        told: Vec<Message>,
    }

    impl Front for Script {
        fn reply(&mut self, chat: &Conversation) -> Result<(Vec<Part>, bool)> {
            self.told.extend(chat.messages.last().cloned());
            self.replies.pop_front().context("no more replies")
        }
        fn approve(&mut self, command: &str) -> Result<Answer> {
            self.asked.push(command.into());
            self.answers.pop_front().context("no more answers")
        }
        fn announce(&mut self, _: &str) {}
        fn show(&mut self, _: &str) {}
        fn next_task(&mut self) -> Result<Option<String>> {
            Ok(self.tasks.pop_front())
        }
    }

    fn options(ask: bool) -> Options {
        Options {
            dir: std::env::temp_dir(),
            ask,
            steps: 9,
            timeout: Duration::from_secs(20),
            effort: crate::chat::DEFAULT_EFFORT,
        }
    }

    fn call(name: &str, args: serde_json::Value) -> (Vec<Part>, bool) {
        let args = args.as_object().unwrap().clone();
        (
            vec![Part::Call {
                name: name.into(),
                args,
            }],
            true,
        )
    }

    fn says(text: &str, complete: bool) -> (Vec<Part>, bool) {
        (vec![Part::Text(text.into())], complete)
    }

    fn text(message: &Message) -> &str {
        match message {
            Message::User(content) | Message::ToolResult { content, .. } => match &content[..] {
                [Content::Text(text)] => text,
                _ => panic!("not a text"),
            },
            _ => panic!("not for the model"),
        }
    }

    #[test]
    fn commands_need_approval() {
        let file = std::env::temp_dir().join(format!("cherrin-agent-{}", std::process::id()));
        let touch = json!({"command": format!("touch {}", file.display())});
        let mut script = Script {
            replies: [
                call(TOOL, touch.clone()),
                call(TOOL, touch.clone()),
                call(TOOL, json!({"command": "echo $((6 * 7)); exit 3"})),
                says("Done.", true),
                says("Bye.", true),
            ]
            .into(),
            answers: [
                Answer::Refuse(String::new()),
                Answer::Refuse("use /x".into()),
                Answer::Run,
            ]
            .into(),
            tasks: ["More".to_owned()].into(),
            ..Script::default()
        };
        run(&mut script, "Do it", &options(true)).unwrap();
        assert!(!file.exists());
        assert_eq!(script.asked.len(), 3);
        let told: Vec<&str> = script.told.iter().map(text).collect();
        assert_eq!(told[0], "Do it");
        assert!(told[1].contains("refused") && told[2].ends_with("They said: use /x"));
        assert_eq!(told[3..], ["42\n[exit code 3]", "More"]);
        // Nothing runs after the user has stopped it.
        script.replies = [call(TOOL, touch)].into();
        script.answers = [Answer::Stop].into();
        run(&mut script, "Do it", &options(true)).unwrap();
        assert!(!file.exists());
    }

    #[test]
    fn broken_replies_are_explained() {
        let mut script = Script {
            replies: [
                says(&format!("{MALFORMED} bash] {{"), true),
                says("Let me", false),
                call("python", json!({"command": "echo hi"})),
                call(TOOL, json!({"cmd": "echo hi"})),
                says("Done.", true),
            ]
            .into(),
            ..Script::default()
        };
        run(&mut script, "Do it", &options(false)).unwrap();
        let told: Vec<&str> = script.told.iter().map(text).collect();
        assert!(told[1].contains("valid JSON") && told[2].contains("cut off"));
        assert!(told[3..].iter().all(|t| t.starts_with("Nothing was run")));
        script.replies = std::iter::repeat_with(|| says("Let me", false)).take(9).collect();
        assert!(run(&mut script, "Do it", &options(false)).is_err());
        script.replies = std::iter::repeat_with(|| call(TOOL, json!({"command": "true"})))
            .take(20)
            .collect();
        assert!(run(&mut script, "Do it", &options(false)).is_err());
        assert_eq!(script.replies.len(), 11);
    }

    #[test]
    fn commands_end_and_so_does_their_output() {
        let mut options = options(false);
        let start = Instant::now();
        // Both streams, in order. No input, and what's left in the background doesn't matter.
        let out = execute("echo a; echo b >&2; printf c; cat; sleep 30 &", &options).unwrap();
        assert_eq!(out, "a\nb\nc\n[exit code 0]");
        options.timeout = Duration::from_millis(300);
        let out = execute("echo a; (sleep 30; echo b) | cat", &options).unwrap();
        assert!(out.starts_with("a\n[stopped after"), "{out}");
        assert!(start.elapsed() < Duration::from_secs(10));
        let out = execute("yes", &options).unwrap();
        assert!(out.len() < 2 * KEPT + 100 && out.contains("bytes left out"));
        assert_eq!(
            execute("printf 'é%.0s' {1..3000}", &super::tests::options(false))
                .unwrap()
                .matches('é')
                .count(),
            3000
        );
    }

    #[test]
    fn nothing_is_hidden_or_run_by_accident() {
        assert_eq!(visible("a\tb\n\x1b[2K\r\u{202E}c"), "a\tb\n\\u{1b}[2K\\u{d}\\u{202e}c");
        assert_eq!(answer("\n"), None);
        assert_eq!(answer("y\n"), Some(Answer::Run));
        assert_eq!(answer("n\n"), Some(Answer::Refuse(String::new())));
        assert_eq!(
            answer("yes, but not there\n"),
            Some(Answer::Refuse("yes, but not there".into()))
        );
        assert_eq!(answer("q\n"), Some(Answer::Stop));
    }
}
