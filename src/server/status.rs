//! What the server prints while it works: whole lines, and one that says what's in progress and is replaced by the
//! next. Only sizes and times, never content.

use std::{
    io::{IsTerminal, Write},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

/// How often it says what's in progress. A terminal's line is replaced, and anything else, such as a log file, gets
/// one more.
const EVERY: Duration = Duration::from_secs(1);

/// Whether a line in progress is on the screen, which the next output has to remove first.
static SHOWN: AtomicBool = AtomicBool::new(false);

/// Print a line.
pub(crate) fn line(text: &str) {
    let clear = if SHOWN.swap(false, Ordering::Relaxed) {
        "\r\x1b[K"
    } else {
        ""
    };
    eprintln!("{clear}{text}");
}

/// Says what's in progress, every now and then.
pub(crate) struct Status {
    terminal: bool,
    last: Instant,
}

impl Status {
    pub fn new() -> Self {
        Self {
            terminal: std::io::stderr().is_terminal(),
            last: Instant::now(),
        }
    }

    /// Whether it's time to say something again.
    pub fn is_due(&self) -> bool {
        self.last.elapsed() >= EVERY
    }

    pub fn show(&mut self, text: &str) {
        self.last = Instant::now();
        if self.terminal {
            eprint!("\r\x1b[K{text}");
            let _ = std::io::stderr().flush();
            SHOWN.store(true, Ordering::Relaxed);
        } else {
            eprintln!("{text}");
        }
    }
}

/// Such as " (25 per s)", or nothing for a time too short to measure.
pub(crate) fn rate(tokens: usize, time: Duration) -> String {
    let seconds = time.as_secs_f64();
    if seconds > 0.001 {
        format!(" ({:.0} per s)", tokens as f64 / seconds)
    } else {
        String::new()
    }
}
