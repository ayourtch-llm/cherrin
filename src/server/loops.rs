//! Notices when the model goes round in circles while thinking.
use std::collections::HashSet;

/// Short window of tokens, about 40 seconds of thinking on an M1 Pro.
const WINDOW: usize = 768;
/// Longer window, to catch slower cycles of 400 to 900 tokens that still look fresh inside [`WINDOW`].
const LONG_WINDOW: usize = 1536;
/// Tokens in a row that count as one passage.
const PASSAGE: usize = 8;
/// A smaller share of different passages in either window means nothing new is being thought.
const LEAST_NEW: f32 = 0.35;
/// Latest tokens compared against all earlier passages of this thinking block.
const RECENT: usize = 512;
/// A smaller share of passages never seen earlier in the block means it has returned to old ground.
const LEAST_UNSEEN: f32 = 0.18;
/// Tokens between checks.
const EVERY: usize = 32;
/// Tail checked for verbatim short-period loops (at least four consecutive copies with no mismatches).
const EXACT_WINDOW: usize = 128;
const EXACT_MAX_PERIOD: usize = 32;
/// Medium-period verbatim loops (`33..=96`, e.g. repeating 1–2 sentence paragraphs) trigger after
/// three consecutive identical copies with zero mismatches.
const EXACT_MEDIUM_MAX_PERIOD: usize = 96;
const EXACT_MEDIUM_COPIES: usize = 3;

/// Follows a reply, token by token.
#[derive(Default)]
pub struct Watch {
    /// The current thinking, or `None` during anything else.
    thinking: Option<Thinking>,
}

#[derive(Default)]
struct Thinking {
    tokens: Vec<u32>,
    /// Passages that finished before the latest [`RECENT`] tokens.
    earlier: HashSet<[u32; PASSAGE]>,
    /// Number of starting positions from `tokens` already added to `earlier`.
    indexed: usize,
}

impl Thinking {
    /// The share of passages in the latest [`RECENT`] tokens that never appeared earlier in this block.
    fn recent_unseen(&mut self) -> Option<f32> {
        if self.tokens.len() < WINDOW {
            return None;
        }
        let cut = self.tokens.len() - RECENT;
        let want = cut + 1 - PASSAGE;
        for start in self.indexed..want {
            let passage: [u32; PASSAGE] = self.tokens[start..start + PASSAGE]
                .try_into()
                .expect("a passage has PASSAGE tokens");
            self.earlier.insert(passage);
        }
        self.indexed = want;
        let unseen = self.tokens[cut..]
            .windows(PASSAGE)
            .filter(|w| !self.earlier.contains(*w))
            .count();
        Some(unseen as f32 / (RECENT + 1 - PASSAGE) as f32)
    }
}

impl Watch {
    /// `thinks` and `ends` are the tokens that start thinking, and end any section. Returns whether the model is stuck.
    pub fn add(&mut self, token: u32, thinks: u32, ends: u32) -> bool {
        if token == thinks {
            self.thinking = Some(Thinking::default());
            return false;
        }
        if token == ends {
            self.thinking = None;
            return false;
        }
        let Some(thinking) = &mut self.thinking else {
            return false;
        };
        thinking.tokens.push(token);
        if !thinking.tokens.len().is_multiple_of(EVERY) {
            return false;
        }
        exact_cycle(&thinking.tokens)
            || novelty(&thinking.tokens, WINDOW).is_some_and(|new| new < LEAST_NEW)
            || novelty(&thinking.tokens, LONG_WINDOW).is_some_and(|new| new < LEAST_NEW)
            || thinking.recent_unseen().is_some_and(|unseen| unseen < LEAST_UNSEEN)
    }
}

/// Whether the tail repeats verbatim:
/// - period `1..=EXACT_MAX_PERIOD` across the latest [`EXACT_WINDOW`] tokens (>= 4 copies), or
/// - period `(EXACT_MAX_PERIOD + 1)..=EXACT_MEDIUM_MAX_PERIOD` across [`EXACT_MEDIUM_COPIES`]
///   consecutive verbatim copies (`3 * p` tokens, zero mismatches).
fn exact_cycle(tokens: &[u32]) -> bool {
    if let Some(start) = tokens.len().checked_sub(EXACT_WINDOW) {
        let tail = &tokens[start..];
        if (1..=EXACT_MAX_PERIOD).any(|p| tail[p..] == tail[..EXACT_WINDOW - p]) {
            return true;
        }
    }
    let max_p = EXACT_MEDIUM_MAX_PERIOD.min(tokens.len() / EXACT_MEDIUM_COPIES);
    for p in (EXACT_MAX_PERIOD + 1)..=max_p {
        let tail = &tokens[tokens.len() - p * EXACT_MEDIUM_COPIES..];
        if tail[p..] == tail[..p * (EXACT_MEDIUM_COPIES - 1)] {
            return true;
        }
    }
    false
}

/// The share of the latest `window` passages that are different from each other. `None` if there's too little text.
fn novelty(tokens: &[u32], window: usize) -> Option<f32> {
    let latest = &tokens[tokens.len().checked_sub(window)?..];
    let different: HashSet<&[u32]> = latest.windows(PASSAGE).collect();
    Some(different.len() as f32 / (window + 1 - PASSAGE) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    const THINKS: u32 = 1;
    const ENDS: u32 = 2;

    fn first_stuck(tokens: &[u32]) -> Option<usize> {
        let mut watch = Watch::default();
        assert!(!watch.add(THINKS, THINKS, ENDS));
        tokens
            .iter()
            .enumerate()
            .find_map(|(i, &t)| watch.add(t, THINKS, ENDS).then_some(i + 1))
    }

    #[test]
    fn catches_short_exact_cycles_early() {
        // Periods 1..=32 repeating verbatim for 128 tokens are caught immediately at token 128.
        assert_eq!(first_stuck(&vec![42; 200]), Some(EXACT_WINDOW));
        let p24: Vec<u32> = (0..200).map(|i| 10 + (i % 24) as u32).collect();
        assert_eq!(first_stuck(&p24), Some(EXACT_WINDOW));
        let p32: Vec<u32> = (0..200).map(|i| 10 + (i % 32) as u32).collect();
        assert_eq!(first_stuck(&p32), Some(EXACT_WINDOW));

        // One mismatch inside the 128-token tail prevents the exact-cycle trigger.
        let mut broken = p24[..EXACT_WINDOW].to_vec();
        broken[50] = 999;
        assert!(!exact_cycle(&broken));
        assert!(!exact_cycle(&p24[..EXACT_WINDOW - 1]));

        // Medium periods (33..=96, e.g. 45-token 2-sentence loops) trigger after 3 verbatim copies.
        let p45: Vec<u32> = (0..300).map(|i| 10 + (i % 45) as u32).collect();
        assert!(!exact_cycle(&p45[..90])); // 2 copies is not enough
        assert!(exact_cycle(&p45[..135])); // 3 copies triggers immediately
        assert_eq!(first_stuck(&p45), Some(160)); // next EVERY=32 check after 135
        let mut p45_broken = p45[..135].to_vec();
        p45_broken[60] = 999;
        assert!(!exact_cycle(&p45_broken));

        let p96: Vec<u32> = (0..400).map(|i| 10 + (i % 96) as u32).collect();
        assert!(!exact_cycle(&p96[..287]));
        assert_eq!(first_stuck(&p96), Some(288));

        // Period 97 exceeds EXACT_MEDIUM_MAX_PERIOD, so it falls through to the 768-token novelty check.
        let p97: Vec<u32> = (0..900).map(|i| 10 + (i % 97) as u32).collect();
        assert!(!exact_cycle(&p97[..300]));
        assert_eq!(first_stuck(&p97), Some(WINDOW));

        // Repetitive template with distinct values (e.g. listing numbers) must not trigger.
        let mut structured = Vec::new();
        for n in 1u32..=80 {
            structured.extend([1000 + n, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]);
        }
        assert_eq!(first_stuck(&structured), None);
    }

    #[test]
    fn catches_short_and_medium_cycles() {
        // 120-token cycle (> EXACT_MEDIUM_MAX_PERIOD): caught as soon as the 768-token window fills.
        let short: Vec<u32> = (0..1000).map(|i| 10 + (i % 120) as u32).collect();
        assert_eq!(first_stuck(&short), Some(WINDOW));

        // 450-token cycle: stays above 0.35 in the 768-token window (450/761 = 0.59),
        // but is caught once the latest 512 tokens repeat earlier passages.
        let medium: Vec<u32> = (0..2000).map(|i| 10 + (i % 450) as u32).collect();
        assert!(novelty(&medium[..WINDOW], WINDOW).unwrap() > LEAST_NEW);
        assert!(novelty(&medium, WINDOW).unwrap() > LEAST_NEW);
        let at = first_stuck(&medium).expect("medium cycle should be caught");
        assert!(at <= 1024, "caught too late at {at}");

        // 900-token cycle: never drops below 0.35 in either window alone, caught by history.
        let long: Vec<u32> = (0..2400).map(|i| 10 + (i % 900) as u32).collect();
        assert!(novelty(&long, LONG_WINDOW).unwrap() > LEAST_NEW);
        let at = first_stuck(&long).expect("long cycle should be caught");
        assert!(at <= 1472, "caught too late at {at}");
    }

    #[test]
    fn ignores_unique_thinking_and_resets_between_blocks() {
        let unique: Vec<u32> = (10..4010).collect();
        assert_eq!(first_stuck(&unique), None);

        // Two separate thinking blocks with the same 600 unique tokens shouldn't trigger.
        let mut watch = Watch::default();
        for _ in 0..2 {
            assert!(!watch.add(THINKS, THINKS, ENDS));
            for token in 10..610 {
                assert!(!watch.add(token, THINKS, ENDS));
            }
            assert!(!watch.add(ENDS, THINKS, ENDS));
        }
    }

    #[test]
    fn incremental_history_matches_direct_scan() {
        let mut thinking = Thinking::default();
        for i in 0..1600u32 {
            thinking.tokens.push(10 + (i * 7 + i / 200) % 400);
            if thinking.tokens.len().is_multiple_of(EVERY) {
                let got = thinking.recent_unseen();
                let want = (thinking.tokens.len() >= WINDOW).then(|| {
                    let cut = thinking.tokens.len() - RECENT;
                    let earlier: HashSet<&[u32]> = thinking.tokens[..cut].windows(PASSAGE).collect();
                    let unseen = thinking.tokens[cut..]
                        .windows(PASSAGE)
                        .filter(|w| !earlier.contains(w))
                        .count();
                    unseen as f32 / (RECENT + 1 - PASSAGE) as f32
                });
                assert_eq!(got, want, "at len {}", thinking.tokens.len());
            }
        }
    }
}
