//! Guesses what a reply says next, from what was said before or with a draft model, so that several tokens
//! can be read at once. The model then checks each guess, so replies don't change.

use anyhow::Result;

use crate::{chat::END_OF_REPLY, vision::FIRST_PICTURE_TOKEN};

/// A zero-VRAM CPU-side speculative drafter (e.g. [`crate::suffix_mem::SuffixDrafter`], an AST/LSP
/// drafter, or a custom prefix trie). Every drafted token is verified against the base model by
/// [`check`], so replies remain bit-identical regardless of what a drafter proposes.
pub trait CpuDrafter: Send + Sync {
    /// Propose up to `most` continuation tokens following `context`.
    /// Returns `(guesses, is_strong_verbatim)` where `is_strong_verbatim` marks high-confidence
    /// exact span matches that may preempt the neural draft head when at least `ENOUGH` tokens match.
    fn draft(&self, context: &[u32], most: usize, least: usize, sure: f32) -> (Vec<u32>, bool);

    /// Optional hook to index newly read prompt/tool tokens or generated replies during a live session.
    fn ingest(&mut self, _tokens: &[u32]) {}
}

/// Most tokens to guess at once.
pub const MOST: usize = 15;
/// Shorter matches are wrong too often to be worth checking.
const LEAST_MATCH: usize = 3;
/// The same without a GPU. There a guess costs half of a token on its own, not a quarter: a block of weights is
/// decoded once for all tokens that use it, but two tokens share few of their experts. With 4, a table turned into
/// JSON took 8% longer than without guessing.
pub const LEAST_MATCH_ON_CPU: usize = 6;

/// Most tokens to guess with the draft model at once, and how likely they must be together. Without a GPU, 0.5 to
/// 0.7 are equally good: there the draft model's guesses are right nine times out of ten above 0.65, and half of the
/// time below 0.5.
const MOST_DRAFTED: usize = 8;
const SURE: f32 = 0.5;
/// This many guesses from earlier text are better than the draft model's, and free.
const ENOUGH: usize = 8;

/// Guess what follows `tokens`, of which the last hasn't been read yet. `draft` asks the draft model, if there is
/// one, for up to that many tokens that are together at least that likely.
pub fn next(
    tokens: &[u32],
    most: usize,
    draft: impl FnOnce(u32, usize, f32) -> Result<Option<Vec<u32>>>,
) -> Result<Vec<u32>> {
    next_with_corpus(tokens, most, &[], draft)
}

/// Like [`next`], also consulting one or more [`CpuDrafter`] instances (e.g. a per-session tool-result
/// index and/or a pre-indexed codebase corpus) before falling back to the neural draft head.
pub fn next_with_corpus(
    tokens: &[u32],
    most: usize,
    corpora: &[&dyn CpuDrafter],
    draft: impl FnOnce(u32, usize, f32) -> Result<Option<Vec<u32>>>,
) -> Result<Vec<u32>> {
    next_with(tokens, most, LEAST_MATCH, corpora, draft)
}

/// [`next`] without a GPU, where guesses from earlier text must be right more often to be worth reading along.
pub fn next_on_cpu(
    tokens: &[u32],
    most: usize,
    draft: impl FnOnce(u32, usize, f32) -> Result<Option<Vec<u32>>>,
) -> Result<Vec<u32>> {
    next_on_cpu_with_corpus(tokens, most, &[], draft)
}

/// [`next_on_cpu`] with optional [`CpuDrafter`] instances.
pub fn next_on_cpu_with_corpus(
    tokens: &[u32],
    most: usize,
    corpora: &[&dyn CpuDrafter],
    draft: impl FnOnce(u32, usize, f32) -> Result<Option<Vec<u32>>>,
) -> Result<Vec<u32>> {
    next_with(tokens, most, LEAST_MATCH_ON_CPU, corpora, draft)
}

fn best_corpus_draft(tokens: &[u32], most: usize, least: usize, corpora: &[&dyn CpuDrafter]) -> (Vec<u32>, bool) {
    let mut best = Vec::new();
    let mut best_strong = false;
    for corpus in corpora {
        let (cand, strong) = corpus.draft(tokens, most, least, SURE);
        if (strong && !best_strong && !cand.is_empty())
            || (strong == best_strong && cand.len() > best.len())
            || (best.is_empty() && !cand.is_empty())
        {
            best = cand;
            best_strong = strong;
        }
    }
    (best, best_strong)
}

fn next_with(
    tokens: &[u32],
    most: usize,
    least: usize,
    corpora: &[&dyn CpuDrafter],
    draft: impl FnOnce(u32, usize, f32) -> Result<Option<Vec<u32>>>,
) -> Result<Vec<u32>> {
    let found = repeated(tokens, most, least);
    let enough = ENOUGH.min(most);
    if found.len() >= enough {
        return Ok(found.to_vec());
    }
    let (corpus_guess, strong_verbatim) = best_corpus_draft(tokens, most, least, corpora);
    if strong_verbatim && corpus_guess.len() >= enough {
        return Ok(corpus_guess);
    }
    let fallback = if corpus_guess.len() > found.len() {
        corpus_guess
    } else {
        found.to_vec()
    };
    let Some(&last) = tokens.last() else {
        return Ok(fallback);
    };
    Ok(draft(last, most.min(MOST_DRAFTED), SURE)?.unwrap_or(fallback))
}

/// What followed the longest earlier match for the end of `tokens`, or the latest of those. The last of `tokens`
/// hasn't been read yet.
///
/// Longer matches are more often right, so they give more guesses: one for `least` matching tokens, and one more
/// for every further one. With a match that covers 10 tokens, the next token was right 97% of the time in five real
/// replies.
pub fn repeated(tokens: &[u32], most: usize, least: usize) -> &[u32] {
    let Some((&last, before)) = tokens.split_last() else {
        return &[];
    };
    let longest = MOST + least - 1;
    let (mut best, mut follows) = (least - 1, tokens.len());
    for (i, _) in before.iter().enumerate().rev().filter(|(_, t)| **t == last) {
        let pairs = tokens[..=i].iter().rev().zip(tokens.iter().rev());
        let same = pairs.take(longest).take_while(|(a, b)| a == b).count();
        if same > best {
            (best, follows) = (same, i + 1);
            if same == longest {
                break;
            }
        }
    }
    let count = (best + 1 - least).min(most).min(tokens.len() - follows);
    let guesses = &tokens[follows..follows + count];
    // A reply's end is never read, and it has no pictures, so don't guess those.
    let end = guesses
        .iter()
        .position(|&t| t == END_OF_REPLY || t >= FIRST_PICTURE_TOKEN);
    &guesses[..end.unwrap_or(count)]
}

/// Pick what follows each token of a batch, which was one certain token and then `guesses`, until a guess
/// was wrong. All tokens picked are right, and all but the last have been read. The guesses beyond
/// those must be undone.
pub fn check<T>(guesses: &[u32], scores: &[Vec<T>], mut pick: impl FnMut(&[T]) -> u32) -> Vec<u32> {
    let mut picked = Vec::new();
    for (i, scores) in scores.iter().enumerate() {
        picked.push(pick(scores));
        if guesses.get(i) != picked.last() {
            break;
        }
    }
    picked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_matches_come_before_the_draft_model() {
        let draft = |last, most, _| Ok(Some(vec![last; most]));
        let long: Vec<u32> = (0..50).chain(0..30).collect();
        assert_eq!(next(&long, 99, draft).unwrap(), (30..45).collect::<Vec<_>>());
        assert_eq!(next(&long, 2, draft).unwrap(), [30, 31]);
        assert!(next(&long, 0, draft).unwrap().is_empty());
        let short = [1, 2, 3, 7, 1, 2, 3];
        assert_eq!(next(&short, 99, draft).unwrap(), [3; MOST_DRAFTED]);
        assert_eq!(next(&short, 4, draft).unwrap(), [3; 4]);
        assert_eq!(next(&short, 4, |_, _, _| Ok(None)).unwrap(), [7]);
        // Without a GPU, a match of three tokens isn't enough, but the draft model is asked all the same.
        assert!(next_on_cpu(&short, 4, |_, _, _| Ok(None)).unwrap().is_empty());
        assert_eq!(next_on_cpu(&short, 4, draft).unwrap(), [3; 4]);
        assert_eq!(next_on_cpu(&long, 99, draft).unwrap(), (30..45).collect::<Vec<_>>());
    }

    #[test]
    fn guesses_follow_the_longest_match() {
        assert!(repeated(&[], 9, LEAST_MATCH).is_empty());
        assert!(repeated(&[1, 2, 3, 4], 9, LEAST_MATCH).is_empty());
        // Two matching tokens aren't enough; three give one guess.
        assert!(repeated(&[2, 3, 7, 8, 1, 2, 3], 9, LEAST_MATCH).is_empty());
        assert_eq!(repeated(&[1, 2, 3, 7, 8, 1, 2, 3], 9, LEAST_MATCH), [7]);
        // The longest match wins over a later one, and the latest among equals.
        assert_eq!(
            repeated(&[1, 2, 3, 4, 7, 8, 2, 3, 4, 9, 1, 2, 3, 4], 9, LEAST_MATCH),
            [7, 8]
        );
        assert_eq!(repeated(&[1, 2, 3, 7, 1, 2, 3, 8, 1, 2, 3], 9, LEAST_MATCH), [8]);
        // Limits: what was asked for, the most there is, and the end of the text.
        let long: Vec<u32> = (0..50).chain(0..30).collect();
        assert_eq!(repeated(&long, 99, LEAST_MATCH), (30..45).collect::<Vec<_>>());
        assert_eq!(repeated(&long, 2, LEAST_MATCH), [30, 31]);
        assert_eq!(repeated(&[5; 6], 99, LEAST_MATCH), [5]);
        for end in [END_OF_REPLY, FIRST_PICTURE_TOKEN + 5] {
            assert!(repeated(&[1, 2, 3, 4, end, 8, 1, 2, 3, 4], 9, LEAST_MATCH).is_empty());
        }
        // A longer match can be asked for.
        assert!(repeated(&[1, 2, 3, 7, 8, 1, 2, 3], 9, 4).is_empty());
        assert_eq!(repeated(&[1, 2, 3, 4, 7, 8, 1, 2, 3, 4], 9, 4), [7]);
        assert_eq!(repeated(&long, 99, 6), (30..45).collect::<Vec<_>>());
    }
}
