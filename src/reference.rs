//! Replies recorded from the base model by `tools/capture_reference.py`, to compare predictions with.
use std::path::Path;

use anyhow::{Context, Result, ensure};

#[derive(serde::Deserialize)]
pub struct Reference {
    pub prompt: Vec<u32>,
    pub reply: Vec<u32>,
    /// Best tokens and their log-probabilities before each reply token.
    top: Vec<Vec<(u32, f64)>>,
}

/// How well some logits match a reference.
pub struct Agreement {
    pub steps: usize,
    /// Steps where both have the same best token.
    pub same: usize,
    /// Differences in log-probability of the reference's best token.
    pub median_gap: f64,
    pub worst_gap: f64,
    /// Mean KL divergence over the reference's top tokens.
    pub divergence: f64,
}

impl Reference {
    pub fn open(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let reference: Self = serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        ensure!(!reference.prompt.is_empty(), "empty prompt");
        ensure!(reference.steps() > 0, "{} has no reply", path.display());
        Ok(reference)
    }

    fn steps(&self) -> usize {
        self.reply.len().min(self.top.len())
    }

    /// What to read before the first prediction, and the inputs that each give one.
    pub fn inputs(&self) -> (&[u32], Vec<u32>) {
        let (&last, prompt) = self.prompt.split_last().expect("checked when opened");
        let replies = self.reply[..self.steps() - 1].iter().copied();
        (prompt, [last].into_iter().chain(replies).collect())
    }

    /// Compare the logits after each of the [`inputs`](Self::inputs).
    pub fn compare(&self, logits: &[Vec<f32>]) -> Result<Agreement> {
        ensure!(logits.len() == self.steps(), "expected logits for every step");
        let (mut same, mut gaps, mut divergence) = (0, Vec::new(), 0.0);
        for (logits, top) in logits.iter().zip(&self.top) {
            // Steps the server forced have no choices.
            let Some(&(best, theirs)) = top.first() else { continue };
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_sum = logits.iter().map(|x| f64::from(x - max).exp()).sum::<f64>().ln();
            let ours = |t: u32| f64::from(logits[t as usize] - max) - log_sum;
            same += usize::from(logits[best as usize] == max);
            gaps.push((ours(best) - theirs).abs());
            divergence += top.iter().map(|&(t, p)| p.exp() * (p - ours(t))).sum::<f64>();
        }
        let steps = gaps.len();
        ensure!(steps > 0, "nothing to compare");
        gaps.sort_by(f64::total_cmp);
        Ok(Agreement {
            steps,
            same,
            median_gap: gaps[steps / 2],
            worst_gap: gaps[steps - 1],
            divergence: divergence / steps as f64,
        })
    }
}
