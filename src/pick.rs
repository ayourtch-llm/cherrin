//! Leaves out tokens that can't be picked, because finishing 200,000 scores takes milliseconds and few matter.

use crate::model::softcap;

/// A token and its score.
pub type Candidate = (u32, f32);

/// How far below the best a token's score may be to still matter at a temperature. [`LEAST_WEIGHT`] is at 20.72 times
/// the temperature, and the rest is room for rounding.
pub fn margin(temperature: f32) -> f32 {
    temperature.max(0.0) * 21.0
}

/// Tokens with less than this share of the best one's weight are never picked.
pub const LEAST_WEIGHT: f64 = 1e-9;

/// The most likely token, and the last of those if there are several.
pub fn best(near: &[Candidate]) -> Candidate {
    near.iter()
        .copied()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0, 0.0))
}

/// All tokens that score at most `margin` below the best, in order.
pub fn near(scores: &[f32], margin: f32) -> Vec<Candidate> {
    let least = scores.iter().copied().fold(f32::MIN, f32::max) - margin;
    let all = (0..).zip(scores.iter().copied());
    all.filter(|&(_, x)| x >= least).collect()
}

/// The same from the output layer's rows, before the soft cap.
pub fn near_rows(rows: &[f32], row_of_token: &[u32], cap: f32, margin: f32) -> Vec<Candidate> {
    let least = softcap(rows.iter().copied().fold(f32::MIN, f32::max), cap) - margin;
    // Undo the cap, with room for rounding, to skip most rows without computing it.
    let share = (least - 0.01) / cap;
    let floor = if share > -0.999 {
        share.atanh() * cap - 0.01
    } else {
        f32::MIN
    };
    let rows = (0..).zip(row_of_token.iter().map(|&r| rows[r as usize]));
    rows.filter(|&(_, x)| x >= floor)
        .map(|(token, x)| (token, softcap(x, cap)))
        .filter(|&(_, x)| x >= least)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Skipping rows early leaves out nothing, whatever the scores and the margin.
    #[test]
    fn rows_give_the_same_candidates() {
        let mut seed = 1u32;
        let mut random = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        let row_of_token: Vec<u32> = (0..5000).map(|i| (i * 7 + 3) % 5000).collect();
        // Far beyond the cap, scores run together, and many tie.
        for (scale, shift) in [
            (5.0, 0.0),
            (20.0, 5.0),
            (60.0, 0.0),
            (400.0, 100.0),
            (3.0, -80.0),
            (0.0, 1.0),
        ] {
            let rows: Vec<f32> = (0..5000).map(|_| (random() * 2.0 - 1.0) * scale + shift).collect();
            let scores: Vec<f32> = row_of_token.iter().map(|&r| softcap(rows[r as usize], 30.0)).collect();
            for temperature in [0.0, 0.1, 0.6, 1.0, 2.0] {
                let margin = margin(temperature);
                let want = near(&scores, margin);
                assert!(!want.is_empty());
                assert_eq!(near_rows(&rows, &row_of_token, 30.0, margin), want);
            }
        }
    }
}
