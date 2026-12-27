//! The orthogonal input rotation `(Q kron H) * diag(signs)`.

use anyhow::{Result, ensure};

use crate::container::Container;

pub struct Rotation {
    pub(crate) signs: Vec<f32>,
    /// Row-major `n` x `n` mixing matrix.
    pub(crate) q: Vec<f32>,
    pub(crate) n: usize,
}

impl Rotation {
    pub fn new(signs: Vec<f32>, q: Vec<f32>) -> Result<Self> {
        let n = q.len().isqrt();
        ensure!(n > 0 && n * n == q.len(), "mixing matrix isn't square");
        ensure!(
            signs.len().is_multiple_of(n) && (signs.len() / n).is_power_of_two(),
            "bad rotation size {}",
            signs.len()
        );
        Ok(Self { signs, q, n })
    }

    /// Load a rotation from its sign and mixing tensors.
    pub fn load(c: &Container, signs: &str, q: &str) -> Result<Self> {
        Self::new(c.floats(signs)?, c.floats(q)?)
    }

    /// Rotated copy of an activation vector.
    pub fn rotated(&self, x: &[f32]) -> Vec<f32> {
        let mut x = x.to_vec();
        self.apply(&mut x);
        x
    }

    /// Rotate an activation vector into the basis the stored weights expect.
    pub fn apply(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.signs.len());
        x.iter_mut().zip(&self.signs).for_each(|(x, s)| *x *= s);
        self.mix(x, |i, j| i * self.n + j);
    }

    /// Undo [`apply`](Self::apply). On a stored weight row, gives the row in the original basis.
    pub fn invert(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.signs.len());
        self.mix(x, |i, j| j * self.n + i);
        x.iter_mut().zip(&self.signs).for_each(|(x, s)| *x *= s);
    }

    fn mix(&self, x: &mut [f32], index: impl Fn(usize, usize) -> usize) {
        let size = x.len() / self.n;
        x.chunks_exact_mut(size).for_each(hadamard);
        let input = x.to_vec();
        for (i, out) in x.chunks_exact_mut(size).enumerate() {
            out.fill(0.0);
            for (j, block) in input.chunks_exact(size).enumerate() {
                let q = self.q[index(i, j)];
                out.iter_mut().zip(block).for_each(|(o, b)| *o += q * b);
            }
        }
    }
}

/// In-place normalized Walsh-Hadamard transform, Sylvester order.
fn hadamard(x: &mut [f32]) {
    let mut half = 1;
    while half < x.len() {
        for pair in x.chunks_exact_mut(half * 2) {
            let (a, b) = pair.split_at_mut(half);
            for (a, b) in a.iter_mut().zip(b) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
    let scale = (x.len() as f32).sqrt().recip();
    x.iter_mut().for_each(|x| *x *= scale);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_dot_products_and_inverts() {
        let (s, c) = 0.7f32.sin_cos();
        let signs = (0..16).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect();
        let r = Rotation::new(signs, vec![c, -s, s, c]).unwrap();
        let x: Vec<f32> = (0..16).map(|i| (i as f32).sin()).collect();
        let w: Vec<f32> = (0..16).map(|i| (i as f32 * 0.3).cos()).collect();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
        let (mut rx, mut rw) = (x.clone(), w.clone());
        r.apply(&mut rx);
        r.invert(&mut rw);
        assert!((dot(&w, &rx) - dot(&rw, &x)).abs() < 1e-5);
        r.invert(&mut rx);
        assert!(rx.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-6));
    }
}
