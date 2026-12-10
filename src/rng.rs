//! Seeded randomness. One seed yields independent `ChaCha8` streams for each generation stage, so
//! e.g. naming a world (which consumes `Naming`) never perturbs its structure or its events.

use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Binomial, Distribution, Exp1, Gamma, Poisson, StandardNormal};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stream {
    Events = 0,
    Structure = 1,
    Params = 2,
    Calibration = 3,
    Naming = 4,
    Narrative = 5,
}

#[derive(Clone, Debug)]
pub struct Rng(ChaCha8Rng);

impl Rng {
    #[must_use]
    pub fn new(seed: u64, stream: Stream) -> Rng {
        let mut inner = ChaCha8Rng::seed_from_u64(seed);
        inner.set_stream(stream as u64);
        Rng(inner)
    }

    /// Uniform on `[0, 1)`.
    pub fn random(&mut self) -> f64 {
        self.0.random::<f64>()
    }

    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.random()
    }

    pub fn normal(&mut self, mean: f64, std: f64) -> f64 {
        let z: f64 = StandardNormal.sample(&mut self.0);
        mean + std * z
    }

    pub fn standard_normal(&mut self) -> f64 {
        self.normal(0.0, 1.0)
    }

    pub fn lognormal(&mut self, sigma: f64) -> f64 {
        self.normal(0.0, sigma).exp()
    }

    pub fn exponential(&mut self, mean: f64) -> f64 {
        let e: f64 = Exp1.sample(&mut self.0);
        mean * e
    }

    pub fn poisson(&mut self, lambda: f64) -> u64 {
        if lambda.is_nan() || lambda <= 0.0 {
            return 0;
        }
        Poisson::new(lambda).map_or(0, |d| d.sample(&mut self.0) as u64)
    }

    pub fn binomial(&mut self, n: u64, p: f64) -> u64 {
        Binomial::new(n, p).map_or(0, |d| d.sample(&mut self.0))
    }

    /// Uniform index in `0..n` (`n > 0`).
    pub fn below(&mut self, n: usize) -> usize {
        self.0.random_range(0..n)
    }

    /// Uniform integer in `low..=high`.
    pub fn int_between(&mut self, low: i64, high: i64) -> i64 {
        self.0.random_range(low..=high)
    }

    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }

    pub fn sign(&mut self) -> f64 {
        if self.random() < 0.5 { 1.0 } else { -1.0 }
    }

    /// Index drawn with probability proportional to `weights` (non-negative, positive sum).
    pub fn weighted(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        let mut u = self.random() * total;
        for (i, w) in weights.iter().enumerate() {
            if u < *w {
                return i;
            }
            u -= w;
        }
        weights.iter().rposition(|w| *w > 0.0).unwrap_or(weights.len() - 1)
    }

    /// `k` distinct indices of `0..n` in random order.
    pub fn sample_indices(&mut self, n: usize, k: usize) -> Vec<usize> {
        rand::seq::index::sample(&mut self.0, n, k).into_vec()
    }

    /// `k` distinct indices drawn sequentially with probability proportional to `weights`.
    pub fn weighted_sample(&mut self, weights: &[f64], k: usize) -> Vec<usize> {
        let mut remaining = weights.to_vec();
        let mut out = Vec::with_capacity(k);
        for _ in 0..k.min(weights.len()) {
            let i = self.weighted(&remaining);
            out.push(i);
            remaining[i] = 0.0;
        }
        out
    }

    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut out: Vec<usize> = (0..n).collect();
        out.shuffle(&mut self.0);
        out
    }

    /// A draw from a symmetric Dirichlet distribution with concentration `alpha`.
    pub fn dirichlet(&mut self, alpha: f64, n: usize) -> Vec<f64> {
        let gamma = Gamma::new(alpha, 1.0).expect("positive concentration");
        let draws: Vec<f64> = (0..n).map(|_| gamma.sample(&mut self.0).max(1e-300)).collect();
        let total: f64 = draws.iter().sum();
        draws.into_iter().map(|g| g / total).collect()
    }
}
