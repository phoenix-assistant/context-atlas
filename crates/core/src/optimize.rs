use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::chunks::Chunk;
use crate::profile::AttentionProfile;

/// Configuration for the structural reordering optimizer
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizeConfig {
    /// Maximum iterations for simulated annealing
    pub max_iterations: usize,
    /// Initial temperature for annealing
    pub initial_temperature: f64,
    /// Cooling rate (0.0-1.0, higher = slower cooling)
    pub cooling_rate: f64,
    /// Weight for coherence constraint (penalizes breaking dependency order)
    pub coherence_weight: f64,
    /// Whether to preserve first chunk position (system prompts, etc.)
    pub pin_first: bool,
    /// Whether to preserve last chunk position
    pub pin_last: bool,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            max_iterations: 10_000,
            initial_temperature: 1.0,
            cooling_rate: 0.9995,
            coherence_weight: 0.3,
            pin_first: false,
            pin_last: false,
        }
    }
}

impl OptimizeConfig {
    pub fn fast() -> Self {
        Self {
            max_iterations: 1_000,
            initial_temperature: 0.8,
            cooling_rate: 0.995,
            ..Default::default()
        }
    }

    pub fn thorough() -> Self {
        Self {
            max_iterations: 50_000,
            initial_temperature: 1.5,
            cooling_rate: 0.99995,
            ..Default::default()
        }
    }
}

/// Result of optimization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizeResult {
    /// New ordering of chunk indices
    pub new_order: Vec<usize>,
    /// Score before optimization
    pub score_before: f64,
    /// Score after optimization
    pub score_after: f64,
    /// Improvement percentage
    pub improvement_pct: f64,
    /// Number of iterations used
    pub iterations_used: usize,
}

pub struct Optimizer {
    config: OptimizeConfig,
}

impl Optimizer {
    pub fn new(config: OptimizeConfig) -> Self {
        Self { config }
    }

    /// Optimize chunk ordering for maximum attention alignment.
    /// Uses simulated annealing for large contexts, greedy for small.
    pub fn optimize(
        &self,
        chunks: &[Chunk],
        profile: &AttentionProfile,
    ) -> OptimizeResult {
        if chunks.len() <= 2 {
            return OptimizeResult {
                new_order: (0..chunks.len()).collect(),
                score_before: self.score_ordering(chunks, &(0..chunks.len()).collect::<Vec<_>>(), profile),
                score_after: self.score_ordering(chunks, &(0..chunks.len()).collect::<Vec<_>>(), profile),
                improvement_pct: 0.0,
                iterations_used: 0,
            };
        }

        let initial_order: Vec<usize> = (0..chunks.len()).collect();
        let score_before = self.score_ordering(chunks, &initial_order, profile);

        let result = if chunks.len() <= 8 {
            self.optimize_greedy(chunks, profile)
        } else {
            self.optimize_annealing(chunks, profile)
        };

        let score_after = self.score_ordering(chunks, &result.0, profile);
        let improvement_pct = if score_before > 0.0 {
            ((score_after - score_before) / score_before) * 100.0
        } else {
            0.0
        };

        OptimizeResult {
            new_order: result.0,
            score_before,
            score_after,
            improvement_pct,
            iterations_used: result.1,
        }
    }

    /// Reorder chunks according to the optimization result
    pub fn reorder_chunks(chunks: &[Chunk], order: &[usize]) -> Vec<Chunk> {
        order
            .iter()
            .enumerate()
            .map(|(new_idx, &old_idx)| {
                let mut chunk = chunks[old_idx].clone();
                chunk.index = new_idx;
                chunk
            })
            .collect()
    }

    /// Reconstruct text from reordered chunks
    pub fn reconstruct_text(chunks: &[Chunk], order: &[usize]) -> String {
        order
            .iter()
            .map(|&i| chunks[i].text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    /// Score a given ordering: Σ(importance_i × attention_weight_i) - coherence_penalty
    fn score_ordering(
        &self,
        chunks: &[Chunk],
        order: &[usize],
        profile: &AttentionProfile,
    ) -> f64 {
        let n = order.len();
        if n == 0 {
            return 0.0;
        }

        let weights = profile.generate_weights(n);

        // Attention alignment score
        let alignment: f64 = order
            .iter()
            .enumerate()
            .map(|(pos, &chunk_idx)| chunks[chunk_idx].importance * weights[pos])
            .sum();

        // Coherence penalty: penalize moving chunks far from original position
        let coherence_penalty: f64 = order
            .iter()
            .enumerate()
            .map(|(new_pos, &orig_idx)| {
                let displacement = (new_pos as f64 - orig_idx as f64).abs();
                let normalized = displacement / n as f64;
                normalized * normalized // Quadratic penalty
            })
            .sum::<f64>()
            / n as f64;

        alignment - self.config.coherence_weight * coherence_penalty
    }

    /// Greedy optimization for small contexts (≤8 chunks)
    /// Tries all beneficial swaps repeatedly until no improvement
    fn optimize_greedy(
        &self,
        chunks: &[Chunk],
        profile: &AttentionProfile,
    ) -> (Vec<usize>, usize) {
        let mut order: Vec<usize> = (0..chunks.len()).collect();
        let mut best_score = self.score_ordering(chunks, &order, profile);
        let mut iterations = 0;
        let mut improved = true;

        while improved && iterations < 1000 {
            improved = false;
            for i in 0..order.len() {
                if self.config.pin_first && i == 0 {
                    continue;
                }
                for j in (i + 1)..order.len() {
                    if self.config.pin_last && j == order.len() - 1 {
                        continue;
                    }
                    // Try swap
                    order.swap(i, j);
                    let new_score = self.score_ordering(chunks, &order, profile);
                    iterations += 1;

                    if new_score > best_score {
                        best_score = new_score;
                        improved = true;
                    } else {
                        order.swap(i, j); // Swap back
                    }
                }
            }
        }

        (order, iterations)
    }

    /// Simulated annealing for large contexts
    fn optimize_annealing(
        &self,
        chunks: &[Chunk],
        profile: &AttentionProfile,
    ) -> (Vec<usize>, usize) {
        let mut rng = rand::thread_rng();
        let n = chunks.len();

        let mut current_order: Vec<usize> = (0..n).collect();
        let mut current_score = self.score_ordering(chunks, &current_order, profile);
        let mut best_order = current_order.clone();
        let mut best_score = current_score;
        let mut temperature = self.config.initial_temperature;

        let start_idx = if self.config.pin_first { 1 } else { 0 };
        let end_idx = if self.config.pin_last { n - 1 } else { n };

        for iteration in 0..self.config.max_iterations {
            if end_idx - start_idx < 2 {
                break;
            }

            // Generate neighbor: random swap or segment reverse
            let mut new_order = current_order.clone();
            let move_type = rng.gen_range(0..3);

            match move_type {
                0 => {
                    // Swap two random elements
                    let i = rng.gen_range(start_idx..end_idx);
                    let j = rng.gen_range(start_idx..end_idx);
                    new_order.swap(i, j);
                }
                1 => {
                    // Reverse a random segment
                    let i = rng.gen_range(start_idx..end_idx);
                    let j = rng.gen_range(start_idx..end_idx);
                    let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                    new_order[lo..=hi].reverse();
                }
                _ => {
                    // Move one element to a different position
                    let from = rng.gen_range(start_idx..end_idx);
                    let to = rng.gen_range(start_idx..end_idx);
                    let elem = new_order.remove(from);
                    new_order.insert(to, elem);
                }
            }

            let new_score = self.score_ordering(chunks, &new_order, profile);
            let delta = new_score - current_score;

            // Accept if better, or with probability based on temperature
            if delta > 0.0 || rng.gen::<f64>() < (delta / temperature).exp() {
                current_order = new_order;
                current_score = new_score;

                if current_score > best_score {
                    best_order = current_order.clone();
                    best_score = current_score;
                }
            }

            temperature *= self.config.cooling_rate;

            // Early termination if temperature is too low
            if temperature < 1e-10 {
                return (best_order, iteration + 1);
            }
        }

        (best_order, self.config.max_iterations)
    }
}

/// Parallel optimization: run multiple annealing passes and take the best
pub fn optimize_parallel(
    chunks: &[Chunk],
    profile: &AttentionProfile,
    config: OptimizeConfig,
    num_runs: usize,
) -> OptimizeResult {
    let results: Vec<OptimizeResult> = (0..num_runs)
        .into_par_iter()
        .map(|_| {
            let optimizer = Optimizer::new(config.clone());
            optimizer.optimize(chunks, profile)
        })
        .collect();

    results
        .into_iter()
        .max_by(|a, b| {
            a.score_after
                .partial_cmp(&b.score_after)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::ModelFamily;

    #[test]
    fn test_optimizer_improves_score() {
        // Create chunks where important ones are in the middle (suboptimal for Claude)
        let chunks = vec![
            Chunk { index: 0, text: "Low importance filler.".into(), token_estimate: 5, char_offset: 0, importance: 0.1, label: None },
            Chunk { index: 1, text: "More filler content.".into(), token_estimate: 5, char_offset: 30, importance: 0.15, label: None },
            Chunk { index: 2, text: "CRITICAL algorithm details.".into(), token_estimate: 5, char_offset: 60, importance: 0.95, label: None },
            Chunk { index: 3, text: "IMPORTANT implementation.".into(), token_estimate: 5, char_offset: 90, importance: 0.9, label: None },
            Chunk { index: 4, text: "Low priority notes.".into(), token_estimate: 5, char_offset: 120, importance: 0.2, label: None },
            Chunk { index: 5, text: "Generic filler again.".into(), token_estimate: 5, char_offset: 150, importance: 0.1, label: None },
        ];

        let profile = AttentionProfile::default_for(ModelFamily::Claude);
        let config = OptimizeConfig::default();
        let optimizer = Optimizer::new(config);
        let result = optimizer.optimize(&chunks, &profile);

        // Score should improve (important chunks moved to high-attention positions)
        assert!(result.score_after >= result.score_before);
        assert!(result.improvement_pct >= 0.0);
    }

    #[test]
    fn test_pin_first_preserved() {
        let chunks = vec![
            Chunk { index: 0, text: "System prompt.".into(), token_estimate: 5, char_offset: 0, importance: 0.5, label: None },
            Chunk { index: 1, text: "Important content.".into(), token_estimate: 5, char_offset: 20, importance: 0.9, label: None },
            Chunk { index: 2, text: "Filler.".into(), token_estimate: 5, char_offset: 40, importance: 0.1, label: None },
        ];

        let profile = AttentionProfile::default_for(ModelFamily::Claude);
        let config = OptimizeConfig { pin_first: true, ..Default::default() };
        let optimizer = Optimizer::new(config);
        let result = optimizer.optimize(&chunks, &profile);

        // First chunk should stay at position 0
        assert_eq!(result.new_order[0], 0);
    }
}
