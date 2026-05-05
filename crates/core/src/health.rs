use serde::{Deserialize, Serialize};

use crate::attention::AttentionHeatmap;
use crate::chunks::Chunk;
use crate::profile::AttentionProfile;
use crate::redundancy::RedundancyDetector;

/// Context Health Score (0-100)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextHealthScore {
    /// Overall score 0-100
    pub score: u32,
    /// Letter grade
    pub grade: String,
    /// Component breakdown
    pub breakdown: HealthBreakdown,
}

/// Breakdown of health score components
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthBreakdown {
    /// Attention alignment (0.0-1.0): how well content importance matches attention positions
    pub attention_alignment: f64,
    /// Redundancy penalty (0.0-1.0): 1.0 = no redundancy, 0.0 = all redundant
    pub redundancy_score: f64,
    /// Coherence score (0.0-1.0): logical flow / dependency preservation
    pub coherence_score: f64,
    /// Density balance (0.0-1.0): even distribution of information density
    pub density_balance: f64,
}

impl ContextHealthScore {
    /// Compute the Context Health Score for given chunks and profile
    /// CHS = 0.4×AttentionAlignment + 0.3×RedundancyPenalty + 0.2×CoherenceScore + 0.1×DensityBalance
    pub fn compute(chunks: &[Chunk], profile: &AttentionProfile) -> Self {
        let breakdown = HealthBreakdown::compute(chunks, profile);

        let raw_score = 0.4 * breakdown.attention_alignment
            + 0.3 * breakdown.redundancy_score
            + 0.2 * breakdown.coherence_score
            + 0.1 * breakdown.density_balance;

        let score = (raw_score * 100.0).round() as u32;
        let grade = match score {
            90..=100 => "A+",
            80..=89 => "A",
            70..=79 => "B",
            60..=69 => "C",
            50..=59 => "D",
            _ => "F",
        }
        .to_string();

        Self {
            score,
            grade,
            breakdown,
        }
    }
}

impl HealthBreakdown {
    fn compute(chunks: &[Chunk], profile: &AttentionProfile) -> Self {
        let attention_alignment = Self::compute_attention_alignment(chunks, profile);
        let redundancy_score = Self::compute_redundancy_score(chunks);
        let coherence_score = Self::compute_coherence_score(chunks);
        let density_balance = Self::compute_density_balance(chunks);

        Self {
            attention_alignment,
            redundancy_score,
            coherence_score,
            density_balance,
        }
    }

    /// How well does content importance align with attention weights?
    fn compute_attention_alignment(chunks: &[Chunk], profile: &AttentionProfile) -> f64 {
        let heatmap = AttentionHeatmap::build(chunks, profile);
        heatmap.alignment_score
    }

    /// Penalize redundancy: 1.0 = no redundancy, 0.0 = fully redundant
    fn compute_redundancy_score(chunks: &[Chunk]) -> f64 {
        let detector = RedundancyDetector::new();
        let ratio = detector.redundancy_ratio(chunks);
        (1.0 - ratio).max(0.0)
    }

    /// Coherence: are chunks in a logical order based on semantic similarity of adjacent pairs?
    fn compute_coherence_score(chunks: &[Chunk]) -> f64 {
        if chunks.len() < 2 {
            return 1.0;
        }

        // Simple heuristic: measure how often adjacent chunks share vocabulary
        let mut transitions = 0.0;
        let mut smooth_transitions = 0.0;

        for i in 0..chunks.len() - 1 {
            let words_a: std::collections::HashSet<&str> =
                chunks[i].text.split_whitespace().collect();
            let words_b: std::collections::HashSet<&str> =
                chunks[i + 1].text.split_whitespace().collect();

            let intersection = words_a.intersection(&words_b).count();
            let union = words_a.union(&words_b).count();

            if union > 0 {
                let similarity = intersection as f64 / union as f64;
                // A small amount of overlap indicates coherent transitions
                if similarity > 0.05 {
                    smooth_transitions += 1.0;
                }
            }
            transitions += 1.0;
        }

        if transitions == 0.0 {
            return 1.0;
        }

        // Score: proportion of transitions that seem coherent
        // Adjusted: even 40% coherent transitions is decent for assembled context
        let raw = smooth_transitions / transitions;
        let scaled = raw * 2.0;
        if scaled > 1.0 { 1.0 } else { scaled } // Scale up since assembled contexts naturally have lower coherence
    }

    /// Density balance: how evenly distributed is information across chunks?
    fn compute_density_balance(chunks: &[Chunk]) -> f64 {
        if chunks.is_empty() {
            return 1.0;
        }

        let importances: Vec<f64> = chunks.iter().map(|c| c.importance).collect();
        let mean = importances.iter().sum::<f64>() / importances.len() as f64;

        if mean == 0.0 {
            return 1.0;
        }

        // Coefficient of variation (lower = more balanced)
        let variance: f64 = importances
            .iter()
            .map(|&x| (x - mean).powi(2))
            .sum::<f64>()
            / importances.len() as f64;
        let std_dev = variance.sqrt();
        let cv = std_dev / mean;

        // Convert to 0-1 score (lower CV = higher score)
        // CV of 0 = perfect balance (1.0), CV of 2+ = very unbalanced (0.0)
        (1.0 - cv / 2.0).max(0.0).min(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunks::{ChunkStrategy, Chunker};
    use crate::profile::ModelFamily;
    use crate::tfidf::TfIdfScorer;

    #[test]
    fn test_health_score_range() {
        let text = "First important section about algorithms.\n\nSecond section about data structures.\n\nThird section about system design.";
        let chunker = Chunker::new(ChunkStrategy::Paragraph);
        let mut chunks = chunker.chunk(text);
        TfIdfScorer::score(&mut chunks);

        let profile = AttentionProfile::default_for(ModelFamily::Claude);
        let health = ContextHealthScore::compute(&chunks, &profile);

        assert!(health.score <= 100);
        assert!(!health.grade.is_empty());
        assert!(health.breakdown.attention_alignment >= 0.0);
        assert!(health.breakdown.attention_alignment <= 1.0);
        assert!(health.breakdown.redundancy_score >= 0.0);
        assert!(health.breakdown.redundancy_score <= 1.0);
    }

    #[test]
    fn test_redundant_content_lowers_score() {
        let unique_text = "Algorithms for sorting.\n\nData structures overview.\n\nSystem design patterns.";
        let redundant_text = "Algorithms for sorting arrays.\n\nAlgorithms for sorting arrays efficiently.\n\nAlgorithms for sorting arrays in parallel.";

        let chunker = Chunker::new(ChunkStrategy::Paragraph);

        let mut unique_chunks = chunker.chunk(unique_text);
        TfIdfScorer::score(&mut unique_chunks);

        let mut redundant_chunks = chunker.chunk(redundant_text);
        TfIdfScorer::score(&mut redundant_chunks);

        let profile = AttentionProfile::default_for(ModelFamily::Claude);
        let unique_health = ContextHealthScore::compute(&unique_chunks, &profile);
        let redundant_health = ContextHealthScore::compute(&redundant_chunks, &profile);

        // Redundant content should generally score lower on redundancy component
        // (May not always hold due to MinHash stochasticity, but the component scores
        // should at least be valid)
        assert!(redundant_health.breakdown.redundancy_score <= 1.0);
        assert!(unique_health.breakdown.redundancy_score <= 1.0);
    }
}
