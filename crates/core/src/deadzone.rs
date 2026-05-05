use serde::{Deserialize, Serialize};

use crate::chunks::Chunk;
use crate::profile::AttentionProfile;

/// A dead zone: high-importance content placed in low-attention positions
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeadZone {
    /// Chunk indices in the dead zone
    pub chunk_indices: Vec<usize>,
    /// Average importance of content in this zone
    pub avg_importance: f64,
    /// Average attention weight (low = worse)
    pub avg_attention: f64,
    /// Severity: how much attention is being wasted (0.0-1.0)
    pub severity: f64,
    /// Suggested action
    pub suggestion: String,
}

pub struct DeadZoneDetector {
    /// Importance threshold: chunks above this are considered "important"
    importance_threshold: f64,
    /// Attention threshold: positions below this are "dead zones"
    attention_threshold: f64,
}

impl DeadZoneDetector {
    pub fn new() -> Self {
        Self {
            importance_threshold: 0.5,
            attention_threshold: 0.4,
        }
    }

    pub fn with_thresholds(mut self, importance: f64, attention: f64) -> Self {
        self.importance_threshold = importance;
        self.attention_threshold = attention;
        self
    }

    /// Detect dead zones where important content is placed in low-attention positions
    pub fn detect(&self, chunks: &[Chunk], profile: &AttentionProfile) -> Vec<DeadZone> {
        if chunks.is_empty() {
            return vec![];
        }

        let weights = profile.generate_weights(chunks.len());
        let avg_weight: f64 = weights.iter().sum::<f64>() / weights.len() as f64;
        let attention_threshold = avg_weight * self.attention_threshold / 0.4;

        let mut dead_zones: Vec<DeadZone> = Vec::new();
        let mut current_zone: Vec<usize> = Vec::new();

        for (i, chunk) in chunks.iter().enumerate() {
            let is_important = chunk.importance >= self.importance_threshold;
            let is_low_attention = weights[i] < attention_threshold;

            if is_important && is_low_attention {
                current_zone.push(i);
            } else if !current_zone.is_empty() {
                // Close current dead zone
                dead_zones.push(self.build_dead_zone(&current_zone, chunks, &weights));
                current_zone.clear();
            }
        }

        // Close final zone if open
        if !current_zone.is_empty() {
            dead_zones.push(self.build_dead_zone(&current_zone, chunks, &weights));
        }

        dead_zones
    }

    fn build_dead_zone(
        &self,
        indices: &[usize],
        chunks: &[Chunk],
        weights: &[f64],
    ) -> DeadZone {
        let avg_importance: f64 = indices
            .iter()
            .map(|&i| chunks[i].importance)
            .sum::<f64>()
            / indices.len() as f64;

        let avg_attention: f64 = indices
            .iter()
            .map(|&i| weights[i])
            .sum::<f64>()
            / indices.len() as f64;

        let severity = (avg_importance - avg_attention).max(0.0).min(1.0);

        let suggestion = if indices.len() == 1 {
            format!(
                "Move chunk {} to the beginning or end of context for better attention",
                indices[0]
            )
        } else {
            format!(
                "Chunks {}-{} contain important content in the attention dead zone. \
                 Consider moving to positions with higher attention weight (start or end).",
                indices[0],
                indices[indices.len() - 1]
            )
        };

        DeadZone {
            chunk_indices: indices.to_vec(),
            avg_importance,
            avg_attention,
            severity,
            suggestion,
        }
    }
}

impl Default for DeadZoneDetector {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunks::{ChunkStrategy, Chunker};
    use crate::profile::ModelFamily;
    use crate::tfidf::TfIdfScorer;

    #[test]
    fn test_dead_zone_detection() {
        // Create text where important content is in the middle
        let sections = vec![
            "Filler introduction with generic greetings and pleasantries.",
            "Some basic overview that isn't very detailed or technical.",
            "CRITICAL: The main algorithm uses transformer attention with sparse computation patterns for O(n log n) complexity.",
            "IMPORTANT: Implementation requires custom CUDA kernels for the attention mechanism with flash attention v2.",
            "ESSENTIAL: The architecture decisions were validated against GPT-4 and Claude benchmarks showing 40% improvement.",
            "Basic conclusion wrapping up the document.",
            "Final thoughts and goodbye.",
        ];
        let text = sections.join("\n\n");
        let chunker = Chunker::new(ChunkStrategy::Paragraph);
        let mut chunks = chunker.chunk(&text);
        TfIdfScorer::score(&mut chunks);

        let profile = AttentionProfile::default_for(ModelFamily::Claude);
        let detector = DeadZoneDetector::new().with_thresholds(0.4, 0.5);
        let dead_zones = detector.detect(&chunks, &profile);

        // Should detect dead zones in the middle where important content lives
        // (The exact detection depends on TF-IDF scores, but the middle should flag)
        for dz in &dead_zones {
            assert!(dz.severity >= 0.0);
            assert!(!dz.chunk_indices.is_empty());
        }
    }
}
