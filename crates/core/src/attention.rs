use serde::{Deserialize, Serialize};

use crate::chunks::Chunk;
use crate::profile::AttentionProfile;

/// Attention heatmap showing how well content aligns with attention patterns
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionHeatmap {
    /// Per-chunk attention data
    pub entries: Vec<HeatmapEntry>,
    /// Overall attention alignment score (0.0-1.0)
    pub alignment_score: f64,
    /// Total estimated tokens
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeatmapEntry {
    /// Chunk index
    pub index: usize,
    /// Normalized position (0.0-1.0)
    pub position: f64,
    /// Attention weight at this position (from profile)
    pub attention_weight: f64,
    /// Content importance (from TF-IDF)
    pub content_importance: f64,
    /// Alignment: how well importance matches attention
    /// Positive = good (important content in high-attention zone)
    /// Negative = bad (important content in low-attention zone)
    pub alignment: f64,
    /// Visual heat level for rendering (0-9)
    pub heat_level: u8,
    /// Chunk label if available
    pub label: Option<String>,
    /// Token estimate
    pub tokens: usize,
}

impl AttentionHeatmap {
    /// Build heatmap from scored chunks and an attention profile
    pub fn build(chunks: &[Chunk], profile: &AttentionProfile) -> Self {
        if chunks.is_empty() {
            return Self {
                entries: vec![],
                alignment_score: 0.0,
                total_tokens: 0,
            };
        }

        let total_tokens: usize = chunks.iter().map(|c| c.token_estimate).sum();
        let weights = profile.generate_weights(chunks.len());

        let mut entries = Vec::with_capacity(chunks.len());
        let mut alignment_sum = 0.0;
        let mut weight_sum = 0.0;

        for (i, chunk) in chunks.iter().enumerate() {
            let position = if chunks.len() > 1 {
                i as f64 / (chunks.len() - 1) as f64
            } else {
                0.5
            };

            let attention_weight = weights[i];
            let importance = chunk.importance;

            // Alignment: product of importance and attention weight
            // High importance + high attention = good alignment
            // High importance + low attention = misalignment (waste)
            let alignment = importance * attention_weight;
            alignment_sum += alignment;
            weight_sum += attention_weight * attention_weight.max(importance);

            // Heat level: 0-9 scale based on attention_weight * importance interaction
            let heat = ((importance * attention_weight * 18.0).sqrt().min(9.0)) as u8;

            entries.push(HeatmapEntry {
                index: i,
                position,
                attention_weight,
                content_importance: importance,
                alignment,
                heat_level: heat,
                label: chunk.label.clone(),
                tokens: chunk.token_estimate,
            });
        }

        // Alignment score: how much of the total potential alignment is achieved
        let alignment_score = if weight_sum > 0.0 {
            (alignment_sum / weight_sum).clamp(0.0, 1.0)
        } else {
            0.0
        };

        Self {
            entries,
            alignment_score,
            total_tokens,
        }
    }

    /// Render a simple terminal heatmap
    pub fn render_terminal(&self) -> String {
        let heat_chars = ['░', '░', '▒', '▒', '▓', '▓', '█', '█', '█', '█'];
        let mut output = String::new();
        output.push_str(&format!(
            "Attention Heatmap | Alignment: {:.1}% | Tokens: {}\n",
            self.alignment_score * 100.0,
            self.total_tokens
        ));
        output.push_str(&"─".repeat(60));
        output.push('\n');

        for entry in &self.entries {
            let heat_char = heat_chars[entry.heat_level as usize];
            let bar_len = (entry.attention_weight * 30.0).round() as usize;
            let bar: String = std::iter::repeat(heat_char).take(bar_len).collect();

            let default_label = format!("chunk_{}", entry.index);
            let label = entry
                .label
                .as_deref()
                .unwrap_or(&default_label);
            let label_short = if label.len() > 20 {
                &label[..20]
            } else {
                label
            };

            output.push_str(&format!(
                "{:>3} {:20} |{}| imp:{:.2} att:{:.2}\n",
                entry.index,
                label_short,
                bar,
                entry.content_importance,
                entry.attention_weight,
            ));
        }

        output.push_str(&"─".repeat(60));
        output.push('\n');
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunks::{ChunkStrategy, Chunker};
    use crate::profile::ModelFamily;
    use crate::tfidf::TfIdfScorer;

    #[test]
    fn test_heatmap_build() {
        let text = "Important first section with key details.\n\nMiddle filler content nothing special.\n\nCritical closing with action items.";
        let chunker = Chunker::new(ChunkStrategy::Paragraph);
        let mut chunks = chunker.chunk(text);
        TfIdfScorer::score(&mut chunks);

        let profile = AttentionProfile::default_for(ModelFamily::Claude);
        let heatmap = AttentionHeatmap::build(&chunks, &profile);

        assert_eq!(heatmap.entries.len(), 3);
        assert!(heatmap.alignment_score >= 0.0 && heatmap.alignment_score <= 1.0);
        // First position should have higher attention weight (primacy)
        assert!(heatmap.entries[0].attention_weight > heatmap.entries[1].attention_weight);
    }
}
