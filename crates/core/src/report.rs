use serde::{Deserialize, Serialize};

use crate::attention::AttentionHeatmap;
use crate::deadzone::DeadZone;
use crate::health::ContextHealthScore;
use crate::optimize::OptimizeResult;
use crate::redundancy::RedundancyCluster;

/// Full analysis report
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    /// Model family used for analysis
    pub model: String,
    /// Total tokens analyzed
    pub total_tokens: usize,
    /// Number of chunks
    pub num_chunks: usize,
    /// Context health score
    pub health: ContextHealthScore,
    /// Attention heatmap data
    pub heatmap: AttentionHeatmap,
    /// Detected dead zones
    pub dead_zones: Vec<DeadZone>,
    /// Redundancy clusters
    pub redundancy_clusters: Vec<RedundancyCluster>,
    /// Optimization result (if optimization was run)
    pub optimization: Option<OptimizeResult>,
}

impl Report {
    /// Render report as a human-readable summary
    pub fn render_summary(&self) -> String {
        let mut out = String::new();

        out.push_str(&format!("╭──────────────────────────────────────────╮\n"));
        out.push_str(&format!("│  Context Atlas Report                    │\n"));
        out.push_str(&format!("╰──────────────────────────────────────────╯\n\n"));

        out.push_str(&format!("Model:   {}\n", self.model));
        out.push_str(&format!("Tokens:  {} ({} chunks)\n", self.total_tokens, self.num_chunks));
        out.push_str(&format!("\n"));

        // Health Score
        out.push_str(&format!("Health Score: {} / 100 ({})\n", self.health.score, self.health.grade));
        out.push_str(&format!("  ├─ Attention Alignment: {:.1}%\n", self.health.breakdown.attention_alignment * 100.0));
        out.push_str(&format!("  ├─ Redundancy Score:    {:.1}%\n", self.health.breakdown.redundancy_score * 100.0));
        out.push_str(&format!("  ├─ Coherence Score:     {:.1}%\n", self.health.breakdown.coherence_score * 100.0));
        out.push_str(&format!("  └─ Density Balance:     {:.1}%\n", self.health.breakdown.density_balance * 100.0));

        // Dead Zones
        if !self.dead_zones.is_empty() {
            out.push_str(&format!("\n⚠️  Dead Zones Detected: {}\n", self.dead_zones.len()));
            for (i, dz) in self.dead_zones.iter().enumerate() {
                out.push_str(&format!(
                    "  {}. Chunks {:?} — severity: {:.0}% — {}\n",
                    i + 1,
                    dz.chunk_indices,
                    dz.severity * 100.0,
                    dz.suggestion
                ));
            }
        }

        // Redundancy
        if !self.redundancy_clusters.is_empty() {
            let total_redundant: usize = self.redundancy_clusters.iter().map(|c| c.redundant_tokens).sum();
            out.push_str(&format!("\n🔄 Redundancy Clusters: {} ({} redundant tokens)\n", self.redundancy_clusters.len(), total_redundant));
            for (i, cluster) in self.redundancy_clusters.iter().enumerate() {
                out.push_str(&format!(
                    "  {}. Chunks {:?} — {:.0}% similar — keep chunk {}\n",
                    i + 1,
                    cluster.chunk_indices,
                    cluster.avg_similarity * 100.0,
                    cluster.representative
                ));
            }
        }

        // Optimization
        if let Some(ref opt) = self.optimization {
            out.push_str(&format!("\n✨ Optimization Result:\n"));
            out.push_str(&format!("  Score: {:.4} → {:.4} (+{:.1}%)\n", opt.score_before, opt.score_after, opt.improvement_pct));
            out.push_str(&format!("  Iterations: {}\n", opt.iterations_used));
            out.push_str(&format!("  New order: {:?}\n", opt.new_order));
        }

        out
    }

    /// Serialize to JSON
    pub fn to_json(&self) -> anyhow::Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}
