use serde::{Deserialize, Serialize};

/// Model family determines the attention profile shape
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelFamily {
    Claude,
    Gpt,
    Gemini,
    Llama,
    Custom,
}

impl std::fmt::Display for ModelFamily {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Claude => write!(f, "claude"),
            Self::Gpt => write!(f, "gpt"),
            Self::Gemini => write!(f, "gemini"),
            Self::Llama => write!(f, "llama"),
            Self::Custom => write!(f, "custom"),
        }
    }
}

impl std::str::FromStr for ModelFamily {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "claude" | "anthropic" => Ok(Self::Claude),
            "gpt" | "openai" | "chatgpt" => Ok(Self::Gpt),
            "gemini" | "google" => Ok(Self::Gemini),
            "llama" | "meta" | "llama3" => Ok(Self::Llama),
            "custom" => Ok(Self::Custom),
            _ => anyhow::bail!("Unknown model family: {s}. Use: claude, gpt, gemini, llama, custom"),
        }
    }
}

/// Attention profile defines positional attention weights for a model family.
/// Uses a U-curve with configurable primacy/recency strengths and middle decay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionProfile {
    pub name: String,
    pub family: ModelFamily,
    /// Strength of primacy effect (0.0-1.0). How much attention the beginning gets.
    pub primacy_strength: f64,
    /// Strength of recency effect (0.0-1.0). How much attention the end gets.
    pub recency_strength: f64,
    /// Middle decay factor (0.0-1.0). Lower = more attention lost in the middle.
    pub middle_floor: f64,
    /// How quickly attention drops from primacy region (steepness of decay)
    pub primacy_decay_rate: f64,
    /// How quickly attention rises toward recency region
    pub recency_rise_rate: f64,
}

impl AttentionProfile {
    /// Get the default profile for a model family
    pub fn default_for(family: ModelFamily) -> Self {
        match family {
            ModelFamily::Claude => Self {
                name: "claude-default".into(),
                family,
                primacy_strength: 0.92,
                recency_strength: 0.88,
                middle_floor: 0.35,
                primacy_decay_rate: 3.0,
                recency_rise_rate: 2.5,
            },
            ModelFamily::Gpt => Self {
                name: "gpt-default".into(),
                family,
                primacy_strength: 0.78,
                recency_strength: 0.95,
                middle_floor: 0.40,
                primacy_decay_rate: 2.5,
                recency_rise_rate: 3.5,
            },
            ModelFamily::Gemini => Self {
                name: "gemini-default".into(),
                family,
                primacy_strength: 0.80,
                recency_strength: 0.82,
                middle_floor: 0.55,
                primacy_decay_rate: 2.0,
                recency_rise_rate: 2.0,
            },
            ModelFamily::Llama => Self {
                name: "llama-default".into(),
                family,
                primacy_strength: 0.95,
                recency_strength: 0.65,
                middle_floor: 0.30,
                primacy_decay_rate: 3.5,
                recency_rise_rate: 1.5,
            },
            ModelFamily::Custom => Self {
                name: "custom-flat".into(),
                family,
                primacy_strength: 0.70,
                recency_strength: 0.70,
                middle_floor: 0.60,
                primacy_decay_rate: 1.5,
                recency_rise_rate: 1.5,
            },
        }
    }

    /// Load a custom profile from YAML
    pub fn from_yaml(yaml: &str) -> anyhow::Result<Self> {
        Ok(serde_yaml::from_str(yaml)?)
    }

    /// Compute the attention weight for a given normalized position (0.0 = start, 1.0 = end)
    pub fn attention_at(&self, position: f64) -> f64 {
        let position = position.clamp(0.0, 1.0);

        // Primacy component: exponential decay from start
        let primacy = self.primacy_strength * (-self.primacy_decay_rate * position).exp();

        // Recency component: exponential rise toward end
        let recency = self.recency_strength * (-self.recency_rise_rate * (1.0 - position)).exp();

        // Combine: max of (primacy, recency, floor)
        primacy.max(recency).max(self.middle_floor)
    }

    /// Generate attention weights for N positions
    pub fn generate_weights(&self, n: usize) -> Vec<f64> {
        if n == 0 {
            return vec![];
        }
        if n == 1 {
            return vec![1.0];
        }
        let weights: Vec<f64> = (0..n)
            .map(|i| {
                let pos = i as f64 / (n - 1) as f64;
                self.attention_at(pos)
            })
            .collect();

        // Normalize to sum to 1.0
        let sum: f64 = weights.iter().sum();
        if sum > 0.0 {
            weights.iter().map(|w| w / sum).collect()
        } else {
            vec![1.0 / n as f64; n]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_u_curve_shape() {
        let profile = AttentionProfile::default_for(ModelFamily::Claude);
        let weights = profile.generate_weights(100);

        // Start should be higher than middle
        assert!(weights[0] > weights[50]);
        // End should be higher than middle
        assert!(weights[99] > weights[50]);
        // Should sum to ~1.0
        let sum: f64 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_gpt_recency_bias() {
        let profile = AttentionProfile::default_for(ModelFamily::Gpt);
        let weights = profile.generate_weights(100);
        // GPT has stronger recency than primacy
        assert!(weights[99] > weights[0]);
    }

    #[test]
    fn test_llama_primacy_bias() {
        let profile = AttentionProfile::default_for(ModelFamily::Llama);
        let weights = profile.generate_weights(100);
        // Llama has stronger primacy than recency
        assert!(weights[0] > weights[99]);
    }

    #[test]
    fn test_gemini_flatter() {
        let claude = AttentionProfile::default_for(ModelFamily::Claude);
        let gemini = AttentionProfile::default_for(ModelFamily::Gemini);

        let claude_w = claude.generate_weights(100);
        let gemini_w = gemini.generate_weights(100);

        // Gemini middle should be higher than Claude middle (flatter)
        let claude_mid: f64 = claude_w[40..60].iter().sum::<f64>() / 20.0;
        let gemini_mid: f64 = gemini_w[40..60].iter().sum::<f64>() / 20.0;
        assert!(gemini_mid > claude_mid);
    }
}
