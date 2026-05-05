use context_atlas_core::profile::{AttentionProfile, ModelFamily};

/// Load all built-in profiles
pub fn builtin_profiles() -> Vec<AttentionProfile> {
    vec![
        AttentionProfile::default_for(ModelFamily::Claude),
        AttentionProfile::default_for(ModelFamily::Gpt),
        AttentionProfile::default_for(ModelFamily::Gemini),
        AttentionProfile::default_for(ModelFamily::Llama),
    ]
}

/// Load a profile from a YAML string
pub fn load_profile(yaml: &str) -> anyhow::Result<AttentionProfile> {
    AttentionProfile::from_yaml(yaml)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_builtin_profiles_load() {
        let profiles = builtin_profiles();
        assert_eq!(profiles.len(), 4);
        for p in &profiles {
            let weights = p.generate_weights(10);
            assert_eq!(weights.len(), 10);
            let sum: f64 = weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-10);
        }
    }
}
