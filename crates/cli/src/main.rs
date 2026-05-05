use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use colored::*;

use context_atlas_core::{
    AttentionHeatmap, AttentionProfile, Chunk, ChunkStrategy, Chunker, ContextHealthScore,
    DeadZoneDetector, ModelFamily, OptimizeConfig, Optimizer, RedundancyDetector, Report,
};
use context_atlas_core::tfidf::TfIdfScorer;

#[derive(Parser)]
#[command(name = "context-atlas")]
#[command(about = "Structural context optimizer for LLMs — analyze, score, and optimize your context")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Analyze context for structural issues
    Analyze {
        /// Input file path
        input: PathBuf,
        /// Model family (claude, gpt, gemini, llama)
        #[arg(short, long, default_value = "claude")]
        model: String,
        /// Output format (text, json)
        #[arg(short, long, default_value = "text")]
        format: String,
        /// Chunking strategy (paragraph, section, fixed)
        #[arg(short, long, default_value = "paragraph")]
        chunk_strategy: String,
        /// Custom profile YAML file
        #[arg(long)]
        profile: Option<PathBuf>,
    },
    /// Get context health score
    Score {
        /// Input file path
        input: PathBuf,
        /// Model family
        #[arg(short, long, default_value = "claude")]
        model: String,
        /// Chunking strategy
        #[arg(short, long, default_value = "paragraph")]
        chunk_strategy: String,
    },
    /// Optimize context ordering for better attention alignment
    Optimize {
        /// Input file path
        input: PathBuf,
        /// Model family
        #[arg(short, long, default_value = "claude")]
        model: String,
        /// Output file (optimized context)
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Optimization mode (fast, default, thorough)
        #[arg(long, default_value = "default")]
        mode: String,
        /// Pin first chunk (don't move system prompts)
        #[arg(long)]
        pin_first: bool,
        /// Pin last chunk
        #[arg(long)]
        pin_last: bool,
        /// Chunking strategy
        #[arg(short, long, default_value = "paragraph")]
        chunk_strategy: String,
    },
    /// Compare original vs optimized context
    Diff {
        /// Original input file
        original: PathBuf,
        /// Optimized input file
        optimized: PathBuf,
        /// Model family
        #[arg(short, long, default_value = "claude")]
        model: String,
    },
    /// Display attention heatmap in terminal
    Heatmap {
        /// Input file path
        input: PathBuf,
        /// Model family
        #[arg(short, long, default_value = "claude")]
        model: String,
        /// Chunking strategy
        #[arg(short, long, default_value = "paragraph")]
        chunk_strategy: String,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Analyze {
            input,
            model,
            format,
            chunk_strategy,
            profile,
        } => cmd_analyze(input, &model, &format, &chunk_strategy, profile),
        Commands::Score {
            input,
            model,
            chunk_strategy,
        } => cmd_score(input, &model, &chunk_strategy),
        Commands::Optimize {
            input,
            model,
            output,
            mode,
            pin_first,
            pin_last,
            chunk_strategy,
        } => cmd_optimize(input, &model, output, &mode, pin_first, pin_last, &chunk_strategy),
        Commands::Diff {
            original,
            optimized,
            model,
        } => cmd_diff(original, optimized, &model),
        Commands::Heatmap {
            input,
            model,
            chunk_strategy,
        } => cmd_heatmap(input, &model, &chunk_strategy),
    }
}

fn load_and_chunk(path: &PathBuf, strategy_str: &str) -> Result<(String, Vec<Chunk>)> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("Failed to read file: {}", path.display()))?;

    let strategy = match strategy_str {
        "section" => ChunkStrategy::Section,
        "fixed" => ChunkStrategy::FixedSize,
        _ => ChunkStrategy::Paragraph,
    };

    let chunker = Chunker::new(strategy);
    let mut chunks = chunker.chunk(&text);
    TfIdfScorer::score(&mut chunks);

    Ok((text, chunks))
}

fn get_profile(model_str: &str, profile_path: Option<PathBuf>) -> Result<AttentionProfile> {
    if let Some(path) = profile_path {
        let yaml = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read profile: {}", path.display()))?;
        return AttentionProfile::from_yaml(&yaml);
    }

    let family: ModelFamily = model_str.parse()?;
    Ok(AttentionProfile::default_for(family))
}

fn cmd_analyze(
    input: PathBuf,
    model: &str,
    format: &str,
    chunk_strategy: &str,
    profile_path: Option<PathBuf>,
) -> Result<()> {
    let (_, chunks) = load_and_chunk(&input, chunk_strategy)?;
    let profile = get_profile(model, profile_path)?;

    let health = ContextHealthScore::compute(&chunks, &profile);
    let heatmap = AttentionHeatmap::build(&chunks, &profile);
    let dead_zones = DeadZoneDetector::new().detect(&chunks, &profile);
    let redundancy_clusters = RedundancyDetector::new().detect(&chunks);

    let total_tokens: usize = chunks.iter().map(|c| c.token_estimate).sum();

    let report = Report {
        model: model.to_string(),
        total_tokens,
        num_chunks: chunks.len(),
        health,
        heatmap,
        dead_zones,
        redundancy_clusters,
        optimization: None,
    };

    match format {
        "json" => println!("{}", report.to_json()?),
        _ => println!("{}", report.render_summary()),
    }

    Ok(())
}

fn cmd_score(input: PathBuf, model: &str, chunk_strategy: &str) -> Result<()> {
    let (_, chunks) = load_and_chunk(&input, chunk_strategy)?;
    let family: ModelFamily = model.parse()?;
    let profile = AttentionProfile::default_for(family);
    let health = ContextHealthScore::compute(&chunks, &profile);

    let color = match health.score {
        80..=100 => "green",
        60..=79 => "yellow",
        _ => "red",
    };

    let score_str = format!("{}", health.score);
    let colored_score = match color {
        "green" => score_str.green(),
        "yellow" => score_str.yellow(),
        _ => score_str.red(),
    };

    println!(
        "Context Health: {} / 100 ({}) [model: {}]",
        colored_score, health.grade, model
    );
    println!(
        "  Attention: {:.0}%  Redundancy: {:.0}%  Coherence: {:.0}%  Density: {:.0}%",
        health.breakdown.attention_alignment * 100.0,
        health.breakdown.redundancy_score * 100.0,
        health.breakdown.coherence_score * 100.0,
        health.breakdown.density_balance * 100.0,
    );

    Ok(())
}

fn cmd_optimize(
    input: PathBuf,
    model: &str,
    output: Option<PathBuf>,
    mode: &str,
    pin_first: bool,
    pin_last: bool,
    chunk_strategy: &str,
) -> Result<()> {
    let (_, chunks) = load_and_chunk(&input, chunk_strategy)?;
    let family: ModelFamily = model.parse()?;
    let profile = AttentionProfile::default_for(family);

    let mut config = match mode {
        "fast" => OptimizeConfig::fast(),
        "thorough" => OptimizeConfig::thorough(),
        _ => OptimizeConfig::default(),
    };
    config.pin_first = pin_first;
    config.pin_last = pin_last;

    let optimizer = Optimizer::new(config);
    let result = optimizer.optimize(&chunks, &profile);

    println!(
        "{}",
        "✨ Optimization Complete".green().bold()
    );
    println!(
        "  Score: {:.4} → {:.4} ({:+.1}%)",
        result.score_before, result.score_after, result.improvement_pct
    );
    println!("  Iterations: {}", result.iterations_used);

    let optimized_text = Optimizer::reconstruct_text(&chunks, &result.new_order);

    if let Some(out_path) = output {
        fs::write(&out_path, &optimized_text)
            .with_context(|| format!("Failed to write output: {}", out_path.display()))?;
        println!("  Output: {}", out_path.display());
    } else {
        println!("\n--- Optimized Output ---\n");
        println!("{}", optimized_text);
    }

    Ok(())
}

fn cmd_diff(original: PathBuf, optimized: PathBuf, model: &str) -> Result<()> {
    let (_, orig_chunks) = load_and_chunk(&original, "paragraph")?;
    let (_, opt_chunks) = load_and_chunk(&optimized, "paragraph")?;
    let family: ModelFamily = model.parse()?;
    let profile = AttentionProfile::default_for(family);

    let orig_health = ContextHealthScore::compute(&orig_chunks, &profile);
    let opt_health = ContextHealthScore::compute(&opt_chunks, &profile);

    println!("{}", "Context Atlas Diff".bold());
    println!("─────────────────────────────────────");
    println!(
        "Original:  {} / 100 ({})",
        orig_health.score, orig_health.grade
    );
    println!(
        "Optimized: {} / 100 ({})",
        opt_health.score, opt_health.grade
    );

    let diff = opt_health.score as i32 - orig_health.score as i32;
    let diff_str = if diff > 0 {
        format!("+{}", diff).green().to_string()
    } else if diff < 0 {
        format!("{}", diff).red().to_string()
    } else {
        "0".yellow().to_string()
    };
    println!("Change:    {} points", diff_str);

    println!("\nComponent Comparison:");
    println!(
        "  Attention:  {:.0}% → {:.0}%",
        orig_health.breakdown.attention_alignment * 100.0,
        opt_health.breakdown.attention_alignment * 100.0,
    );
    println!(
        "  Redundancy: {:.0}% → {:.0}%",
        orig_health.breakdown.redundancy_score * 100.0,
        opt_health.breakdown.redundancy_score * 100.0,
    );
    println!(
        "  Coherence:  {:.0}% → {:.0}%",
        orig_health.breakdown.coherence_score * 100.0,
        opt_health.breakdown.coherence_score * 100.0,
    );
    println!(
        "  Density:    {:.0}% → {:.0}%",
        orig_health.breakdown.density_balance * 100.0,
        opt_health.breakdown.density_balance * 100.0,
    );

    Ok(())
}

fn cmd_heatmap(input: PathBuf, model: &str, chunk_strategy: &str) -> Result<()> {
    let (_, chunks) = load_and_chunk(&input, chunk_strategy)?;
    let family: ModelFamily = model.parse()?;
    let profile = AttentionProfile::default_for(family);

    let heatmap = AttentionHeatmap::build(&chunks, &profile);
    println!("{}", heatmap.render_terminal());

    Ok(())
}
