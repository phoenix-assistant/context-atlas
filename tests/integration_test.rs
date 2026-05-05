use std::process::Command;
use std::path::Path;

fn binary_path() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent().unwrap()
        .parent().unwrap()
        .join("target/debug/context-atlas");
    path.to_string_lossy().to_string()
}

#[test]
fn test_cli_analyze_json() {
    let output = Command::new(binary_path())
        .args(["analyze", "examples/code-review-context.txt", "--model", "claude", "--format", "json"])
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap())
        .output()
        .expect("Failed to run CLI");

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("Invalid JSON output");
    assert!(json["health"]["score"].as_u64().unwrap() > 0);
    assert!(json["health"]["score"].as_u64().unwrap() <= 100);
    assert_eq!(json["model"], "claude");
}

#[test]
fn test_cli_score() {
    let output = Command::new(binary_path())
        .args(["score", "examples/research-assistant-context.txt", "--model", "gpt"])
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap())
        .output()
        .expect("Failed to run CLI");

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Context Health:"));
    assert!(stdout.contains("/ 100"));
}

#[test]
fn test_cli_optimize() {
    let output = Command::new(binary_path())
        .args(["optimize", "examples/code-review-context.txt", "--model", "claude", "--mode", "fast"])
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap())
        .output()
        .expect("Failed to run CLI");

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Optimization Complete"));
}

#[test]
fn test_cli_heatmap() {
    let output = Command::new(binary_path())
        .args(["heatmap", "examples/code-review-context.txt", "--model", "gemini"])
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap())
        .output()
        .expect("Failed to run CLI");

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Attention Heatmap"));
    assert!(stdout.contains("Alignment:"));
}

#[test]
fn test_cli_all_models() {
    for model in &["claude", "gpt", "gemini", "llama"] {
        let output = Command::new(binary_path())
            .args(["score", "examples/code-review-context.txt", "--model", model])
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap())
            .output()
            .expect("Failed to run CLI");

        assert!(output.status.success(), "Failed for model: {}", model);
    }
}

#[test]
fn test_cli_section_chunking() {
    let output = Command::new(binary_path())
        .args(["analyze", "examples/code-review-context.txt", "--model", "claude", "--chunk-strategy", "section", "--format", "json"])
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap())
        .output()
        .expect("Failed to run CLI");

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("Invalid JSON");
    assert!(json["num_chunks"].as_u64().unwrap() > 0);
}
