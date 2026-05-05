# Contributing to Context Atlas

Thanks for your interest in contributing! Here's how to get started.

## Development Setup

```bash
# Clone the repo
git clone https://github.com/phoenix-assistant/context-atlas.git
cd context-atlas

# Build
cargo build

# Run tests
cargo test

# Run benchmarks
cargo bench
```

## Project Structure

```
crates/
├── core/       # Main library (algorithms, scoring, optimization)
├── cli/        # CLI binary
└── profiles/   # Model attention profile definitions
```

## How to Contribute

### Bug Reports
- Use the GitHub issue templates
- Include: input file (or minimal reproduction), expected vs actual output, model used

### Feature Requests
- Open an issue with the "enhancement" label
- Describe the use case, not just the solution

### Code Contributions

1. Fork the repository
2. Create a feature branch (`git checkout -b feat/my-feature`)
3. Write tests for your changes
4. Ensure `cargo test` passes
5. Ensure `cargo clippy` passes with no warnings
6. Submit a PR

### Adding a New Model Profile

1. Create a YAML file in `profiles/` (see existing ones for format)
2. Add a variant to `ModelFamily` enum in `crates/core/src/profile.rs`
3. Add default profile parameters in `AttentionProfile::default_for()`
4. Add tests verifying the profile shape

## Code Style

- Follow standard Rust conventions
- Use `cargo fmt` before committing
- All public functions need doc comments
- Error handling: use `anyhow` for CLI, `thiserror` for library errors

## Testing

- Unit tests live alongside code (`#[cfg(test)]` modules)
- Integration tests in `tests/`
- Benchmarks in `crates/core/benches/`

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
