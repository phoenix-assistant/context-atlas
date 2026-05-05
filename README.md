# Context Atlas

**Structural context optimizer for LLMs** — analyze, score, and restructure your context for maximum model attention.

[![CI](https://github.com/phoenix-assistant/context-atlas/actions/workflows/ci.yml/badge.svg)](https://github.com/phoenix-assistant/context-atlas/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## The Problem

LLMs suffer from **positional attention bias** — information in the middle of long contexts gets 20-40% less attention than content at the beginning or end ([Liu et al., 2024](https://arxiv.org/abs/2307.03172)). At scale:

- **Dead zones:** ~30-40% of a 256K context receives near-zero effective attention
- **Cost waste:** 35% structural waste × $3/M tokens × 10K calls/day = **$5,200/day burned**
- **No visibility:** Zero feedback on whether assembled context is actually attended to

Every tool optimizes *what* goes in. None optimize *how it's organized*.

**Context Atlas fixes the structure.**

## Features

- 🔍 **Analyze** — Detect dead zones, redundancy, and structural issues
- 📊 **Score** — Health score (0-100) with actionable diagnostics
- ⚡ **Optimize** — Restructure context for maximum attention coverage
- 🧠 **Model-aware** — Profiles for Claude, GPT, Gemini, Llama (each has different attention patterns)
- 🗺️ **Heatmap** — Visualize attention distribution across your context
- 🔄 **Redundancy detection** — Find and deduplicate repeated information

## Quick Start

### Install from source

```bash
cargo install --git https://github.com/phoenix-assistant/context-atlas.git
```

### Or download a binary

Grab the latest from [Releases](https://github.com/phoenix-assistant/context-atlas/releases).

### First command

```bash
# Analyze a context file
context-atlas analyze my-context.txt --model claude

# Get a health score
context-atlas score my-context.txt

# Optimize and output restructured context
context-atlas optimize my-context.txt --model claude -o optimized.txt
```

## CLI Reference

```
context-atlas <COMMAND>

Commands:
  analyze    Analyze context for structural issues
  score      Calculate context health score (0-100)
  optimize   Restructure context for better attention
  heatmap    Generate attention heatmap visualization

Options:
  -m, --model <MODEL>           Model family: claude, gpt, gemini, llama [default: claude]
  -f, --format <FORMAT>         Output format: text, json [default: text]
  -c, --chunk-strategy <STRAT>  Chunking: paragraph, section, fixed [default: paragraph]
      --profile <PATH>          Custom profile YAML file
```

### Examples

```bash
# JSON output for CI integration
context-atlas analyze context.txt --model gpt --format json

# Use custom attention profile
context-atlas analyze context.txt --profile profiles/claude.yaml

# Score with section-based chunking
context-atlas score large-doc.txt --chunk-strategy section

# Optimize for Gemini's attention pattern
context-atlas optimize rag-output.txt --model gemini -o optimized.txt
```

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   context-atlas CLI                   │
├─────────────────────────────────────────────────────┤
│                                                       │
│  ┌──────────┐  ┌──────────┐  ┌───────────────────┐  │
│  │ Chunker  │→ │ Analyzer │→ │ Report Generator  │  │
│  └──────────┘  └──────────┘  └───────────────────┘  │
│       │              │                                │
│       ▼              ▼                                │
│  ┌──────────┐  ┌──────────────┐                      │
│  │ TF-IDF   │  │ Dead Zone    │                      │
│  │ Scorer   │  │ Detector     │                      │
│  └──────────┘  └──────────────┘                      │
│       │              │                                │
│       ▼              ▼                                │
│  ┌──────────┐  ┌──────────────┐                      │
│  │Redundancy│  │  Optimizer   │                      │
│  │ Detector │  │ (reorder)    │                      │
│  └──────────┘  └──────────────┘                      │
│                      │                                │
│                      ▼                                │
│              ┌──────────────┐                         │
│              │   Attention  │                         │
│              │   Profiles   │                         │
│              └──────────────┘                         │
│                                                       │
├─────────────────────────────────────────────────────┤
│  crates/core    crates/cli    crates/profiles        │
└─────────────────────────────────────────────────────┘
```

## Model Profiles

Each model family has different attention patterns. Profiles define:

| Parameter | Description |
|-----------|-------------|
| `primacy_strength` | How strongly the model attends to the beginning (0-1) |
| `recency_strength` | How strongly the model attends to the end (0-1) |
| `middle_floor` | Minimum attention in the middle zone (lower = worse dead zone) |
| `primacy_decay_rate` | How quickly primacy attention drops off |
| `recency_rise_rate` | How quickly recency attention ramps up |

### Built-in profiles

| Model | Primacy | Recency | Middle Floor | Notes |
|-------|---------|---------|--------------|-------|
| Claude | 0.92 | 0.88 | 0.35 | Strong primacy, good recency |
| GPT | 0.88 | 0.85 | 0.40 | More balanced, higher floor |
| Gemini | 0.85 | 0.90 | 0.38 | Strongest recency |
| Llama | 0.90 | 0.82 | 0.30 | Deepest middle dead zone |

Custom profiles: create a YAML file and pass `--profile path/to/profile.yaml`.

## SDK (Coming Soon)

### Python

```python
from context_atlas import analyze, optimize

report = analyze("my-context.txt", model="claude")
print(report.health_score)  # 0-100
print(report.dead_zones)    # List of low-attention regions

optimized = optimize("my-context.txt", model="claude")
optimized.save("output.txt")
```

### TypeScript

```typescript
import { analyze, optimize } from 'context-atlas';

const report = await analyze('my-context.txt', { model: 'claude' });
console.log(report.healthScore);

const optimized = await optimize('my-context.txt', { model: 'claude' });
await optimized.save('output.txt');
```

> Python and TypeScript bindings are under development. See `bindings/` for progress.

## MCP Server (Coming Soon)

Context Atlas will be available as an MCP server for direct integration with Claude, Cursor, and other MCP-compatible tools.

```json
{
  "mcpServers": {
    "context-atlas": {
      "command": "context-atlas",
      "args": ["mcp-serve"]
    }
  }
}
```

> See `mcp-server/` for implementation progress.

## Comparison

| Feature | Context Atlas | context-mode | TokenOptimizer | Manual |
|---------|:---:|:---:|:---:|:---:|
| Structural analysis | ✅ | ❌ | ❌ | ❌ |
| Attention heatmap | ✅ | ❌ | ❌ | ❌ |
| Dead zone detection | ✅ | ❌ | ❌ | ❌ |
| Redundancy detection | ✅ | ❌ | ❌ | ❌ |
| Auto-restructure | ✅ | ❌ | ❌ | ❌ |
| Model-specific profiles | ✅ | ❌ | ❌ | ❌ |
| Token reduction | ❌ | ✅ | ✅ | ✅ |
| Context selection | ❌ | ✅ | ❌ | ✅ |
| Health scoring | ✅ | ❌ | ❌ | ❌ |

Context Atlas is **complementary** — use it *after* selecting/compressing context to optimize the final structure.

## Docker

```bash
docker compose up --build
# Then:
docker run --rm -v $(pwd)/examples:/data context-atlas analyze /data/simple-context.txt
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, testing, and PR guidelines.

## License

MIT — see [LICENSE](LICENSE).
