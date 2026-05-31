# deepresearch

An AI agent that plans, researches, and writes reports — entirely from the command line.

Give it a topic → it breaks it into subtopics → searches the web → reads sources → writes a structured markdown report.

## Demo

```
$ python agent.py "Impact of AI on software engineering jobs in 2025"

╭──── 🔬 Deep Research ────╮
│ Impact of AI on software │
│ engineering jobs in 2025  │
╰──────────────────────────╯

Phase 1: Planning
📋 Research Plan: AI's Impact on Software Engineering Employment
├── 1. Current AI coding tool adoption rates
│   └── 🔍 AI coding assistant adoption 2025 statistics
├── 2. Job market changes for developers
│   └── 🔍 software developer job market AI impact 2025
├── 3. New roles created by AI
│   └── 🔍 new software engineering roles AI 2025
└── 4. Expert predictions and industry outlook
    └── 🔍 expert predictions AI software engineering future

Phase 2: Researching
  ✓ Current AI coding tool adoption rates: 4 findings
  ✓ Job market changes for developers: 3 findings
  ✓ New roles created by AI: 5 findings
  ✓ Expert predictions and industry outlook: 4 findings

Phase 3: Writing Report

╭──── 📄 Report ────╮
│ # AI's Impact ... │
│ ...               │
╰───────────────────╯

Report saved to: reports/20260530_143022.md
```

## How It Works

```
User: "topic"
    │
    ▼
┌─────────────────────────────┐
│  Phase 1: PLAN              │
│  LLM creates research plan  │
│  → 3-6 subtopics            │
│  → search queries per topic  │
└──────────┬──────────────────┘
           ▼
┌─────────────────────────────┐
│  Phase 2: RESEARCH          │
│  For each subtopic:         │
│  → Search DuckDuckGo        │
│  → Scrape top 3 sources     │
│  → LLM extracts findings    │
└──────────┬──────────────────┘
           ▼
┌─────────────────────────────┐
│  Phase 3: WRITE             │
│  LLM synthesizes all        │
│  findings into a markdown   │
│  report with sources        │
└─────────────────────────────┘
```

Three LLM calls per subtopic + 1 for planning + 1 for writing = **~15-20 API calls total** for a normal-depth report.

## Install

```bash
git clone https://github.com/YOUR_USERNAME/deepresearch.git
cd deepresearch
pip install -r requirements.txt

# Set your OpenAI API key
set OPENAI_API_KEY=sk-your-key-here    # Windows
export OPENAI_API_KEY=sk-your-key-here  # Linux/Mac
```

## Usage

```bash
# Basic research
python agent.py "Your research topic here"

# Quick mode (3 subtopics, faster)
python agent.py "Topic" --depth quick

# Deep mode (5-6 subtopics, more thorough)
python agent.py "Topic" --depth deep

# Save to specific file
python agent.py "Topic" --output my-report.md

# Use a different model
python agent.py "Topic" --model gpt-4o-mini
```

## Examples

```bash
python agent.py "Compare PostgreSQL vs MongoDB for a startup in 2025"
python agent.py "State of WebAssembly adoption" --depth deep
python agent.py "Best practices for LLM prompt engineering" --output prompting-guide.md
python agent.py "Rust vs Go for backend services" --depth quick --model gpt-4o-mini
```

## Output

Reports are saved as markdown files in the `reports/` directory (auto-timestamped), or to a custom path with `--output`.

Each report includes:
- Executive summary
- Researched sections with specific findings
- Key takeaways
- Source URLs

## Tech Stack

| Component | What |
|-----------|------|
| Agent brain | OpenAI GPT-4o |
| Web search | DuckDuckGo HTML API |
| Content extraction | BeautifulSoup4 |
| Terminal UI | Rich |
| Output | Markdown |

## Cost

Roughly **$0.03–0.08** per report using GPT-4o (depending on depth). Use `--model gpt-4o-mini` for ~10x cheaper.

## License

MIT
