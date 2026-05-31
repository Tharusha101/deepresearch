"""
paper.py — Long-form research paper generator, built for overnight runs.

Features:
  - Token budget tracking synced from Groq API headers (authoritative)
  - Rate-limit-aware pacing tuned for llama-3.3-70b-versatile free tier
      (12 000 TPM / 1 000 RPM — no exposed daily cap)
  - --overnight mode: 12 sections, 4 research rounds, 15-min pace between
    sections, plus a full revision pass — spreads the run across ~5-6 hours
  - Checkpointing every section so Ctrl-C + --resume picks up exactly
  - Adaptive strategy degrades quality gracefully as budget fills
  - Numbered inline citations with a formatted References section

Usage:
    python paper.py "State of LLMs in 2025" --overnight
    python paper.py "..." --style survey --sections 8 --rounds 3
    python paper.py "..." --resume
    python paper.py --list
"""

from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.tree import Tree

from tools import WebSearchTool, WebScrapeTool

console = Console()

# ─── Strategy config ──────────────────────────────────────────────────────────

# Word-count targets per section at each strategy level
STRATEGY_WORDS = {
    "full":     "800-1200",
    "reduced":  "500-800",
    "minimal":  "300-500",
    "skeleton": "150-300",
}

# Max research rounds per strategy
STRATEGY_ROUNDS = {
    "full":     5,   # initial + gap + deep + critical + recent
    "reduced":  3,
    "minimal":  2,
    "skeleton": 1,
}

# ─── Prompts ──────────────────────────────────────────────────────────────────

PLANNER_SYSTEM = """You are a senior academic research planner. Given a topic, style, and target section count, produce a rigorous paper outline.

Return a JSON object with:
- "title": A precise, scholarly paper title
- "thesis": One sentence stating the paper's central argument or contribution
- "sections": list of exactly {n} sections, each containing:
  - "heading": Section heading
  - "purpose": One sentence on what this section establishes and why it matters
  - "search_queries": 4-5 specific, varied web search queries covering different angles
  - "key_questions": 3-4 precise questions this section must answer with evidence

Style guidelines:
- academic: Historical Context, Literature Review, 4-5 substantive body sections, Critical Analysis, Discussion, Conclusion
- survey:   Taxonomy/Overview, 6-8 distinct topic areas, Comparative Analysis, Open Problems, Future Directions
- technical: Theoretical Background, 3-4 Technical Deep-Dive sections, Experimental Evidence, Implementation Considerations, Limitations, Future Work

Rules:
- Every section must have a distinct, non-overlapping scope
- No filler sections — every section must advance the thesis
- Do NOT include Abstract or Introduction — generated last from completed sections
Return ONLY valid JSON, no markdown fences."""

RESEARCHER_SYSTEM = """You are a rigorous research analyst extracting evidence from web sources.

Return a JSON object with:
- "key_findings": list of 6-10 specific findings — each must include at least one of: a statistic, a date, an author/institution name, a direct measurement, or a named study
- "sources": list of source URLs actually used
- "summary": 3-4 sentence summary that synthesises the findings into a coherent narrative
- "consensus": one sentence on what experts broadly agree on in this area
- "contested": one sentence on what remains debated or uncertain

Be ruthlessly specific — "performance improved significantly" is useless; "accuracy increased from 72.3% to 89.1% on the MMLU benchmark (Brown et al., 2020)" is what you want.
Return ONLY valid JSON, no markdown fences."""

GAP_FINDER_SYSTEM = """You are a research gap analyst. Given current findings for a section, identify what important angles are still missing.

Return a JSON object with:
- "gaps": list of 2-4 specific missing aspects (be precise about what kind of evidence is absent)
- "follow_up_queries": list of 2-4 targeted search queries — each should address a different gap
- "critical_query": one search query specifically looking for criticism, limitations, or counter-evidence

Return ONLY valid JSON, no markdown fences."""

INTRO_WRITER_SYSTEM = """You are an expert academic writer. Write the Introduction of a research paper.

Requirements:
- Paragraph 1: Hook — open with the broader significance of this topic and why it matters now
- Paragraph 2: Problem statement — what gap, tension, or question motivates this paper
- Paragraph 3: Paper overview — one sentence per section explaining what each establishes and how it builds on the previous
- Paragraph 4: Contribution — what the reader will understand after reading this paper that they didn't before
- Target: 600-800 words, formal but engaging academic prose
- Do NOT use phrases like "This paper examines..." as your opening line

Write only the introduction body — no heading, no fences."""

ABSTRACT_WRITER_SYSTEM = """You are an expert academic writer. Write the Abstract for a research paper.

Requirements:
- Exactly 200-250 words — abstracts that are too short look thin
- Structure: (1) Context/motivation, (2) what this paper covers and how, (3) 3-4 key findings with specifics, (4) significance and implications
- No citations, no jargon without definition, no vague claims
- Every sentence must be independently informative — a reader should learn something new from each one

Write only the abstract text — no heading, no fences."""

SYNTHESIS_SYSTEM = """You are a senior academic editor performing a coherence review of a research paper.

You will be given all sections of a draft paper. Your task:
1. Write a 1-2 sentence transition paragraph to place BETWEEN each pair of sections, showing how they connect
2. Identify any terminology used inconsistently across sections and note the preferred term
3. Note any claims made in later sections that contradict earlier ones

Return a JSON object with:
- "transitions": dict mapping "SectionA → SectionB" to a 1-2 sentence transition paragraph
- "terminology": dict mapping inconsistent terms to the preferred unified term
- "contradictions": list of any contradictions found (or empty list)

Return ONLY valid JSON, no markdown fences."""

REVISER_SYSTEM = """You are a senior academic editor improving a draft section of a research paper.

You have access to:
1. The draft section text
2. All research findings for this section
3. Summaries of other sections (for cross-referencing)

Your task:
- Strengthen every claim with specific evidence from the findings
- Add cross-references to related sections where appropriate ("As established in the Background section...", "This connects to the limitations discussed later...")
- Replace vague language with precise, evidenced statements
- Improve paragraph structure: each paragraph should have a clear topic sentence, 2-3 supporting sentences with evidence, and a concluding sentence
- Target the same word count as the draft

Return only the revised section body — no heading, no fences."""


def _section_writer_prompt(words: str) -> str:
    return f"""You are an expert academic writer producing a section of a scholarly research paper.

Requirements:
- {words} words — hit this target, do not write less
- Each paragraph: topic sentence → 2-3 sentences of evidence/analysis → synthesis sentence
- Integrate findings as evidence for arguments, not as a list of facts
- Use hedged academic language for uncertain claims ("suggests", "evidence indicates", "it appears")
- Use direct language for well-established claims ("demonstrates", "establishes", "shows")
- Insert citation markers [1], [2] from the provided map — aim for at least one citation per paragraph
- Cross-reference other sections by heading name where relevant
- Do NOT add a References section
- Do NOT restate the heading — begin directly with the argument

Write only the section body as flowing, well-structured paragraphs."""


# ─── Token Budget ─────────────────────────────────────────────────────────────

def _h_int(headers: dict, key: str) -> int | None:
    """Parse an integer from a response header, return None if missing/invalid."""
    v = headers.get(key)
    try:
        return int(v) if v is not None else None
    except (ValueError, TypeError):
        return None


def _h_reset_secs(headers: dict, key: str) -> float | None:
    """Parse Groq reset headers like '1s', '30.5s', '1m30s' into seconds."""
    v = headers.get(key, "")
    try:
        v = v.strip()
        if "m" in v:
            m, s = v.rstrip("s").split("m")
            return int(m) * 60 + float(s or 0)
        if v.endswith("ms"):
            return float(v[:-2]) / 1000
        if v.endswith("s"):
            return float(v[:-1])
        return float(v)
    except (ValueError, AttributeError):
        return None


class TokenBudget:
    """
    Tracks token usage against your Groq daily quota.

    After each API call, sync_from_headers() is called with the raw response
    headers. Groq returns:
      x-ratelimit-limit-tokens-day      — your daily cap
      x-ratelimit-remaining-tokens-day  — authoritative remaining count

    When those headers are present the budget is pinned to Groq's reality.
    When they're absent (some tiers omit them) we fall back to local counting.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0
        self._lock = threading.Lock()
        self._synced_from_api = False  # True once we've seen a daily header

    def add(self, tokens: int) -> None:
        """Increment local counter (fallback when API headers lack daily info)."""
        with self._lock:
            if not self._synced_from_api:
                self.used += tokens

    def sync_from_headers(self, headers: dict) -> int:
        """
        Sync from Groq response headers. Returns tokens consumed in this call.
        If daily headers are present, `used` is set authoritatively from the API.
        """
        with self._lock:
            rem_day = _h_int(headers, "x-ratelimit-remaining-tokens-day")
            lim_day = _h_int(headers, "x-ratelimit-limit-tokens-day")

            if rem_day is not None:
                self._synced_from_api = True
                if lim_day is not None:
                    self.limit = lim_day
                prev = self.used
                self.used = max(self.used, self.limit - rem_day)
                return self.used - prev  # delta = tokens this call consumed

            # No daily header — local add() is the source of truth
            return 0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    @property
    def pct_used(self) -> float:
        return self.used / self.limit * 100 if self.limit else 0

    @property
    def strategy(self) -> str:
        pct = self.pct_used
        if pct < 30:
            return "full"
        if pct < 60:
            return "reduced"
        if pct < 80:
            return "minimal"
        return "skeleton"

    def status_line(self) -> str:
        pct = self.pct_used
        filled = int(pct / 5)
        bar = "█" * filled + "░" * (20 - filled)
        color = "green" if pct < 50 else "yellow" if pct < 80 else "red"
        source = "API" if self._synced_from_api else "est"
        return (
            f"[{color}]{bar}[/{color}] "
            f"{self.used:,} / {self.limit:,} tokens "
            f"({pct:.1f}% used, {self.remaining:,} left) [{source}]"
            f" — strategy: [bold]{self.strategy}[/bold]"
        )

    def can_continue(self) -> bool:
        return self.remaining > 500


# ─── Rate Limiter ─────────────────────────────────────────────────────────────

class RateLimiter:
    """
    Token-slot reservation + request-count limiter.
    Threads call pace() before each LLM request; it blocks until the
    current one-minute window has room, reserving the estimated tokens upfront.
    After the call, update() corrects for the actual token count.
    """

    def __init__(self, tpm: int = 6_000, rpm: int = 30) -> None:
        self.tpm = tpm
        self.rpm = rpm
        self._lock = threading.Lock()
        self._win_start = time.time()
        self._win_tokens = 0
        self._win_requests = 0

    def _reset_if_needed(self, now: float) -> None:
        if now - self._win_start >= 60:
            self._win_start = now
            self._win_tokens = 0
            self._win_requests = 0

    def pace(self, estimated_tokens: int = 1_000) -> None:
        """Block until there is room in the current window, then reserve a slot."""
        while True:
            with self._lock:
                now = time.time()
                self._reset_if_needed(now)
                tokens_ok = self._win_tokens + estimated_tokens <= self.tpm * 0.85
                reqs_ok = self._win_requests + 1 <= self.rpm * 0.85
                if tokens_ok and reqs_ok:
                    self._win_tokens += estimated_tokens
                    self._win_requests += 1
                    return
                wait_until = self._win_start + 62
            sleep = min(wait_until - time.time(), 10)
            if sleep > 0:
                time.sleep(sleep)

    def update(self, actual_tokens: int, estimated_tokens: int) -> None:
        """Correct the reservation for the difference between estimate and reality."""
        with self._lock:
            self._win_tokens += actual_tokens - estimated_tokens

    def sync_from_headers(self, headers: dict) -> None:
        """
        Sync the per-minute window from Groq response headers.
          x-ratelimit-remaining-tokens   — tokens left this minute
          x-ratelimit-reset-tokens       — seconds until the window resets
        """
        with self._lock:
            rem = _h_int(headers, "x-ratelimit-remaining-tokens")
            if rem is not None:
                self._win_tokens = max(0, self.tpm - rem)

            reset_secs = _h_reset_secs(headers, "x-ratelimit-reset-tokens")
            if reset_secs is not None:
                self._win_start = time.time() - (60 - min(reset_secs, 60))


# ─── Checkpoint Manager ───────────────────────────────────────────────────────

class CheckpointManager:
    """Persists plan, per-section research, and written sections to disk."""

    def __init__(self, topic: str) -> None:
        slug = hashlib.md5(topic.lower().encode()).hexdigest()[:10]
        self.dir = Path(".paper_state") / slug
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "topic.txt").write_text(topic, encoding="utf-8")

    def _key(self, heading: str) -> str:
        return hashlib.md5(heading.encode()).hexdigest()[:8]

    # Plan
    def save_plan(self, plan: dict) -> None:
        (self.dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    def load_plan(self) -> dict | None:
        p = self.dir / "plan.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    # Per-section research
    def save_research(self, heading: str, findings: dict) -> None:
        (self.dir / f"r_{self._key(heading)}.json").write_text(
            json.dumps(findings, indent=2), encoding="utf-8"
        )

    def load_research(self, heading: str) -> dict | None:
        p = self.dir / f"r_{self._key(heading)}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    # Per-section written text
    def save_section(self, heading: str, text: str) -> None:
        (self.dir / f"s_{self._key(heading)}.md").write_text(text, encoding="utf-8")

    def load_section(self, heading: str) -> str | None:
        p = self.dir / f"s_{self._key(heading)}.md"
        return p.read_text(encoding="utf-8") if p.exists() else None

    # Intro / abstract
    def save_part(self, name: str, text: str) -> None:
        (self.dir / f"{name}.md").write_text(text, encoding="utf-8")

    def load_part(self, name: str) -> str | None:
        p = self.dir / f"{name}.md"
        return p.read_text(encoding="utf-8") if p.exists() else None

    # Revised section text (overnight revision pass)
    def save_revision(self, heading: str, text: str) -> None:
        (self.dir / f"rev_{self._key(heading)}.md").write_text(text, encoding="utf-8")

    def load_revision(self, heading: str) -> str | None:
        p = self.dir / f"rev_{self._key(heading)}.md"
        return p.read_text(encoding="utf-8") if p.exists() else None

    # Budget snapshot (so resumed runs start with the right usage count)
    def save_budget(self, used: int) -> None:
        (self.dir / "budget.json").write_text(json.dumps({"used": used}), encoding="utf-8")

    def load_budget(self) -> int:
        p = self.dir / "budget.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")).get("used", 0)
        return 0

    def clear(self) -> None:
        import shutil
        shutil.rmtree(self.dir)


# ─── Citation Registry ────────────────────────────────────────────────────────

class CitationRegistry:
    """Thread-safe numbered citation tracker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._map: dict[str, int] = {}
        self._counter = 0

    def cite(self, url: str) -> str:
        with self._lock:
            if url not in self._map:
                self._counter += 1
                self._map[url] = self._counter
            return f"[{self._map[url]}]"

    def marker(self, url: str) -> str:
        return f"[{self._map.get(url, '?')}]"

    def load(self, state: dict[str, int]) -> None:
        """Restore from a saved state dict {url: n}."""
        with self._lock:
            self._map = dict(state)
            self._counter = max(state.values(), default=0)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._map)

    def format_references(self) -> str:
        with self._lock:
            if not self._map:
                return ""
            lines = ["## References\n"]
            for url, n in sorted(self._map.items(), key=lambda x: x[1]):
                lines.append(f"[{n}] {url}")
            return "\n".join(lines)


# ─── Agent ────────────────────────────────────────────────────────────────────

class PaperAgent:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "llama-3.3-70b-versatile",
        budget: int = 400_000,
        tpm: int = 12_000,
        rpm: int = 1_000,
        topic: str = "",
        max_rounds: int = 3,
        pace_mins: int = 0,
        overnight: bool = False,
    ) -> None:
        self.client = OpenAI(
            api_key=api_key or os.environ.get("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
        self.model = model
        self.search_tool = WebSearchTool()
        self.scrape_tool = WebScrapeTool()
        self.budget = TokenBudget(budget)
        self.limiter = RateLimiter(tpm=tpm, rpm=rpm)
        self.citations = CitationRegistry()
        self.checkpoint = CheckpointManager(topic or "unnamed")
        self._log = logging.getLogger("paper")
        self.max_rounds = max_rounds
        self.pace_mins = pace_mins
        self.overnight = overnight

    # ── LLM call with pacing, retries, and token tracking ─────────────────────

    def _call_llm(
        self,
        system: str,
        user: str,
        temperature: float = 0.3,
        stream: bool = False,
        label: str = "",
    ) -> str:
        if not self.budget.can_continue():
            console.print("[red]Token budget exhausted — stopping.[/red]")
            raise RuntimeError("Token budget exhausted")

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        estimated = (len(system) + len(user)) // 4 + 500  # rough chars→tokens

        backoff = 1
        for attempt in range(6):
            self.limiter.pace(estimated)
            try:
                if stream:
                    raw = self.client.chat.completions.with_raw_response.create(
                        model=self.model,
                        messages=messages,
                        temperature=temperature,
                        stream=True,
                    )
                    headers = dict(raw.headers)
                    chunks: list[str] = []
                    for chunk in raw.parse():
                        text = chunk.choices[0].delta.content or ""
                        if text:
                            console.print(text, end="", markup=False, highlight=False)
                            chunks.append(text)
                    console.print()
                    result = "".join(chunks)
                    actual = len(result) // 4 + estimated // 2  # best estimate for stream
                else:
                    raw = self.client.chat.completions.with_raw_response.create(
                        model=self.model,
                        messages=messages,
                        temperature=temperature,
                    )
                    headers = dict(raw.headers)
                    resp = raw.parse()
                    result = resp.choices[0].message.content or ""
                    actual = (
                        resp.usage.total_tokens
                        if resp.usage
                        else len(result) // 4 + estimated // 2
                    )

                # Sync rate limiter and budget from Groq's authoritative headers
                self.limiter.sync_from_headers(headers)
                self.limiter.update(actual, estimated)
                api_delta = self.budget.sync_from_headers(headers)
                if api_delta == 0:
                    # Daily header absent — use local counter
                    self.budget.add(actual)

                self.checkpoint.save_budget(self.budget.used)
                if label:
                    self._log.info(
                        "[%s] %s — this call ~%d tokens | total %d / %d remaining %d",
                        label, self.budget.strategy, actual,
                        self.budget.used, self.budget.limit, self.budget.remaining,
                    )
                console.print(f"  [dim]{self.budget.status_line()}[/dim]")
                return result

            except Exception as exc:
                msg = str(exc)
                is_rate_limit = "429" in msg or "quota" in msg.lower()
                is_retryable = is_rate_limit or "500" in msg or "503" in msg or "timeout" in msg.lower()

                console.print(f"  [red]API error (attempt {attempt + 1}/6): {msg[:200]}[/red]")

                if is_rate_limit:
                    wait = backoff * 10
                    console.print(f"  [yellow]Rate limited — waiting {wait}s[/yellow]")
                    time.sleep(wait)
                    backoff = min(backoff * 2, 64)
                elif is_retryable and attempt < 4:
                    time.sleep(3)
                else:
                    raise

        raise RuntimeError(f"LLM call failed after 6 attempts: {label}")

    def _parse_json(self, text: str) -> dict:
        text = text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else ""
            text = text.rsplit("```", 1)[0]
        return json.loads(text.strip())

    def _scrape_urls(self, results: list[dict], max_urls: int = 4) -> list[dict]:
        scraped: list[dict] = []
        seen: set[str] = set()
        for r in results:
            url = r.get("url", "")
            if url and url not in seen:
                seen.add(url)
                content = self.scrape_tool.scrape(url, max_chars=2_500)
                if content:
                    scraped.append({"url": url, "title": r.get("title", ""), "content": content})
            if len(scraped) >= max_urls:
                break
        return scraped

    def _build_research_context(
        self, heading: str, key_questions: list, results: list, scraped: list
    ) -> str:
        ctx = (
            f"Section: {heading}\n"
            f"Key questions: {json.dumps(key_questions)}\n\n"
            f"Search results:\n{json.dumps(results[:6], indent=2)}\n\n"
            "Source content:\n"
        )
        for sc in scraped:
            ctx += f"\n--- {sc['title']} ({sc['url']}) ---\n{sc['content'][:2_000]}\n"
        return ctx

    # ── Phase 1: Plan ─────────────────────────────────────────────────────────

    def plan(self, topic: str, style: str, sections: int = 8) -> dict:
        saved = self.checkpoint.load_plan()
        if saved:
            console.print("  [dim]Resuming: plan loaded from checkpoint.[/dim]")
            tree = Tree(f"[bold cyan]📄 {saved['title']} (resumed)")
            for s in saved["sections"]:
                tree.add(f"[yellow]{s['heading']}")
            console.print(tree)
            console.print()
            return saved

        system = PLANNER_SYSTEM.format(n=sections)
        with console.status("[bold cyan]Planning paper structure...", spinner="dots"):
            raw = self._call_llm(system, f"Topic: {topic}\nStyle: {style}", label="plan")
        p = self._parse_json(raw)
        self.checkpoint.save_plan(p)

        tree = Tree(f"[bold cyan]📄 {p['title']}")
        for i, s in enumerate(p["sections"], 1):
            branch = tree.add(f"[yellow]{i}. {s['heading']}")
            branch.add(f"[dim]{s.get('purpose', '')}")
        console.print(tree)
        console.print()
        return p

    # ── Phase 2: Research ─────────────────────────────────────────────────────

    def _run_research_round(
        self, heading: str, queries: list[str],
        key_questions: list, max_urls: int, label: str
    ) -> tuple[list[str], list[str]]:
        """Run one search+scrape+extract cycle. Returns (findings, sources)."""
        results: list[dict] = []
        for q in queries:
            results.extend(self.search_tool.search(q, max_results=5))
        scraped = self._scrape_urls(results, max_urls=max_urls)
        if not scraped:
            return [], []
        ctx = self._build_research_context(heading, key_questions, results, scraped)
        try:
            raw = self._call_llm(RESEARCHER_SYSTEM, ctx, label=label)
            data = self._parse_json(raw)
            return data.get("key_findings", []), data.get("sources", [])
        except Exception:
            return [], []

    def _research_section(self, section: dict, depth: str) -> dict:
        heading = section["heading"]
        strategy = self.budget.strategy
        max_rounds = min(self.max_rounds, STRATEGY_ROUNDS[strategy])
        max_urls = 8 if strategy == "full" else 5
        key_questions = section.get("key_questions", [])

        all_findings: list[str] = []
        all_sources: list[str] = []

        def extend(findings, sources):
            all_findings.extend(findings)
            all_sources.extend(sources)

        # Round 1 — broad initial sweep
        f, s = self._run_research_round(
            heading, section["search_queries"], key_questions,
            max_urls, f"r1:{heading[:25]}"
        )
        extend(f, s)
        if not all_findings:
            console.print(f"  [red]✗ {heading}: no sources found[/red]")

        # Round 2 — gap filling
        if max_rounds >= 2 and all_findings and self.budget.can_continue():
            try:
                gap_prompt = (
                    f"Section: {heading}\n"
                    f"Current findings:\n{json.dumps(all_findings, indent=2)}"
                )
                gap_raw = self._call_llm(GAP_FINDER_SYSTEM, gap_prompt, label=f"gap:{heading[:25]}")
                gaps = self._parse_json(gap_raw)
                queries2 = gaps.get("follow_up_queries", [])[:3]
                if queries2:
                    extend(*self._run_research_round(
                        heading, queries2, [], max_urls - 2, f"r2:{heading[:25]}"
                    ))
            except Exception:
                pass

        # Round 3 — recent advances (2024-2025)
        if max_rounds >= 3 and self.budget.can_continue():
            extend(*self._run_research_round(
                heading,
                [f"{heading} 2024 2025 latest research findings",
                 f"{heading} recent advances breakthroughs"],
                [], max_urls - 3, f"r3:{heading[:25]}"
            ))

        # Round 4 — critical perspectives and limitations
        if max_rounds >= 4 and self.budget.can_continue():
            extend(*self._run_research_round(
                heading,
                [f"{heading} criticism limitations challenges problems",
                 f"{heading} debate controversy opposing views"],
                [], 4, f"r4:{heading[:25]}"
            ))

        # Round 5 — second gap pass with updated findings
        if max_rounds >= 5 and all_findings and self.budget.can_continue():
            try:
                gap_prompt2 = (
                    f"Section: {heading}\n"
                    f"Updated findings after {len(all_findings)} items:\n"
                    f"{json.dumps(all_findings[-10:], indent=2)}"
                )
                gap_raw2 = self._call_llm(GAP_FINDER_SYSTEM, gap_prompt2, label=f"gap2:{heading[:25]}")
                gaps2 = self._parse_json(gap_raw2)
                crit_q = gaps2.get("critical_query", "")
                queries5 = gaps2.get("follow_up_queries", [])[:2]
                if crit_q:
                    queries5.append(crit_q)
                if queries5:
                    extend(*self._run_research_round(
                        heading, queries5, [], 4, f"r5:{heading[:25]}"
                    ))
            except Exception:
                pass

        # Register citations and deduplicate
        cited: list[str] = []
        for url in dict.fromkeys(all_sources):
            if url:
                self.citations.cite(url)
                cited.append(url)

        findings = {
            "heading": heading,
            "purpose": section.get("purpose", ""),
            "key_findings": list(dict.fromkeys(all_findings)),
            "sources": cited,
        }
        self.checkpoint.save_research(heading, findings)
        self.checkpoint.save_budget(self.budget.used)
        return findings

    def research(self, plan: dict, depth: str) -> list[dict]:
        sections = plan["sections"]
        order = {s["heading"]: i for i, s in enumerate(sections)}
        results: list[dict | None] = [None] * len(sections)

        # Check which sections are already checkpointed
        pending = [s for s in sections if not self.checkpoint.load_research(s["heading"])]
        cached = [s for s in sections if self.checkpoint.load_research(s["heading"])]

        for s in cached:
            data = self.checkpoint.load_research(s["heading"])
            results[order[s["heading"]]] = data
            # Re-register citations from checkpoint
            for url in data.get("sources", []):
                self.citations.cite(url)
            console.print(
                f"  [dim]✓ {s['heading']}: resumed from checkpoint "
                f"({len(data.get('key_findings', []))} findings)[/dim]"
            )

        if pending:
            console.print(f"\n  Researching {len(pending)} section(s) in parallel (up to 2 workers)...\n")

        # Research pending sections — LLM calls are serialised by the rate limiter
        # inside _research_section, but scraping runs freely in parallel
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {
                pool.submit(self._research_section, s, depth): s["heading"]
                for s in pending
            }
            completed = 0
            for future in as_completed(futures):
                heading = futures[future]
                try:
                    data = future.result()
                    results[order[heading]] = data
                    completed += 1
                    console.print(
                        f"  [green]✓[/green] {heading}: "
                        f"{len(data.get('key_findings', []))} findings"
                        f"  [{completed}/{len(pending)}]"
                    )
                except Exception as exc:
                    console.print(f"  [red]✗[/red] {heading}: {exc}")
                    results[order[heading]] = {
                        "heading": heading,
                        "purpose": "",
                        "key_findings": ["Research unavailable."],
                        "sources": [],
                    }
                    completed += 1

                # Pace between sections for overnight runs
                if self.pace_mins > 0 and completed < len(pending):
                    wake_at = datetime.fromtimestamp(
                        time.time() + self.pace_mins * 60
                    ).strftime("%H:%M:%S")
                    console.print(
                        f"\n  [dim]Overnight pace — sleeping {self.pace_mins} min. "
                        f"Next section starts at {wake_at}[/dim]\n"
                    )
                    time.sleep(self.pace_mins * 60)

        console.print()
        return [r for r in results if r is not None]

    # ── Phase 3: Write ────────────────────────────────────────────────────────

    def _write_section(
        self,
        findings: dict,
        all_headings: list[str],
        written_so_far: dict[str, str],
    ) -> str:
        heading = findings["heading"]
        words = STRATEGY_WORDS[self.budget.strategy]
        cit_map = {url: self.citations.marker(url) for url in findings.get("sources", [])}

        # Summaries of already-written sections so this section can cross-reference
        prior_summaries = ""
        if written_so_far:
            prior_summaries = "\n\nSummaries of sections already written (use for cross-referencing):\n"
            for h, text in written_so_far.items():
                # First 300 chars as a summary proxy
                prior_summaries += f"\n[{h}]: {text[:300].strip()}...\n"

        prompt = (
            f"Paper section to write: {heading}\n"
            f"Section purpose: {findings.get('purpose', '')}\n\n"
            f"All sections in this paper: {json.dumps(all_headings)}\n"
            f"{prior_summaries}\n"
            f"Citations available (URL → marker):\n{json.dumps(cit_map, indent=2)}\n\n"
            f"Research findings to draw from:\n{json.dumps(findings.get('key_findings', []), indent=2)}\n\n"
            f"Expert consensus: {findings.get('consensus', '')}\n"
            f"Contested points: {findings.get('contested', '')}\n\n"
            f'Write the body of the "{heading}" section ({words} words).'
        )
        return self._call_llm(
            _section_writer_prompt(words), prompt,
            temperature=0.4, stream=True, label=f"write:{heading[:30]}"
        )

    def _revise_section(
        self, heading: str, draft: str,
        findings: dict, written_so_far: dict[str, str]
    ) -> str:
        prior = "\n".join(
            f"[{h}]: {t[:200].strip()}..."
            for h, t in written_so_far.items() if h != heading
        )
        prompt = (
            f"Section: {heading}\n\n"
            f"Draft:\n{draft}\n\n"
            f"Research findings:\n{json.dumps(findings.get('key_findings', []), indent=2)}\n\n"
            f"Summaries of other sections (for cross-referencing):\n{prior}\n\n"
            "Revise the section. Return only the improved body."
        )
        return self._call_llm(
            REVISER_SYSTEM, prompt, temperature=0.3,
            stream=True, label=f"revise:{heading[:30]}"
        )

    def _synthesis_pass(self, sections_text: dict[str, str]) -> dict[str, str]:
        """Ask the LLM for transition paragraphs and apply them between sections."""
        headings = list(sections_text.keys())
        prompt = (
            f"Paper sections and their opening text:\n\n"
            + "\n\n".join(
                f"## {h}\n{t[:400].strip()}..."
                for h, t in sections_text.items()
            )
        )
        try:
            raw = self._call_llm(SYNTHESIS_SYSTEM, prompt, label="synthesis")
            data = self._parse_json(raw)
            transitions: dict[str, str] = data.get("transitions", {})

            # Inject transitions: append to the end of the preceding section
            updated = dict(sections_text)
            for i, heading in enumerate(headings[:-1]):
                next_heading = headings[i + 1]
                key = f"{heading} → {next_heading}"
                transition = transitions.get(key, "")
                if transition:
                    updated[heading] = updated[heading].rstrip() + f"\n\n*{transition}*"
            return updated
        except Exception:
            return sections_text

    def write_paper(self, plan: dict, all_findings: list[dict]) -> str:
        title = plan["title"]
        all_headings = [f["heading"] for f in all_findings]
        sections_text: dict[str, str] = {}

        # Body sections — written sequentially so each one has cross-section context
        for findings in all_findings:
            heading = findings["heading"]
            cached = self.checkpoint.load_section(heading)
            if cached:
                sections_text[heading] = cached
                console.print(f"  [dim]↩ {heading}: resumed from checkpoint[/dim]")
                continue

            if not self.budget.can_continue():
                sections_text[heading] = (
                    "*Section skipped — token budget exhausted.*\n\n"
                    + "\n".join(f"- {f}" for f in findings.get("key_findings", []))
                )
                continue

            console.print(f"\n[bold cyan]Writing: {heading}[/bold cyan]\n")
            # Pass everything written so far so this section can cross-reference
            text = self._write_section(findings, all_headings, dict(sections_text))
            sections_text[heading] = text
            self.checkpoint.save_section(heading, text)

        # Revision pass — always on, uses cross-section context
        if self.budget.can_continue():
            console.print("\n[bold cyan]Revision pass[/bold cyan]")
            for findings in all_findings:
                heading = findings["heading"]
                cached_rev = self.checkpoint.load_revision(heading)
                if cached_rev:
                    sections_text[heading] = cached_rev
                    console.print(f"  [dim]↩ {heading}: revision loaded from checkpoint[/dim]")
                    continue
                if not self.budget.can_continue():
                    break
                console.print(f"\n  [bold]Revising: {heading}[/bold]\n")
                revised = self._revise_section(
                    heading, sections_text[heading], findings, dict(sections_text)
                )
                sections_text[heading] = revised
                self.checkpoint.save_revision(heading, revised)

        # Synthesis pass — adds transitions between sections
        if self.budget.can_continue():
            console.print("\n[bold cyan]Synthesis pass (adding transitions)[/bold cyan]")
            sections_text = self._synthesis_pass(sections_text)

        # Introduction
        intro = self.checkpoint.load_part("intro")
        if intro:
            console.print("  [dim]Introduction: resumed from checkpoint[/dim]")
        elif self.budget.can_continue():
            console.print("\n[bold cyan]Writing: Introduction[/bold cyan]\n")
            words = STRATEGY_WORDS[self.budget.strategy]
            section_summaries = "\n".join(
                f"- {f['heading']}: {f.get('purpose', '')}" for f in all_findings
            )
            intro_prompt = (
                f"Paper title: {title}\n"
                f"Date: {datetime.now().strftime('%B %Y')}\n\n"
                f"Sections covered:\n{section_summaries}\n\n"
                f"Write the Introduction ({words} words)."
            )
            intro = self._call_llm(
                INTRO_WRITER_SYSTEM.format(words=words),
                intro_prompt, temperature=0.4, stream=True, label="intro"
            )
            self.checkpoint.save_part("intro", intro)
        else:
            intro = "*Introduction skipped — token budget exhausted.*"

        # Abstract
        abstract = self.checkpoint.load_part("abstract")
        if abstract:
            console.print("  [dim]Abstract: resumed from checkpoint[/dim]")
        elif self.budget.can_continue():
            console.print("\n[bold cyan]Writing: Abstract[/bold cyan]\n")
            top_findings: list[str] = []
            for f in all_findings:
                top_findings.extend(f.get("key_findings", [])[:2])
            abstract_prompt = (
                f"Title: {title}\n"
                f"Sections: {json.dumps(all_headings)}\n\n"
                f"Key findings across all sections:\n{json.dumps(top_findings[:12], indent=2)}\n\n"
                "Write the Abstract (150-250 words)."
            )
            abstract = self._call_llm(
                ABSTRACT_WRITER_SYSTEM, abstract_prompt,
                temperature=0.3, stream=True, label="abstract"
            )
            self.checkpoint.save_part("abstract", abstract)
        else:
            abstract = "*Abstract skipped — token budget exhausted.*"

        # Assemble
        parts: list[str] = [
            f"# {title}",
            f"\n*{datetime.now().strftime('%B %d, %Y')}*\n",
            "---\n",
            "## Abstract\n",
            abstract,
            "\n---\n",
            "## Introduction\n",
            intro,
        ]
        for findings in all_findings:
            parts.append(f"\n## {findings['heading']}\n")
            parts.append(sections_text.get(findings["heading"], ""))
        parts.append("\n\n---\n")
        parts.append(self.citations.format_references())
        return "\n".join(parts)

    # ── Full Pipeline ─────────────────────────────────────────────────────────

    def run(
        self, topic: str, style: str = "academic",
        depth: str = "normal", sections: int = 8,
    ) -> str:
        mode = "overnight" if self.overnight else style.title()
        console.print(Panel(
            f"[bold white]{topic}",
            title=f"[bold cyan]📄 Research Paper — {mode} | {self.budget.limit:,} token budget",
            border_style="cyan",
        ))
        console.print()
        console.print(self.budget.status_line())
        if self.overnight:
            eta_mins = sections * (self.pace_mins + self.max_rounds * 2 + 3)
            console.print(
                f"  [dim]Overnight mode — {sections} sections, "
                f"{self.max_rounds} research rounds, "
                f"{self.pace_mins} min pace, revision pass ON[/dim]\n"
                f"  [dim]Estimated runtime: {eta_mins // 60}h {eta_mins % 60}m[/dim]"
            )
        console.print()

        console.print("[bold cyan]Phase 1: Planning[/bold cyan]")
        plan = self.plan(topic, style, sections=sections)

        console.print("[bold cyan]Phase 2: Researching (iterative)[/bold cyan]")
        findings = self.research(plan, depth)

        console.print("[bold cyan]Phase 3: Writing[/bold cyan]")
        paper = self.write_paper(plan, findings)

        console.print()
        console.print(Panel(
            self.budget.status_line(),
            title="[bold green]Final Token Summary",
            border_style="green",
        ))
        return paper


# ─── CLI helpers ──────────────────────────────────────────────────────────────

def _list_papers() -> None:
    papers_dir = Path("papers")
    if not papers_dir.exists():
        console.print("[dim]No papers yet.[/dim]")
        return
    papers = sorted(papers_dir.glob("*.md"), reverse=True)
    if not papers:
        console.print("[dim]No papers yet.[/dim]")
        return
    console.print(f"\n[bold cyan]Saved papers ({len(papers)}):[/bold cyan]")
    for p in papers:
        size_kb = p.stat().st_size / 1024
        console.print(f"  [green]{p.name}[/green]  [dim]{size_kb:.1f} KB[/dim]")
    console.print()


def _write_html(paper_md: str, output_path: Path) -> None:
    title = next(
        (line[2:].strip() for line in paper_md.splitlines() if line.startswith("# ")),
        "Research Paper",
    )
    body_parts: list[str] = []
    in_ul = False
    for line in paper_md.splitlines():
        if line.startswith("# "):
            if in_ul: body_parts.append("</ul>"); in_ul = False
            body_parts.append(f"<h1>{html_lib.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            if in_ul: body_parts.append("</ul>"); in_ul = False
            body_parts.append(f"<h2>{html_lib.escape(line[3:])}</h2>")
        elif line.startswith("### "):
            if in_ul: body_parts.append("</ul>"); in_ul = False
            body_parts.append(f"<h3>{html_lib.escape(line[4:])}</h3>")
        elif line.startswith(("- ", "* ")):
            if not in_ul: body_parts.append("<ul>"); in_ul = True
            body_parts.append(f"<li>{html_lib.escape(line[2:])}</li>")
        elif line.startswith("---"):
            if in_ul: body_parts.append("</ul>"); in_ul = False
            body_parts.append("<hr>")
        elif not line.strip():
            if in_ul: body_parts.append("</ul>"); in_ul = False
            body_parts.append("<br>")
        else:
            if in_ul: body_parts.append("</ul>"); in_ul = False
            body_parts.append(f"<p>{html_lib.escape(line)}</p>")
    if in_ul:
        body_parts.append("</ul>")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html_lib.escape(title)}</title>
<style>
  body{{font-family:Georgia,serif;max-width:800px;margin:60px auto;padding:0 24px;
       color:#1a1a1a;line-height:1.85;font-size:17px}}
  h1{{font-size:2em;border-bottom:3px solid #2a5caa;padding-bottom:10px}}
  h2{{font-size:1.35em;color:#1a3a6e;margin-top:2.5em;
      border-left:4px solid #2a5caa;padding-left:10px}}
  h3{{color:#2a5caa}}
  p{{margin:.7em 0;text-align:justify}}
  ul{{padding-left:1.5em}} li{{margin:5px 0}}
  hr{{border:none;border-top:1px solid #ccc;margin:2em 0}}
  em{{color:#555;font-size:.9em}}
</style>
</head>
<body>{"".join(body_parts)}</body>
</html>"""
    html_path = output_path.with_suffix(".html")
    html_path.write_text(html, encoding="utf-8")
    console.print(f"[green]HTML saved to: {html_path}[/green]")


def _setup_logging(topic: str) -> None:
    slug = hashlib.md5(topic.lower().encode()).hexdigest()[:10]
    log_dir = Path(".paper_state") / slug
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )
    console.print(f"[dim]Logging to: {log_path}[/dim]\n")


# ─── CLI ──────────────────────────────────────────────────────────────────────

# Provider presets: (base_url, default_model, tpm, rpm, api_key_env)
PROVIDERS: dict[str, tuple[str, str, int, int, str]] = {
    "groq": (
        "https://api.groq.com/openai/v1",
        "llama-3.3-70b-versatile",
        12_000, 1_000,
        "GROQ_API_KEY",
    ),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "gemini-2.0-flash",
        1_000_000, 1_500,   # free tier: 1M tokens/day, 1500 req/day
        "GEMINI_API_KEY",
    ),
    "openai": (
        "https://api.openai.com/v1",
        "gpt-4o-mini",
        500_000, 500,
        "OPENAI_API_KEY",
    ),
    "anthropic": (
        # Anthropic has an OpenAI-compatible endpoint
        "https://api.anthropic.com/v1",
        "claude-sonnet-4-6",
        100_000, 50,
        "ANTHROPIC_API_KEY",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Research Paper Generator — fast, high-quality, multi-provider"
    )
    parser.add_argument("topic", nargs="?", help="Paper topic or research question")
    parser.add_argument(
        "--provider", choices=list(PROVIDERS), default="groq",
        help="LLM provider (default: groq). gemini recommended for free users.",
    )
    parser.add_argument(
        "--style", choices=["academic", "survey", "technical"], default="academic",
        help="Paper structure style (default: academic)",
    )
    parser.add_argument(
        "--depth", choices=["normal", "deep"], default="deep",
        help="Research depth: deep = 3 rounds per section (default: deep)",
    )
    parser.add_argument(
        "--sections", type=int, default=8,
        help="Number of sections (default: 8)",
    )
    parser.add_argument(
        "--rounds", type=int, default=None,
        help="Max research rounds per section (overrides --depth)",
    )
    parser.add_argument(
        "--budget", type=int, default=None,
        help="Token budget cap (default: provider free-tier limit)",
    )
    parser.add_argument(
        "--tpm", type=int, default=None,
        help="Tokens-per-minute override",
    )
    parser.add_argument(
        "--rpm", type=int, default=None,
        help="Requests-per-minute override",
    )
    parser.add_argument(
        "--model", default=None,
        help="Model override (default: provider's recommended model)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from the last checkpoint for this topic",
    )
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Save paper to file (default: papers/<timestamp>.md)")
    parser.add_argument("--html", action="store_true", help="Also save an HTML version")
    parser.add_argument("--list", action="store_true", help="List saved papers and exit")
    args = parser.parse_args()

    if args.list:
        _list_papers()
        sys.exit(0)

    if not args.topic:
        parser.error("topic is required unless --list is used")

    # Resolve provider settings
    base_url, default_model, default_tpm, default_rpm, key_env = PROVIDERS[args.provider]
    model   = args.model  or default_model
    tpm     = args.tpm    or default_tpm
    rpm     = args.rpm    or default_rpm
    budget  = args.budget or (1_000_000 if args.provider == "gemini" else 400_000)
    rounds  = args.rounds or (3 if args.depth == "normal" else 4)

    api_key = os.environ.get(key_env)
    if not api_key:
        console.print(f"[red]Error: {key_env} not set.[/red]")
        if args.provider == "groq":
            console.print("[dim]Free key at https://console.groq.com[/dim]")
        elif args.provider == "gemini":
            console.print("[dim]Free key at https://aistudio.google.com/apikey[/dim]")
        sys.exit(1)

    console.print(
        f"[dim]Provider: {args.provider} | Model: {model} | "
        f"TPM: {tpm:,} | Budget: {budget:,} tokens[/dim]\n"
    )

    _setup_logging(args.topic)

    agent = PaperAgent(
        api_key=api_key,
        model=model,
        budget=budget,
        tpm=tpm,
        rpm=rpm,
        topic=args.topic,
        max_rounds=rounds,
        pace_mins=0,
        overnight=False,
    )
    # Override the base URL for non-Groq providers
    from openai import OpenAI
    agent.client = OpenAI(api_key=api_key, base_url=base_url)

    if args.resume:
        saved_used = agent.checkpoint.load_budget()
        if saved_used:
            agent.budget.used = saved_used
            console.print(
                f"[dim]Resuming — restoring {saved_used:,} tokens already used.[/dim]\n"
            )

    paper = agent.run(args.topic, style=args.style, depth=args.depth, sections=args.sections)

    if args.output:
        output_path = Path(args.output)
    else:
        papers_dir = Path("papers")
        papers_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = papers_dir / f"{ts}.md"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(paper, encoding="utf-8")
    console.print(f"\n[green]Paper saved to: {output_path}[/green]")

    if args.html:
        _write_html(paper, output_path)


if __name__ == "__main__":
    main()
