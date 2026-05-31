"""
deepresearch — An AI agent that plans, researches, and writes reports.

Give it a topic, and it will:
1. Create a research plan (subtopics to investigate)
2. Search the web for each subtopic
3. Read and extract key information from sources
4. Synthesize findings into a structured markdown report

Usage:
    python agent.py "Impact of AI on software engineering jobs"
    python agent.py "Compare React vs Vue vs Svelte in 2025" --depth deep
    python agent.py "History of quantum computing" --output report.md
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.tree import Tree

from tools import WebSearchTool, WebScrapeTool

console = Console()
logger = logging.getLogger(__name__)

# ─── Agent Configuration ────────────────────────────────────────────────

PLANNER_SYSTEM = """You are a research planner. Given a topic, create a structured research plan.

Return a JSON object with:
- "title": A clear title for the research report
- "subtopics": A list of 3-6 subtopics to research, each with:
  - "heading": Section heading for the report
  - "search_queries": 1-2 specific web search queries to find information
  - "key_questions": 1-2 specific questions this section should answer

Be specific with search queries — use terms that will return high-quality results.
Return ONLY valid JSON, no markdown fences."""

RESEARCHER_SYSTEM = """You are a research analyst. You are given search results and source content about a specific subtopic.

Your task: Extract the most important, factual, and relevant information.

Return a JSON object with:
- "key_findings": A list of 3-5 key findings (specific facts, data points, expert opinions)
- "sources": A list of source URLs used
- "summary": A 2-3 sentence summary of this subtopic

Focus on facts, numbers, and expert consensus. Avoid speculation.
Return ONLY valid JSON, no markdown fences."""

WRITER_SYSTEM = """You are a research report writer. You are given a research plan and findings for each subtopic.

Write a comprehensive, well-structured markdown report. Requirements:
- Start with a title (# heading) and brief executive summary
- One section (## heading) per subtopic with the findings integrated naturally
- Include specific data points, statistics, and expert views from the research
- End with a "Key Takeaways" section with 3-5 bullet points
- End with a "Sources" section listing all URLs used
- Write in a professional but accessible tone
- Target length: 800-1500 words

Write the full markdown report directly — no JSON, no code fences."""


# ─── Agent ───────────────────────────────────────────────────────────────

class ResearchAgent:
    def __init__(self, api_key: str | None = None, model: str = "llama-3.3-70b-versatile") -> None:
        self.client = OpenAI(
            api_key=api_key or os.environ.get("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
        self.model = model
        self.search_tool = WebSearchTool()
        self.scrape_tool = WebScrapeTool()

    def _call_llm(self, system: str, user: str, temperature: float = 0.3, stream: bool = False) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if stream:
            chunks = []
            s = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=True,
            )
            for chunk in s:
                text = chunk.choices[0].delta.content or ""
                if text:
                    console.print(text, end="", markup=False, highlight=False)
                    chunks.append(text)
            console.print()
            return "".join(chunks)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    def _parse_json(self, text: str) -> dict:
        text = text.strip()
        if text.startswith("```"):
            # Strip opening fence line (e.g. ```json or just ```)
            text = text.split("\n", 1)[1] if "\n" in text else ""
            text = text.rsplit("```", 1)[0]
        return json.loads(text.strip())

    # ── Phase 1: Plan ──────────────────────────────────────────────────

    def plan(self, topic: str, depth: str = "normal") -> dict:
        """Create a research plan from a topic."""
        depth_hint = ""
        if depth == "quick":
            depth_hint = "\nKeep it focused: 3 subtopics max, 1 search query each."
        elif depth == "deep":
            depth_hint = "\nBe thorough: 5-6 subtopics, 2 search queries each."

        prompt = f"Research topic: {topic}{depth_hint}"

        with console.status("[bold cyan]Planning research...", spinner="dots"):
            response = self._call_llm(PLANNER_SYSTEM, prompt)

        plan = self._parse_json(response)

        # Display the plan
        tree = Tree(f"[bold cyan]📋 Research Plan: {plan['title']}")
        for i, sub in enumerate(plan["subtopics"], 1):
            branch = tree.add(f"[yellow]{i}. {sub['heading']}")
            for q in sub["search_queries"]:
                branch.add(f"[dim]🔍 {q}")
        console.print(tree)
        console.print()

        return plan

    # ── Phase 2: Research ──────────────────────────────────────────────

    def _research_subtopic(self, subtopic: dict, progress, task) -> dict:
        """Research a single subtopic: search, scrape, extract findings."""
        heading = subtopic["heading"]

        search_results = []
        for query in subtopic["search_queries"]:
            results = self.search_tool.search(query, max_results=5)
            search_results.extend(results)
            progress.advance(task)

        scraped_content = []
        seen_urls: set[str] = set()
        for result in search_results[:5]:
            url = result.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                content = self.scrape_tool.scrape(url, max_chars=2000)
                if content:
                    scraped_content.append({
                        "url": url,
                        "title": result.get("title", ""),
                        "content": content,
                    })
            if len(scraped_content) >= 3:
                break

        context = f"""Subtopic: {heading}
Key questions: {json.dumps(subtopic.get('key_questions', []))}

Search results:
{json.dumps(search_results[:5], indent=2)}

Source content:
"""
        for sc in scraped_content:
            context += f"\n--- {sc['title']} ({sc['url']}) ---\n{sc['content'][:1500]}\n"

        try:
            response = self._call_llm(RESEARCHER_SYSTEM, context)
            findings = self._parse_json(response)
            findings["heading"] = heading
            return findings
        except Exception:
            # Retry once with a simplified query
            try:
                retry_query = f"{heading} overview key facts"
                retry_results = self.search_tool.search(retry_query, max_results=3)
                context_retry = f"Subtopic: {heading}\nSearch results:\n{json.dumps(retry_results, indent=2)}"
                response = self._call_llm(RESEARCHER_SYSTEM, context_retry)
                findings = self._parse_json(response)
                findings["heading"] = heading
                findings["_retried"] = True
                return findings
            except Exception:
                return {
                    "heading": heading,
                    "key_findings": ["Research data unavailable for this section."],
                    "sources": [],
                    "summary": "Could not retrieve information for this subtopic.",
                    "_failed": True,
                }

    def research(self, plan: dict) -> list[dict]:
        """Execute the research plan in parallel across subtopics."""
        subtopics = plan["subtopics"]
        total_queries = sum(len(s["search_queries"]) for s in subtopics)
        # index map so results come back in plan order
        order = {s["heading"]: i for i, s in enumerate(subtopics)}
        results: list[dict] = [{}] * len(subtopics)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("[cyan]Researching subtopics...", total=total_queries)

            with ThreadPoolExecutor(max_workers=min(4, len(subtopics))) as pool:
                futures = {
                    pool.submit(self._research_subtopic, s, progress, task): s["heading"]
                    for s in subtopics
                }
                for future in as_completed(futures):
                    heading = futures[future]
                    findings = future.result()
                    results[order[heading]] = findings
                    if findings.get("_failed"):
                        console.print(f"  [red]✗[/red] {heading}: failed after retry")
                    elif findings.get("_retried"):
                        console.print(f"  [yellow]⚠[/yellow] {heading}: {len(findings.get('key_findings', []))} findings (retried)")
                    else:
                        console.print(f"  [green]✓[/green] {heading}: {len(findings.get('key_findings', []))} findings")

        console.print()
        return results

    # ── Phase 3: Write ─────────────────────────────────────────────────

    def write_report(self, plan: dict, findings: list[dict]) -> str:
        """Synthesize all findings into a final markdown report."""
        context = f"""Research Plan:
Title: {plan['title']}
Subtopics: {json.dumps([s['heading'] for s in plan['subtopics']])}

Research Findings:
{json.dumps(findings, indent=2)}

Today's date: {datetime.now().strftime('%B %d, %Y')}
"""

        console.print("[bold cyan]Writing report...[/bold cyan]\n")
        report = self._call_llm(WRITER_SYSTEM, context, temperature=0.4, stream=True)

        return report

    # ── Follow-up ──────────────────────────────────────────────────────

    def follow_up(self, plan: dict, findings: list[dict], report: str) -> str:
        """Ask the user if they want to drill deeper into any section."""
        headings = [f.get("heading", "") for f in findings if not f.get("_failed")]
        if not headings:
            return report

        console.print("\n[bold cyan]Want to dig deeper into any section?[/bold cyan]")
        for i, h in enumerate(headings, 1):
            console.print(f"  [yellow]{i}.[/yellow] {h}")
        console.print("  [dim]0. No thanks, I'm done[/dim]")

        try:
            raw = input("\nEnter number (or 0 to skip): ").strip()
            choice = int(raw)
        except (ValueError, EOFError):
            return report

        if choice < 1 or choice > len(headings):
            return report

        chosen_heading = headings[choice - 1]
        console.print(f"\n[bold cyan]Drilling deeper into: {chosen_heading}[/bold cyan]\n")

        subtopic = next(
            (s for s in plan["subtopics"] if s["heading"] == chosen_heading),
            {"heading": chosen_heading, "search_queries": [f"{chosen_heading} detailed analysis"], "key_questions": []},
        )
        # Run 2 extra queries for more depth
        extra_queries = [
            f"{chosen_heading} research 2024 2025",
            f"{chosen_heading} expert analysis case study",
        ]
        subtopic = {**subtopic, "search_queries": subtopic["search_queries"] + extra_queries}

        with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as progress:
            task = progress.add_task(f"[cyan]Deep research: {chosen_heading}", total=None)
            deeper = self._research_subtopic(subtopic, progress, task)

        # Merge deeper findings into the existing section
        existing = next((f for f in findings if f.get("heading") == chosen_heading), {})
        merged_findings = list({
            f for f in existing.get("key_findings", []) + deeper.get("key_findings", [])
        })
        merged = {**existing, "key_findings": merged_findings, "sources": list(set(
            existing.get("sources", []) + deeper.get("sources", [])
        ))}
        updated_findings = [merged if f.get("heading") == chosen_heading else f for f in findings]

        console.print("\n[bold cyan]Rewriting report with deeper findings...[/bold cyan]\n")
        return self.write_report(plan, updated_findings)

    # ── Full Pipeline ──────────────────────────────────────────────────

    def run(self, topic: str, depth: str = "normal", follow_up: bool = False) -> str:
        """Run the full research pipeline: plan → research → write."""
        console.print(Panel(
            f"[bold white]{topic}",
            title="[bold cyan]🔬 Deep Research",
            border_style="cyan",
        ))
        console.print()

        # Phase 1
        console.print("[bold cyan]Phase 1: Planning[/bold cyan]")
        plan = self.plan(topic, depth=depth)

        # Phase 2
        console.print("[bold cyan]Phase 2: Researching[/bold cyan]")
        findings = self.research(plan)

        # Phase 3
        console.print("[bold cyan]Phase 3: Writing Report[/bold cyan]")
        report = self.write_report(plan, findings)

        # Follow-up
        if follow_up:
            report = self.follow_up(plan, findings, report)

        return report


# ─── CLI ─────────────────────────────────────────────────────────────────

def _list_reports() -> None:
    reports_dir = Path("reports")
    if not reports_dir.exists():
        console.print("[dim]No reports yet.[/dim]")
        return
    reports = sorted(reports_dir.glob("*.md"), reverse=True)
    if not reports:
        console.print("[dim]No reports yet.[/dim]")
        return
    console.print(f"\n[bold cyan]Saved reports ({len(reports)}):[/bold cyan]")
    for r in reports:
        size_kb = r.stat().st_size / 1024
        console.print(f"  [green]{r.name}[/green]  [dim]{size_kb:.1f} KB[/dim]")
    console.print()


def _write_html(report_md: str, output_path: Path) -> None:
    """Write a minimal styled HTML alongside the markdown report."""
    import html as html_lib
    title = ""
    for line in report_md.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            break

    # Convert basic markdown to HTML (headings, bold, bullets, paragraphs)
    lines = report_md.splitlines()
    body_parts: list[str] = []
    in_ul = False
    for line in lines:
        if line.startswith("# "):
            if in_ul: body_parts.append("</ul>"); in_ul = False
            body_parts.append(f"<h1>{html_lib.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            if in_ul: body_parts.append("</ul>"); in_ul = False
            body_parts.append(f"<h2>{html_lib.escape(line[3:])}</h2>")
        elif line.startswith("### "):
            if in_ul: body_parts.append("</ul>"); in_ul = False
            body_parts.append(f"<h3>{html_lib.escape(line[4:])}</h3>")
        elif line.startswith("- ") or line.startswith("* "):
            if not in_ul: body_parts.append("<ul>"); in_ul = True
            body_parts.append(f"<li>{html_lib.escape(line[2:])}</li>")
        elif line.strip() == "":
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
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html_lib.escape(title)}</title>
<style>
  body {{ font-family: Georgia, serif; max-width: 860px; margin: 40px auto; padding: 0 20px; color: #222; line-height: 1.7; }}
  h1 {{ color: #1a1a2e; border-bottom: 2px solid #4a90d9; padding-bottom: 8px; }}
  h2 {{ color: #16213e; margin-top: 2em; }}
  h3 {{ color: #0f3460; }}
  ul {{ padding-left: 1.4em; }}
  li {{ margin: 4px 0; }}
  p {{ margin: 0.6em 0; }}
</style>
</head>
<body>
{"".join(body_parts)}
</body>
</html>"""
    html_path = output_path.with_suffix(".html")
    html_path.write_text(html, encoding="utf-8")
    console.print(f"[green]HTML report saved to: {html_path}[/green]")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Research Agent")
    parser.add_argument("topic", nargs="?", help="Research topic or question")
    parser.add_argument("--depth", choices=["quick", "normal", "deep"], default="normal",
                        help="Research depth (default: normal)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Save report to file (default: reports/<timestamp>.md)")
    parser.add_argument("--model", default="llama-3.3-70b-versatile",
                        help="Groq model (default: llama-3.3-70b-versatile)")
    parser.add_argument("--follow-up", action="store_true",
                        help="After the report, offer to drill deeper into any section")
    parser.add_argument("--list", action="store_true",
                        help="List all saved reports and exit")
    parser.add_argument("--html", action="store_true",
                        help="Also save an HTML version of the report")
    args = parser.parse_args()

    if args.list:
        _list_reports()
        sys.exit(0)

    if not args.topic:
        parser.error("topic is required unless --list is used")

    if not os.environ.get("GROQ_API_KEY"):
        console.print("[red]Error: GROQ_API_KEY environment variable not set.[/red]")
        console.print("[dim]Get a free key at https://console.groq.com[/dim]")
        sys.exit(1)

    agent = ResearchAgent(model=args.model)
    report = agent.run(args.topic, depth=args.depth, follow_up=args.follow_up)

    # Save report
    if args.output:
        output_path = Path(args.output)
    else:
        reports_dir = Path("reports")
        reports_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = reports_dir / f"{ts}.md"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    console.print(f"\n[green]Report saved to: {output_path}[/green]")

    if args.html:
        _write_html(report, output_path)


if __name__ == "__main__":
    main()
