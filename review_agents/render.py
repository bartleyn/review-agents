"""Turn a Report into the markdown posted on the PR."""

from __future__ import annotations

from .orchestrator import Report

MARKER = "<!-- review-agents -->"
ICON = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "⚪"}


def to_markdown(report: Report, *, repo_url: str | None = None, sha: str | None = None) -> str:
    lines = [MARKER, "## Multi-agent review", ""]
    if not report.findings:
        lines.append("No verified findings." if report.runs else "No changes to review.")
    for n, f in enumerate(report.findings, start=1):
        where = f"{f['file']}:{f['line']}"
        if repo_url and sha:
            where = f"[{where}]({repo_url}/blob/{sha}/{f['file']}#L{f['line']})"
        lines += [
            f"### {n}. {ICON[f['severity']]} {f['severity']} · {f['title']}",
            f"{where} · {f['verdict']} · found by {', '.join(sorted(f['reviewers']))}",
            "",
            f"**Failure:** {f['failure_scenario']}",
            "",
            f"**Fix:** {f['fix']}",
            "",
            f"<sub>Verifier: {f['verifier_reason']}</sub>",
        ]
        if f["also"]:
            lines.append(f"<sub>Also noted nearby: {'; '.join(f['also'])}</sub>")
        lines.append("")

    notes = []
    if report.rejected:
        notes.append(f"{report.rejected} finding(s) rejected by the verifier.")
    if report.diff_truncated:
        notes.append("The diff was too large to send whole; agents read the rest through repository tools.")
    failed = [r for r in report.runs if r.error]
    if failed:
        notes.append("Failed agents: " + "; ".join(f"`{r.role}` ({r.error})" for r in failed))
    if notes:
        lines += ["", *(f"> {n}" for n in notes)]

    if report.runs:
        lines += [
            "",
            "<details><summary>Agent runs</summary>",
            "",
            "| agent | model | turns | tool calls | input tok | cached | output tok |",
            "|---|---|--:|--:|--:|--:|--:|",
        ]
        for r in report.runs:
            u = r.usage
            lines.append(
                f"| {r.role} | `{r.model}` | {r.turns} | {r.tool_calls} | {u.input_tokens:,} "
                f"| {u.cache_read_tokens:,} | {u.output_tokens:,} |"
            )
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"
