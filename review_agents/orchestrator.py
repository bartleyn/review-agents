"""The review pipeline: route -> specialists in parallel -> verify -> rank -> one report.

    diff ──► router ──► correctness ─┐
                       security    ─┼─► verifier ──► rank + dedupe ──► PR comment
                       data        ─┤
                       standards   ─┘

Agents never talk to each other directly; the orchestrator passes structured results
between stages, so every hand-off is inspectable and each stage can run on its own model.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .agent import AgentError, AgentRun, run_agent
from .llm import DEFAULT_MODEL, LLM
from .roles import ROUTER, SEVERITIES, SPECIALISTS, specialist, verifier
from .tools import Toolbox

log = logging.getLogger(__name__)

MAX_DIFF_CHARS = 150_000
MAX_FINDINGS_PER_SPECIALIST = 8
DEDUPE_LINE_WINDOW = 3


@dataclass
class Models:
    """Which model each stage runs on. REVIEW_MODEL sets all; REVIEW_MODEL_<STAGE> overrides one."""

    router: str
    specialist: str
    verifier: str

    @classmethod
    def from_env(cls, default: str | None = None) -> Models:
        base = default or os.environ.get("REVIEW_MODEL") or DEFAULT_MODEL
        pick = lambda stage: os.environ.get(f"REVIEW_MODEL_{stage.upper()}") or base  # noqa: E731
        return cls(router=pick("router"), specialist=pick("specialist"), verifier=pick("verifier"))


@dataclass
class PullRequest:
    base: str
    head: str
    title: str = ""
    body: str = ""


@dataclass
class Report:
    findings: list[dict] = field(default_factory=list)  # kept findings, ranked
    rejected: int = 0
    runs: list[AgentRun] = field(default_factory=list)
    diff_truncated: bool = False
    changed_files: int = 0


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout


async def review(root: Path, pr: PullRequest, models: Models, llm: LLM | None = None) -> Report:
    llm = llm or LLM()
    span = f"{pr.base}...{pr.head}"
    stat = git(root, "diff", "--stat", span)
    diff = git(root, "diff", "--unified=5", span)
    report = Report(changed_files=len(git(root, "diff", "--name-only", span).split()))
    if not diff.strip():
        return report
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS]
        report.diff_truncated = True

    toolbox = Toolbox(root)
    summary = f"Title: {pr.title}\n\nDescription:\n{pr.body or '(none)'}\n\nChanged files:\n{stat}"
    diff_block = f"<diff>\n{diff}\n</diff>" + (
        f"\n\nThe diff above is cut at {MAX_DIFF_CHARS} characters; read the remaining changed files with the tools."
        if report.diff_truncated
        else ""
    )

    # 1. Router: which specialists, with what focus.
    assignments = await _route(llm, models.router, summary, report)

    # 2. Specialists in parallel. One failing does not sink the others, but it is reported.
    async def one(name: str, focus: str) -> AgentRun:
        prompt = f"{summary}\n\nYour focus for this PR: {focus}\n\n{diff_block}"
        try:
            return await run_agent(
                llm, models.specialist, specialist(name, MAX_FINDINGS_PER_SPECIALIST), prompt, toolbox
            )
        except Exception as exc:  # record and keep going; surfaced in the report
            log.exception("specialist %s failed", name)
            return AgentRun(role=name, model=models.specialist, error=f"{type(exc).__name__}: {exc}")

    specialist_runs = await asyncio.gather(*(one(a["name"], a["focus"]) for a in assignments))
    report.runs.extend(specialist_runs)
    if all(r.error for r in specialist_runs):
        raise AgentError("every specialist failed: " + "; ".join(f"{r.role}: {r.error}" for r in specialist_runs))

    candidates = [
        {"id": i, "reviewer": run.role, **finding}
        for i, (run, finding) in enumerate(
            ((run, f) for run in specialist_runs if run.result for f in run.result["findings"]), start=1
        )
    ]
    if not candidates:
        return report

    # 3. Verifier: an independent agent tries to disprove each finding.
    prompt = f"{summary}\n\n{diff_block}\n\nFindings to verify:\n" + json.dumps(candidates, indent=1)
    verify_run = await run_agent(llm, models.verifier, verifier({c["id"] for c in candidates}), prompt, toolbox)
    report.runs.append(verify_run)
    verdicts = {v["id"]: v for v in verify_run.result["verdicts"]}

    # 4. Rank and dedupe (plain code: no model needed to sort a list).
    kept = []
    for c in candidates:
        v = verdicts[c["id"]]
        if v["verdict"] == "rejected":
            report.rejected += 1
            continue
        kept.append({**c, "verdict": v["verdict"], "verifier_reason": v["reason"]})
    report.findings = rank_and_dedupe(kept)
    return report


async def _route(llm: LLM, model: str, summary: str, report: Report) -> list[dict]:
    try:
        run = await run_agent(llm, model, ROUTER, summary, toolbox=None)
    except Exception as exc:
        log.warning("router failed (%s); running every specialist", exc)
        report.runs.append(AgentRun(role="router", model=model, error=str(exc)))
        return [{"name": n, "focus": "Review the whole change."} for n in SPECIALISTS]
    report.runs.append(run)
    seen, assignments = set(), []
    for a in run.result["reviewers"]:
        if a["name"] not in seen:
            seen.add(a["name"])
            assignments.append(a)
    return assignments


def rank_and_dedupe(findings: list[dict]) -> list[dict]:
    """Most severe first, confirmed before plausible; near-identical locations merged."""
    order = lambda f: (SEVERITIES.index(f["severity"]), f["verdict"] != "confirmed", f["file"], f["line"])  # noqa: E731
    merged: list[dict] = []
    for f in sorted(findings, key=order):
        twin = next(
            (m for m in merged if m["file"] == f["file"] and abs(m["line"] - f["line"]) <= DEDUPE_LINE_WINDOW),
            None,
        )
        if twin:
            twin["reviewers"].add(f["reviewer"])
            if f["title"] != twin["title"]:
                twin["also"].append(f"{f['title']} (line {f['line']})")
        else:
            merged.append({**f, "reviewers": {f["reviewer"]}, "also": []})
    return merged
