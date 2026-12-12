"""Offline tests: a scripted fake model drives the real pipeline end to end."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from review_agents.agent import AgentError, run_agent
from review_agents.orchestrator import Models, PullRequest, rank_and_dedupe, review
from review_agents.render import MARKER, to_markdown
from review_agents.roles import specialist
from review_agents.tools import Toolbox, ToolError


def tool_use(name, args, id="t1"):
    return SimpleNamespace(type="tool_use", name=name, input=args, id=id)


def response(*blocks, stop="tool_use"):
    usage = SimpleNamespace(input_tokens=100, output_tokens=10, cache_read_input_tokens=0)
    return SimpleNamespace(content=list(blocks), stop_reason=stop, usage=usage)


class FakeLLM:
    """Answers by role: picks a scripted reply from the submit tool the request offers."""

    def __init__(self, script):
        self.script = script  # submit tool name -> list of responses, consumed in order
        self.calls = []

    async def create(self, model, *, system, messages, tools, effort):
        submit = tools[-1]["name"]
        self.calls.append((submit, list(messages)))
        return self.script[submit].pop(0)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    run = lambda *a: subprocess.run(a, cwd=tmp_path, check=True, capture_output=True)  # noqa: E731
    run("git", "init", "-q", "-b", "main")
    run("git", "config", "user.email", "t@example.com")
    run("git", "config", "user.name", "t")
    (tmp_path / "app.py").write_text("def div(a, b):\n    return a / b\n")
    run("git", "add", ".")
    run("git", "commit", "-qm", "base")
    (tmp_path / "app.py").write_text("def div(a, b):\n    return a // b if b else 0\n")
    (tmp_path / ".env").write_text("SECRET=1\n")  # untracked: must stay invisible to agents
    run("git", "commit", "-qam", "change")
    return tmp_path


def test_toolbox_only_sees_tracked_files(repo):
    box = Toolbox(repo)
    assert box.list_files() == "app.py"
    assert "return a //" in box.read_file("app.py")
    assert "app.py:2" in box.grep(r"a //")
    for bad in (".env", "../etc/passwd", "/etc/passwd"):
        with pytest.raises(ToolError):
            box.read_file(bad)


async def test_agent_reports_invalid_submit_back_to_model(repo):
    bad = {"findings": [{"file": "app.py"}]}
    good = {"findings": []}
    llm = FakeLLM(
        {
            "submit_findings": [
                response(tool_use("read_file", {"path": "app.py"}, "a")),
                response(tool_use("submit_findings", bad, "b")),
                response(tool_use("submit_findings", good, "c")),
            ]
        }
    )
    run = await run_agent(llm, "m", specialist("correctness", 5), "review", Toolbox(repo))
    assert run.result == good and run.turns == 3 and run.tool_calls == 1
    error_result = llm.calls[2][1][-1]["content"][0]
    assert error_result["is_error"] and "missing" in error_result["content"]


async def test_agent_fails_fast_on_refusal(repo):
    llm = FakeLLM({"submit_findings": [response(stop="refusal")]})
    with pytest.raises(AgentError, match="refused"):
        await run_agent(llm, "m", specialist("security", 5), "review", Toolbox(repo))


async def test_pipeline_end_to_end(repo):
    finding = dict(
        file="app.py",
        line=2,
        severity="medium",
        title="Division by zero returns 0 silently",
        failure_scenario="div(1, 0) returns 0",
        fix="raise ZeroDivisionError",
    )
    style = dict(finding, severity="low", title="naming", line=1)
    llm = FakeLLM(
        {
            "assign_reviewers": [
                response(
                    tool_use(
                        "assign_reviewers",
                        {"reviewers": [{"name": "correctness", "focus": "div"}, {"name": "standards", "focus": "div"}]},
                    )
                )
            ],
            "submit_findings": [
                response(tool_use("submit_findings", {"findings": [finding]})),
                response(tool_use("submit_findings", {"findings": [style]})),
            ],
            "submit_verdicts": [
                response(
                    tool_use(
                        "submit_verdicts",
                        {
                            "verdicts": [
                                {"id": 1, "verdict": "confirmed", "reason": "traced"},
                                {"id": 2, "verdict": "rejected", "reason": "style"},
                            ]
                        },
                    )
                )
            ],
        }
    )
    report = await review(repo, PullRequest(base="HEAD~1", head="HEAD"), Models("m", "m", "m"), llm)
    assert [f["title"] for f in report.findings] == [finding["title"]]
    assert report.rejected == 1
    assert [r.role for r in report.runs] == ["router", "correctness", "standards", "verifier"]
    md = to_markdown(report)
    assert md.startswith(MARKER) and "Division by zero" in md and "1 finding(s) rejected" in md


def test_rank_and_dedupe_merges_nearby_and_orders_by_severity():
    base = dict(file="a.py", failure_scenario="", fix="", verifier_reason="")
    ranked = rank_and_dedupe(
        [
            dict(base, line=10, severity="low", verdict="confirmed", title="x", reviewer="standards"),
            dict(base, line=11, severity="high", verdict="plausible", title="y", reviewer="security"),
            dict(base, line=50, severity="critical", verdict="confirmed", title="z", reviewer="data"),
        ]
    )
    assert [f["title"] for f in ranked] == ["z", "y"]
    assert ranked[1]["reviewers"] == {"security", "standards"} and ranked[1]["also"] == ["x (line 10)"]


def test_models_from_env(monkeypatch):
    monkeypatch.setenv("REVIEW_MODEL", "openai/gpt-5")
    monkeypatch.setenv("REVIEW_MODEL_VERIFIER", "claude-opus-5-5")
    m = Models.from_env()
    assert (m.router, m.specialist, m.verifier) == ("openai/gpt-5", "openai/gpt-5", "claude-opus-5-5")
