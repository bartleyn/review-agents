"""The agent loop every role shares: call the model, run its tool calls, repeat until it submits.

Each role ends by calling its own `submit_*` tool, whose input is the role's structured
result. That keeps output parsing out of free text and works on any model behind the
gateway, since tool use is part of the portable API.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from .llm import LLM, Usage
from .tools import SCHEMAS, Toolbox, ToolError

log = logging.getLogger(__name__)


class AgentError(RuntimeError):
    pass


@dataclass
class Role:
    name: str
    system: str
    submit: dict  # tool schema whose input is the result
    validate: Callable[[dict], None]  # raises ValueError with a message for the model
    effort: str = "high"
    use_repo_tools: bool = True
    max_turns: int = 30


@dataclass
class AgentRun:
    role: str
    model: str
    result: dict | None = None
    error: str | None = None
    turns: int = 0
    tool_calls: int = 0
    usage: Usage = field(default_factory=Usage)


async def run_agent(llm: LLM, model: str, role: Role, prompt: str, toolbox: Toolbox | None) -> AgentRun:
    run = AgentRun(role=role.name, model=model)
    tools = (SCHEMAS if role.use_repo_tools else []) + [role.submit]
    messages: list = [{"role": "user", "content": prompt}]
    submit_name = role.submit["name"]

    for turn in range(1, role.max_turns + 1):
        run.turns = turn
        response = await llm.create(model, system=role.system, messages=messages, tools=tools, effort=role.effort)
        run.usage.add(response.usage)
        if response.stop_reason == "refusal":
            raise AgentError(f"{role.name}: model refused ({getattr(response, 'stop_details', None)})")
        if response.stop_reason == "max_tokens":
            raise AgentError(f"{role.name}: hit max_tokens on turn {turn}")
        messages.append({"role": "assistant", "content": response.content})

        calls = [b for b in response.content if b.type == "tool_use"]
        if not calls:
            messages.append({"role": "user", "content": f"Call {submit_name} to finish."})
            continue

        results = []
        for call in calls:
            if call.name == submit_name:
                try:
                    role.validate(call.input)
                except ValueError as exc:
                    results.append(
                        _tool_result(call.id, f"Invalid {submit_name} input: {exc}. Fix and resubmit.", True)
                    )
                    continue
                run.result = call.input
                return run
            run.tool_calls += 1
            try:
                output, is_error = toolbox.call(call.name, call.input), False
            except ToolError as exc:
                output, is_error = str(exc), True
            log.debug("%s %s(%s) -> %d chars", role.name, call.name, json.dumps(call.input)[:120], len(output))
            results.append(_tool_result(call.id, output, is_error))

        if turn == role.max_turns - 1:
            results.append({"type": "text", "text": f"One turn left: call {submit_name} now with what you have."})
        messages.append({"role": "user", "content": results})

    raise AgentError(f"{role.name}: no {submit_name} after {role.max_turns} turns")


def _tool_result(tool_use_id: str, content: str, is_error: bool) -> dict:
    return {"type": "tool_result", "tool_use_id": tool_use_id, "content": content, "is_error": is_error}
