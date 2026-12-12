"""Read-only repository tools the agents can call.

Every path is checked against `git ls-files`, so agents see only tracked files: no path
traversal, no untracked .env files, no writes. The PR under review is untrusted input, so
the tools are the security boundary, not the prompts.
"""

from __future__ import annotations

import fnmatch
import subprocess
from pathlib import Path

MAX_CHARS = 20_000
READ_WINDOW = 400

SCHEMAS = [
    {
        "name": "list_files",
        "description": "List tracked files in the repository, optionally filtered by a glob such as 'src/**/*.ts'.",
        "input_schema": {
            "type": "object",
            "properties": {"glob": {"type": "string", "description": "fnmatch glob; omit for all files"}},
            "additionalProperties": False,
        },
    },
    {
        "name": "read_file",
        "description": f"Read a tracked file with line numbers. Returns at most {READ_WINDOW} lines per call.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "grep",
        "description": "Search tracked files with an extended regex (git grep -nE): find callers, definitions, usages.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "glob": {"type": "string", "description": "limit to paths matching this glob"},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    },
]


class ToolError(Exception):
    """A bad tool call: reported back to the model as an error result, not raised to the run."""


def _clip(text: str) -> str:
    if len(text) <= MAX_CHARS:
        return text
    return text[:MAX_CHARS] + f"\n[output clipped at {MAX_CHARS} chars; narrow the request]"


class Toolbox:
    def __init__(self, root: Path):
        self.root = root.resolve()
        listed = subprocess.run(["git", "ls-files", "-z"], cwd=self.root, capture_output=True, check=True)
        self.tracked = sorted(p for p in listed.stdout.decode().split("\0") if p)
        self._tracked_set = set(self.tracked)

    def call(self, name: str, args: dict) -> str:
        handler = {"list_files": self.list_files, "read_file": self.read_file, "grep": self.grep}.get(name)
        if handler is None:
            raise ToolError(f"unknown tool {name!r}")
        try:
            return handler(**args)
        except TypeError as exc:
            raise ToolError(f"bad arguments for {name}: {exc}") from exc

    def list_files(self, glob: str | None = None) -> str:
        files = [f for f in self.tracked if glob is None or fnmatch.fnmatch(f, glob)]
        return _clip("\n".join(files) or "(no tracked files match)")

    def read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        path = path.removeprefix("./")
        if path not in self._tracked_set:
            raise ToolError(f"{path!r} is not a tracked file (use list_files)")
        lines = (self.root / path).read_text(errors="replace").splitlines()
        start = max(start_line, 1)
        end = min(end_line or start + READ_WINDOW - 1, start + READ_WINDOW - 1, len(lines))
        body = "\n".join(f"{n:>5}  {lines[n - 1]}" for n in range(start, end + 1))
        return _clip(f"{path} lines {start}-{end} of {len(lines)}\n{body}")

    def grep(self, pattern: str, glob: str | None = None) -> str:
        cmd = ["git", "grep", "-nIE", "-e", pattern, "--"]
        if glob:
            cmd.append(f":(glob){glob}")
        result = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True)
        if result.returncode == 1:
            return "(no matches)"
        if result.returncode != 0:
            raise ToolError(result.stderr.strip() or "git grep failed")
        return _clip(result.stdout)
