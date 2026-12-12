"""Post the report as one sticky PR comment, updated in place on every run."""

from __future__ import annotations

import json
import subprocess

from .render import MARKER


def _gh(*args: str, body: str | None = None) -> str:
    return subprocess.run(["gh", "api", *args], input=body, capture_output=True, text=True, check=True).stdout


def post_sticky_comment(repo: str, pr_number: int, markdown: str) -> str:
    comments = json.loads(_gh(f"repos/{repo}/issues/{pr_number}/comments", "--paginate", "--slurp"))
    existing = next((c for c in (c for page in comments for c in page) if MARKER in (c.get("body") or "")), None)
    payload = json.dumps({"body": markdown})
    if existing:
        out = _gh("-X", "PATCH", f"repos/{repo}/issues/comments/{existing['id']}", "--input", "-", body=payload)
    else:
        out = _gh("-X", "POST", f"repos/{repo}/issues/{pr_number}/comments", "--input", "-", body=payload)
    return json.loads(out)["html_url"]
