"""CLI: python -m review_agents --base origin/main [--pr 12 --post]

Runs locally against any git checkout, or in CI through the reusable workflow.
PR title and body come from the PR_TITLE / PR_BODY environment variables so that CI
never interpolates untrusted text into a shell command.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from dataclasses import asdict
from pathlib import Path

from .github import post_sticky_comment
from .orchestrator import Models, PullRequest, review
from .render import to_markdown


def main() -> int:
    parser = argparse.ArgumentParser(prog="review_agents", description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path("."), help="git checkout to review")
    parser.add_argument("--base", required=True, help="base ref, e.g. origin/main")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--model", help="model for every stage (else REVIEW_MODEL, else claude-opus-5-5)")
    parser.add_argument("--pr", type=int, help="pull request number, for --post")
    parser.add_argument(
        "--post", action="store_true", help="post/update the PR comment (needs gh and GITHUB_REPOSITORY)"
    )
    parser.add_argument("--json", type=Path, help="also write the raw report as JSON here")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    if args.post and not (args.pr and os.environ.get("GITHUB_REPOSITORY")):
        parser.error("--post needs --pr and GITHUB_REPOSITORY")

    models = Models.from_env(args.model)
    pr = PullRequest(
        base=args.base, head=args.head, title=os.environ.get("PR_TITLE", ""), body=os.environ.get("PR_BODY", "")
    )
    report = asyncio.run(review(args.repo, pr, models))

    repo = os.environ.get("GITHUB_REPOSITORY")
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    markdown = to_markdown(report, repo_url=f"{server}/{repo}" if repo else None, sha=os.environ.get("REVIEW_HEAD_SHA"))
    print(markdown)
    if args.json:
        args.json.write_text(json.dumps(asdict(report), indent=1, default=sorted))
    if args.post:
        print(f"Posted: {post_sticky_comment(repo, args.pr, markdown)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
