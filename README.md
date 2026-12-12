# review-agents

Multi-agent pull request review. A router plans the review, specialist agents review in
parallel with read-only access to the repository, an adversarial verifier tries to disprove
every finding, and what survives is ranked into one PR comment.

Runs on Claude through the Anthropic API, or on any model behind
[Vercel AI Gateway](https://vercel.com/docs/ai-gateway), chosen per stage.

```mermaid
flowchart LR
    PR[PR diff + description] --> R[router<br/>effort: low, no tools]
    R -->|focus notes| C[correctness]
    R --> S[security]
    R --> D[data]
    R --> T[standards]
    C & S & D & T -->|structured findings| V[verifier<br/>tries to disprove each]
    V -->|verdicts| A[rank + dedupe<br/>plain code]
    A --> M[sticky PR comment]
    subgraph tools [read-only repo tools]
        L[list_files] --- F[read_file] --- G[grep]
    end
    C & S & D & T & V -.-> tools
```

## How it works

| Stage | What it does | Why it is separate |
|---|---|---|
| **Router** | Reads the PR summary and changed files, picks specialists and writes a focus note for each. | Cheap planning step (low effort, no tools); a README-only change doesn't pay for a SQL review. If it fails, every specialist runs. |
| **Specialists** (`correctness`, `security`, `data`, `standards`) | Each runs its own tool-use loop over the diff, reading callers, tests and definitions before reporting. Up to 8 findings each, each with a concrete failure scenario. | Narrow prompts find more than one broad prompt; they run concurrently, and one failing doesn't sink the review (the failure is shown in the comment). |
| **Verifier** | Gets every candidate finding and the same tools, and must give each one a verdict: `confirmed`, `plausible` or `rejected`. | Reviewers over-report. An independent agent whose job is to disprove claims cuts false positives, and can run on a *different model* than the reviewers. |
| **Rank + dedupe** | Drops rejected findings, sorts by severity then verdict, merges findings within 3 lines of each other. | Deterministic work stays in code: cheaper, testable, reproducible. |

Design points:

- **Structured hand-offs.** Every agent ends by calling its own `submit_*` tool; the tool input is
  its result. The orchestrator validates it and sends errors back to the model to fix, so no stage
  parses free text, and the loop works on any model that supports tool use.
- **The tools are the security boundary.** A PR is untrusted input that can contain prompt injection.
  Agents can only list, read and grep files tracked by git: no writes, no shell, no network, no
  untracked files such as `.env`. In CI, PR text reaches the process through environment variables,
  never interpolated into a shell command.
- **One API, many models.** Both backends speak the Anthropic Messages API, so the agent loop is
  identical. A bare Claude ID (`claude-opus-5-5`) goes to Anthropic with adaptive thinking, per-stage
  effort and server-side refusal fallbacks; a `provider/model` ID (`openai/gpt-5`,
  `anthropic/claude-opus-5`) goes through the gateway with the portable request only.
- **Observable.** The comment ends with a per-agent table of turns, tool calls and tokens, and CI
  uploads the full report as JSON.
- **Fails loudly.** Refusals, token-limit cut-offs, turn limits and an all-specialists failure raise;
  a single failed specialist is reported in the comment rather than silently missing.

## Use it in a repository

1. Copy [`examples/ai-review.yml`](examples/ai-review.yml) to `.github/workflows/ai-review.yml`.
2. Add a repository secret: `ANTHROPIC_API_KEY`, and/or `AI_GATEWAY_API_KEY` for gateway models.
3. Create the label: `gh label create ai-review --color 5319e7 --description "Run multi-agent review"`.
4. Add the `ai-review` label to a PR. It reviews then, and again on every push while the label stays.

Optional repository variables choose models without editing the workflow:

| Variable | Effect |
|---|---|
| `REVIEW_MODEL` | Model for every stage. Default `claude-opus-5-5`. |
| `REVIEW_MODEL_VERIFIER` | A different model for the verifier, e.g. review with `openai/gpt-5`, verify with `claude-opus-5-5`. |

PRs from forks are skipped, since GitHub does not pass secrets to them.

## Run locally

```bash
uv venv && uv pip install -e ".[dev]"
export ANTHROPIC_API_KEY=...            # or AI_GATEWAY_API_KEY for provider/model ids
python -m review_agents --repo ~/code/some-repo --base origin/main            # prints the report
REVIEW_MODEL=openai/gpt-5 python -m review_agents --repo . --base main --json out.json
```

Per-stage overrides: `REVIEW_MODEL_ROUTER`, `REVIEW_MODEL_SPECIALIST`, `REVIEW_MODEL_VERIFIER`.

## Layout

```
review_agents/
  llm.py           backend routing: Anthropic API or Vercel AI Gateway, by model name
  agent.py         the shared tool-use loop; ends when the agent calls its submit tool
  tools.py         read-only repo tools, limited to git-tracked files
  roles.py         prompts, submit schemas and validators for router, specialists, verifier
  orchestrator.py  the pipeline and the rank/dedupe step
  render.py        report -> markdown
  github.py        sticky PR comment via gh
.github/workflows/review.yml   the reusable workflow other repos call
tests/             offline tests: a scripted fake model drives the real pipeline
```

```bash
pytest -q && ruff check .
```
