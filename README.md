# agent-loop

A small, autonomous **multi-agent development loop** in Rust. It drives
command-line coding agents (Codex, Claude, DeepSeek, …) through an
**implement → review → fix** pipeline on isolated git worktrees, and keeps
making progress even when an individual agent is rate-limited or crashes.

It started as a from-scratch Rust reimplementation of a Python orchestration
script — and, fittingly, its own `run-e2e` and `run-merge` loops were
implemented by running the implement loop on itself.

## What it does

- **Queue → schedule → execute.** Tasks live in a file-backed queue. A scheduler
  assigns each task to a primary agent and runs it through a multi-stage pipeline,
  recording results.
- **Isolated worktrees.** Every task runs in its own `git worktree` on a throwaway
  branch; your main checkout is never touched. The implement loop never commits or
  pushes — it leaves changes uncommitted for you to review.
- **Resilient by design:**
  - **Output classification** — success/failure is decided by parsing each agent's
    JSON event stream, not just its exit code (so an agent that prints an error and
    exits 0 is correctly treated as failed).
  - **Fallback** — when the primary agent hits a usage limit or times out, the stage
    automatically falls back to a secondary engine (DeepSeek by default).
  - **Cross-agent review** — a different agent reviews the implementer's work.
  - **Leases + recovery** — a crashed or hung stage is automatically requeued.
  - **Per-agent timeouts** — a stuck agent's entire process group is killed.
  - **Cross-process safety** — the queue is guarded by `flock`, so multiple workers
    (and processes) coordinate without corrupting state.
  - **Real-work gate** — a task is only "done" if the agent produced actual changes
    **and** your check command passes.

## Commands

- `agent-loop bootstrap` — ask an agent to analyze the project and write `agent-loop.toml`.
- `agent-loop run-implement` — the core daemon: take queued tasks through implement → review → fix.
- `agent-loop run-e2e` — re-validate completed tasks by running their suites N times, with agent triage of failures.
- `agent-loop run-merge` — a tournament that pairwise-merges task branches, fixing only *new* regressions.

Useful `run-implement` flags: `--max-total`, `--workers` (per engine),
`--lease-seconds`, `--poll-seconds`, `--agent-timeout-seconds`,
`--disable-deepseek-fallback`.

## Configuration — `agent-loop.toml`

```toml
agent_engines = ["codex", "claude"]   # primary engines (balanced across tasks; the "other" one reviews)
container_engine = "container"         # container CLI (optional; e.g. "docker")
check_cmd = "cargo fmt --check && cargo clippy --all-targets --all-features -- -D warnings && cargo test"
check_scope = "each_repo"              # or "agent_cwd" for one gate over a multi-repo workspace
# deepseek_cmd = "..."                 # fallback command (defaults to a DeepSeek CLI invocation)
```

`check_cmd` is your project's green gate (tests/lint/build). It runs inside each
task's worktree, and the loop also writes a `dev/check.sh` wrapper that runs it.
By default, multi-repo tasks run `check_cmd` once per repo worktree. Set
`check_scope = "agent_cwd"` when the gate must run once from the directory the
agent sees; for multi-repo tasks this is the run directory containing all repo
worktrees as sibling directories.

### Agent commands & local aliases (optional)

`agent-loop` just shells out to whatever each engine name maps to. The built-in
mapping in `src/agents.rs` is the author's local setup and assumes a few
**optional** CLI wrappers are on your `PATH`:

| engine              | command it runs                       | assumed local alias        |
|---------------------|---------------------------------------|----------------------------|
| `codex`             | `c exec --json …`                     | `c` → Codex CLI            |
| `claude`            | `cl -p --output-format stream-json …` | `cl` → Claude Code CLI     |
| deepseek (fallback) | `pi --provider deepseek …`            | `pi` → a DeepSeek CLI      |

**These aliases are not required.** Any unknown engine string is passed through
verbatim, so you can point `agent_engines` at any command you like
(e.g. `agent_engines = ["my-agent --flags"]`) or edit the mapping in
`src/agents.rs`. The loop only needs an agent to (a) accept a prompt as its final
argument and (b) edit files in the working directory. JSON-output classification
is a bonus that applies when the `codex`/`claude` engines are used.

> For the `claude` engine, the loop unsets `ANTHROPIC_API_KEY` (and related vars)
> so it uses your local Claude subscription/login rather than an API key.

## Tasks — `.agent-loop/queue/tasks.jsonl`

One JSON object per line:

```json
{"id": "my-task", "prompt": "Do the thing. Keep ./dev/check.sh green. Don't commit or push.", "repos": ["."]}
```

`repos` lists the git repositories to work in (use `["."]` for the current repo;
list multiple paths for a multi-repo task — each must be a git repo with commits).

## Usage

```sh
cargo build --release

# Run from your project's git root (it must have at least one commit):
echo '{"id":"t1","prompt":"...","repos":["."]}' >> .agent-loop/queue/tasks.jsonl
/path/to/agent-loop run-implement --max-total 1
```

Per-stage transcripts, check logs, and diffs land in `.agent-loop/runs/<run_id>/`;
completed tasks move to `.agent-loop/queue/done.jsonl`. The process exits non-zero
if any task ends failed or blocked.

## Requirements

- Rust (2024 edition) and `git`
- The agent CLIs you reference, authenticated (the optional aliases above, or your own)
- Optionally, a container engine

## License

MIT — see [LICENSE](LICENSE). Do whatever you want.
