use crate::agents::{AgentExecutor, Classification, classify_agent_result};
use crate::config::AgentLoopConfig;
use crate::queue::QueueStore;
use crate::state::Task;
use crate::workspace::{Workspace, remove_worktree, resolve_repo_within};
use anyhow::{Context, Result};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tracing::{info, warn};
use uuid::Uuid;

/// Git identity used for the merge commits this loop creates. Injected per
/// command so the loop works even in repos without a configured user.
const GIT_ID: &[&str] = &[
    "-c",
    "user.name=agent-loop",
    "-c",
    "user.email=agent-loop@local",
];

/// Default ceiling on a single merge-resolution agent invocation.
const MERGE_AGENT_TIMEOUT: Duration = Duration::from_secs(6 * 60 * 60);

/// The set of failing check items captured for a branch (or a merge result).
/// Backed by a `BTreeSet` so it is order-independent and de-duplicated: two gate
/// runs that report the same failures in a different order compare equal, which
/// is what makes regression diffing well-defined.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct FailureSignature {
    fails: BTreeSet<String>,
}

impl FailureSignature {
    fn from_fails(fails: Vec<String>) -> Self {
        Self {
            fails: fails.into_iter().collect(),
        }
    }

    fn contains(&self, item: &str) -> bool {
        self.fails.contains(item)
    }

    fn failure_count(&self) -> usize {
        self.fails.len()
    }
}

/// A branch competing in the tournament together with its baseline failure
/// signature (the gate result for its content).
#[derive(Debug, Clone)]
struct Candidate {
    branch: String,
    signature: FailureSignature,
}

/// Session-wide configuration shared across every repo tournament and worker.
#[derive(Clone)]
struct Session {
    workspace: Arc<Workspace>,
    check_cmd: String,
    run_dir: PathBuf,
    agent_engine: Option<String>,
    agent_timeout: Option<Duration>,
    workers: usize,
    /// Short token unique to this merge-loop invocation, woven into every
    /// intermediate merge-branch name so a re-run never collides with leftovers
    /// from a prior run (which would otherwise make `worktree add -b` fail and
    /// silently fall back to a parent).
    run_token: String,
}

/// An intermediate worktree + the merge branch it carries — both throwaway,
/// recorded so the tournament can tear them down at the end (keeping only the
/// final branch, whose ref already pins the winning commit).
#[derive(Debug, Clone)]
struct Intermediate {
    worktree: PathBuf,
    branch: String,
}

/// Per-round context handed to each worker thread (owns its data so it can be
/// moved across threads).
#[derive(Clone)]
struct MergeCtx {
    session: Session,
    repo_token: String,
    /// Canonicalized, workspace-confined path to the repo (via
    /// `resolve_repo_within`) so every worker shells git in a validated dir.
    repo_path: PathBuf,
    round: usize,
    /// Worktrees + merge branches created this tournament, collected across
    /// worker threads so they can be cleaned up once the final branch is set.
    intermediates: Arc<Mutex<Vec<Intermediate>>>,
}

/// Outcome of a `git merge` into a freshly created merge branch.
enum MergeOutcome {
    Clean,
    Conflict,
}

// ---- pure helpers (unit tested) ----

/// Failures present in `merged` but in NEITHER parent's baseline — the
/// regressions the merge introduced. Pre-existing failures (present in either
/// parent) are excluded; those are explicitly NOT the merge's responsibility.
/// The result is sorted and de-duplicated (BTreeSet iteration order).
fn new_regressions(
    parent_a: &FailureSignature,
    parent_b: &FailureSignature,
    merged: &FailureSignature,
) -> Vec<String> {
    merged
        .fails
        .iter()
        .filter(|f| !parent_a.contains(f) && !parent_b.contains(f))
        .cloned()
        .collect()
}

/// A pairing needs an agent when the merge conflicted or introduced new
/// regressions; otherwise the merge is accepted as-is.
fn needs_agent(conflict: bool, regressions: &[String]) -> bool {
    conflict || !regressions.is_empty()
}

/// Split a round's candidates into pairs to merge plus an optional odd one out
/// that advances untouched (a "bye").
fn pair_round<T>(mut items: Vec<T>) -> (Vec<(T, T)>, Option<T>) {
    let bye = if items.len() % 2 == 1 {
        items.pop()
    } else {
        None
    };
    let mut pairs = Vec::with_capacity(items.len() / 2);
    let mut it = items.into_iter();
    while let (Some(a), Some(b)) = (it.next(), it.next()) {
        pairs.push((a, b));
    }
    (pairs, bye)
}

/// When a merge can't be salvaged, the candidate carried forward is the one with
/// fewer failures; ties keep `a` (the first parent).
fn stronger<'c>(a: &'c Candidate, b: &'c Candidate) -> &'c Candidate {
    if b.signature.failure_count() < a.signature.failure_count() {
        b
    } else {
        a
    }
}

/// Pair every done task's repos with its result branches, dropping rows that
/// produced no branches. `branches[i]` corresponds to `repos[i]` (see
/// implement.rs, which pushes them in lockstep).
fn gather_candidates(tasks: &[Task]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for task in tasks {
        // A task with no branches yet is normal — `zip` simply drops it. A task
        // with *some* branches but a count that differs from its repos means the
        // two lists drifted out of lockstep; pair what we can but flag it, since
        // a silent `zip` truncation would otherwise hide the corruption.
        if !task.branches.is_empty() && task.branches.len() != task.repos.len() {
            warn!(
                "merge: task {} has {} repo(s) but {} branch(es); pairing by position",
                task.id,
                task.repos.len(),
                task.branches.len()
            );
        }
        for (repo, branch) in task.repos.iter().zip(task.branches.iter()) {
            out.push((repo.clone(), branch.clone()));
        }
    }
    out
}

/// Group `(repo, branch)` pairs into a per-repo branch list, preserving
/// first-seen order within each repo. Tournaments run independently per repo
/// since branches from different repos cannot be merged together.
fn group_by_repo(candidates: Vec<(String, String)>) -> BTreeMap<String, Vec<String>> {
    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (repo, branch) in candidates {
        groups.entry(repo).or_default().push(branch);
    }
    groups
}

fn merge_branch_name(repo_token: &str, run_token: &str, round: usize, idx: usize) -> String {
    format!("agent-loop/merge-{repo_token}-{run_token}-r{round}-p{idx}")
}

fn final_branch_name(repo_token: &str) -> String {
    format!("agent-loop/merge-final-{repo_token}")
}

/// Reject branch/ref strings that git could interpret as options (so an
/// adversarial `task.branches` entry like `--foo` cannot inject a `git` flag,
/// even before a `--` separator is parsed). Empty refs are also rejected.
fn valid_git_ref(reference: &str) -> bool {
    !reference.is_empty() && !reference.starts_with('-')
}

fn merge_agent_prompt(check_cmd: &str, conflict: bool, regressions: &[String]) -> String {
    let mut what = Vec::new();
    if conflict {
        what.push("resolve the in-progress git merge conflicts in this worktree".to_string());
    }
    if !regressions.is_empty() {
        what.push(format!(
            "fix ONLY these newly-introduced check failures (leave any pre-existing failures \
             alone): {regressions:?}"
        ));
    }
    format!(
        "You are finishing a merge of two agent result branches.\n\nPlease {}.\n\n\
         Keep the check command green:\n    {check_cmd}\n\n\
         MANDATORY GUARDRAILS: stage your resolution with `git add`, but do NOT git push and do \
         NOT run any GitHub publishing/PR/release commands. Do not attempt to fix pre-existing \
         failures that are unrelated to this merge.\n",
        what.join(" and ")
    )
}

// ---- git plumbing ----

fn run_git(dir: &Path, args: &[&str]) -> Result<Output> {
    Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .with_context(|| format!("Failed to run git {args:?} in {dir:?}"))
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).trim().to_string()
}

/// `git worktree add -b <new_branch> <worktree> <start_ref>` — a fresh branch
/// rooted at `start_ref`, used as the merge target so the parent branch is never
/// double-checked-out.
fn worktree_add_branch(
    repo_path: &Path,
    new_branch: &str,
    start_ref: &str,
    worktree: &Path,
) -> Result<()> {
    if !valid_git_ref(new_branch) || !valid_git_ref(start_ref) {
        anyhow::bail!("refusing unsafe ref(s): new_branch '{new_branch}', start_ref '{start_ref}'");
    }
    if let Some(parent) = worktree.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create worktree parent {parent:?}"))?;
    }
    let wt = worktree.to_string_lossy();
    // `--` separates flags from the worktree path and (validated) start ref so a
    // leading-`-` value can never be parsed as an option. `-b <new_branch>` must
    // precede `--`; the branch name is validated above.
    let out = run_git(
        repo_path,
        &[
            "worktree",
            "add",
            "-b",
            new_branch,
            "--",
            wt.as_ref(),
            start_ref,
        ],
    )?;
    if !out.status.success() {
        anyhow::bail!(
            "git worktree add -b {new_branch} ({start_ref}) failed: {}",
            stderr_of(&out)
        );
    }
    Ok(())
}

/// `git worktree add --detach <worktree> <start_ref>` — a throwaway checkout for
/// measuring a branch's baseline without locking its branch ref.
fn worktree_add_detached(repo_path: &Path, start_ref: &str, worktree: &Path) -> Result<()> {
    if !valid_git_ref(start_ref) {
        anyhow::bail!("refusing unsafe start ref '{start_ref}'");
    }
    if let Some(parent) = worktree.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create worktree parent {parent:?}"))?;
    }
    let wt = worktree.to_string_lossy();
    // `--` separates flags from the worktree path and (validated) start ref.
    let out = run_git(
        repo_path,
        &["worktree", "add", "--detach", "--", wt.as_ref(), start_ref],
    )?;
    if !out.status.success() {
        anyhow::bail!(
            "git worktree add --detach ({start_ref}) failed: {}",
            stderr_of(&out)
        );
    }
    Ok(())
}

fn merge_in_progress(worktree: &Path) -> Result<bool> {
    let out = run_git(worktree, &["rev-parse", "-q", "--verify", "MERGE_HEAD"])?;
    Ok(out.status.success())
}

fn has_unmerged(worktree: &Path) -> Result<bool> {
    let out = run_git(worktree, &["ls-files", "--unmerged"])?;
    Ok(!String::from_utf8_lossy(&out.stdout).trim().is_empty())
}

fn worktree_dirty(worktree: &Path) -> Result<bool> {
    let out = run_git(worktree, &["status", "--porcelain"])?;
    Ok(!String::from_utf8_lossy(&out.stdout).trim().is_empty())
}

/// Merge `b_branch` into the worktree's current branch. A non-zero exit that
/// left a merge in progress is a conflict; any other failure (e.g. unrelated
/// histories) is an error.
fn git_merge(worktree: &Path, b_branch: &str) -> Result<MergeOutcome> {
    if !valid_git_ref(b_branch) {
        anyhow::bail!("refusing to merge unsafe ref '{b_branch}'");
    }
    let mut args: Vec<&str> = GIT_ID.to_vec();
    // `--` terminates options before the (validated) branch to merge.
    args.extend(["merge", "--no-edit", "--", b_branch]);
    let out = run_git(worktree, &args)?;
    if out.status.success() {
        return Ok(MergeOutcome::Clean);
    }
    if merge_in_progress(worktree)? {
        return Ok(MergeOutcome::Conflict);
    }
    anyhow::bail!(
        "git merge {b_branch} failed without entering a merge state: {}",
        stderr_of(&out)
    );
}

fn git_merge_abort(worktree: &Path) {
    let _ = run_git(worktree, &["merge", "--abort"]);
}

/// Commit whatever the agent staged/edited. Returns false when conflicts are
/// still unresolved (caller should abort and fall back to a parent) so we never
/// stage conflict markers as if they were resolved.
fn commit_resolution(worktree: &Path) -> Result<bool> {
    if has_unmerged(worktree)? {
        return Ok(false);
    }
    let add = run_git(worktree, &["add", "-A"])?;
    if !add.status.success() {
        anyhow::bail!("git add -A failed: {}", stderr_of(&add));
    }
    let merging = merge_in_progress(worktree)?;
    if merging || worktree_dirty(worktree)? {
        let mut args: Vec<&str> = GIT_ID.to_vec();
        if merging {
            args.extend(["commit", "--no-edit"]);
        } else {
            args.extend(["commit", "-m", "agent-loop merge resolution"]);
        }
        let out = run_git(worktree, &args)?;
        if !out.status.success() {
            return Ok(false);
        }
    }
    Ok(true)
}

fn set_final_branch(repo_path: &Path, repo_token: &str, winner_branch: &str) -> Result<String> {
    if !valid_git_ref(winner_branch) {
        anyhow::bail!("refusing to point final branch at unsafe ref '{winner_branch}'");
    }
    let name = final_branch_name(repo_token);
    // `--` terminates options before the branch name and (validated) start ref.
    let out = run_git(repo_path, &["branch", "-f", "--", &name, winner_branch])?;
    if !out.status.success() {
        anyhow::bail!("git branch -f {name} failed: {}", stderr_of(&out));
    }
    Ok(name)
}

// ---- orchestration ----

pub async fn run_merge_loop(
    config: &AgentLoopConfig,
    store: &QueueStore,
    workers: usize,
    workspace_dir: &Path,
) -> Result<()> {
    info!("Merge loop running with workers={}", workers);

    let done = store.load_done()?;
    let groups = group_by_repo(gather_candidates(&done));
    if groups.is_empty() {
        info!("merge: no completed branches to combine");
        return Ok(());
    }

    let run_id = Uuid::new_v4().to_string();
    let run_dir = workspace_dir
        .join(".agent-loop")
        .join("merge")
        .join(&run_id);
    std::fs::create_dir_all(&run_dir)
        .with_context(|| format!("Failed to create merge run dir {run_dir:?}"))?;

    // A short, ref-safe token unique to this invocation. Woven into every
    // intermediate merge-branch name so a re-run cannot collide with a prior
    // run's leftover `agent-loop/merge-*` refs.
    let run_token = run_id.split('-').next().unwrap_or("run").to_string();

    let session = Session {
        workspace: Arc::new(Workspace::new(workspace_dir.to_path_buf())),
        check_cmd: config.check_cmd.clone(),
        run_dir,
        agent_engine: config.agent_engines.first().cloned(),
        agent_timeout: Some(MERGE_AGENT_TIMEOUT),
        workers: workers.max(1),
        run_token,
    };

    let mut finals = Vec::new();
    for (repo, branches) in groups {
        match run_repo_tournament(&session, &repo, &branches) {
            Ok(Some(final_branch)) => finals.push(final_branch),
            Ok(None) => warn!("merge: repo {repo} produced no mergeable branches"),
            Err(e) => warn!("merge: tournament for repo {repo} failed: {e:#}"),
        }
    }
    info!(
        "merge: produced {} final branch(es): {:?}",
        finals.len(),
        finals
    );
    Ok(())
}

/// Run the full pairwise tournament for one repo and point its
/// `agent-loop/merge-final-*` branch at the winner.
fn run_repo_tournament(
    session: &Session,
    repo: &str,
    branches: &[String],
) -> Result<Option<String>> {
    let repo_token = Workspace::sanitize_repo(repo);
    // Confine the task-supplied repo path to the workspace root before any git
    // op (rejects absolute paths / `..` traversal, asserts a work tree), and use
    // the canonicalized path everywhere downstream.
    let repo_path = resolve_repo_within(&session.workspace.root, repo)?;

    // Throwaway baseline checkouts (detached, no branch) and intermediate merge
    // worktrees+branches, both torn down before we return. The final branch's
    // ref pins the winning commit, so deleting the intermediate branches is safe.
    let mut baseline_worktrees: Vec<PathBuf> = Vec::new();
    let intermediates: Arc<Mutex<Vec<Intermediate>>> = Arc::new(Mutex::new(Vec::new()));

    let mut candidates = Vec::new();
    for (i, branch) in branches.iter().enumerate() {
        let worktree = session.run_dir.join(format!("{repo_token}-baseline-{i}"));
        match baseline_signature(session, &repo_path, branch, &worktree) {
            Ok(signature) => {
                baseline_worktrees.push(worktree);
                candidates.push(Candidate {
                    branch: branch.clone(),
                    signature,
                });
            }
            Err(e) => warn!("merge: skipping branch {branch} (baseline failed): {e:#}"),
        }
    }
    if candidates.is_empty() {
        cleanup_intermediates(&repo_path, &baseline_worktrees, &intermediates);
        return Ok(None);
    }

    let mut round = 1;
    while candidates.len() > 1 {
        let (pairs, bye) = pair_round(candidates);
        let ctx = MergeCtx {
            session: session.clone(),
            repo_token: repo_token.clone(),
            repo_path: repo_path.clone(),
            round,
            intermediates: Arc::clone(&intermediates),
        };
        let mut winners = run_pairings(&ctx, pairs);
        if let Some(bye) = bye {
            winners.push(bye);
        }
        if winners.is_empty() {
            warn!("merge: round {round} for repo {repo} produced no winners");
            cleanup_intermediates(&repo_path, &baseline_worktrees, &intermediates);
            return Ok(None);
        }
        info!(
            "merge: repo {repo} round {round} -> {} candidate(s)",
            winners.len()
        );
        candidates = winners;
        round += 1;
    }

    let result = match candidates.into_iter().next() {
        Some(winner) => set_final_branch(&repo_path, &repo_token, &winner.branch).map(|name| {
            info!("merge: repo {repo} final {name} <- {}", winner.branch);
            Some(name)
        }),
        None => Ok(None),
    };
    // The final branch now holds its own ref to the winning commit; every
    // intermediate worktree/branch (winners included) is throwaway from here.
    // Always run cleanup, even when set_final_branch errored, so nothing leaks.
    cleanup_intermediates(&repo_path, &baseline_worktrees, &intermediates);
    result
}

/// Tear down every throwaway worktree this tournament created: the detached
/// baseline checkouts (worktree only — they carry no branch) and the
/// intermediate merge worktrees plus their `agent-loop/merge-*` branches. The
/// final branch already pins the winning commit, so dropping the intermediate
/// branches is safe. Best-effort via `remove_worktree` (never errors).
fn cleanup_intermediates(
    repo_path: &Path,
    baseline_worktrees: &[PathBuf],
    intermediates: &Arc<Mutex<Vec<Intermediate>>>,
) {
    for worktree in baseline_worktrees {
        let _ = remove_worktree(repo_path, worktree, None);
    }
    let drained: Vec<Intermediate> = {
        // A worker panic could poison this lock; cleanup is best-effort, so
        // recover the inner Vec rather than panicking and leaking worktrees.
        let mut guard = intermediates
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::mem::take(&mut *guard)
    };
    for item in drained {
        let _ = remove_worktree(repo_path, &item.worktree, Some(&item.branch));
    }
}

fn baseline_signature(
    session: &Session,
    repo_path: &Path,
    branch: &str,
    worktree: &Path,
) -> Result<FailureSignature> {
    worktree_add_detached(repo_path, branch, worktree)?;
    let (_green, fails, _output) = session.workspace.run_check(&session.check_cmd, worktree)?;
    Ok(FailureSignature::from_fails(fails))
}

/// Run a round's pairings on up to `workers` threads, returning the winners in
/// stable pairing order. A pairing that errors carries the stronger parent
/// forward instead of dropping a branch from the tournament.
fn run_pairings(ctx: &MergeCtx, pairs: Vec<(Candidate, Candidate)>) -> Vec<Candidate> {
    if pairs.is_empty() {
        return Vec::new();
    }
    let queue = Arc::new(Mutex::new(
        pairs.into_iter().enumerate().collect::<VecDeque<_>>(),
    ));
    let results = Arc::new(Mutex::new(Vec::<(usize, Candidate)>::new()));

    let mut handles = Vec::new();
    for _ in 0..ctx.session.workers.max(1) {
        let queue = Arc::clone(&queue);
        let results = Arc::clone(&results);
        let ctx = ctx.clone();
        handles.push(std::thread::spawn(move || {
            loop {
                let next = {
                    let mut q = queue.lock().expect("merge queue lock");
                    q.pop_front()
                };
                let Some((idx, (a, b))) = next else { break };
                // A merge worker that *panics* (rather than returning Err) must
                // not silently drop this candidate — that could zero out a whole
                // round. Catch the unwind and carry the stronger parent forward,
                // identically to the Err path.
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    merge_pair(&ctx, idx, &a, &b)
                }));
                let winner = match outcome {
                    Ok(Ok(c)) => c,
                    Ok(Err(e)) => {
                        warn!("merge: pairing {idx} failed ({e:#}); carrying stronger parent");
                        stronger(&a, &b).clone()
                    }
                    Err(_) => {
                        warn!("merge: pairing {idx} panicked; carrying stronger parent");
                        stronger(&a, &b).clone()
                    }
                };
                results
                    .lock()
                    .expect("merge results lock")
                    .push((idx, winner));
            }
        }));
    }
    for h in handles {
        let _ = h.join();
    }

    let mut out = results.lock().expect("merge results lock").clone();
    out.sort_by_key(|(idx, _)| *idx);
    out.into_iter().map(|(_, c)| c).collect()
}

/// Merge parent `b` into a fresh branch off parent `a`, run the gate, and (when
/// the merge conflicted or introduced regressions) drive an agent to resolve
/// only the new problems. Returns the winning candidate, or an error if the
/// merge can't be salvaged.
fn merge_pair(ctx: &MergeCtx, idx: usize, a: &Candidate, b: &Candidate) -> Result<Candidate> {
    let merge_branch = merge_branch_name(&ctx.repo_token, &ctx.session.run_token, ctx.round, idx);
    let worktree = ctx
        .session
        .run_dir
        .join(format!("{}-r{}-p{}", ctx.repo_token, ctx.round, idx));
    let repo_path = &ctx.repo_path;

    worktree_add_branch(repo_path, &merge_branch, &a.branch, &worktree)?;
    // Record the worktree+branch the moment they exist so the tournament can
    // tear them down later, even if this pairing later errors out.
    ctx.intermediates
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(Intermediate {
            worktree: worktree.clone(),
            branch: merge_branch.clone(),
        });
    let conflict = matches!(git_merge(&worktree, &b.branch)?, MergeOutcome::Conflict);

    let merged = gate_signature(ctx, &worktree)?;
    let regressions = new_regressions(&a.signature, &b.signature, &merged);

    if !needs_agent(conflict, &regressions) {
        return Ok(Candidate {
            branch: merge_branch,
            signature: merged,
        });
    }

    let class = run_merge_agent(ctx, idx, &worktree, conflict, &regressions)?;

    // A blocking classification (usage limit / timeout) means the agent never
    // finished its work. Attribute the failure to the agent itself rather than
    // letting the downstream "conflicts unresolved" / "regressions remain"
    // symptoms mask the real cause.
    if class.status.is_blocking() {
        git_merge_abort(&worktree);
        anyhow::bail!(
            "pairing {idx}: merge agent did not complete: {}",
            class.reason
        );
    }

    if !commit_resolution(&worktree)? {
        git_merge_abort(&worktree);
        anyhow::bail!(
            "pairing {idx}: conflicts unresolved after agent ({})",
            class.reason
        );
    }

    let after = gate_signature(ctx, &worktree)?;
    let remaining = new_regressions(&a.signature, &b.signature, &after);
    if !remaining.is_empty() {
        anyhow::bail!(
            "pairing {idx}: {} new regression(s) remain after agent ({}): {remaining:?}",
            remaining.len(),
            class.reason
        );
    }
    Ok(Candidate {
        branch: merge_branch,
        signature: after,
    })
}

fn gate_signature(ctx: &MergeCtx, worktree: &Path) -> Result<FailureSignature> {
    let (_green, fails, _output) = ctx
        .session
        .workspace
        .run_check(&ctx.session.check_cmd, worktree)?;
    Ok(FailureSignature::from_fails(fails))
}

/// Drive the resolution agent over the in-progress merge and return how its run
/// classified. The caller decides what a non-`Ok` status means for the pairing;
/// here we only run, log, and classify (mirroring `implement.rs::run_one_agent`).
fn run_merge_agent(
    ctx: &MergeCtx,
    idx: usize,
    worktree: &Path,
    conflict: bool,
    regressions: &[String],
) -> Result<Classification> {
    let engine = match ctx.session.agent_engine.as_deref() {
        Some(engine) => engine,
        None => anyhow::bail!("pairing {idx}: no agent engine configured to resolve merge"),
    };
    let prompt = merge_agent_prompt(&ctx.session.check_cmd, conflict, regressions);
    let run = AgentExecutor::new(engine)
        .run(&prompt, worktree, ctx.session.agent_timeout)
        .with_context(|| format!("pairing {idx}: merge agent failed to start"))?;
    let log = ctx.session.run_dir.join(format!(
        "{}-r{}-p{}-merge-agent.log",
        ctx.repo_token, ctx.round, idx
    ));
    if let Err(e) = std::fs::write(&log, &run.output) {
        warn!("merge: failed to write agent log {log:?}: {e}");
    }
    let class = classify_agent_result(engine, &run);
    info!(
        "merge: pairing {idx} agent {:?} ({})",
        class.status, class.reason
    );
    Ok(class)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AgentLoopConfig;
    use crate::queue::QueueStore;
    use crate::state::{STATUS_DONE, Task};
    use crate::test_utils::{task, temp_dir, write_done_tasks};

    // ---- pure helper unit tests ----

    fn sig(items: &[&str]) -> FailureSignature {
        FailureSignature::from_fails(items.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn signature_is_order_independent_and_deduped() {
        let a = sig(&["b", "a", "a"]);
        let b = sig(&["a", "b"]);
        assert_eq!(a, b);
        assert_eq!(a.failure_count(), 2);
        assert!(a.contains("a"));
        assert!(!a.contains("c"));
    }

    #[test]
    fn new_regressions_excludes_failures_present_in_either_parent() {
        let parent_a = sig(&["pre_a"]);
        let parent_b = sig(&["pre_b"]);
        let merged = sig(&["pre_a", "pre_b", "fresh_2", "fresh_1"]);

        // Only failures in NEITHER parent count, and they come out sorted.
        assert_eq!(
            new_regressions(&parent_a, &parent_b, &merged),
            vec!["fresh_1".to_string(), "fresh_2".to_string()]
        );
    }

    #[test]
    fn new_regressions_empty_when_all_preexisting_or_clean() {
        let parent_a = sig(&["x"]);
        let parent_b = sig(&["y"]);
        assert!(new_regressions(&parent_a, &parent_b, &sig(&["x", "y"])).is_empty());
        assert!(new_regressions(&parent_a, &parent_b, &sig(&[])).is_empty());
    }

    #[test]
    fn needs_agent_only_on_conflict_or_regression() {
        assert!(needs_agent(true, &[]));
        assert!(needs_agent(false, &["r".to_string()]));
        assert!(needs_agent(true, &["r".to_string()]));
        assert!(!needs_agent(false, &[]));
    }

    #[test]
    fn pair_round_pairs_evenly_and_byes_the_odd_one() {
        let (pairs, bye) = pair_round(vec![1, 2, 3, 4]);
        assert_eq!(pairs, vec![(1, 2), (3, 4)]);
        assert_eq!(bye, None);

        let (pairs, bye) = pair_round(vec![1, 2, 3]);
        assert_eq!(pairs, vec![(1, 2)]);
        assert_eq!(bye, Some(3));

        let (pairs, bye) = pair_round(vec![1]);
        assert!(pairs.is_empty());
        assert_eq!(bye, Some(1));
    }

    #[test]
    fn stronger_prefers_fewer_failures_ties_keep_first() {
        let a = Candidate {
            branch: "a".to_string(),
            signature: sig(&["1", "2"]),
        };
        let b = Candidate {
            branch: "b".to_string(),
            signature: sig(&["1"]),
        };
        assert_eq!(stronger(&a, &b).branch, "b");
        let tie = Candidate {
            branch: "c".to_string(),
            signature: sig(&["9", "8"]),
        };
        assert_eq!(stronger(&a, &tie).branch, "a");
    }

    #[test]
    fn gather_candidates_zips_repos_and_branches_skipping_branchless() {
        let mut t1 = task("t1", STATUS_DONE);
        t1.repos = vec!["api".to_string(), "web".to_string()];
        t1.branches = vec![
            "agent-loop/r1-api".to_string(),
            "agent-loop/r1-web".to_string(),
        ];
        let mut t2 = task("t2", STATUS_DONE);
        t2.repos = vec!["api".to_string()];
        t2.branches = vec!["agent-loop/r2-api".to_string()];
        let mut branchless = task("t3", STATUS_DONE);
        branchless.repos = vec!["api".to_string()];
        branchless.branches = vec![];

        let gathered = gather_candidates(&[t1, t2, branchless]);
        assert_eq!(
            gathered,
            vec![
                ("api".to_string(), "agent-loop/r1-api".to_string()),
                ("web".to_string(), "agent-loop/r1-web".to_string()),
                ("api".to_string(), "agent-loop/r2-api".to_string()),
            ]
        );

        let groups = group_by_repo(gathered);
        assert_eq!(
            groups.get("api").unwrap(),
            &vec![
                "agent-loop/r1-api".to_string(),
                "agent-loop/r2-api".to_string()
            ]
        );
        assert_eq!(groups.get("web").unwrap().len(), 1);
    }

    #[test]
    fn gather_candidates_pairs_by_position_when_lengths_drift() {
        // Fewer branches than repos (the lists drifted out of lockstep): the
        // surplus repo is dropped and only the positionally-paired entry remains.
        let mut t = task("t", STATUS_DONE);
        t.repos = vec!["api".to_string(), "web".to_string()];
        t.branches = vec!["agent-loop/only-one".to_string()];
        assert_eq!(
            gather_candidates(&[t]),
            vec![("api".to_string(), "agent-loop/only-one".to_string())]
        );
    }

    #[test]
    fn branch_names_are_ref_safe_and_descriptive() {
        assert_eq!(
            merge_branch_name("root", "abc123", 2, 5),
            "agent-loop/merge-root-abc123-r2-p5"
        );
        assert_eq!(
            final_branch_name("services-api"),
            "agent-loop/merge-final-services-api"
        );
    }

    #[test]
    fn merge_branch_names_are_unique_per_run_token() {
        // Two distinct run tokens for the same repo/round/pairing must not
        // collide, so a re-run never reuses a prior run's leftover refs.
        let first = merge_branch_name("repo", "run1tok", 1, 0);
        let second = merge_branch_name("repo", "run2tok", 1, 0);
        assert_ne!(first, second);
        assert!(first.contains("run1tok"));
        assert!(second.contains("run2tok"));
    }

    #[test]
    fn valid_git_ref_rejects_option_like_and_empty_refs() {
        assert!(valid_git_ref("agent-loop/run1-repo"));
        assert!(valid_git_ref("main"));
        assert!(!valid_git_ref("--upload-pack=evil"));
        assert!(!valid_git_ref("-x"));
        assert!(!valid_git_ref(""));
    }

    #[test]
    fn merge_agent_prompt_describes_only_requested_work() {
        let conflict_only = merge_agent_prompt("./dev/check.sh", true, &[]);
        assert!(conflict_only.contains("resolve the in-progress git merge conflicts"));
        assert!(conflict_only.contains("do NOT git push"));
        assert!(!conflict_only.contains("newly-introduced"));

        let regr = merge_agent_prompt("cargo test", false, &["test_x".to_string()]);
        assert!(regr.contains("newly-introduced"));
        assert!(regr.contains("test_x"));
        assert!(regr.contains("cargo test"));
    }

    // ---- integration tests (real git) ----

    fn git_ok(dir: &Path, args: &[&str]) -> String {
        let out = Command::new("git")
            .current_dir(dir)
            .args(args)
            .output()
            .unwrap_or_else(|e| panic!("git {args:?}: {e}"));
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    fn write(path: &Path, contents: &str) {
        std::fs::write(path, contents).unwrap();
    }

    /// Create a git repo with an initial commit and return its default branch.
    fn init_repo(repo: &Path) -> String {
        std::fs::create_dir_all(repo).unwrap();
        git_ok(repo, &["init", "-q"]);
        git_ok(repo, &["config", "user.email", "test@example.com"]);
        git_ok(repo, &["config", "user.name", "Test"]);
        write(&repo.join("shared.txt"), "base\n");
        git_ok(repo, &["add", "-A"]);
        git_ok(repo, &["commit", "-q", "-m", "base"]);
        git_ok(repo, &["rev-parse", "--abbrev-ref", "HEAD"])
    }

    /// Branch off `base`, write `file`=`contents`, commit, and return to `base`.
    fn branch_with(repo: &Path, base: &str, branch: &str, file: &str, contents: &str) {
        git_ok(repo, &["checkout", "-q", "-b", branch, base]);
        write(&repo.join(file), contents);
        git_ok(repo, &["add", "-A"]);
        git_ok(repo, &["commit", "-q", "-m", branch]);
        git_ok(repo, &["checkout", "-q", base]);
    }

    fn done_task(id: &str, branch: &str) -> Task {
        done_task_in(id, "repo", branch)
    }

    fn done_task_in(id: &str, repo: &str, branch: &str) -> Task {
        let mut t = task(id, STATUS_DONE);
        t.repos = vec![repo.to_string()];
        t.branches = vec![branch.to_string()];
        t
    }

    fn config_with(engine: &str) -> AgentLoopConfig {
        config_with_check(engine, "true")
    }

    fn config_with_check(engine: &str, check_cmd: &str) -> AgentLoopConfig {
        AgentLoopConfig {
            agent_engines: vec![engine.to_string()],
            container_engine: "container".to_string(),
            check_cmd: check_cmd.to_string(),
            check_scope: crate::config::CheckScope::EachRepo,
            deepseek_cmd: None,
        }
    }

    /// A repo with two clean branches that each pass [`REGRESSION_CHECK`] alone
    /// but whose merge fails it — a regression present in NEITHER parent. The
    /// gate is red exactly when both `a.txt` and `b.txt` exist together.
    const REGRESSION_CHECK: &str = "test -f a.txt && test -f b.txt && exit 1; exit 0";

    fn setup_regression(temp: &crate::test_utils::TempDir) -> (PathBuf, QueueStore) {
        let repo = temp.join("repo");
        let base = init_repo(&repo);
        branch_with(&repo, &base, "agent-loop/run1-repo", "a.txt", "A\n");
        branch_with(&repo, &base, "agent-loop/run2-repo", "b.txt", "B\n");

        let store = QueueStore::new(temp.path()).unwrap();
        write_done_tasks(
            temp.path(),
            &[
                done_task("t1", "agent-loop/run1-repo"),
                done_task("t2", "agent-loop/run2-repo"),
            ],
        )
        .unwrap();
        (repo, store)
    }

    /// Drive the async loop to completion synchronously. The git-shelling tests
    /// run this while holding `env_lock` (so a concurrent fake-git test can't put
    /// its stub on PATH); using `block_on` rather than `#[tokio::test]` keeps the
    /// guard off any `.await` point.
    fn run_merge_blocking(
        config: &AgentLoopConfig,
        store: &QueueStore,
        workers: usize,
        dir: &Path,
    ) {
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(run_merge_loop(config, store, workers, dir))
            .unwrap();
    }

    #[tokio::test]
    async fn merge_loop_no_candidates_is_ok() {
        let temp = temp_dir("agent-loop-merge-empty");
        let config = AgentLoopConfig::load(temp.path()).unwrap();
        let store = QueueStore::new(temp.path()).unwrap();

        run_merge_loop(&config, &store, 4, temp.path())
            .await
            .unwrap();
    }

    #[test]
    fn tournament_merges_two_clean_branches_into_final() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-merge-clean");
        let repo = temp.join("repo");
        let base = init_repo(&repo);
        branch_with(&repo, &base, "agent-loop/run1-repo", "a.txt", "A\n");
        branch_with(&repo, &base, "agent-loop/run2-repo", "b.txt", "B\n");

        let store = QueueStore::new(temp.path()).unwrap();
        write_done_tasks(
            temp.path(),
            &[
                done_task("t1", "agent-loop/run1-repo"),
                done_task("t2", "agent-loop/run2-repo"),
            ],
        )
        .unwrap();

        run_merge_blocking(&config_with("unused"), &store, 1, temp.path());

        // The final branch exists and its tree carries both contributions.
        let files = git_ok(
            &repo,
            &[
                "ls-tree",
                "-r",
                "--name-only",
                "agent-loop/merge-final-repo",
            ],
        );
        assert!(files.contains("a.txt"), "missing a.txt in {files}");
        assert!(files.contains("b.txt"), "missing b.txt in {files}");
        assert!(files.contains("shared.txt"));
    }

    #[test]
    fn three_clean_branches_advance_through_rounds_with_a_bye() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-merge-three");
        let repo = temp.join("repo");
        let base = init_repo(&repo);
        branch_with(&repo, &base, "agent-loop/run1-repo", "a.txt", "A\n");
        branch_with(&repo, &base, "agent-loop/run2-repo", "b.txt", "B\n");
        branch_with(&repo, &base, "agent-loop/run3-repo", "c.txt", "C\n");

        let store = QueueStore::new(temp.path()).unwrap();
        write_done_tasks(
            temp.path(),
            &[
                done_task("t1", "agent-loop/run1-repo"),
                done_task("t2", "agent-loop/run2-repo"),
                done_task("t3", "agent-loop/run3-repo"),
            ],
        )
        .unwrap();

        run_merge_blocking(&config_with("unused"), &store, 2, temp.path());

        let files = git_ok(
            &repo,
            &[
                "ls-tree",
                "-r",
                "--name-only",
                "agent-loop/merge-final-repo",
            ],
        );
        for f in ["a.txt", "b.txt", "c.txt", "shared.txt"] {
            assert!(files.contains(f), "missing {f} in {files}");
        }
    }

    #[test]
    fn conflict_triggers_agent_resolution_and_commits_the_merge() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-merge-conflict");
        let repo = temp.join("repo");
        let base = init_repo(&repo);
        // Both branches edit the SAME file -> a merge conflict.
        branch_with(&repo, &base, "agent-loop/run1-repo", "shared.txt", "OURS\n");
        branch_with(
            &repo,
            &base,
            "agent-loop/run2-repo",
            "shared.txt",
            "THEIRS\n",
        );

        let store = QueueStore::new(temp.path()).unwrap();
        write_done_tasks(
            temp.path(),
            &[
                done_task("t1", "agent-loop/run1-repo"),
                done_task("t2", "agent-loop/run2-repo"),
            ],
        )
        .unwrap();

        // A fake agent that resolves every conflict by taking "theirs" and
        // staging it; emits a codex-style completion event.
        let resolver = "sh -c 'for f in $(git diff --name-only --diff-filter=U); do \
             git checkout --theirs -- \"$f\"; git add -- \"$f\"; done; \
             printf \"{\\\"type\\\":\\\"item.completed\\\"}\\n\"' --";

        run_merge_blocking(&config_with(resolver), &store, 1, temp.path());

        // Final branch exists, the merge was committed, and conflict was resolved
        // to "theirs" (the branch merged in).
        let resolved = git_ok(&repo, &["show", "agent-loop/merge-final-repo:shared.txt"]);
        assert_eq!(resolved, "THEIRS");
        let log = git_ok(&repo, &["log", "--oneline", "agent-loop/merge-final-repo"]);
        assert!(log.contains("Merge"), "expected a merge commit, got: {log}");
    }

    #[test]
    fn unresolved_conflict_falls_back_to_stronger_parent() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-merge-fallback");
        let repo = temp.join("repo");
        let base = init_repo(&repo);
        branch_with(&repo, &base, "agent-loop/run1-repo", "shared.txt", "OURS\n");
        branch_with(
            &repo,
            &base,
            "agent-loop/run2-repo",
            "shared.txt",
            "THEIRS\n",
        );

        let store = QueueStore::new(temp.path()).unwrap();
        write_done_tasks(
            temp.path(),
            &[
                done_task("t1", "agent-loop/run1-repo"),
                done_task("t2", "agent-loop/run2-repo"),
            ],
        )
        .unwrap();

        // Agent that exits cleanly but does NOT resolve the conflict, so the merge
        // cannot be committed and the tournament carries a parent forward instead.
        let noop = "sh -c 'printf \"{\\\"type\\\":\\\"item.completed\\\"}\\n\"' --";
        run_merge_blocking(&config_with(noop), &store, 1, temp.path());

        // On a tie the first parent wins, untouched (no merge commit).
        let resolved = git_ok(&repo, &["show", "agent-loop/merge-final-repo:shared.txt"]);
        assert_eq!(resolved, "OURS");
    }

    #[test]
    fn unreadable_branch_is_skipped_and_remaining_winner_is_final() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-merge-skip");
        let repo = temp.join("repo");
        let base = init_repo(&repo);
        branch_with(&repo, &base, "agent-loop/run1-repo", "a.txt", "A\n");

        let store = QueueStore::new(temp.path()).unwrap();
        write_done_tasks(
            temp.path(),
            &[
                done_task("t1", "agent-loop/run1-repo"),
                done_task("t2", "agent-loop/does-not-exist"),
            ],
        )
        .unwrap();

        run_merge_blocking(&config_with("unused"), &store, 1, temp.path());

        // The bogus branch is dropped at baseline; the one good branch is the final.
        let files = git_ok(
            &repo,
            &[
                "ls-tree",
                "-r",
                "--name-only",
                "agent-loop/merge-final-repo",
            ],
        );
        assert!(files.contains("a.txt"), "missing a.txt in {files}");
    }

    #[test]
    fn clean_merge_regression_is_fixed_by_agent() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-merge-regr-fix");
        let (repo, store) = setup_regression(&temp);

        // a.txt and b.txt merge with no conflict, but the gate is red while both
        // exist (a regression present in NEITHER parent). The agent is invoked to
        // fix only that, which it does by dropping b.txt; the merge is accepted.
        let fixer = "sh -c 'rm -f b.txt; printf \"{\\\"type\\\":\\\"item.completed\\\"}\\n\"' --";
        run_merge_blocking(
            &config_with_check(fixer, REGRESSION_CHECK),
            &store,
            1,
            temp.path(),
        );

        let files = git_ok(
            &repo,
            &[
                "ls-tree",
                "-r",
                "--name-only",
                "agent-loop/merge-final-repo",
            ],
        );
        assert!(files.contains("a.txt"), "missing a.txt in {files}");
        assert!(
            !files.contains("b.txt"),
            "b.txt should be removed in {files}"
        );
        // The regression fix was committed on top of the merge commit.
        let log = git_ok(&repo, &["log", "--oneline", "agent-loop/merge-final-repo"]);
        assert!(
            log.contains("agent-loop merge resolution"),
            "expected a resolution commit, got: {log}"
        );
    }

    #[test]
    fn unfixed_regression_falls_back_to_stronger_parent() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-merge-regr-unfixed");
        let (repo, store) = setup_regression(&temp);

        // Agent exits cleanly but does NOT fix the regression; the post-merge gate
        // still reports it, so the pairing is abandoned for the stronger parent.
        let noop = "sh -c 'printf \"{\\\"type\\\":\\\"item.completed\\\"}\\n\"' --";
        run_merge_blocking(
            &config_with_check(noop, REGRESSION_CHECK),
            &store,
            1,
            temp.path(),
        );

        // On a tie the first parent (run1 = a.txt) is carried forward untouched.
        let files = git_ok(
            &repo,
            &[
                "ls-tree",
                "-r",
                "--name-only",
                "agent-loop/merge-final-repo",
            ],
        );
        assert!(files.contains("a.txt"), "missing a.txt in {files}");
        assert!(
            !files.contains("b.txt"),
            "should not carry b.txt in {files}"
        );
    }

    #[test]
    fn blocked_merge_agent_falls_back_to_stronger_parent() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-merge-regr-blocked");
        let (repo, store) = setup_regression(&temp);

        // The agent hits a usage limit (a blocking result): the merge cannot be
        // salvaged, so the tournament carries the stronger parent forward instead
        // of misreporting the failure as a leftover regression.
        let limited = "sh -c 'printf \"rate limit reached\\n\"; exit 1' --";
        run_merge_blocking(
            &config_with_check(limited, REGRESSION_CHECK),
            &store,
            1,
            temp.path(),
        );

        let files = git_ok(
            &repo,
            &[
                "ls-tree",
                "-r",
                "--name-only",
                "agent-loop/merge-final-repo",
            ],
        );
        assert!(files.contains("a.txt"), "missing a.txt in {files}");
        assert!(
            !files.contains("b.txt"),
            "should not carry b.txt in {files}"
        );
    }

    #[test]
    fn all_baselines_failing_produces_no_final_branch() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-merge-allbad");
        let repo = temp.join("repo");
        init_repo(&repo);

        let store = QueueStore::new(temp.path()).unwrap();
        write_done_tasks(
            temp.path(),
            &[
                done_task("t1", "agent-loop/missing-1"),
                done_task("t2", "agent-loop/missing-2"),
            ],
        )
        .unwrap();

        // Every branch is unreadable, so every baseline fails and no tournament
        // runs; the loop completes cleanly without producing a final branch.
        run_merge_blocking(&config_with("unused"), &store, 1, temp.path());

        let out = Command::new("git")
            .current_dir(&repo)
            .args([
                "rev-parse",
                "--verify",
                "--quiet",
                "agent-loop/merge-final-repo",
            ])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "no final branch should be produced when all baselines fail"
        );
    }

    #[test]
    fn multiple_repos_each_produce_a_final_branch() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-merge-multirepo");

        let repo_a = temp.join("repo");
        let base_a = init_repo(&repo_a);
        branch_with(&repo_a, &base_a, "agent-loop/a1", "a1.txt", "A1\n");
        branch_with(&repo_a, &base_a, "agent-loop/a2", "a2.txt", "A2\n");

        let repo_b = temp.join("repo2");
        let base_b = init_repo(&repo_b);
        branch_with(&repo_b, &base_b, "agent-loop/b1", "b1.txt", "B1\n");
        branch_with(&repo_b, &base_b, "agent-loop/b2", "b2.txt", "B2\n");

        let store = QueueStore::new(temp.path()).unwrap();
        write_done_tasks(
            temp.path(),
            &[
                done_task_in("t1", "repo", "agent-loop/a1"),
                done_task_in("t2", "repo", "agent-loop/a2"),
                done_task_in("t3", "repo2", "agent-loop/b1"),
                done_task_in("t4", "repo2", "agent-loop/b2"),
            ],
        )
        .unwrap();

        // One run_merge_loop call runs an independent tournament per repo.
        run_merge_blocking(&config_with("unused"), &store, 2, temp.path());

        let files_a = git_ok(
            &repo_a,
            &[
                "ls-tree",
                "-r",
                "--name-only",
                "agent-loop/merge-final-repo",
            ],
        );
        assert!(
            files_a.contains("a1.txt") && files_a.contains("a2.txt"),
            "repo final missing contributions: {files_a}"
        );

        let files_b = git_ok(
            &repo_b,
            &[
                "ls-tree",
                "-r",
                "--name-only",
                "agent-loop/merge-final-repo2",
            ],
        );
        assert!(
            files_b.contains("b1.txt") && files_b.contains("b2.txt"),
            "repo2 final missing contributions: {files_b}"
        );
    }

    /// A green check command whose OUTPUT mentions tests and would, pre-fix,
    /// have populated a failure signature via line-scraping even though the
    /// check passed (exit 0). The workspace fix makes `check_failure_lines`
    /// empty on green, so the merge of two all-green branches must yield ZERO
    /// new regressions — no agent, no resolution commit.
    const GREEN_TESTY_CHECK: &str = "echo 'running 2 tests'; echo 'test result: ok. 2 passed'; \
         exit 0";

    #[test]
    fn merging_two_all_green_test_adding_branches_has_zero_regressions() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-merge-green-tests");
        let repo = temp.join("repo");
        let base = init_repo(&repo);
        // Each branch adds a *new test file* on disjoint paths: the merge is
        // clean and the gate is green for both parents and the merge.
        branch_with(
            &repo,
            &base,
            "agent-loop/run1-repo",
            "test_a.txt",
            "test_a\n",
        );
        branch_with(
            &repo,
            &base,
            "agent-loop/run2-repo",
            "test_b.txt",
            "test_b\n",
        );

        let store = QueueStore::new(temp.path()).unwrap();
        write_done_tasks(
            temp.path(),
            &[
                done_task("t1", "agent-loop/run1-repo"),
                done_task("t2", "agent-loop/run2-repo"),
            ],
        )
        .unwrap();

        // Engine is "unused": if the green check ever produced a phantom
        // regression, `needs_agent` would fire and try to run this engine,
        // which would fail the pairing — instead both contributions land.
        run_merge_blocking(
            &config_with_check("unused", GREEN_TESTY_CHECK),
            &store,
            1,
            temp.path(),
        );

        let files = git_ok(
            &repo,
            &[
                "ls-tree",
                "-r",
                "--name-only",
                "agent-loop/merge-final-repo",
            ],
        );
        assert!(
            files.contains("test_a.txt"),
            "missing test_a.txt in {files}"
        );
        assert!(
            files.contains("test_b.txt"),
            "missing test_b.txt in {files}"
        );
        // No regression was detected, so no agent ran and no resolution commit
        // was created on top of the clean merge.
        let log = git_ok(&repo, &["log", "--oneline", "agent-loop/merge-final-repo"]);
        assert!(
            !log.contains("agent-loop merge resolution"),
            "a green merge must not trigger a resolution commit: {log}"
        );
    }

    /// List worktrees registered for a repo (one path per line, "worktree ..."
    /// records) — used to assert the intermediate checkouts were cleaned up.
    fn worktree_paths(repo: &Path) -> String {
        git_ok(repo, &["worktree", "list", "--porcelain"])
    }

    #[test]
    fn intermediate_worktrees_and_branches_are_cleaned_up() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-merge-cleanup");
        let repo = temp.join("repo");
        let base = init_repo(&repo);
        branch_with(&repo, &base, "agent-loop/run1-repo", "a.txt", "A\n");
        branch_with(&repo, &base, "agent-loop/run2-repo", "b.txt", "B\n");

        let store = QueueStore::new(temp.path()).unwrap();
        write_done_tasks(
            temp.path(),
            &[
                done_task("t1", "agent-loop/run1-repo"),
                done_task("t2", "agent-loop/run2-repo"),
            ],
        )
        .unwrap();

        run_merge_blocking(&config_with("unused"), &store, 1, temp.path());

        // The final branch survives, but every throwaway baseline/merge worktree
        // is gone (only the main worktree remains registered).
        let worktrees = worktree_paths(&repo);
        assert!(
            !worktrees.contains("baseline"),
            "baseline worktrees should be cleaned up: {worktrees}"
        );
        assert!(
            !worktrees.contains("-r1-p"),
            "intermediate merge worktrees should be cleaned up: {worktrees}"
        );

        // No intermediate `agent-loop/merge-<token>-*` branch ref leaks; only the
        // final branch and the two original result branches remain.
        let branches = git_ok(&repo, &["branch", "--format=%(refname:short)"]);
        assert!(
            branches.contains("agent-loop/merge-final-repo"),
            "final branch must survive: {branches}"
        );
        assert!(
            !branches
                .lines()
                .any(|b| b.starts_with("agent-loop/merge-")
                    && !b.starts_with("agent-loop/merge-final-")),
            "intermediate merge branches must be deleted: {branches}"
        );
    }

    #[test]
    fn second_merge_run_still_merges_despite_prior_leftovers() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-merge-rerun");
        let repo = temp.join("repo");
        let base = init_repo(&repo);
        branch_with(&repo, &base, "agent-loop/run1-repo", "a.txt", "A\n");
        branch_with(&repo, &base, "agent-loop/run2-repo", "b.txt", "B\n");

        let store = QueueStore::new(temp.path()).unwrap();
        write_done_tasks(
            temp.path(),
            &[
                done_task("t1", "agent-loop/run1-repo"),
                done_task("t2", "agent-loop/run2-repo"),
            ],
        )
        .unwrap();

        // First run produces the final branch (and per-run unique intermediates).
        run_merge_blocking(&config_with("unused"), &store, 1, temp.path());
        let first = git_ok(&repo, &["rev-parse", "agent-loop/merge-final-repo"]);

        // Second run must ACTUALLY merge again (not silently fall back to a
        // parent because a deterministic merge-branch name collided). Because
        // intermediate branch names carry a fresh run token AND prior
        // intermediates were cleaned up, the merge succeeds again.
        run_merge_blocking(&config_with("unused"), &store, 1, temp.path());
        let second = git_ok(&repo, &["rev-parse", "agent-loop/merge-final-repo"]);

        // The re-run's final still carries both contributions (proving it merged,
        // not fell back to a single parent).
        let files = git_ok(
            &repo,
            &[
                "ls-tree",
                "-r",
                "--name-only",
                "agent-loop/merge-final-repo",
            ],
        );
        assert!(files.contains("a.txt"), "missing a.txt in {files}");
        assert!(files.contains("b.txt"), "missing b.txt in {files}");
        // Sanity: both runs produced a real merge commit (a merge has two
        // parents); a fallback would have a single-parent tip.
        for sha in [first, second] {
            let parents = git_ok(&repo, &["rev-list", "--parents", "-n", "1", &sha]);
            let parent_count = parents.split_whitespace().count() - 1;
            assert_eq!(
                parent_count, 2,
                "final {sha} should be a merge commit (2 parents), got {parent_count}"
            );
        }
    }
}
