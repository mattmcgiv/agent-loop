use crate::agents::{
    AgentExecutor, AgentStatus, StageDecision, classify_agent_result, decide_stage,
};
use crate::config::{AgentLoopConfig, CheckScope};
use crate::container::Container;
use crate::queue::{QueueStore, now_epoch};
use crate::state::{
    STATUS_BLOCKED, STATUS_DONE, STATUS_DONE_RED_BASELINE, STATUS_FAILED, STATUS_FIXING,
    STATUS_IMPLEMENTING, STATUS_NEEDS_FIX, STATUS_NEEDS_REVIEW, STATUS_REVIEWING, Task,
};
use crate::workspace::{Workspace, remove_worktree, resolve_repo_within};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;
use tracing::{error, info, warn};
use uuid::Uuid;

/// Runtime knobs for the worker pool.
#[derive(Clone)]
pub struct LoopOpts {
    pub workers_per_agent: usize,
    pub lease_seconds: u64,
    pub poll: Duration,
    pub timeout: Option<Duration>,
    pub fallback_enabled: bool,
    pub deepseek_cmd: Option<String>,
}

enum StageResult {
    Ok { label: String },
    Block { reason: String },
    Fail { reason: String },
}

/// The log filename a stage writes for `label`, matching exactly what
/// `run_stage_with_fallback` emits: the primary engine writes
/// `<num>-<sanitized-engine>-<stage>.log`, while the deepseek fallback writes
/// `<num>-deepseek-<stage>-fallback.log`. Sharing this keeps the fix stage's
/// review-log path in sync with the agent that actually produced it (primary
/// vs fallback), so it never reads a non-existent log.
fn stage_log_name(num: &str, label: &str, stage: &str) -> String {
    if label == "deepseek" {
        format!("{num}-deepseek-{stage}-fallback.log")
    } else {
        format!("{num}-{}-{stage}.log", Workspace::sanitize_repo(label))
    }
}

/// Assign a balanced batch, then run a pool of per-engine worker threads that
/// claim and process pipeline stages until the batch is drained. Returns an
/// error if any task ends failed or blocked.
pub fn run_implement_loop(
    config: &AgentLoopConfig,
    store: &QueueStore,
    max_total: usize,
    opts: LoopOpts,
    workspace_dir: &Path,
) -> Result<()> {
    let engines = config.agent_engines.clone();
    if engines.is_empty() {
        anyhow::bail!("no agent_engines configured; nothing to run");
    }

    // Include a per-process UUID so two batches assigned in the same second (or
    // from different processes) can never collide on batch_id.
    let batch_id = format!("batch-{}-{}", now_epoch(), Uuid::new_v4());
    let selected = store.assign_batch(&engines, max_total, &batch_id)?;
    info!(
        "batch {} assigned {} task(s) across engines {:?}",
        batch_id,
        selected.len(),
        engines
    );
    if selected.is_empty() && !store.batch_has_open_work(Some(&batch_id))? {
        info!("no queued tasks to implement");
        return Ok(());
    }

    let workspace = Arc::new(Workspace::new(workspace_dir.to_path_buf()));
    let container = Arc::new(Container::new(&config.container_engine));
    let check_cmd = config.check_cmd.clone();
    let check_scope = config.check_scope;
    let workspace_dir = workspace_dir.to_path_buf();

    let mut handles = Vec::new();
    for engine in &engines {
        for w in 0..opts.workers_per_agent.max(1) {
            let engine = engine.clone();
            let store = store.clone();
            let workspace = workspace.clone();
            let container = container.clone();
            let check_cmd = check_cmd.clone();
            let opts = opts.clone();
            let workspace_dir = workspace_dir.clone();
            let batch_id = batch_id.clone();
            let label = format!("{engine}#{w}:{}", std::process::id());
            handles.push(std::thread::spawn(move || {
                worker_loop(
                    engine,
                    label,
                    store,
                    workspace,
                    container,
                    check_cmd,
                    check_scope,
                    opts,
                    workspace_dir,
                    batch_id,
                );
            }));
        }
    }
    for h in handles {
        let _ = h.join();
    }

    // Aggregate the batch outcome.
    let done = store.load_done()?;
    let tasks = store.load_tasks()?;
    let in_batch = |t: &&Task| t.batch_id.as_deref() == Some(batch_id.as_str());
    let completed = done.iter().filter(in_batch).count();
    let failed: Vec<&Task> = tasks
        .iter()
        .filter(|t| in_batch(t) && (t.status == STATUS_FAILED || t.status == STATUS_BLOCKED))
        .collect();
    info!(
        "batch {}: {} completed, {} failed/blocked",
        batch_id,
        completed,
        failed.len()
    );
    for t in &failed {
        warn!(
            "task {} ended {}: {}",
            t.id,
            t.status,
            t.failure
                .as_deref()
                .or(t.blocked_reason.as_deref())
                .unwrap_or("")
        );
    }
    if !failed.is_empty() {
        anyhow::bail!(
            "{} task(s) failed or blocked in batch {}",
            failed.len(),
            batch_id
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    engine: String,
    label: String,
    store: QueueStore,
    workspace: Arc<Workspace>,
    container: Arc<Container>,
    check_cmd: String,
    check_scope: CheckScope,
    opts: LoopOpts,
    workspace_dir: PathBuf,
    batch_id: String,
) {
    loop {
        if store.stop_requested() {
            info!("{label}: STOP file present, exiting");
            return;
        }
        let claimed =
            match store.claim_next_stage(&engine, Some(&batch_id), opts.lease_seconds, &label) {
                Ok(Some(task)) => task,
                Ok(None) => match store.batch_has_open_work(Some(&batch_id)) {
                    Ok(true) => {
                        std::thread::sleep(opts.poll);
                        continue;
                    }
                    Ok(false) => return,
                    Err(e) => {
                        warn!("{label}: checking open work failed: {e:#}");
                        return;
                    }
                },
                Err(e) => {
                    warn!("{label}: claim failed: {e:#}");
                    std::thread::sleep(opts.poll);
                    continue;
                }
            };

        info!("{label}: claimed {} ({})", claimed.id, claimed.status);
        let result = match claimed.status.as_str() {
            STATUS_IMPLEMENTING => run_implement_stage(
                &store,
                &engine,
                &claimed,
                &workspace,
                &container,
                &check_cmd,
                check_scope,
                &opts,
                &workspace_dir,
            ),
            STATUS_REVIEWING => run_review_stage(&store, &engine, &claimed, &opts, &workspace_dir),
            STATUS_FIXING => run_fix_stage(
                &store,
                &engine,
                &claimed,
                &workspace,
                &check_cmd,
                check_scope,
                &opts,
                &workspace_dir,
            ),
            other => {
                let reason = format!("worker claimed unexpected status {other}");
                match store.fail_task(&claimed.id, &reason) {
                    Ok(false) => warn!(
                        "{label}: could not fail {} (already requeued/taken): {reason}",
                        claimed.id
                    ),
                    Err(e) => {
                        error!("{label}: failed to mark {} failed: {e:#}", claimed.id)
                    }
                    Ok(true) => {}
                }
                continue;
            }
        };
        if let Err(e) = result {
            warn!("{label}: stage error on {}: {e:#}", claimed.id);
            match store.fail_task(&claimed.id, &format!("{e:#}")) {
                Ok(false) => warn!(
                    "{label}: could not fail {} (already requeued/taken)",
                    claimed.id
                ),
                Err(fe) => error!("{label}: failed to mark {} failed: {fe:#}", claimed.id),
                Ok(true) => {}
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_implement_stage(
    store: &QueueStore,
    engine: &str,
    task: &Task,
    workspace: &Workspace,
    container: &Container,
    check_cmd: &str,
    check_scope: CheckScope,
    opts: &LoopOpts,
    workspace_dir: &Path,
) -> Result<()> {
    // A previously-recorded run_id means this task already had an implement
    // attempt that was superseded (its lease went stale and the task was
    // re-queued). Those worktrees/branches are abandoned dead ends — NOT the
    // reviewable deliverable — so tear them down before starting fresh to avoid
    // leaking a worktree + branch per recovery.
    if let Some(prior_run_id) = task.run_id.as_deref() {
        remove_prior_attempt(workspace, workspace_dir, task, prior_run_id);
    }

    let run_id = Uuid::new_v4().to_string();
    let run_dir = workspace_dir.join(".agent-loop").join("runs").join(&run_id);
    std::fs::create_dir_all(&run_dir)
        .with_context(|| format!("Failed to create run dir {:?}", run_dir))?;

    let mut branches = Vec::new();
    let mut repo_worktrees: Vec<(String, PathBuf)> = Vec::new();
    for (idx, repo) in task.repos.iter().enumerate() {
        let sanitized = Workspace::sanitize_repo(repo);
        let branch = format!("agent-loop/{}-{}", run_id, sanitized);
        let worktree = run_dir.join(&sanitized);
        if let Err(e) = workspace.create_worktree(repo, &branch, &worktree) {
            // Roll back any sibling worktrees we already created for repos
            // 0..idx so a later repo's failure doesn't leak them.
            rollback_created_worktrees(workspace, &task.repos[..idx], &repo_worktrees, &branches);
            return Err(e).with_context(|| format!("creating worktree for repo '{}'", repo));
        }
        branches.push(branch);
        repo_worktrees.push((sanitized, worktree));
    }
    let worktree_paths: Vec<PathBuf> = repo_worktrees.iter().map(|(_, p)| p.clone()).collect();
    let agent_cwd = agent_cwd_for(&run_dir, &worktree_paths);
    for wt in &worktree_paths {
        container
            .write_wrappers(wt, check_cmd)
            .with_context(|| format!("writing wrappers into {:?}", wt))?;
    }
    if !worktree_paths.iter().any(|wt| wt == &agent_cwd) {
        container
            .write_wrappers(&agent_cwd, check_cmd)
            .with_context(|| format!("writing wrappers into {:?}", agent_cwd))?;
    }

    // Persist the run identity so review/fix (possibly other workers) find it.
    let branches_for_update = branches.clone();
    let run_id_for_update = run_id.clone();
    store.update_task(&task.id, move |t| {
        t.run_id = Some(run_id_for_update);
        t.branches = branches_for_update;
    })?;

    let (baseline_green, _) = run_gate(
        workspace,
        check_cmd,
        &worktree_paths,
        &agent_cwd,
        check_scope,
        &run_dir,
        "00-baseline-check.log",
    )?;
    info!(
        "task {} baseline: {}",
        task.id,
        if baseline_green { "green" } else { "red" }
    );

    let prompt = implementation_prompt(&agent_cwd.display().to_string(), task, engine, check_cmd);
    match run_stage_with_fallback(
        engine,
        opts,
        &prompt,
        &agent_cwd,
        &run_dir,
        "01",
        "implement",
        &worktree_paths,
    ) {
        StageResult::Ok { label } => {
            if !worktrees_changed(workspace, &worktree_paths)? {
                warn!("implement: {} produced no changes for {}", label, task.id);
                if lease_stolen(store, task)? {
                    warn!(
                        "implement: lease for {} taken over; skipping write",
                        task.id
                    );
                    return Ok(());
                }
                store.fail_task(&task.id, "implement stage produced no changes")?;
                return Ok(());
            }
            capture_diffs(&repo_worktrees, &run_dir, "diff-after-implement");
            let _ = run_gate(
                workspace,
                check_cmd,
                &worktree_paths,
                &agent_cwd,
                check_scope,
                &run_dir,
                "02-implement-check.log",
            )?;
            if lease_stolen(store, task)? {
                warn!(
                    "implement: lease for {} taken over; skipping write",
                    task.id
                );
                return Ok(());
            }
            let updated = store.update_task(&task.id, move |t| {
                t.status = STATUS_NEEDS_REVIEW.to_string();
                t.implementer = Some(label);
                t.baseline_check_green = Some(baseline_green);
                t.lease_owner = None;
                t.lease_until = None;
                t.previous_status = None;
            })?;
            if updated {
                info!("task {} implemented, -> needs_review", task.id);
            } else {
                warn!(
                    "implement: task {} absent at write (requeued/taken); skipping",
                    task.id
                );
            }
        }
        StageResult::Block { reason } => {
            let _ = store.block_task(&task.id, &reason)?;
        }
        StageResult::Fail { reason } => {
            let _ = store.fail_task(&task.id, &reason)?;
        }
    }
    Ok(())
}

fn run_review_stage(
    store: &QueueStore,
    engine: &str,
    task: &Task,
    opts: &LoopOpts,
    workspace_dir: &Path,
) -> Result<()> {
    let run_id = task
        .run_id
        .clone()
        .ok_or_else(|| anyhow::anyhow!("review stage for {} has no run_id", task.id))?;
    let (run_dir, _repo_worktrees, agent_cwd) = compute_paths(workspace_dir, task, &run_id);

    let prompt = review_prompt(&agent_cwd.display().to_string(), task);
    // Review is read-only, so there are no worktree changes to reset before a
    // fallback re-run.
    match run_stage_with_fallback(
        engine,
        opts,
        &prompt,
        &agent_cwd,
        &run_dir,
        "03",
        "review",
        &[],
    ) {
        StageResult::Ok { label } => {
            if lease_stolen(store, task)? {
                warn!("review: lease for {} taken over; skipping write", task.id);
                return Ok(());
            }
            let updated = store.update_task(&task.id, move |t| {
                t.status = STATUS_NEEDS_FIX.to_string();
                t.reviewer = Some(label);
                t.lease_owner = None;
                t.lease_until = None;
                t.previous_status = None;
            })?;
            if updated {
                info!("task {} reviewed, -> needs_fix", task.id);
            } else {
                warn!(
                    "review: task {} absent at write (requeued/taken); skipping",
                    task.id
                );
            }
        }
        StageResult::Block { reason } => {
            let _ = store.block_task(&task.id, &reason)?;
        }
        StageResult::Fail { reason } => {
            let _ = store.fail_task(&task.id, &reason)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_fix_stage(
    store: &QueueStore,
    engine: &str,
    task: &Task,
    workspace: &Workspace,
    check_cmd: &str,
    check_scope: CheckScope,
    opts: &LoopOpts,
    workspace_dir: &Path,
) -> Result<()> {
    let run_id = task
        .run_id
        .clone()
        .ok_or_else(|| anyhow::anyhow!("fix stage for {} has no run_id", task.id))?;
    let (run_dir, repo_worktrees, agent_cwd) = compute_paths(workspace_dir, task, &run_id);
    let worktree_paths: Vec<PathBuf> = repo_worktrees.iter().map(|(_, p)| p.clone()).collect();
    // Read the review log written by the agent that actually produced it. The
    // reviewer label is "deepseek" when the review stage fell back, whose log
    // lives at "03-deepseek-review-fallback.log", not "03-deepseek-review.log".
    let review_log = run_dir.join(stage_log_name(
        "03",
        task.reviewer.as_deref().unwrap_or("review"),
        "review",
    ));

    let prompt = fix_prompt(
        &agent_cwd.display().to_string(),
        task,
        &review_log,
        check_cmd,
    );
    match run_stage_with_fallback(
        engine,
        opts,
        &prompt,
        &agent_cwd,
        &run_dir,
        "04",
        "fix",
        &worktree_paths,
    ) {
        StageResult::Ok { .. } => {
            // Real-work gate: an exit-0 fix that left the worktree with no agent
            // changes at all (the fix never ran / produced nothing, and even the
            // prior implement changes are gone) is not a reviewable deliverable —
            // do not complete it as done.
            if !worktrees_changed(workspace, &worktree_paths)? {
                warn!("fix: produced no changes for {}", task.id);
                if lease_stolen(store, task)? {
                    warn!("fix: lease for {} taken over; skipping write", task.id);
                    return Ok(());
                }
                store.fail_task(&task.id, "fix stage produced no changes")?;
                return Ok(());
            }
            capture_diffs(&repo_worktrees, &run_dir, "diff-final");
            let (final_green, fails) = run_gate(
                workspace,
                check_cmd,
                &worktree_paths,
                &agent_cwd,
                check_scope,
                &run_dir,
                "05-final-check.log",
            )?;
            if lease_stolen(store, task)? {
                warn!("fix: lease for {} taken over; skipping write", task.id);
                return Ok(());
            }
            // BY DESIGN: a successful task's worktrees under
            // `.agent-loop/runs/<run_id>/` and its run logs are intentionally
            // left in place — they are the user's reviewable deliverable (per the
            // README) and must never be removed by the loop. Only orphaned or
            // superseded attempts (see remove_prior_attempt) are cleaned up.
            let baseline_green = task.baseline_check_green.unwrap_or(false);
            if final_green {
                if store
                    .complete_done(&task.id, STATUS_DONE, |t| t.final_check_green = Some(true))?
                {
                    info!("task {} done", task.id);
                } else {
                    warn!(
                        "fix: task {} absent at completion (requeued/taken)",
                        task.id
                    );
                }
            } else if !baseline_green {
                warn!(
                    "task {}: final check red but baseline was already red -> done_red_baseline",
                    task.id
                );
                if !store.complete_done(&task.id, STATUS_DONE_RED_BASELINE, |t| {
                    t.final_check_green = Some(false)
                })? {
                    warn!(
                        "fix: task {} absent at completion (requeued/taken)",
                        task.id
                    );
                }
            } else {
                store.fail_task(
                    &task.id,
                    &format!("final check failed (baseline was green): {fails:?}"),
                )?;
            }
        }
        StageResult::Block { reason } => {
            let _ = store.block_task(&task.id, &reason)?;
        }
        StageResult::Fail { reason } => {
            let _ = store.fail_task(&task.id, &reason)?;
        }
    }
    Ok(())
}

/// Run a stage's agent, falling back to deepseek when the primary is blocked by
/// a usage limit / timeout. `reset_worktrees` are the side-effecting worktrees
/// to restore to a clean state before a fallback re-run, so the primary's
/// partial changes are not double-applied; pass an empty slice for read-only
/// stages (review).
#[allow(clippy::too_many_arguments)]
fn run_stage_with_fallback(
    engine: &str,
    opts: &LoopOpts,
    prompt: &str,
    cwd: &Path,
    run_dir: &Path,
    num: &str,
    stage: &str,
    reset_worktrees: &[PathBuf],
) -> StageResult {
    let log = stage_log_name(num, engine, stage);
    let (status, reason) = run_one_agent(engine, engine, prompt, cwd, run_dir, &log, opts.timeout);
    match decide_stage(status, opts.fallback_enabled, opts.deepseek_cmd.is_some()) {
        StageDecision::Ok => StageResult::Ok {
            label: engine.to_string(),
        },
        StageDecision::Fallback => {
            // Discard any partial changes the blocked primary left behind so the
            // fallback agent re-runs against a clean worktree (no double-apply).
            for wt in reset_worktrees {
                reset_worktree(wt);
            }
            let deepseek = opts.deepseek_cmd.as_deref().unwrap_or("");
            let log = stage_log_name(num, "deepseek", stage);
            let (st2, reason2) = run_one_agent(
                deepseek,
                "deepseek",
                prompt,
                cwd,
                run_dir,
                &log,
                opts.timeout,
            );
            match decide_stage(st2, false, false) {
                StageDecision::Ok => StageResult::Ok {
                    label: "deepseek".to_string(),
                },
                _ => StageResult::Block {
                    reason: format!("{engine}: {reason}; deepseek fallback: {reason2}"),
                },
            }
        }
        StageDecision::Block => StageResult::Block { reason },
        StageDecision::Fail => StageResult::Fail { reason },
    }
}

/// Run one agent invocation: `cmd_engine` builds/runs it, `label` is used for
/// classification and the log filename. Never panics; a spawn failure maps to
/// AgentFailed.
fn run_one_agent(
    cmd_engine: &str,
    label: &str,
    prompt: &str,
    cwd: &Path,
    run_dir: &Path,
    log_name: &str,
    timeout: Option<Duration>,
) -> (AgentStatus, String) {
    let exec = AgentExecutor::new(cmd_engine);
    let run = match exec.run(prompt, cwd, timeout) {
        Ok(run) => run,
        Err(e) => return (AgentStatus::AgentFailed, format!("failed to start: {e}")),
    };
    if let Err(e) = std::fs::write(run_dir.join(log_name), &run.output) {
        warn!("Failed to write agent log {}: {}", log_name, e);
    }
    let classification = classify_agent_result(label, &run);
    (classification.status, classification.reason)
}

pub(crate) fn agent_cwd_for(run_dir: &Path, worktree_paths: &[PathBuf]) -> PathBuf {
    if worktree_paths.len() == 1 {
        worktree_paths[0].clone()
    } else {
        run_dir.to_path_buf()
    }
}

pub(crate) fn compute_paths(
    workspace_dir: &Path,
    task: &Task,
    run_id: &str,
) -> (PathBuf, Vec<(String, PathBuf)>, PathBuf) {
    let run_dir = workspace_dir.join(".agent-loop").join("runs").join(run_id);
    let mut repo_worktrees = Vec::new();
    for repo in &task.repos {
        let sanitized = Workspace::sanitize_repo(repo);
        let path = run_dir.join(&sanitized);
        repo_worktrees.push((sanitized, path));
    }
    let worktree_paths: Vec<PathBuf> = repo_worktrees.iter().map(|(_, p)| p.clone()).collect();
    let agent_cwd = agent_cwd_for(&run_dir, &worktree_paths);
    (run_dir, repo_worktrees, agent_cwd)
}

pub(crate) fn run_gate(
    workspace: &Workspace,
    check_cmd: &str,
    worktrees: &[PathBuf],
    agent_cwd: &Path,
    check_scope: CheckScope,
    run_dir: &Path,
    log_name: &str,
) -> Result<(bool, Vec<String>)> {
    let mut all_green = true;
    let mut all_fails = Vec::new();
    let mut log = String::new();
    let check_dirs: Vec<PathBuf> = match check_scope {
        CheckScope::EachRepo => worktrees.to_vec(),
        CheckScope::AgentCwd => vec![agent_cwd.to_path_buf()],
    };
    for check_dir in check_dirs {
        let (green, fails, output) = workspace.run_check(check_cmd, &check_dir)?;
        log.push_str(&output);
        log.push('\n');
        if !green {
            all_green = false;
            all_fails.extend(fails);
        }
    }
    let _ = std::fs::write(run_dir.join(log_name), log);
    Ok((all_green, all_fails))
}

/// Best-effort restore of a worktree to its baseline before a fallback re-run:
/// discard tracked modifications (`git checkout -- .`) and remove untracked
/// files, but keep the `dev/` wrapper scripts the loop wrote (the fallback agent
/// still needs them). Failures are logged, never fatal — the fallback proceeds.
fn reset_worktree(worktree: &Path) {
    let git = |args: &[&str], what: &str| match Command::new("git")
        .current_dir(worktree)
        .args(args)
        .output()
    {
        Ok(out) if !out.status.success() => warn!(
            "reset_worktree {what} {:?} failed: {}",
            worktree,
            String::from_utf8_lossy(&out.stderr).trim()
        ),
        Err(e) => warn!("reset_worktree {what} {:?} failed: {e}", worktree),
        _ => {}
    };
    // Discard tracked modifications, then untracked files — keeping the loop's
    // own `dev/` wrappers so the fallback agent can still run the check.
    git(&["checkout", "--", "."], "checkout");
    git(&["clean", "-fd", "-e", "dev"], "clean");
}

/// Tear down a task's previous, superseded implement attempt: its per-repo
/// worktrees under `.agent-loop/runs/<prior_run_id>/` and the branches it
/// created. Best-effort; a repo that no longer resolves is skipped with a warn.
/// NOTE: only abandoned attempts reach here — a SUCCESSFUL implement worktree is
/// the user's reviewable deliverable and is never removed.
fn remove_prior_attempt(
    workspace: &Workspace,
    workspace_dir: &Path,
    task: &Task,
    prior_run_id: &str,
) {
    let prior_run_dir = workspace_dir
        .join(".agent-loop")
        .join("runs")
        .join(prior_run_id);
    for repo in &task.repos {
        let sanitized = Workspace::sanitize_repo(repo);
        let worktree = prior_run_dir.join(&sanitized);
        let branch = format!("agent-loop/{prior_run_id}-{sanitized}");
        match resolve_repo_within(&workspace.root, repo) {
            Ok(repo_path) => {
                let _ = remove_worktree(&repo_path, &worktree, Some(&branch));
            }
            Err(e) => warn!(
                "skipping cleanup of prior worktree for repo '{}': {e:#}",
                repo
            ),
        }
    }
}

/// Roll back worktrees already created for `repos` (with their `(sanitized,
/// path)` pairs and `branches`, indexed identically) when a later repo's
/// `create_worktree` fails, so a partial multi-repo setup doesn't leak.
/// Best-effort.
fn rollback_created_worktrees(
    workspace: &Workspace,
    repos: &[String],
    repo_worktrees: &[(String, PathBuf)],
    branches: &[String],
) {
    for (idx, repo) in repos.iter().enumerate() {
        let Some((_, worktree)) = repo_worktrees.get(idx) else {
            continue;
        };
        let branch = branches.get(idx).map(|s| s.as_str());
        match resolve_repo_within(&workspace.root, repo) {
            Ok(repo_path) => {
                let _ = remove_worktree(&repo_path, worktree, branch);
            }
            Err(e) => warn!("skipping rollback of worktree for repo '{}': {e:#}", repo),
        }
    }
}

/// Whether this worker's lease was taken over by someone else mid-stage. A
/// stage can outlive its lease: it expired, `reset_stale_leases` reverted the
/// task, and another worker re-claimed it under a fresh lease. Writing the
/// terminal result then would clobber that concurrent attempt. We detect this
/// only when the task still carries a *different* lease_owner than the one we
/// claimed under; an unleased claim (lease_owner == None, e.g. direct calls) or
/// a matching owner is treated as still ours. A task already gone from the queue
/// (completed elsewhere) also counts as stolen so the caller skips gracefully.
fn lease_stolen(store: &QueueStore, task: &Task) -> Result<bool> {
    let Some(ours) = task.lease_owner.as_deref() else {
        return Ok(false);
    };
    let tasks = store.load_tasks()?;
    match tasks.iter().find(|t| t.id == task.id) {
        Some(current) => Ok(current.lease_owner.as_deref() != Some(ours)),
        None => Ok(true),
    }
}

fn worktrees_changed(workspace: &Workspace, worktrees: &[PathBuf]) -> Result<bool> {
    for wt in worktrees {
        if workspace.has_agent_changes(wt)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn capture_diffs(repo_worktrees: &[(String, PathBuf)], run_dir: &Path, prefix: &str) {
    for (repo, worktree) in repo_worktrees {
        match Command::new("git")
            .current_dir(worktree)
            .args(["diff"])
            .output()
        {
            Ok(out) => {
                let _ = std::fs::write(run_dir.join(format!("{prefix}-{repo}.patch")), out.stdout);
            }
            Err(e) => warn!("Failed to capture diff for {:?}: {}", worktree, e),
        }
    }
}

fn implementation_prompt(ws: &str, task: &Task, engine: &str, check_cmd: &str) -> String {
    format!(
        "You are the primary implementer for this task, running as {engine}.\n\n\
         Work in {ws}.\nTask ID: {id}\n\n{body}\n\n\
         MANDATORY GUARDRAILS:\n\
         - Do NOT git commit, git merge, or git push, and no GitHub publishing/PR/release commands. \
         Leave all changes uncommitted in the worktree.\n\
         - Keep the project's check command green:\n    {check_cmd}\n  \
         (You can run ./dev/check.sh, which runs exactly this command.)\n\
         - Follow TDD with Red/Green/Refactor. Make focused changes only.\n",
        id = task.id,
        body = task.prompt,
    )
}

fn review_prompt(ws: &str, task: &Task) -> String {
    format!(
        "Review only; do not modify files.\n\n\
         Workspace: {ws}\nTask ID: {id}\nTask: {body}\n\n\
         Review the implementation for correctness, missing tests, regressions, and \
         no-commit/no-push compliance. Write concrete findings to stdout. \
         If there are no substantive findings, end with exactly: FINDINGS: 0\n",
        id = task.id,
        body = task.prompt,
    )
}

fn fix_prompt(ws: &str, task: &Task, review_log: &Path, check_cmd: &str) -> String {
    format!(
        "Address review findings for this task.\n\n\
         Workspace: {ws}\nTask ID: {id}\nTask: {body}\nReview log: {review_log:?}\n\n\
         If the review says FINDINGS: 0, leave the implementation unchanged except for any \
         clearly necessary fixes. Otherwise make the smallest focused fixes. \
         Keep the check command green:\n    {check_cmd}\n\n\
         MANDATORY GUARDRAILS: no git commit/merge/push or GitHub publishing commands \
         (leave changes uncommitted).\n",
        id = task.id,
        body = task.prompt,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AgentLoopConfig;
    use crate::queue::QueueStore;
    use crate::state::{STATUS_DONE, STATUS_DONE_RED_BASELINE, STATUS_FAILED, STATUS_QUEUED};
    use crate::test_utils::{
        env_lock, prepend_path, queued_task, task, temp_dir, write_queue_tasks,
    };

    fn success_agent() -> String {
        "sh -c 'printf changed >> agent-output.txt; printf \"{\\\"type\\\":\\\"item.completed\\\"}\\n\"' --"
            .to_string()
    }

    fn usage_limited_agent() -> String {
        "sh -c 'printf \"rate limit reached\"; exit 1' --".to_string()
    }

    fn failing_agent() -> String {
        "sh -c 'printf boom; exit 2' --".to_string()
    }

    /// Exits 0 like a completed run but touches nothing in the worktree — used to
    /// exercise the real-work gate (an exit-0 no-op must not complete as done).
    fn noop_agent() -> String {
        "sh -c 'printf \"{\\\"type\\\":\\\"item.completed\\\"}\\n\"' --".to_string()
    }

    fn install_fake_git(temp: &crate::test_utils::TempDir) -> crate::test_utils::EnvVarGuard {
        let bin = temp.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let git = bin.join("git");
        std::fs::write(
            &git,
            r#"#!/bin/sh
set -eu
if [ "$1" = "rev-parse" ]; then
  exit 0
fi
if [ "$1" = "worktree" ] && [ "$2" = "add" ]; then
  mkdir -p "$5"
  printf "baseline\n" > "$5/tracked.txt"
  exit 0
fi
if [ "$1" = "status" ] && [ "$2" = "--porcelain" ]; then
  if [ -f "agent-output.txt" ]; then
    printf "?? agent-output.txt\n"
  fi
  if [ -f "src/main.rs" ]; then
    printf "?? src/main.rs\n"
  fi
  exit 0
fi
if [ "$1" = "diff" ]; then
  printf "diff --git a/tracked.txt b/tracked.txt\n"
  exit 0
fi
printf "unexpected git args: %s\n" "$*" >&2
exit 1
"#,
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&git).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&git, perms).unwrap();
        }
        prepend_path(&bin)
    }

    fn opts(deepseek_cmd: Option<String>) -> LoopOpts {
        LoopOpts {
            workers_per_agent: 1,
            lease_seconds: 60,
            poll: Duration::from_millis(1),
            timeout: Some(Duration::from_secs(5)),
            fallback_enabled: deepseek_cmd.is_some(),
            deepseek_cmd,
        }
    }

    #[test]
    fn implement_loop_runs_fake_pipeline_to_done() {
        let _env_lock = env_lock();
        let temp = temp_dir("agent-loop-implement-full");
        let _path_guard = install_fake_git(&temp);
        std::fs::create_dir_all(temp.join("repo")).unwrap();

        let mut queued = queued_task("task-full");
        queued.prompt = "change the repo".to_string();
        queued.repos = vec!["repo".to_string()];
        write_queue_tasks(temp.path(), &[queued]).unwrap();
        let store = QueueStore::new(temp.path()).unwrap();
        let engine = success_agent();
        let config = AgentLoopConfig {
            agent_engines: vec![engine],
            container_engine: "container".to_string(),
            check_cmd: "test -f tracked.txt".to_string(),
            check_scope: CheckScope::EachRepo,
            deepseek_cmd: None,
        };

        run_implement_loop(&config, &store, 1, opts(None), temp.path()).unwrap();

        let done = store.load_done().unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].id, "task-full");
        assert_eq!(done[0].status, STATUS_DONE);
        assert_eq!(done[0].baseline_check_green, Some(true));
        assert_eq!(done[0].final_check_green, Some(true));
        assert!(done[0].implementer.is_some());
        assert!(done[0].reviewer.is_some());
        assert!(store.load_tasks().unwrap().is_empty());

        let run_id = done[0].run_id.as_deref().unwrap();
        let run_dir = temp.join(format!(".agent-loop/runs/{run_id}"));
        assert!(run_dir.join("00-baseline-check.log").exists());
        assert!(run_dir.join("02-implement-check.log").exists());
        assert!(run_dir.join("05-final-check.log").exists());
        assert!(run_dir.join("diff-after-implement-repo.patch").exists());
        assert!(run_dir.join("repo/dev/check.sh").exists());
    }

    #[test]
    fn stage_fallback_block_and_fail_decisions_are_applied() {
        let temp = temp_dir("agent-loop-implement-fallback");
        let prompt = "do work";
        let fallback_opts = opts(Some(success_agent()));

        match run_stage_with_fallback(
            &usage_limited_agent(),
            &fallback_opts,
            prompt,
            temp.path(),
            temp.path(),
            "01",
            "implement",
            &[],
        ) {
            StageResult::Ok { label } => assert_eq!(label, "deepseek"),
            _ => panic!("usage-limited primary should fall back successfully"),
        }
        assert!(temp.join("01-deepseek-implement-fallback.log").exists());

        let blocked_opts = LoopOpts {
            fallback_enabled: false,
            deepseek_cmd: None,
            ..fallback_opts.clone()
        };
        match run_stage_with_fallback(
            &usage_limited_agent(),
            &blocked_opts,
            prompt,
            temp.path(),
            temp.path(),
            "02",
            "review",
            &[],
        ) {
            StageResult::Block { reason } => assert!(reason.contains("usage-limit")),
            _ => panic!("usage-limited primary without fallback should block"),
        }

        match run_stage_with_fallback(
            &failing_agent(),
            &blocked_opts,
            prompt,
            temp.path(),
            temp.path(),
            "03",
            "fix",
            &[],
        ) {
            StageResult::Fail { reason } => assert!(reason.contains("exited with code")),
            _ => panic!("ordinary nonzero exit should fail"),
        }
    }

    #[test]
    fn run_one_agent_maps_spawn_error_to_agent_failed() {
        let temp = temp_dir("agent-loop-implement-spawn");
        let missing = temp.join("missing");

        let (status, reason) = run_one_agent(
            &success_agent(),
            "fake",
            "prompt",
            &missing,
            temp.path(),
            "missing.log",
            Some(Duration::from_secs(1)),
        );

        assert_eq!(status, AgentStatus::AgentFailed);
        assert!(reason.contains("failed to start"));
    }

    #[test]
    fn path_and_prompt_helpers_cover_single_and_multi_repo_tasks() {
        let temp = temp_dir("agent-loop-implement-paths");
        let mut single = task("single", STATUS_QUEUED);
        single.repos = vec![".".to_string()];
        single.prompt = "implement the thing".to_string();
        let (run_dir, repos, cwd) = compute_paths(temp.path(), &single, "run-1");
        assert_eq!(run_dir, temp.join(".agent-loop/runs/run-1"));
        assert_eq!(repos, vec![("root".to_string(), run_dir.join("root"))]);
        assert_eq!(cwd, run_dir.join("root"));

        let mut multi = single.clone();
        multi.repos = vec!["services/api".to_string(), "web ui".to_string()];
        let (run_dir, repos, cwd) = compute_paths(temp.path(), &multi, "run-2");
        assert_eq!(cwd, run_dir);
        assert_eq!(repos[0].0, "services-api");
        assert_eq!(repos[1].0, "web-ui");

        let implementation = implementation_prompt("/tmp/ws", &single, "codex", "cargo test");
        assert!(implementation.contains("Task ID: single"));
        assert!(implementation.contains("Do NOT git commit"));
        assert!(implementation.contains("Follow TDD"));
        assert!(implementation.contains("cargo test"));

        let review = review_prompt("/tmp/ws", &single);
        assert!(review.contains("Review only"));
        assert!(review.contains("FINDINGS: 0"));

        let fix = fix_prompt("/tmp/ws", &single, Path::new("review.log"), "cargo test");
        assert!(fix.contains("Review log"));
        assert!(fix.contains("no git commit/merge/push"));
    }

    #[test]
    fn run_gate_aggregates_multiple_worktrees_and_writes_log() {
        let temp = temp_dir("agent-loop-implement-gate");
        let pass = temp.join("pass");
        let fail = temp.join("fail");
        let logs = temp.join("logs");
        std::fs::create_dir_all(&pass).unwrap();
        std::fs::create_dir_all(&fail).unwrap();
        std::fs::create_dir_all(&logs).unwrap();
        std::fs::write(pass.join("ok"), "").unwrap();
        let workspace = Workspace::new(temp.path().to_path_buf());

        let (green, fails) = run_gate(
            &workspace,
            "test -f ok",
            &[pass.clone(), fail.clone()],
            &logs,
            CheckScope::EachRepo,
            &logs,
            "gate.log",
        )
        .unwrap();

        assert!(!green);
        assert_eq!(fails, vec!["NONTEST_BUILD_OR_LINT_ERROR"]);
        let log = std::fs::read_to_string(logs.join("gate.log")).unwrap();
        assert!(log.contains(&format!("in {pass:?}")));
        assert!(log.contains(&format!("in {fail:?}")));
    }

    #[test]
    fn run_gate_can_execute_once_from_agent_cwd_for_multi_repo_workspaces() {
        let temp = temp_dir("agent-loop-implement-gate-agent-cwd");
        let run_dir = temp.join("run");
        let frontend = run_dir.join("fmft-frontend");
        let api = run_dir.join("Healthcare-Assessment-API");
        std::fs::create_dir_all(&frontend).unwrap();
        std::fs::create_dir_all(&api).unwrap();
        std::fs::write(run_dir.join("combined-ok"), "").unwrap();
        let workspace = Workspace::new(temp.path().to_path_buf());

        let (green, fails) = run_gate(
            &workspace,
            "test -f combined-ok",
            &[frontend.clone(), api.clone()],
            &run_dir,
            CheckScope::AgentCwd,
            &run_dir,
            "gate.log",
        )
        .unwrap();

        assert!(green);
        assert!(fails.is_empty());
        let log = std::fs::read_to_string(run_dir.join("gate.log")).unwrap();
        assert!(log.contains(&format!("in {run_dir:?}")));
        assert!(!log.contains(&format!("in {frontend:?}")));
        assert!(!log.contains(&format!("in {api:?}")));
    }

    #[test]
    fn fix_stage_completes_red_baseline_and_fails_green_baseline() {
        let _env_lock = env_lock();
        let temp = temp_dir("agent-loop-implement-fix");
        // The fix stage now gates completion on a detectable worktree change, so
        // the fake git must answer `status --porcelain` for these worktrees.
        let _path_guard = install_fake_git(&temp);
        let store = QueueStore::new(temp.path()).unwrap();
        let workspace = Workspace::new(temp.path().to_path_buf());
        let mut red_task = task("red", STATUS_FIXING);
        red_task.run_id = Some("run-red".to_string());
        red_task.repos = vec!["repo".to_string()];
        red_task.reviewer = Some("reviewer".to_string());
        red_task.baseline_check_green = Some(false);
        let mut green_task = red_task.clone();
        green_task.id = "green".to_string();
        green_task.run_id = Some("run-green".to_string());
        green_task.baseline_check_green = Some(true);
        write_queue_tasks(temp.path(), &[red_task.clone(), green_task.clone()]).unwrap();
        for run in ["run-red", "run-green"] {
            std::fs::create_dir_all(temp.join(format!(".agent-loop/runs/{run}/repo"))).unwrap();
        }
        let opts = opts(None);

        run_fix_stage(
            &store,
            &success_agent(),
            &red_task,
            &workspace,
            "test -f missing",
            CheckScope::EachRepo,
            &opts,
            temp.path(),
        )
        .unwrap();
        run_fix_stage(
            &store,
            &success_agent(),
            &green_task,
            &workspace,
            "test -f missing",
            CheckScope::EachRepo,
            &opts,
            temp.path(),
        )
        .unwrap();

        let done = store.load_done().unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].id, "red");
        assert_eq!(done[0].status, STATUS_DONE_RED_BASELINE);
        assert_eq!(done[0].final_check_green, Some(false));

        let tasks = store.load_tasks().unwrap();
        let failed = tasks.iter().find(|t| t.id == "green").unwrap();
        assert_eq!(failed.status, STATUS_FAILED);
        assert!(
            failed
                .failure
                .as_deref()
                .unwrap()
                .contains("final check failed")
        );
    }

    #[test]
    fn fix_stage_no_op_is_failed_not_done() {
        let _env_lock = env_lock();
        let temp = temp_dir("agent-loop-implement-fix-noop");
        let _path_guard = install_fake_git(&temp);
        let store = QueueStore::new(temp.path()).unwrap();
        let workspace = Workspace::new(temp.path().to_path_buf());
        let mut t = task("noop", STATUS_FIXING);
        t.run_id = Some("run-noop".to_string());
        t.repos = vec!["repo".to_string()];
        t.reviewer = Some("reviewer".to_string());
        t.baseline_check_green = Some(false);
        write_queue_tasks(temp.path(), &[t.clone()]).unwrap();
        std::fs::create_dir_all(temp.join(".agent-loop/runs/run-noop/repo")).unwrap();

        // An exit-0 agent that changes nothing must NOT complete as done, even on
        // a red baseline — there is no reviewable deliverable.
        run_fix_stage(
            &store,
            &noop_agent(),
            &t,
            &workspace,
            "test -f missing",
            CheckScope::EachRepo,
            &opts(None),
            temp.path(),
        )
        .unwrap();

        assert!(store.load_done().unwrap().is_empty());
        let tasks = store.load_tasks().unwrap();
        let failed = tasks.iter().find(|t| t.id == "noop").unwrap();
        assert_eq!(failed.status, STATUS_FAILED);
        assert!(failed.failure.as_deref().unwrap().contains("no changes"));
    }

    #[test]
    fn stage_log_name_matches_primary_and_fallback_filenames() {
        // Primary engine logs are sanitized; the deepseek fallback has its own
        // suffixed name. The fix stage must reconstruct the right one.
        assert_eq!(
            stage_log_name("03", "codex", "review"),
            "03-codex-review.log"
        );
        assert_eq!(
            stage_log_name("03", "deepseek", "review"),
            "03-deepseek-review-fallback.log"
        );
        assert_eq!(
            stage_log_name("01", "claude code", "implement"),
            "01-claude-code-implement.log"
        );
    }

    #[test]
    fn lease_stolen_detects_takeover_and_absence() {
        let _env_lock = env_lock();
        let temp = temp_dir("agent-loop-implement-lease");
        let store = QueueStore::new(temp.path()).unwrap();
        let mut ours = task("t", STATUS_FIXING);
        ours.lease_owner = Some("worker-a".to_string());
        write_queue_tasks(temp.path(), &[ours.clone()]).unwrap();

        // Same owner present -> still ours.
        assert!(!lease_stolen(&store, &ours).unwrap());

        // Unleased claim (None owner) is never considered stolen.
        let mut unleased = ours.clone();
        unleased.lease_owner = None;
        assert!(!lease_stolen(&store, &unleased).unwrap());

        // A different current owner -> stolen.
        let mut taken = ours.clone();
        taken.lease_owner = Some("worker-b".to_string());
        write_queue_tasks(temp.path(), &[taken]).unwrap();
        assert!(lease_stolen(&store, &ours).unwrap());

        // Task gone from the queue (completed elsewhere) -> stolen.
        write_queue_tasks(temp.path(), &[]).unwrap();
        assert!(lease_stolen(&store, &ours).unwrap());
    }

    #[test]
    fn implement_stage_removes_superseded_prior_attempt() {
        let _env_lock = env_lock();
        let temp = temp_dir("agent-loop-implement-prior");
        let _path_guard = install_fake_git(&temp);
        std::fs::create_dir_all(temp.join("repo")).unwrap();
        let store = QueueStore::new(temp.path()).unwrap();
        let workspace = Workspace::new(temp.path().to_path_buf());
        let container = Container::new("container");

        // Seed a prior, superseded attempt: a worktree dir + recorded run_id.
        let prior_wt = temp.join(".agent-loop/runs/run-old/repo");
        std::fs::create_dir_all(&prior_wt).unwrap();
        std::fs::write(prior_wt.join("tracked.txt"), "old\n").unwrap();

        let mut t = task("re-run", STATUS_IMPLEMENTING);
        t.repos = vec!["repo".to_string()];
        t.run_id = Some("run-old".to_string());
        t.branches = vec!["agent-loop/run-old-repo".to_string()];
        t.lease_owner = Some("worker-a".to_string());
        t.lease_until = Some(now_epoch() + 60);
        write_queue_tasks(temp.path(), &[t.clone()]).unwrap();

        run_implement_stage(
            &store,
            &success_agent(),
            &t,
            &workspace,
            &container,
            "test -f tracked.txt",
            CheckScope::EachRepo,
            &opts(None),
            temp.path(),
        )
        .unwrap();

        // A fresh run_id replaced the prior one; the task progressed past
        // implement (the fake git reports the agent's change).
        let updated = store
            .load_tasks()
            .unwrap()
            .into_iter()
            .find(|x| x.id == "re-run")
            .unwrap();
        assert_ne!(updated.run_id.as_deref(), Some("run-old"));
        assert_eq!(updated.status, STATUS_NEEDS_REVIEW);
    }
}
