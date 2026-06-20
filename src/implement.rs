use crate::agents::{
    AgentExecutor, AgentStatus, StageDecision, classify_agent_result, decide_stage,
};
use crate::config::AgentLoopConfig;
use crate::container::Container;
use crate::queue::{QueueStore, now_epoch};
use crate::state::{
    STATUS_BLOCKED, STATUS_DONE, STATUS_DONE_RED_BASELINE, STATUS_FAILED, STATUS_FIXING,
    STATUS_IMPLEMENTING, STATUS_NEEDS_FIX, STATUS_NEEDS_REVIEW, STATUS_REVIEWING, Task,
};
use crate::workspace::Workspace;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};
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

    let batch_id = format!("batch-{}", now_epoch());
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
                &opts,
                &workspace_dir,
            ),
            other => {
                let _ = store.fail_task(
                    &claimed.id,
                    &format!("worker claimed unexpected status {other}"),
                );
                continue;
            }
        };
        if let Err(e) = result {
            warn!("{label}: stage error on {}: {e:#}", claimed.id);
            let _ = store.fail_task(&claimed.id, &format!("{e:#}"));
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
    opts: &LoopOpts,
    workspace_dir: &Path,
) -> Result<()> {
    let run_id = Uuid::new_v4().to_string();
    let run_dir = workspace_dir.join(".agent-loop").join("runs").join(&run_id);
    std::fs::create_dir_all(&run_dir)
        .with_context(|| format!("Failed to create run dir {:?}", run_dir))?;

    let mut branches = Vec::new();
    let mut repo_worktrees: Vec<(String, PathBuf)> = Vec::new();
    for repo in &task.repos {
        let sanitized = Workspace::sanitize_repo(repo);
        let branch = format!("agent-loop/{}-{}", run_id, sanitized);
        let worktree = run_dir.join(&sanitized);
        workspace
            .create_worktree(repo, &branch, &worktree)
            .with_context(|| format!("creating worktree for repo '{}'", repo))?;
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
    ) {
        StageResult::Ok { label } => {
            if !worktrees_changed(workspace, &worktree_paths)? {
                warn!("implement: {} produced no changes for {}", label, task.id);
                store.fail_task(&task.id, "implement stage produced no changes")?;
                return Ok(());
            }
            capture_diffs(&repo_worktrees, &run_dir, "diff-after-implement");
            let _ = run_gate(
                workspace,
                check_cmd,
                &worktree_paths,
                &run_dir,
                "02-implement-check.log",
            )?;
            store.update_task(&task.id, move |t| {
                t.status = STATUS_NEEDS_REVIEW.to_string();
                t.implementer = Some(label);
                t.baseline_check_green = Some(baseline_green);
                t.lease_owner = None;
                t.lease_until = None;
                t.previous_status = None;
            })?;
            info!("task {} implemented, -> needs_review", task.id);
        }
        StageResult::Block { reason } => store.block_task(&task.id, &reason)?,
        StageResult::Fail { reason } => store.fail_task(&task.id, &reason)?,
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
    match run_stage_with_fallback(engine, opts, &prompt, &agent_cwd, &run_dir, "03", "review") {
        StageResult::Ok { label } => {
            store.update_task(&task.id, move |t| {
                t.status = STATUS_NEEDS_FIX.to_string();
                t.reviewer = Some(label);
                t.lease_owner = None;
                t.lease_until = None;
                t.previous_status = None;
            })?;
            info!("task {} reviewed, -> needs_fix", task.id);
        }
        StageResult::Block { reason } => store.block_task(&task.id, &reason)?,
        StageResult::Fail { reason } => store.fail_task(&task.id, &reason)?,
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
    opts: &LoopOpts,
    workspace_dir: &Path,
) -> Result<()> {
    let run_id = task
        .run_id
        .clone()
        .ok_or_else(|| anyhow::anyhow!("fix stage for {} has no run_id", task.id))?;
    let (run_dir, repo_worktrees, agent_cwd) = compute_paths(workspace_dir, task, &run_id);
    let worktree_paths: Vec<PathBuf> = repo_worktrees.iter().map(|(_, p)| p.clone()).collect();
    let review_log = run_dir.join(format!(
        "03-{}-review.log",
        Workspace::sanitize_repo(task.reviewer.as_deref().unwrap_or("review"))
    ));

    let prompt = fix_prompt(
        &agent_cwd.display().to_string(),
        task,
        &review_log,
        check_cmd,
    );
    match run_stage_with_fallback(engine, opts, &prompt, &agent_cwd, &run_dir, "04", "fix") {
        StageResult::Ok { .. } => {
            capture_diffs(&repo_worktrees, &run_dir, "diff-final");
            let (final_green, fails) = run_gate(
                workspace,
                check_cmd,
                &worktree_paths,
                &run_dir,
                "05-final-check.log",
            )?;
            let baseline_green = task.baseline_check_green.unwrap_or(false);
            if final_green {
                store.complete_done(&task.id, STATUS_DONE, |t| t.final_check_green = Some(true))?;
                info!("task {} done", task.id);
            } else if !baseline_green {
                warn!(
                    "task {}: final check red but baseline was already red -> done_red_baseline",
                    task.id
                );
                store.complete_done(&task.id, STATUS_DONE_RED_BASELINE, |t| {
                    t.final_check_green = Some(false)
                })?;
            } else {
                store.fail_task(
                    &task.id,
                    &format!("final check failed (baseline was green): {fails:?}"),
                )?;
            }
        }
        StageResult::Block { reason } => store.block_task(&task.id, &reason)?,
        StageResult::Fail { reason } => store.fail_task(&task.id, &reason)?,
    }
    Ok(())
}

/// Run a stage's agent, falling back to deepseek when the primary is blocked by
/// a usage limit / timeout.
fn run_stage_with_fallback(
    engine: &str,
    opts: &LoopOpts,
    prompt: &str,
    cwd: &Path,
    run_dir: &Path,
    num: &str,
    stage: &str,
) -> StageResult {
    let log = format!("{num}-{}-{stage}.log", Workspace::sanitize_repo(engine));
    let (status, reason) = run_one_agent(engine, engine, prompt, cwd, run_dir, &log, opts.timeout);
    match decide_stage(status, opts.fallback_enabled, opts.deepseek_cmd.is_some()) {
        StageDecision::Ok => StageResult::Ok {
            label: engine.to_string(),
        },
        StageDecision::Fallback => {
            let deepseek = opts.deepseek_cmd.as_deref().unwrap_or("");
            let log = format!("{num}-deepseek-{stage}-fallback.log");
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

fn agent_cwd_for(run_dir: &Path, worktree_paths: &[PathBuf]) -> PathBuf {
    if worktree_paths.len() == 1 {
        worktree_paths[0].clone()
    } else {
        run_dir.to_path_buf()
    }
}

fn compute_paths(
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

fn run_gate(
    workspace: &Workspace,
    check_cmd: &str,
    worktrees: &[PathBuf],
    run_dir: &Path,
    log_name: &str,
) -> Result<(bool, Vec<String>)> {
    let mut all_green = true;
    let mut all_fails = Vec::new();
    let mut log = String::new();
    for wt in worktrees {
        let (green, fails, output) = workspace.run_check(check_cmd, wt)?;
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
