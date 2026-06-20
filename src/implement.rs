use crate::agents::{AgentExecutor, AgentStatus, classify_agent_result};
use crate::config::AgentLoopConfig;
use crate::container::Container;
use crate::state::{DoneTask, StateManager, Task};
use crate::workspace::Workspace;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use tracing::{info, warn};
use uuid::Uuid;

pub async fn run_implement_loop(
    config: &AgentLoopConfig,
    state_manager: &mut StateManager,
    tasks: Vec<Task>,
    max_total: usize,
    workspace_dir: &Path,
) -> Result<()> {
    let workspace = Arc::new(Workspace::new(workspace_dir.to_path_buf()));
    let container = Arc::new(Container::new(&config.container_engine));

    let config_engines = config.agent_engines.clone();
    let check_cmd = config.check_cmd.clone();
    let workspace_dir = workspace_dir.to_path_buf();

    if config_engines.is_empty() {
        anyhow::bail!("no agent_engines configured; nothing to run");
    }

    let mut handles = Vec::new();

    // Take up to max_total tasks
    for (i, task) in tasks.into_iter().take(max_total).enumerate() {
        let workspace = workspace.clone();
        let container = container.clone();
        let state_manager = state_manager.clone();
        let engines = config_engines.clone();
        let check_cmd = check_cmd.clone();
        let workspace_dir = workspace_dir.clone();
        let task_id = task.id.clone();

        let handle = tokio::spawn(async move {
            implement_task(
                task,
                i,
                workspace,
                container,
                state_manager,
                engines,
                check_cmd,
                workspace_dir,
            )
            .await
        });

        handles.push((task_id, handle));
    }

    // Wait for all concurrent tasks and aggregate the outcome so a failing run
    // surfaces as a non-zero exit instead of a silent success.
    let mut failures = 0usize;
    let total = handles.len();
    for (task_id, handle) in handles {
        match handle.await {
            Ok(Ok(())) => info!("Task {} completed successfully", task_id),
            Ok(Err(e)) => {
                warn!("Task {} failed: {:#}", task_id, e);
                failures += 1;
            }
            Err(join_err) => {
                warn!("Task {} panicked: {}", task_id, join_err);
                failures += 1;
            }
        }
    }

    if failures > 0 {
        anyhow::bail!("{}/{} implement task(s) failed", failures, total);
    }

    info!("All {} implement task(s) completed successfully", total);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn implement_task(
    task: Task,
    index: usize,
    workspace: Arc<Workspace>,
    container: Arc<Container>,
    state_manager: StateManager,
    engines: Vec<String>,
    check_cmd: String,
    workspace_dir: PathBuf,
) -> Result<()> {
    info!("Implementing task: {}", task.id);

    let run_id = Uuid::new_v4().to_string();
    let run_dir = workspace_dir.join(".agent-loop").join("runs").join(&run_id);
    std::fs::create_dir_all(&run_dir)
        .with_context(|| format!("Failed to create run dir {:?}", run_dir))?;

    if task.repos.is_empty() {
        anyhow::bail!("task {} has no repos", task.id);
    }

    // Create one worktree per repo *inside* the run dir, and remember the real
    // checkout paths — this is where the agents work and where the gate runs.
    let mut branches = Vec::new();
    let mut repo_worktrees: Vec<(String, PathBuf)> = Vec::new();
    for repo in &task.repos {
        let sanitized = Workspace::sanitize_repo(repo);
        let branch_name = format!("agent-loop/{}-{}", run_id, sanitized);
        let worktree_path = run_dir.join(&sanitized);
        workspace
            .create_worktree(repo, &branch_name, &worktree_path)
            .with_context(|| format!("creating worktree for repo '{}'", repo))?;
        branches.push(branch_name);
        repo_worktrees.push((sanitized, worktree_path));
    }
    let worktree_paths: Vec<PathBuf> = repo_worktrees.iter().map(|(_, p)| p.clone()).collect();

    // Single-repo tasks run directly inside that repo; multi-repo tasks run in
    // the parent run dir that holds every repo worktree as a subdirectory.
    let agent_cwd = if worktree_paths.len() == 1 {
        worktree_paths[0].clone()
    } else {
        run_dir.clone()
    };

    // Write dev/ helpers (including check.sh, which mirrors the gate) into each
    // worktree so the agents can reproduce the exact green gate.
    for worktree in &worktree_paths {
        container
            .write_wrappers(worktree, &check_cmd)
            .with_context(|| format!("writing wrappers into {:?}", worktree))?;
    }

    let n = engines.len();
    let ws_display = agent_cwd.display().to_string();

    // --- baseline: record whether the gate was already green before any work,
    // so a final failure on an already-red tree isn't blamed on the agents.
    let (baseline_green, _) = run_gate(
        workspace.clone(),
        check_cmd.clone(),
        worktree_paths.clone(),
        run_dir.clone(),
        "00-baseline-check.log".to_string(),
    )
    .await?;
    info!(
        "Task {} baseline check: {}",
        task.id,
        if baseline_green { "green" } else { "red" }
    );

    // --- implement stage: rotate engines (starting at the task's primary) until
    // one completes cleanly AND actually changes the worktree.
    let mut implementer: Option<(usize, String)> = None;
    for attempt in 0..n {
        let idx = (index + attempt) % n;
        let engine = engines[idx].clone();
        info!(
            "Task {} implement attempt {}/{} with agent {}",
            task.id,
            attempt + 1,
            n,
            engine
        );
        let prompt = implementation_prompt(&ws_display, &task, &engine, &check_cmd);
        let log_name = format!("01-{}-implement.log", Workspace::sanitize_repo(&engine));
        let (status, reason) = run_agent_stage(
            &engine,
            prompt,
            agent_cwd.clone(),
            run_dir.clone(),
            log_name,
            &task.id,
        )
        .await;
        if status != AgentStatus::Ok {
            warn!(
                "implement: agent {} not OK for {} ({})",
                engine, task.id, reason
            );
            continue;
        }
        if !worktrees_changed(workspace.clone(), worktree_paths.clone()).await? {
            warn!(
                "implement: agent {} produced no changes for {}",
                engine, task.id
            );
            continue;
        }
        implementer = Some((idx, engine));
        break;
    }
    let (impl_idx, impl_engine) = implementer.ok_or_else(|| {
        anyhow::anyhow!(
            "implement stage failed for all {} engine(s) on task {}",
            n,
            task.id
        )
    })?;
    capture_diffs(&repo_worktrees, &run_dir, "diff-after-implement");
    let _ = run_gate(
        workspace.clone(),
        check_cmd.clone(),
        worktree_paths.clone(),
        run_dir.clone(),
        "02-implement-check.log".to_string(),
    )
    .await?;

    // --- review stage: a *different* agent reviews the implementation (read
    // only). With a single engine configured it reviews its own work.
    let review_engine = engines[(impl_idx + 1) % n].clone();
    let review_log_name = format!("03-{}-review.log", Workspace::sanitize_repo(&review_engine));
    let review_log_path = run_dir.join(&review_log_name);
    let (rstatus, rreason) = run_agent_stage(
        &review_engine,
        review_prompt(&ws_display, &task),
        agent_cwd.clone(),
        run_dir.clone(),
        review_log_name,
        &task.id,
    )
    .await;
    if rstatus != AgentStatus::Ok {
        anyhow::bail!(
            "review stage failed on task {} (agent {}): {}",
            task.id,
            review_engine,
            rreason
        );
    }

    // --- fix stage: the implementer addresses review findings.
    let fix_log_name = format!("04-{}-fix.log", Workspace::sanitize_repo(&impl_engine));
    let (fstatus, freason) = run_agent_stage(
        &impl_engine,
        fix_prompt(&ws_display, &task, &review_log_path, &check_cmd),
        agent_cwd.clone(),
        run_dir.clone(),
        fix_log_name,
        &task.id,
    )
    .await;
    if fstatus != AgentStatus::Ok {
        anyhow::bail!(
            "fix stage failed on task {} (agent {}): {}",
            task.id,
            impl_engine,
            freason
        );
    }
    capture_diffs(&repo_worktrees, &run_dir, "diff-final");

    // --- final check: green => done. Red but baseline was already red =>
    // done_red_baseline (flag for manual review). Red on a clean baseline => fail.
    let (final_green, final_fails) = run_gate(
        workspace.clone(),
        check_cmd.clone(),
        worktree_paths.clone(),
        run_dir.clone(),
        "05-final-check.log".to_string(),
    )
    .await?;
    let status = if final_green {
        "done".to_string()
    } else if !baseline_green {
        warn!(
            "Task {}: final check failed but the baseline was already red; marking done_red_baseline",
            task.id
        );
        "done_red_baseline".to_string()
    } else {
        anyhow::bail!(
            "final check failed on task {} (baseline was green): {:?}",
            task.id,
            final_fails
        );
    };

    let reviewer = if n > 1 { Some(review_engine) } else { None };
    let done_task = DoneTask {
        task: task.clone(),
        run_id,
        status: status.clone(),
        branches,
        implementer: impl_engine.clone(),
        reviewer: reviewer.clone(),
        baseline_check_green: baseline_green,
        final_check_green: final_green,
        checklist_path: Some(review_log_path.to_string_lossy().into_owned()),
        passes: 0,
    };
    state_manager
        .append_done_task(&done_task)
        .context("recording done task")?;
    info!(
        "Task {} completed ({}) — implemented by {}, reviewed by {}",
        task.id,
        status,
        impl_engine,
        reviewer.as_deref().unwrap_or("(self)")
    );

    Ok(())
}

/// Run one agent stage: invoke the engine, persist its transcript, and classify
/// the result from the output (not just the exit code). Returns (status, reason).
async fn run_agent_stage(
    engine: &str,
    prompt: String,
    cwd: PathBuf,
    run_dir: PathBuf,
    log_name: String,
    task_id: &str,
) -> (AgentStatus, String) {
    let engine_owned = engine.to_string();
    let exec = AgentExecutor::new(engine);
    let res = tokio::task::spawn_blocking(move || exec.run(&prompt, &cwd)).await;
    let run = match res {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return (AgentStatus::AgentFailed, format!("failed to start: {e}")),
        Err(e) => {
            return (
                AgentStatus::AgentFailed,
                format!("spawn_blocking failed: {e}"),
            );
        }
    };
    let log_path = run_dir.join(&log_name);
    if let Err(e) = std::fs::write(&log_path, &run.output) {
        warn!(
            "Failed to write agent log {:?} for {}: {}",
            log_path, task_id, e
        );
    }
    let classification = classify_agent_result(&engine_owned, &run);
    (classification.status, classification.reason)
}

/// True if any worktree has changes beyond the `dev/` wrappers we wrote.
async fn worktrees_changed(ws: Arc<Workspace>, worktrees: Vec<PathBuf>) -> Result<bool> {
    match tokio::task::spawn_blocking(move || -> Result<bool> {
        for wt in &worktrees {
            if ws.has_agent_changes(wt)? {
                return Ok(true);
            }
        }
        Ok(false)
    })
    .await
    {
        Ok(inner) => inner,
        Err(e) => Err(anyhow::anyhow!("change-detection task panicked: {e}")),
    }
}

/// Run the check command in every worktree (all must pass), write the combined
/// output to `run_dir/log_name`, and return (all_green, failure_lines).
async fn run_gate(
    ws: Arc<Workspace>,
    check_cmd: String,
    worktrees: Vec<PathBuf>,
    run_dir: PathBuf,
    log_name: String,
) -> Result<(bool, Vec<String>)> {
    match tokio::task::spawn_blocking(move || -> Result<(bool, Vec<String>)> {
        let mut all_green = true;
        let mut all_fails = Vec::new();
        let mut log = String::new();
        for wt in &worktrees {
            let (green, fails, output) = ws.run_check(&check_cmd, wt)?;
            log.push_str(&output);
            log.push('\n');
            if !green {
                all_green = false;
                all_fails.extend(fails);
            }
        }
        let _ = std::fs::write(run_dir.join(&log_name), log);
        Ok((all_green, all_fails))
    })
    .await
    {
        Ok(inner) => inner,
        Err(e) => Err(anyhow::anyhow!("gate task panicked: {e}")),
    }
}

/// Capture `git diff` of each worktree into a patch file for later review.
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
