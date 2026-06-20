use crate::agents::{AgentExecutor, AgentStatus, classify_agent_result};
use crate::config::AgentLoopConfig;
use crate::container::Container;
use crate::state::{StateManager, Task};
use crate::workspace::Workspace;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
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
    // checkout paths — this is where the agent works and where the gate runs.
    let mut branches = Vec::new();
    let mut worktrees = Vec::new();
    for repo in &task.repos {
        let sanitized = Workspace::sanitize_repo(repo);
        let branch_name = format!("agent-loop/{}-{}", run_id, sanitized);
        let worktree_path = run_dir.join(&sanitized);
        workspace
            .create_worktree(repo, &branch_name, &worktree_path)
            .with_context(|| format!("creating worktree for repo '{}'", repo))?;
        branches.push(branch_name);
        worktrees.push(worktree_path);
    }

    // Single-repo tasks run directly inside that repo; multi-repo tasks run in
    // the parent run dir that holds every repo worktree as a subdirectory.
    let agent_cwd = if worktrees.len() == 1 {
        worktrees[0].clone()
    } else {
        run_dir.clone()
    };

    // Write dev/ helpers (including check.sh, which mirrors the gate) into each
    // worktree so the agent can reproduce the exact green gate.
    for worktree in &worktrees {
        container
            .write_wrappers(worktree, &check_cmd)
            .with_context(|| format!("writing wrappers into {:?}", worktree))?;
    }

    let prompt = format!(
        "Implement the following task:\n\n{}\n\nKeep the project's check command green:\n  {}\n\
         (You can run ./dev/check.sh, which runs exactly this command.)\n\
         Do NOT git commit or push.",
        task.prompt, check_cmd
    );

    let mut success = false;
    let num_engines = engines.len();

    // Stagger the starting engine by task index so concurrent tasks use
    // different agents initially.
    for attempt in 0..num_engines {
        let engine_index = (index + attempt) % num_engines;
        let agent_name = engines[engine_index].clone();

        let agent = AgentExecutor::new(&agent_name);
        info!(
            "Task {} (attempt {}/{}) using agent {} in {:?}",
            task.id,
            attempt + 1,
            num_engines,
            agent_name,
            agent_cwd
        );

        // AgentExecutor::run and Workspace::run_check are synchronous; wrap them
        // in spawn_blocking so we don't block the tokio executor.
        let prompt_clone = prompt.clone();
        let agent_cwd_clone = agent_cwd.clone();
        let agent_res =
            tokio::task::spawn_blocking(move || agent.run(&prompt_clone, &agent_cwd_clone)).await;

        let run = match agent_res {
            Ok(Ok(run)) => run,
            Ok(Err(e)) => {
                warn!(
                    "Agent {} failed to start for task {}: {}",
                    agent_name, task.id, e
                );
                continue;
            }
            Err(e) => {
                warn!("spawn_blocking failed for task {}: {}", task.id, e);
                continue;
            }
        };

        // Persist the transcript and classify from the output, not the exit code
        // alone: agents can print an auth/usage error (or a codex turn.failed
        // event) and still exit 0.
        let log_path = run_dir.join(format!(
            "{:02}-{}-implement.log",
            attempt + 1,
            Workspace::sanitize_repo(&agent_name)
        ));
        if let Err(e) = std::fs::write(&log_path, &run.output) {
            warn!("Failed to write agent log {:?}: {}", log_path, e);
        }
        let classification = classify_agent_result(&agent_name, &run);
        if classification.status != AgentStatus::Ok {
            warn!(
                "Agent {} not OK for task {} ({}); see {:?}",
                agent_name, task.id, classification.reason, log_path
            );
            continue;
        }

        // The agent exiting 0 is not enough: some agents exit 0 even after
        // failing to start, and a green baseline gate would then mark an
        // untouched task "done". Require real changes before trusting it.
        let ws = workspace.clone();
        let wts = worktrees.clone();
        let changed = tokio::task::spawn_blocking(move || -> Result<bool> {
            for wt in &wts {
                if ws.has_agent_changes(wt)? {
                    return Ok(true);
                }
            }
            Ok(false)
        })
        .await;

        match changed {
            Ok(Ok(true)) => {}
            Ok(Ok(false)) => {
                warn!(
                    "Agent {} produced no changes for task {}; treating attempt as failed",
                    agent_name, task.id
                );
                continue;
            }
            Ok(Err(e)) => {
                warn!("Change detection failed for task {}: {}", task.id, e);
                continue;
            }
            Err(e) => {
                warn!(
                    "Change detection spawn_blocking failed for task {}: {}",
                    task.id, e
                );
                continue;
            }
        }

        // Green gate: run the check command in every repo worktree; all must pass.
        let mut all_green = true;
        for worktree in &worktrees {
            let check_cmd_clone = check_cmd.clone();
            let worktree_clone = worktree.clone();
            let workspace_clone = workspace.clone();
            let check_res = tokio::task::spawn_blocking(move || {
                workspace_clone.run_check(&check_cmd_clone, &worktree_clone)
            })
            .await;

            match check_res {
                Ok(Ok((true, _))) => {}
                Ok(Ok((false, fails))) => {
                    all_green = false;
                    warn!(
                        "Agent {} failed green gate for task {} in {:?}: {:?}",
                        agent_name, task.id, worktree, fails
                    );
                    break;
                }
                Ok(Err(e)) => {
                    all_green = false;
                    warn!("Green gate errored for task {}: {}", task.id, e);
                    break;
                }
                Err(e) => {
                    all_green = false;
                    warn!(
                        "Green gate spawn_blocking failed for task {}: {}",
                        task.id, e
                    );
                    break;
                }
            }
        }

        if all_green {
            info!(
                "Task {} implemented successfully by agent {}",
                task.id, agent_name
            );
            success = true;
            break;
        }
    }

    if !success {
        anyhow::bail!(
            "task {} exhausted all {} agent attempts",
            task.id,
            num_engines
        );
    }

    let checklist_path = worktrees[0].join("review-checklist.md");
    let done_task = crate::state::DoneTask {
        task,
        run_id,
        branches,
        checklist_path: Some(checklist_path.to_string_lossy().to_string()),
        passes: 0,
    };
    state_manager
        .append_done_task(&done_task)
        .context("recording done task")?;

    Ok(())
}
