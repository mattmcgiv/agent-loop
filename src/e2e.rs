use crate::agents::{AgentExecutor, AgentStatus, classify_agent_result};
use crate::config::AgentLoopConfig;
use crate::container::Container;
use crate::implement;
use crate::queue::QueueStore;
use crate::state::Task;
use crate::workspace::Workspace;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tracing::{info, warn};

/// Per-agent timeout for e2e triage invocations (10 minutes).
const E2E_AGENT_TIMEOUT: Duration = Duration::from_secs(10 * 60);

/// Outcome of validating one done task through the e2e loop.
#[derive(Debug, Clone)]
pub(crate) struct E2eTaskResult {
    task_id: String,
    passes_attempted: usize,
    final_green: bool,
    fixes_applied: usize,
    error: Option<String>,
}

pub async fn run_e2e_loop(
    config: &AgentLoopConfig,
    store: &QueueStore,
    passes: usize,
    workers: usize,
    workspace_dir: &Path,
) -> Result<()> {
    if passes == 0 {
        anyhow::bail!("passes must be greater than 0");
    }

    let done = store.load_done()?;
    if done.is_empty() {
        info!("No done tasks to validate");
        write_e2e_summary(workspace_dir, &[])?;
        return Ok(());
    }

    info!(
        "E2E loop: {} done task(s), passes={}, workers={}",
        done.len(),
        passes,
        workers
    );

    let results: Arc<Mutex<Vec<E2eTaskResult>>> = Arc::new(Mutex::new(Vec::new()));
    let task_queue: Arc<Mutex<Vec<Task>>> = Arc::new(Mutex::new(done));
    let config = Arc::new(config.clone());
    let workspace_dir = Arc::new(workspace_dir.to_path_buf());

    let workers = workers.max(1);
    let mut handles = Vec::new();
    for _ in 0..workers {
        let results = Arc::clone(&results);
        let task_queue = Arc::clone(&task_queue);
        let config = Arc::clone(&config);
        let workspace_dir = Arc::clone(&workspace_dir);
        handles.push(std::thread::spawn(move || {
            e2e_worker(task_queue, results, config, passes, &workspace_dir);
        }));
    }
    for h in handles {
        let _ = h.join();
    }

    let results = results.lock().unwrap().clone();
    write_e2e_summary(&workspace_dir, &results)?;

    let failures = results.iter().filter(|r| !r.final_green).count();
    if failures > 0 {
        anyhow::bail!("{} task(s) failed e2e validation", failures);
    }
    Ok(())
}

fn e2e_worker(
    task_queue: Arc<Mutex<Vec<Task>>>,
    results: Arc<Mutex<Vec<E2eTaskResult>>>,
    config: Arc<AgentLoopConfig>,
    passes: usize,
    workspace_dir: &Path,
) {
    loop {
        let task = {
            let mut queue = task_queue.lock().unwrap();
            queue.pop()
        };
        let Some(task) = task else {
            return;
        };

        info!("E2E worker: validating task {}", task.id);
        let result = validate_one_task(&task, &config, passes, workspace_dir);
        results.lock().unwrap().push(result);
    }
}

fn validate_one_task(
    task: &Task,
    config: &AgentLoopConfig,
    passes: usize,
    workspace_dir: &Path,
) -> E2eTaskResult {
    let run_id = match &task.run_id {
        Some(id) => id.clone(),
        None => {
            return E2eTaskResult {
                task_id: task.id.clone(),
                passes_attempted: 0,
                final_green: false,
                fixes_applied: 0,
                error: Some("task has no run_id".to_string()),
            };
        }
    };

    let workspace = Workspace::new(workspace_dir.to_path_buf());
    let container = Container::new(&config.container_engine);

    // Reconstruct the worktree layout from the task's run metadata.
    let (run_dir, repo_worktrees, agent_cwd) =
        implement::compute_paths(workspace_dir, task, &run_id);

    // Ensure worktrees exist on disk; recreate any that are missing.
    if let Err(e) = ensure_worktrees_exist(&workspace, task, &run_id, &repo_worktrees) {
        return E2eTaskResult {
            task_id: task.id.clone(),
            passes_attempted: 0,
            final_green: false,
            fixes_applied: 0,
            error: Some(format!("Failed to reconstruct worktrees: {e:#}")),
        };
    }

    // Write dev/ helper scripts into every worktree.
    for (_sanitized, worktree) in &repo_worktrees {
        if let Err(e) = container.write_wrappers(worktree, &config.check_cmd) {
            warn!("E2E: failed to write wrappers in {:?}: {e:#}", worktree);
        }
    }
    if !repo_worktrees
        .iter()
        .any(|(_sanitized, worktree)| worktree == &agent_cwd)
        && let Err(e) = container.write_wrappers(&agent_cwd, &config.check_cmd)
    {
        warn!("E2E: failed to write wrappers in {:?}: {e:#}", agent_cwd);
    }

    let worktree_paths: Vec<PathBuf> = repo_worktrees.iter().map(|(_, p)| p.clone()).collect();

    let mut fixes_applied = 0usize;
    let mut final_green = false;
    let mut attempted = 0usize;

    for pass in 1..=passes {
        attempted = pass;

        let log_name = format!("e2e-pass-{:02}-check.log", pass);
        match implement::run_gate(
            &workspace,
            &config.check_cmd,
            &worktree_paths,
            &agent_cwd,
            config.check_scope,
            &run_dir,
            &log_name,
        ) {
            Ok((true, _)) => {
                final_green = true;
                continue;
            }
            Ok((false, fails)) => {
                info!(
                    "Task {} pass {}/{} failed ({} failure lines), invoking agent triage",
                    task.id,
                    pass,
                    passes,
                    fails.len()
                );
                let agent_fixed = invoke_e2e_triage(
                    task,
                    config,
                    &agent_cwd,
                    &config.check_cmd,
                    &fails,
                    pass,
                    passes,
                    &run_dir,
                );
                let recheck_log = format!("e2e-pass-{:02}-recheck.log", pass);
                match implement::run_gate(
                    &workspace,
                    &config.check_cmd,
                    &worktree_paths,
                    &agent_cwd,
                    config.check_scope,
                    &run_dir,
                    &recheck_log,
                ) {
                    Ok((true, _)) => {
                        if agent_fixed {
                            fixes_applied += 1;
                        }
                        final_green = true;
                        continue;
                    }
                    Ok((false, _)) => {
                        final_green = false;
                        break;
                    }
                    Err(e) => {
                        warn!("Gate re-run error for task {}: {e:#}", task.id);
                        final_green = false;
                        break;
                    }
                }
            }
            Err(e) => {
                warn!("Gate error for task {}: {e:#}", task.id);
                final_green = false;
                break;
            }
        }
    }

    E2eTaskResult {
        task_id: task.id.clone(),
        passes_attempted: attempted,
        final_green,
        fixes_applied,
        error: None,
    }
}

/// Make sure each worktree directory exists. If one was cleaned up, recreate
/// it from the task's branch (the branch was created during the implement
/// stage and still lives in the main repo).
fn ensure_worktrees_exist(
    workspace: &Workspace,
    task: &Task,
    run_id: &str,
    repo_worktrees: &[(String, PathBuf)],
) -> Result<()> {
    for (i, (_sanitized, worktree_path)) in repo_worktrees.iter().enumerate() {
        if worktree_path.exists() {
            continue;
        }
        let repo = &task.repos[i];
        let branch = task.branches.get(i).cloned().unwrap_or_else(|| {
            let sanitized = Workspace::sanitize_repo(repo);
            format!("agent-loop/{}-{}", run_id, sanitized)
        });
        let repo_path = workspace.root.join(repo);
        let worktree_arg = worktree_path.to_str().ok_or_else(|| {
            anyhow::anyhow!("worktree path is not valid UTF-8: {:?}", worktree_path)
        })?;
        let output = Command::new("git")
            .current_dir(&repo_path)
            .args(["worktree", "add", worktree_arg, &branch])
            .output()
            .with_context(|| {
                format!(
                    "Failed to recreate worktree for repo '{}' at {:?}",
                    repo, worktree_path
                )
            })?;
        if !output.status.success() {
            anyhow::bail!(
                "git worktree add failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
    }
    Ok(())
}

/// Invoke the first configured agent engine to triage and fix a failing e2e
/// pass. Returns true if the agent exited successfully. The caller decides
/// whether the subsequent re-check proves an actual fix was applied.
#[allow(clippy::too_many_arguments)]
fn invoke_e2e_triage(
    task: &Task,
    config: &AgentLoopConfig,
    agent_cwd: &Path,
    check_cmd: &str,
    failure_lines: &[String],
    pass: usize,
    total_passes: usize,
    run_dir: &Path,
) -> bool {
    let engine = match config.agent_engines.first() {
        Some(e) => e.clone(),
        None => {
            warn!("E2E triage: no agent engines configured");
            return false;
        }
    };

    let prompt = build_e2e_fix_prompt(task, check_cmd, pass, total_passes, failure_lines);
    let exec = AgentExecutor::new(&engine);

    let run = match exec.run(&prompt, agent_cwd, Some(E2E_AGENT_TIMEOUT)) {
        Ok(r) => r,
        Err(e) => {
            warn!("E2E triage agent failed to start: {e:#}");
            return false;
        }
    };

    let log_name = format!("e2e-pass-{:02}-triage.log", pass);
    if let Err(e) = std::fs::write(run_dir.join(&log_name), &run.output) {
        warn!("Failed to write triage log {}: {}", log_name, e);
    }

    let classification = classify_agent_result(&engine, &run);
    if classification.status != AgentStatus::Ok {
        warn!(
            "E2E triage agent for {} returned {:?}: {}",
            task.id, classification.status, classification.reason
        );
        return false;
    }

    info!("E2E triage agent for {} completed successfully", task.id);
    true
}

/// Build the prompt the e2e triage agent sees. The agent is asked to fix only
/// *shallow* failures (formatting, lint, trivial test fixes) and leave
/// architecture / deep logic alone.
pub fn build_e2e_fix_prompt(
    task: &Task,
    check_cmd: &str,
    pass: usize,
    total_passes: usize,
    failure_lines: &[String],
) -> String {
    let failures_block = if failure_lines.is_empty() {
        "(the check command exited non-zero but produced no recognised failure lines)".to_string()
    } else {
        failure_lines
            .iter()
            .enumerate()
            .map(|(i, l)| format!("  {}. {}", i + 1, l))
            .collect::<Vec<_>>()
            .join("\n")
    };

    format!(
        "You are an E2E triage agent. A previously completed task is failing \
         its validation check.\n\n\
         Task ID: {id}\n\
         Original task: {prompt}\n\
         Check command: {check_cmd}\n\
         Pass: {pass}/{total_passes}\n\n\
         The check command failed. Failure markers:\n\
         {failures_block}\n\n\
         Fix ONLY shallow issues:\n\
         - Formatting problems (rustfmt, gofmt, etc.)\n\
         - Lint warnings that are easy to resolve\n\
         - Simple test failures where the fix is a one-liner\n\
         - Missing imports, obvious typos, trivial compilation errors\n\n\
         Do NOT:\n\
         - Rewrite architecture or redesign modules\n\
         - Make large refactors\n\
         - Change core logic unless it is a clear, minor bug\n\
         - Git commit, git merge, git push, or publish anything\n\n\
         Make the smallest focused changes that get the check command green. \
         Leave changes uncommitted.\n",
        id = task.id,
        prompt = task.prompt,
        check_cmd = check_cmd,
        pass = pass,
        total_passes = total_passes,
        failures_block = failures_block,
    )
}

/// Build a Markdown summary of e2e results and write it to `e2e_test_results.md`.
pub fn write_e2e_summary(workspace_dir: &Path, results: &[E2eTaskResult]) -> Result<()> {
    let md = format_e2e_summary_md(results);
    let path = workspace_dir.join("e2e_test_results.md");
    std::fs::write(&path, md)
        .with_context(|| format!("Failed to write e2e summary to {:?}", path))?;
    info!("E2E summary written to {:?}", path);
    Ok(())
}

/// Pure Markdown formatter (unit-testable).
pub fn format_e2e_summary_md(results: &[E2eTaskResult]) -> String {
    let mut md = String::new();
    md.push_str("# E2E Test Results\n\n");
    md.push_str("| Task ID | Passes Attempted | Final | Fixes Applied | Error |\n");
    md.push_str("|---------|-----------------|-------|---------------|-------|\n");
    let mut ordered: Vec<&E2eTaskResult> = results.iter().collect();
    ordered.sort_by(|a, b| a.task_id.cmp(&b.task_id));
    for r in ordered {
        let icon = if r.final_green { "🟢" } else { "🔴" };
        let error = r
            .error
            .as_deref()
            .map(|e| {
                let short: String = e.chars().take(80).collect();
                if e.len() > 80 {
                    format!("{}…", short)
                } else {
                    short
                }
            })
            .unwrap_or_default();
        md.push_str(&format!(
            "| {} | {} | {} | {} | {} |\n",
            r.task_id, r.passes_attempted, icon, r.fixes_applied, error,
        ));
    }

    let total = results.len();
    let green = results.iter().filter(|r| r.final_green).count();
    md.push_str(&format!(
        "\n**Summary**: {}/{} task(s) green\n",
        green, total
    ));
    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AgentLoopConfig;
    use crate::queue::QueueStore;
    use crate::state::{STATUS_DONE, Task};
    use crate::test_utils::{env_lock, prepend_path, temp_dir, write_queue_tasks};

    fn done_task(id: &str) -> Task {
        Task {
            id: id.to_string(),
            prompt: "ship it".to_string(),
            repos: vec![".".to_string()],
            status: STATUS_DONE.to_string(),
            primary_agent: None,
            review_agent: None,
            batch_id: None,
            lease_owner: None,
            lease_until: None,
            previous_status: None,
            run_id: Some("run-1".to_string()),
            branches: vec!["agent-loop/run-1-root".to_string()],
            implementer: Some("codex".to_string()),
            reviewer: Some("claude".to_string()),
            baseline_check_green: Some(true),
            final_check_green: Some(true),
            failure: None,
            blocked_reason: None,
            passes: 1,
        }
    }

    fn e2e_config(agent_engines: Vec<String>, check_cmd: &str) -> AgentLoopConfig {
        AgentLoopConfig {
            agent_engines,
            container_engine: "container".to_string(),
            check_cmd: check_cmd.to_string(),
            check_scope: crate::config::CheckScope::EachRepo,
            deepseek_cmd: None,
        }
    }

    fn agent_creates_fixed_file() -> String {
        "sh -c 'touch fixed.txt; printf \"{\\\"type\\\":\\\"item.completed\\\"}\\n\"' --"
            .to_string()
    }

    fn agent_exits_clean_without_fix() -> String {
        "sh -c 'printf \"{\\\"type\\\":\\\"item.completed\\\"}\\n\"' --".to_string()
    }

    fn agent_exits_with_failure() -> String {
        "sh -c 'printf boom; exit 2' --".to_string()
    }

    fn create_existing_worktree(temp: &crate::test_utils::TempDir, run_id: &str) -> PathBuf {
        let wt = temp.join(format!(".agent-loop/runs/{run_id}/root"));
        std::fs::create_dir_all(&wt).unwrap();
        std::fs::write(wt.join(".git"), "gitdir: fake\n").unwrap();
        wt
    }

    fn install_fake_git(temp: &crate::test_utils::TempDir) -> crate::test_utils::EnvVarGuard {
        let bin = temp.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let git = bin.join("git");
        std::fs::write(
            &git,
            r#"#!/bin/sh
set -eu
if [ "$1" = "worktree" ] && [ "$2" = "add" ]; then
  mkdir -p "$3"
  printf "gitdir: fake\n" > "$3/.git"
  printf "%s\n" "$4" > "$3/branch.txt"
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

    // ---- pure helpers ----

    #[test]
    fn build_e2e_fix_prompt_includes_failure_lines_and_constraints() {
        let task = done_task("t1");
        let prompt = build_e2e_fix_prompt(
            &task,
            "cargo test",
            2,
            5,
            &[
                "error[E0425]: not found".to_string(),
                "failures:".to_string(),
            ],
        );

        assert!(prompt.contains("Task ID: t1"));
        assert!(prompt.contains("Pass: 2/5"));
        assert!(prompt.contains("cargo test"));
        assert!(prompt.contains("1. error[E0425]: not found"));
        assert!(prompt.contains("2. failures:"));
        assert!(prompt.contains("shallow issues"));
        assert!(prompt.contains("Do NOT"));
        assert!(!prompt.contains("no recognised failure lines"));
    }

    #[test]
    fn build_e2e_fix_prompt_handles_empty_failure_lines() {
        let task = done_task("t2");
        let prompt = build_e2e_fix_prompt(&task, "make check", 1, 1, &[]);
        assert!(prompt.contains("no recognised failure lines"));
    }

    #[test]
    fn format_summary_produces_complete_markdown_table_and_tally() {
        let results = vec![
            E2eTaskResult {
                task_id: "a".to_string(),
                passes_attempted: 3,
                final_green: true,
                fixes_applied: 2,
                error: None,
            },
            E2eTaskResult {
                task_id: "b".to_string(),
                passes_attempted: 1,
                final_green: false,
                fixes_applied: 0,
                error: Some("no run_id".to_string()),
            },
        ];

        let md = format_e2e_summary_md(&results);

        assert!(md.contains("# E2E Test Results"));
        assert!(md.contains("| a | 3 | 🟢 | 2 |  |"));
        assert!(md.contains("| b | 1 | 🔴 | 0 | no run_id |"));
        assert!(md.contains("**Summary**: 1/2 task(s) green"));
    }

    #[test]
    fn format_summary_truncates_long_errors() {
        let long = "x".repeat(200);
        let results = vec![E2eTaskResult {
            task_id: "c".to_string(),
            passes_attempted: 0,
            final_green: false,
            fixes_applied: 0,
            error: Some(long.clone()),
        }];
        let md = format_e2e_summary_md(&results);
        // Should contain a truncated version ending with …
        assert!(md.contains('…'));
        assert!(!md.contains(&long));
    }

    #[test]
    fn format_summary_empty_list_produces_header_and_zero_tally() {
        let md = format_e2e_summary_md(&[]);
        assert!(md.contains("**Summary**: 0/0 task(s) green"));
    }

    #[test]
    fn format_summary_sorts_rows_by_task_id() {
        let results = vec![
            E2eTaskResult {
                task_id: "b".to_string(),
                passes_attempted: 1,
                final_green: true,
                fixes_applied: 0,
                error: None,
            },
            E2eTaskResult {
                task_id: "a".to_string(),
                passes_attempted: 1,
                final_green: true,
                fixes_applied: 0,
                error: None,
            },
        ];

        let md = format_e2e_summary_md(&results);

        assert!(md.find("| a |").unwrap() < md.find("| b |").unwrap());
    }

    // ---- integration-style (local state, no external processes) ----

    #[test]
    fn e2e_loop_rejects_zero_passes() {
        let temp = temp_dir("agent-loop-e2e-zero-passes");
        let config = AgentLoopConfig::load(temp.path()).unwrap();
        let store = QueueStore::new(temp.path()).unwrap();

        let rt = tokio::runtime::Runtime::new().unwrap();
        let err = rt
            .block_on(run_e2e_loop(&config, &store, 0, 1, temp.path()))
            .unwrap_err();

        assert!(format!("{err:#}").contains("passes must be greater than 0"));
    }

    #[test]
    fn e2e_loop_with_no_done_tasks_writes_empty_summary_and_succeeds() {
        let temp = temp_dir("agent-loop-e2e-empty");
        let config = AgentLoopConfig::load(temp.path()).unwrap();
        let store = QueueStore::new(temp.path()).unwrap();

        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(run_e2e_loop(&config, &store, 3, 2, temp.path()))
            .unwrap();

        let summary = std::fs::read_to_string(temp.join("e2e_test_results.md")).unwrap();
        assert!(summary.contains("0/0 task(s) green"));
    }

    #[tokio::test]
    async fn e2e_loop_stub_returns_success_for_requested_parallelism() {
        // Keep the original stub test — the async signature is preserved.
        let temp = temp_dir("agent-loop-e2e");
        let config = AgentLoopConfig::load(temp.path()).unwrap();
        let store = QueueStore::new(temp.path()).unwrap();

        run_e2e_loop(&config, &store, 3, 2, temp.path())
            .await
            .unwrap();
    }

    #[test]
    fn e2e_loop_with_task_missing_run_id_still_produces_summary() {
        let temp = temp_dir("agent-loop-e2e-missing-runid");
        let mut task = done_task("no-run");
        task.run_id = None;
        write_queue_tasks(temp.path(), &[]).unwrap();
        // Put a done task with no run_id into done.jsonl manually.
        {
            let done_path = temp.join(".agent-loop/queue/done.jsonl");
            let mut line = serde_json::to_string(&task).unwrap();
            line.push('\n');
            std::fs::write(&done_path, line).unwrap();
        }

        let config = AgentLoopConfig::load(temp.path()).unwrap();
        let store = QueueStore::new(temp.path()).unwrap();
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(run_e2e_loop(&config, &store, 1, 1, temp.path()))
            .unwrap_err(); // validation fails

        let summary = std::fs::read_to_string(temp.join("e2e_test_results.md")).unwrap();
        assert!(summary.contains("no-run"));
        assert!(summary.contains("🔴"));
        assert!(summary.contains("no run_id"));
    }

    #[test]
    fn validate_one_task_skips_worktrees_that_already_exist() {
        let temp = temp_dir("agent-loop-e2e-existing-wt");
        let mut task = done_task("existing");
        task.run_id = Some("r-existing".to_string());
        task.repos = vec![".".to_string()];
        task.branches = vec!["agent-loop/r-existing-root".to_string()];

        // Pre-create the worktree directory and a .git file (makes it look
        // like an existing worktree, so ensure_worktrees_exist is a no-op).
        let wt = temp.join(".agent-loop/runs/r-existing/root");
        std::fs::create_dir_all(&wt).unwrap();
        std::fs::write(wt.join(".git"), "gitdir: fake\n").unwrap();

        // Write config so the check command passes trivially.
        std::fs::write(
            temp.join("agent-loop.toml"),
            "agent_engines = [\"true\"]\ncheck_cmd = \"true\"\n",
        )
        .unwrap();

        let config = AgentLoopConfig::load(temp.path()).unwrap();
        let result = validate_one_task(&task, &config, 2, temp.path());

        assert!(result.final_green);
        assert_eq!(result.passes_attempted, 2);
        assert_eq!(result.fixes_applied, 0);
        assert!(result.error.is_none());
    }

    #[test]
    fn validate_one_task_recovers_after_agent_fix_and_counts_only_green_recheck() {
        let temp = temp_dir("agent-loop-e2e-agent-fix");
        let mut task = done_task("agent-fix");
        task.run_id = Some("r-agent-fix".to_string());
        task.branches = vec!["agent-loop/r-agent-fix-root".to_string()];
        let wt = create_existing_worktree(&temp, "r-agent-fix");

        let config = e2e_config(vec![agent_creates_fixed_file()], "test -f fixed.txt");
        let result = validate_one_task(&task, &config, 2, temp.path());

        assert!(result.final_green);
        assert_eq!(result.passes_attempted, 2);
        assert_eq!(result.fixes_applied, 1);
        assert!(wt.join("fixed.txt").exists());
        assert!(
            temp.join(".agent-loop/runs/r-agent-fix/e2e-pass-01-triage.log")
                .exists()
        );
        assert!(
            temp.join(".agent-loop/runs/r-agent-fix/e2e-pass-01-recheck.log")
                .exists()
        );
    }

    #[test]
    fn validate_one_task_does_not_count_clean_agent_exit_as_fix_when_recheck_stays_red() {
        let temp = temp_dir("agent-loop-e2e-agent-noop");
        let mut task = done_task("agent-noop");
        task.run_id = Some("r-agent-noop".to_string());
        task.branches = vec!["agent-loop/r-agent-noop-root".to_string()];
        create_existing_worktree(&temp, "r-agent-noop");

        let config = e2e_config(vec![agent_exits_clean_without_fix()], "false");
        let result = validate_one_task(&task, &config, 3, temp.path());

        assert!(!result.final_green);
        assert_eq!(result.passes_attempted, 1);
        assert_eq!(result.fixes_applied, 0);
        assert!(
            temp.join(".agent-loop/runs/r-agent-noop/e2e-pass-01-triage.log")
                .exists()
        );
    }

    #[test]
    fn invoke_e2e_triage_returns_false_for_failed_agent_and_writes_log() {
        let temp = temp_dir("agent-loop-e2e-agent-fails");
        let task = done_task("agent-fails");
        let config = e2e_config(vec![agent_exits_with_failure()], "false");

        let ran_ok = invoke_e2e_triage(
            &task,
            &config,
            temp.path(),
            &config.check_cmd,
            &["error: still failing".to_string()],
            1,
            1,
            temp.path(),
        );

        assert!(!ran_ok);
        let log = std::fs::read_to_string(temp.join("e2e-pass-01-triage.log")).unwrap();
        assert!(log.contains("boom"));
    }

    #[test]
    fn ensure_worktrees_exist_recreates_missing_worktree_from_default_branch_name() {
        let _env_lock = env_lock();
        let temp = temp_dir("agent-loop-e2e-recreate-worktree");
        let _path_guard = install_fake_git(&temp);
        let mut task = done_task("recreate");
        task.run_id = Some("r-recreate".to_string());
        task.branches.clear();
        let workspace = Workspace::new(temp.path().to_path_buf());
        let (_run_dir, repo_worktrees, _agent_cwd) =
            implement::compute_paths(temp.path(), &task, "r-recreate");

        ensure_worktrees_exist(&workspace, &task, "r-recreate", &repo_worktrees).unwrap();

        let wt = temp.join(".agent-loop/runs/r-recreate/root");
        assert!(wt.join(".git").exists());
        let branch = std::fs::read_to_string(wt.join("branch.txt")).unwrap();
        assert_eq!(branch.trim(), "agent-loop/r-recreate-root");
    }

    #[test]
    fn validate_one_task_stops_early_on_persistent_failure() {
        let temp = temp_dir("agent-loop-e2e-persistent-fail");
        let mut task = done_task("fail-task");
        task.run_id = Some("r-fail".to_string());
        task.repos = vec![".".to_string()];
        task.branches = vec!["agent-loop/r-fail-root".to_string()];

        let wt = temp.join(".agent-loop/runs/r-fail/root");
        std::fs::create_dir_all(&wt).unwrap();
        std::fs::write(wt.join(".git"), "gitdir: fake\n").unwrap();

        // check_cmd always fails; no agents configured so triage is a no-op.
        std::fs::write(
            temp.join("agent-loop.toml"),
            "agent_engines = []\ncheck_cmd = \"false\"\n",
        )
        .unwrap();

        let config = AgentLoopConfig::load(temp.path()).unwrap();
        let result = validate_one_task(&task, &config, 3, temp.path());

        assert!(!result.final_green);
        assert_eq!(result.passes_attempted, 1); // stopped after first failure
        assert_eq!(result.fixes_applied, 0);
    }
}
