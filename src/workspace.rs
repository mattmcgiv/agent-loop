use anyhow::{Context, Result};
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tracing::warn;

/// Default wall-clock cap for a single `run_check` invocation. A hung check
/// (e.g. a test that deadlocks) would otherwise wedge the worker forever.
/// Override with `AGENT_LOOP_CHECK_TIMEOUT_SECS`.
const CHECK_TIMEOUT: Duration = Duration::from_secs(30 * 60);

pub struct Workspace {
    pub root: PathBuf,
}

impl Workspace {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    /// Turn an arbitrary repo path (e.g. ".", "services/api") into a single,
    /// git-ref-safe path component. git rejects refs that end in `.`, contain
    /// `..`, etc., so we map anything outside `[A-Za-z0-9_-]` to `-` and never
    /// emit an empty or dot-only component.
    pub fn sanitize_repo(repo: &str) -> String {
        let trimmed = repo.trim().trim_matches('/');
        let base = if trimmed.is_empty() || trimmed == "." {
            "root"
        } else {
            trimmed
        };
        let mut mapped = String::with_capacity(base.len());
        for c in base.chars() {
            let mapped_c = match c {
                'a'..='z' | 'A'..='Z' | '0'..='9' | '_' => c,
                _ => '-',
            };
            // Collapse runs of '-' so "a..b" / "a//b" become "a-b".
            if mapped_c == '-' && mapped.ends_with('-') {
                continue;
            }
            mapped.push(mapped_c);
        }
        let cleaned = mapped.trim_matches(|c| c == '-' || c == '.').to_string();
        if cleaned.is_empty() {
            "root".to_string()
        } else {
            cleaned
        }
    }

    /// Create a worktree for `repo` on a fresh `branch_name` at `worktree_path`.
    /// Fails with a clear message if the repo has no commits yet (an unborn
    /// HEAD has no source branch for `git worktree add -b`).
    pub fn create_worktree(
        &self,
        repo: &str,
        branch_name: &str,
        worktree_path: &Path,
    ) -> Result<()> {
        let repo_path = resolve_repo_within(&self.root, repo)?;

        let head = Command::new("git")
            .current_dir(&repo_path)
            .args(["rev-parse", "--verify", "--quiet", "HEAD"])
            .output()
            .with_context(|| format!("Failed to run git in {:?}", repo_path))?;
        if !head.status.success() {
            anyhow::bail!(
                "repo '{}' has no commits yet — create an initial commit before running the loop",
                repo
            );
        }

        if let Some(parent) = worktree_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create worktree parent dir {:?}", parent))?;
        }

        let output = Command::new("git")
            .current_dir(&repo_path)
            .arg("worktree")
            .arg("add")
            .arg("-b")
            .arg(branch_name)
            .arg(worktree_path)
            .output()
            .with_context(|| format!("Failed to create git worktree in {:?}", repo_path))?;

        if !output.status.success() {
            anyhow::bail!(
                "git worktree add failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }

        Ok(())
    }

    /// Whether the agent actually changed anything in the worktree. A green
    /// gate alone is NOT proof of work: the baseline already compiles/tests
    /// clean, so an agent that does nothing (or one that exits 0 after failing
    /// to start) would otherwise be marked "done". We ignore the `dev/` helper
    /// scripts we write ourselves.
    pub fn has_agent_changes(&self, worktree: &Path) -> Result<bool> {
        // `--untracked-files=all` forces git to list untracked files individually
        // instead of collapsing a wholly-untracked directory to e.g. `dev/`, so the
        // DEV_WRAPPER_FILES filter can distinguish loop-written wrappers from real
        // agent changes that happen to live under dev/.
        let output = Command::new("git")
            .current_dir(worktree)
            .args(["status", "--porcelain", "--untracked-files=all"])
            .output()
            .with_context(|| format!("Failed to run git status in {:?}", worktree))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        Ok(status_has_agent_changes(&stdout))
    }

    /// Run `check_cmd` in `target_dir`. Returns (is_success, failure_lines,
    /// combined_output) — the output is returned so the caller can persist a
    /// per-stage check log.
    pub fn run_check(
        &self,
        check_cmd: &str,
        target_dir: &Path,
    ) -> Result<(bool, Vec<String>, String)> {
        let mut cmd = Command::new("sh");
        cmd.arg("-c")
            .arg(check_cmd)
            .current_dir(target_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        // Put the check in its own session/process group so a timeout can kill
        // the whole tree (the shell plus any children it spawned), not just sh.
        unsafe {
            cmd.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }

        let run = spawn_check(cmd, check_timeout())
            .with_context(|| format!("Failed to run check command in {:?}", target_dir))?;

        if run.timed_out {
            let combined = format!(
                "$ {check_cmd}  (in {target_dir:?}, CHECK_TIMED_OUT after {:?})\n{}{}",
                run.timeout, run.stdout, run.stderr
            );
            return Ok((false, vec!["CHECK_TIMED_OUT".to_string()], combined));
        }

        let is_success = run.code == Some(0);
        let fails = check_failure_lines(&run.stdout, &run.stderr, is_success);

        let combined = format!(
            "$ {check_cmd}  (in {target_dir:?}, exit={})\n{}{}",
            run.code.unwrap_or(-1),
            run.stdout,
            run.stderr
        );

        Ok((is_success, fails, combined))
    }
}

/// Confine a task-supplied `repo` path to `root` before any git operation:
/// rejects absolute paths and any `..` component, canonicalizes, asserts the
/// result is inside `root`, and verifies it is a git work tree. Shared so that
/// e2e/merge can validate their `task.repos`-derived paths the same way.
pub fn resolve_repo_within(root: &Path, repo: &str) -> Result<PathBuf> {
    let rel = Path::new(repo);
    if rel.is_absolute() {
        anyhow::bail!("repo path '{repo}' must be relative to the workspace root");
    }
    if rel.components().any(|c| matches!(c, Component::ParentDir)) {
        anyhow::bail!("repo path '{repo}' must not contain '..'");
    }

    let joined = root.join(rel);
    let canonical = joined
        .canonicalize()
        .with_context(|| format!("repo path '{repo}' does not resolve under {root:?}"))?;
    let canonical_root = root
        .canonicalize()
        .with_context(|| format!("workspace root {root:?} does not exist"))?;
    if !canonical.starts_with(&canonical_root) {
        anyhow::bail!(
            "repo path '{repo}' escapes the workspace root ({canonical:?} not under {canonical_root:?})"
        );
    }

    let inside = Command::new("git")
        .current_dir(&canonical)
        .args(["rev-parse", "--is-inside-work-tree"])
        .output()
        .with_context(|| format!("Failed to run git in {:?}", canonical))?;
    if !inside.status.success() {
        anyhow::bail!("repo path '{repo}' is not inside a git work tree");
    }

    Ok(canonical)
}

/// Best-effort teardown of an intermediate worktree: remove the worktree, delete
/// its branch (when given), and prune. Individual git failures are logged but do
/// not abort — cleanup must stay resilient. NOTE: only orphaned/superseded and
/// merge/e2e INTERMEDIATE worktrees should be passed here; a successful IMPLEMENT
/// worktree is the user's reviewable deliverable and must not be removed.
// Consumers (implement/e2e/merge) wire this per their own semantics in a
// follow-up; allow it to be unused for now so the `-D warnings` gate stays green.
#[allow(dead_code)]
pub fn remove_worktree(repo_path: &Path, worktree: &Path, branch: Option<&str>) -> Result<()> {
    let worktree_arg = worktree.to_string_lossy();
    let remove = Command::new("git")
        .current_dir(repo_path)
        .args(["worktree", "remove", "--force", worktree_arg.as_ref()])
        .output();
    match remove {
        Ok(out) if !out.status.success() => warn!(
            "git worktree remove {:?} failed: {}",
            worktree,
            String::from_utf8_lossy(&out.stderr).trim()
        ),
        Err(e) => warn!("git worktree remove {:?} failed: {e}", worktree),
        _ => {}
    }

    if let Some(branch) = branch {
        let del = Command::new("git")
            .current_dir(repo_path)
            .args(["branch", "-D", branch])
            .output();
        match del {
            Ok(out) if !out.status.success() => warn!(
                "git branch -D {branch} failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ),
            Err(e) => warn!("git branch -D {branch} failed: {e}"),
            _ => {}
        }
    }

    let prune = Command::new("git")
        .current_dir(repo_path)
        .args(["worktree", "prune"])
        .output();
    match prune {
        Ok(out) if !out.status.success() => warn!(
            "git worktree prune failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ),
        Err(e) => warn!("git worktree prune failed: {e}"),
        _ => {}
    }

    Ok(())
}

/// Resolved wall-clock cap for a check, honoring `AGENT_LOOP_CHECK_TIMEOUT_SECS`.
fn check_timeout() -> Duration {
    std::env::var("AGENT_LOOP_CHECK_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(Duration::from_secs)
        .unwrap_or(CHECK_TIMEOUT)
}

/// Captured output of a check command, including whether it was killed for
/// exceeding its timeout.
struct CheckRun {
    stdout: String,
    stderr: String,
    code: Option<i32>,
    timed_out: bool,
    timeout: Duration,
}

/// Spawn `cmd`, drain its pipes, and wait — killing the whole process group if
/// `timeout` elapses (SIGTERM, then SIGKILL after a 5s grace). The child must
/// already have been placed in its own process group via `setsid`.
fn spawn_check(mut cmd: Command, timeout: Duration) -> Result<CheckRun> {
    let mut child = cmd.spawn()?;
    let pid = child.id() as i32;

    let mut stdout = child.stdout.take().expect("piped stdout");
    let mut stderr = child.stderr.take().expect("piped stderr");
    let out_handle = std::thread::spawn(move || {
        use std::io::Read;
        let mut buf = Vec::new();
        let _ = stdout.read_to_end(&mut buf);
        buf
    });
    let err_handle = std::thread::spawn(move || {
        use std::io::Read;
        let mut buf = Vec::new();
        let _ = stderr.read_to_end(&mut buf);
        buf
    });

    let start = Instant::now();
    let mut timed_out = false;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if start.elapsed() >= timeout {
            // SIGTERM the group, grace, then SIGKILL.
            unsafe { libc::kill(-pid, libc::SIGTERM) };
            let grace = Instant::now();
            while grace.elapsed() < Duration::from_secs(5) {
                if child.try_wait()?.is_some() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            if child.try_wait()?.is_none() {
                unsafe { libc::kill(-pid, libc::SIGKILL) };
            }
            timed_out = true;
            break child.wait()?;
        }
        std::thread::sleep(Duration::from_millis(100));
    };

    let out = out_handle.join().unwrap_or_default();
    let err = err_handle.join().unwrap_or_default();

    Ok(CheckRun {
        stdout: String::from_utf8_lossy(&out).into_owned(),
        stderr: String::from_utf8_lossy(&err).into_owned(),
        code: status.code(),
        timed_out,
        timeout,
    })
}

/// The wrapper scripts the loop itself writes into each worktree; an agent that
/// only "changed" these has done no real work. We ignore exactly these files
/// rather than the whole `dev/` tree, so an agent whose real change set lives
/// under `dev/` is not falsely treated as a no-op.
const DEV_WRAPPER_FILES: &[&str] = &["dev/check.sh", "dev/up.sh", "dev/sh.sh"];

fn status_has_agent_changes(stdout: &str) -> bool {
    stdout.lines().any(|line| {
        // porcelain lines are "XY <path>"; drop the 2-char status + space.
        let path = line.get(3..).unwrap_or("").trim().trim_matches('"');
        !(path.is_empty() || DEV_WRAPPER_FILES.contains(&path))
    })
}

fn check_failure_lines(stdout: &str, stderr: &str, is_success: bool) -> Vec<String> {
    // A passing check has no failures: scanning a green run for "fail"/"error:"
    // markers wrongly matches benign lines (e.g. "test result: ok. N passed; 0
    // failed"), polluting merge/e2e failure signatures with phantom regressions.
    if is_success {
        return Vec::new();
    }

    let mut fails = Vec::new();
    // Catch the common failure markers across cargo test, rustc, and clippy.
    for line in stdout.lines().chain(stderr.lines()) {
        let lower = line.to_ascii_lowercase();
        if lower.contains("fail")
            || lower.contains("error[")
            || lower.contains("error:")
            || lower.starts_with("error")
        {
            fails.push(line.trim().to_string());
        }
    }

    // Reached only on a failing check; if nothing matched, leave a sentinel so
    // downstream signatures still record that the gate failed.
    if fails.is_empty() {
        fails.push("NONTEST_BUILD_OR_LINT_ERROR".to_string());
    }
    fails
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::temp_dir;

    fn git_init(path: &Path) {
        let output = Command::new("git")
            .arg("init")
            .current_dir(path)
            .output()
            .expect("run git init");
        assert!(
            output.status.success(),
            "git init failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn sanitize_produces_valid_ref_components() {
        // "." must not produce a trailing-dot ref (git rejects it).
        assert_eq!(Workspace::sanitize_repo("."), "root");
        assert_eq!(Workspace::sanitize_repo(""), "root");
        assert_eq!(Workspace::sanitize_repo("services/api"), "services-api");
        assert_eq!(Workspace::sanitize_repo("./foo/"), "foo");
        assert_eq!(Workspace::sanitize_repo("a..b"), "a-b");
        // No result should be empty or contain a path separator / leading-trailing dot.
        for input in ["..", "///", "...", "-", "a/b/c", "x."] {
            let s = Workspace::sanitize_repo(input);
            assert!(!s.is_empty(), "empty for {input:?}");
            assert!(!s.contains('/'), "slash for {input:?}");
            assert!(
                !s.starts_with('.') && !s.ends_with('.'),
                "dot edge for {input:?}"
            );
        }
    }

    #[test]
    fn status_change_detection_ignores_dev_helpers_only() {
        assert!(!status_has_agent_changes(""));
        assert!(!status_has_agent_changes(
            "?? dev/check.sh\n M dev/up.sh\n?? dev/sh.sh\n"
        ));
        assert!(status_has_agent_changes("?? src/lib.rs\n"));
        assert!(status_has_agent_changes(" M \"src/main.rs\"\n"));
        assert!(status_has_agent_changes("?? devtools/readme.md\n"));
        // A real change that merely lives under dev/ is NOT a wrapper file and
        // must count as agent work (no longer falsely ignored).
        assert!(status_has_agent_changes("?? dev/feature.rs\n"));
        assert!(status_has_agent_changes(
            "?? dev/check.sh\n?? dev/data.json\n"
        ));
    }

    #[test]
    fn failure_line_extraction_catches_common_markers() {
        let fails = check_failure_lines(
            "running\nfailures:\n",
            "error[E0425]: missing\nwarning\n",
            false,
        );
        assert_eq!(fails, vec!["failures:", "error[E0425]: missing"]);

        assert_eq!(
            check_failure_lines("all good", "", true),
            Vec::<String>::new()
        );
        assert_eq!(
            check_failure_lines("no useful marker", "", false),
            vec!["NONTEST_BUILD_OR_LINT_ERROR"]
        );
    }

    #[test]
    fn green_run_with_zero_failed_marker_has_no_fails() {
        // A passing check whose output mentions "failed"/"error" must not be
        // mined for failure lines — that produced phantom merge/e2e regressions.
        let fails = check_failure_lines(
            "test result: ok. 12 passed; 0 failed; 0 ignored\n",
            "error: none\n",
            true,
        );
        assert_eq!(fails, Vec::<String>::new());
    }

    #[test]
    fn run_check_reports_success_and_failure_context() {
        let temp = temp_dir("agent-loop-workspace-check");
        let workspace = Workspace::new(temp.path().to_path_buf());

        let (green, fails, output) = workspace.run_check("printf ok", temp.path()).unwrap();
        assert!(green);
        assert!(fails.is_empty());
        assert!(output.contains("$ printf ok"));
        assert!(output.contains("exit=0"));

        let (green, fails, output) = workspace
            .run_check("printf 'error: nope\\n' >&2; exit 2", temp.path())
            .unwrap();
        assert!(!green);
        assert_eq!(fails, vec!["error: nope"]);
        assert!(output.contains("exit=2"));
    }

    #[test]
    fn has_agent_changes_ignores_dev_directory() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-workspace-status");
        git_init(temp.path());
        let workspace = Workspace::new(temp.path().to_path_buf());

        std::fs::create_dir_all(temp.join("dev")).unwrap();
        std::fs::write(temp.join("dev/check.sh"), "true\n").unwrap();
        assert!(!workspace.has_agent_changes(temp.path()).unwrap());

        std::fs::create_dir_all(temp.join("src")).unwrap();
        std::fs::write(temp.join("src/main.rs"), "fn main() {}\n").unwrap();
        assert!(workspace.has_agent_changes(temp.path()).unwrap());
    }

    #[test]
    fn create_worktree_reports_unborn_head() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-workspace-worktree");
        let repo = temp.join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        git_init(&repo);
        let workspace = Workspace::new(temp.path().to_path_buf());

        let err = workspace
            .create_worktree("repo", "agent-loop/test", &temp.join("wt"))
            .unwrap_err();

        assert!(err.to_string().contains("has no commits yet"));
    }

    #[test]
    fn run_check_kills_hanging_command_on_timeout() {
        let _env_lock = crate::test_utils::env_lock();
        let _guard = crate::test_utils::EnvVarGuard::set("AGENT_LOOP_CHECK_TIMEOUT_SECS", "1");
        let temp = temp_dir("agent-loop-workspace-timeout");
        let workspace = Workspace::new(temp.path().to_path_buf());

        let start = Instant::now();
        let (green, fails, output) = workspace
            .run_check("sleep 120", temp.path())
            .expect("run_check returns");
        assert!(!green, "a timed-out check must not be a success");
        assert_eq!(fails, vec!["CHECK_TIMED_OUT".to_string()]);
        assert!(output.contains("CHECK_TIMED_OUT"));
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "check killed promptly, took {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn resolve_repo_within_rejects_traversal_and_absolute() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-workspace-confine");
        git_init(temp.path());

        let escape = resolve_repo_within(temp.path(), "../escape").unwrap_err();
        assert!(
            escape.to_string().contains("..") || escape.to_string().contains("escape"),
            "got: {escape}"
        );

        let abs = resolve_repo_within(temp.path(), "/etc").unwrap_err();
        assert!(abs.to_string().contains("relative"), "got: {abs}");
    }

    #[test]
    fn resolve_repo_within_accepts_in_root_git_repo() {
        let _env_lock = crate::test_utils::env_lock();
        let temp = temp_dir("agent-loop-workspace-confine-ok");
        let repo = temp.join("svc");
        std::fs::create_dir_all(&repo).unwrap();
        git_init(&repo);

        let resolved = resolve_repo_within(temp.path(), "svc").expect("in-root git repo resolves");
        assert!(resolved.ends_with("svc"));
        assert!(resolved.starts_with(temp.path().canonicalize().unwrap()));

        // A directory that exists but is not a git work tree is rejected.
        let plain = temp.join("plain");
        std::fs::create_dir_all(&plain).unwrap();
        let err = resolve_repo_within(temp.path(), "plain").unwrap_err();
        assert!(err.to_string().contains("work tree"), "got: {err}");
    }
}
