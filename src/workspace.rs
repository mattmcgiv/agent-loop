use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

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
        let repo_path = self.root.join(repo);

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
        let output = Command::new("git")
            .current_dir(worktree)
            .args(["status", "--porcelain"])
            .output()
            .with_context(|| format!("Failed to run git status in {:?}", worktree))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines() {
            // porcelain lines are "XY <path>"; drop the 2-char status + space.
            let path = line.get(3..).unwrap_or("").trim().trim_matches('"');
            if path.is_empty() || path == "dev/" || path.starts_with("dev/") {
                continue;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Run `check_cmd` in `target_dir`. Returns (is_success, failure_lines,
    /// combined_output) — the output is returned so the caller can persist a
    /// per-stage check log.
    pub fn run_check(
        &self,
        check_cmd: &str,
        target_dir: &Path,
    ) -> Result<(bool, Vec<String>, String)> {
        let output = Command::new("sh")
            .arg("-c")
            .arg(check_cmd)
            .current_dir(target_dir)
            .output()
            .with_context(|| format!("Failed to run check command in {:?}", target_dir))?;

        let is_success = output.status.success();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);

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

        if !is_success && fails.is_empty() {
            fails.push("NONTEST_BUILD_OR_LINT_ERROR".to_string());
        }

        let combined = format!(
            "$ {check_cmd}  (in {target_dir:?}, exit={})\n{stdout}{stderr}",
            output.status.code().unwrap_or(-1)
        );

        Ok((is_success, fails, combined))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
