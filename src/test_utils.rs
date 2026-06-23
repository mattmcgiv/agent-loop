use crate::state::{STATUS_QUEUED, Task};
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

static NEXT: AtomicU64 = AtomicU64::new(0);
static ENV_LOCK: Mutex<()> = Mutex::new(());

pub(crate) struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn join(&self, path: impl AsRef<Path>) -> PathBuf {
        self.path.join(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

pub(crate) fn temp_dir(prefix: &str) -> TempDir {
    let mut path = std::env::temp_dir();
    path.push(format!(
        "{prefix}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&path).expect("create temp test dir");
    TempDir { path }
}

pub(crate) fn task(id: &str, status: &str) -> Task {
    Task {
        id: id.to_string(),
        prompt: "do it".to_string(),
        repos: vec![".".to_string()],
        status: status.to_string(),
        primary_agent: None,
        review_agent: None,
        batch_id: None,
        lease_owner: None,
        lease_until: None,
        previous_status: None,
        run_id: None,
        branches: Vec::new(),
        implementer: None,
        reviewer: None,
        baseline_check_green: None,
        final_check_green: None,
        failure: None,
        blocked_reason: None,
        passes: 0,
    }
}

pub(crate) fn queued_task(id: &str) -> Task {
    task(id, STATUS_QUEUED)
}

pub(crate) fn write_queue_tasks(workspace_dir: &Path, tasks: &[Task]) -> Result<()> {
    write_queue_file(workspace_dir, "tasks.jsonl", tasks)
}

pub(crate) fn write_done_tasks(workspace_dir: &Path, tasks: &[Task]) -> Result<()> {
    write_queue_file(workspace_dir, "done.jsonl", tasks)
}

fn write_queue_file(workspace_dir: &Path, name: &str, tasks: &[Task]) -> Result<()> {
    let queue_dir = workspace_dir.join(".agent-loop").join("queue");
    std::fs::create_dir_all(&queue_dir)?;
    let mut body = String::new();
    for task in tasks {
        body.push_str(&serde_json::to_string(task)?);
        body.push('\n');
    }
    std::fs::write(queue_dir.join(name), body)?;
    Ok(())
}

pub(crate) struct EnvVarGuard {
    key: &'static str,
    previous: Option<std::ffi::OsString>,
}

impl EnvVarGuard {
    pub(crate) fn set(key: &'static str, value: impl AsRef<std::ffi::OsStr>) -> Self {
        let previous = std::env::var_os(key);
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, previous }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        unsafe {
            if let Some(previous) = &self.previous {
                std::env::set_var(self.key, previous);
            } else {
                std::env::remove_var(self.key);
            }
        }
    }
}

pub(crate) fn prepend_path(path: &Path) -> EnvVarGuard {
    let mut paths = vec![path.to_path_buf()];
    if let Some(existing) = std::env::var_os("PATH") {
        paths.extend(std::env::split_paths(&existing));
    }
    EnvVarGuard::set(
        "PATH",
        std::env::join_paths(paths).expect("join PATH entries"),
    )
}

pub(crate) fn env_lock() -> MutexGuard<'static, ()> {
    // Recover from a poisoned lock: if a prior env-serialized test panicked, the
    // env state is still usable here and we don't want that panic to cascade into
    // spurious failures of unrelated tests that merely share this lock.
    ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
