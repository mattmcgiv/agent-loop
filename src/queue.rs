use crate::state::{
    STATUS_BLOCKED, STATUS_FAILED, STATUS_FIXING, STATUS_IMPLEMENTING, STATUS_NEEDS_FIX,
    STATUS_NEEDS_REVIEW, STATUS_QUEUED, STATUS_REVIEWING, Task, is_in_progress, is_open,
};
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use tracing::warn;

pub fn now_epoch() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Advisory cross-process lock via flock(2). Held for the duration of a queue
/// critical section and released on drop. Works across separate `agent-loop`
/// processes and across threads in one process.
struct FlockGuard {
    file: fs::File,
}

impl FlockGuard {
    fn acquire(path: &Path) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)
            .with_context(|| format!("Failed to open lock file {:?}", path))?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error()).context("flock LOCK_EX failed");
        }
        Ok(Self { file })
    }
}

impl Drop for FlockGuard {
    fn drop(&mut self) {
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

/// Process-global cooperative-shutdown flag, set by a signal handler
/// (SIGINT/SIGTERM) so every loop in this process exits between stages,
/// releasing leases cleanly instead of being killed mid-stage.
static SHUTDOWN_REQUESTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Request cooperative shutdown of every loop in this process. Only stores to an
/// atomic, so it is safe to call from a signal-driven context.
pub fn request_shutdown() {
    SHUTDOWN_REQUESTED.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Whether cooperative shutdown has been requested in this process.
pub fn shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(std::sync::atomic::Ordering::SeqCst)
}

/// Persistent, lock-guarded task queue backing the scheduler.
#[derive(Clone)]
pub struct QueueStore {
    lock_path: PathBuf,
    tasks_path: PathBuf,
    done_path: PathBuf,
    scheduler_path: PathBuf,
    stop_path: PathBuf,
}

impl QueueStore {
    pub fn new(workspace_dir: &Path) -> Result<Self> {
        let loop_dir = workspace_dir.join(".agent-loop");
        let queue_dir = loop_dir.join("queue");
        fs::create_dir_all(&queue_dir)
            .with_context(|| format!("Failed to create queue dir at {:?}", queue_dir))?;
        Ok(Self {
            lock_path: queue_dir.join(".lock"),
            tasks_path: queue_dir.join("tasks.jsonl"),
            done_path: queue_dir.join("done.jsonl"),
            scheduler_path: queue_dir.join("scheduler.json"),
            stop_path: loop_dir.join("STOP"),
        })
    }

    pub fn stop_requested(&self) -> bool {
        shutdown_requested() || self.stop_path.exists()
    }

    // ---- unlocked primitives (caller must hold the flock) ----

    fn read_jsonl(path: &Path) -> Result<Vec<Task>> {
        if !path.exists() {
            return Ok(Vec::new());
        }
        let contents =
            fs::read_to_string(path).with_context(|| format!("Failed to read {:?}", path))?;
        let mut rows = Vec::new();
        for line in contents.lines() {
            if line.trim().is_empty() {
                continue;
            }
            // Skip-and-warn on malformed rows so one bad line can't wedge every
            // locked queue operation; keep the well-formed rows flowing.
            let task: Task = match serde_json::from_str(line) {
                Ok(task) => task,
                Err(e) => {
                    warn!("skipping malformed task line in {:?}: {e}: {}", path, line);
                    continue;
                }
            };
            if task.id.is_empty() {
                warn!("skipping task line with empty id in {:?}: {}", path, line);
                continue;
            }
            rows.push(task);
        }
        Ok(rows)
    }

    fn write_tasks_unlocked(&self, tasks: &[Task]) -> Result<()> {
        let mut body = String::new();
        for task in tasks {
            body.push_str(&serde_json::to_string(task)?);
            body.push('\n');
        }
        write_atomic(&self.tasks_path, body.as_bytes())
    }

    fn append_done_unlocked(&self, task: &Task) -> Result<()> {
        let mut line = serde_json::to_string(task)?;
        line.push('\n');
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.done_path)
            .with_context(|| format!("Failed to open {:?}", self.done_path))?;
        f.write_all(line.as_bytes())?;
        // Durably persist the appended row before the caller drops the lock or
        // mutates tasks.jsonl, so a crash can't lose a completed task.
        f.flush()?;
        f.sync_all()
            .with_context(|| format!("Failed to fsync {:?}", self.done_path))?;
        Ok(())
    }

    fn read_scheduler_unlocked(&self) -> HashMap<String, String> {
        fs::read_to_string(&self.scheduler_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    fn write_scheduler_unlocked(&self, state: &HashMap<String, String>) -> Result<()> {
        write_atomic(
            &self.scheduler_path,
            serde_json::to_string_pretty(state)?.as_bytes(),
        )
    }

    // ---- locked public API ----

    pub fn load_tasks(&self) -> Result<Vec<Task>> {
        let _g = FlockGuard::acquire(&self.lock_path)?;
        Self::read_jsonl(&self.tasks_path)
    }

    pub fn load_done(&self) -> Result<Vec<Task>> {
        let _g = FlockGuard::acquire(&self.lock_path)?;
        Self::read_jsonl(&self.done_path)
    }

    /// Assign up to `max_total` queued tasks to balanced primary engines and tag
    /// them with `batch_id`. Returns the selected tasks.
    pub fn assign_batch(
        &self,
        engines: &[String],
        max_total: usize,
        batch_id: &str,
    ) -> Result<Vec<Task>> {
        let _g = FlockGuard::acquire(&self.lock_path)?;
        let mut tasks = Self::read_jsonl(&self.tasks_path)?;
        let now = now_epoch();
        let mut changed = reset_stale_leases(&mut tasks, now);
        let done = Self::read_jsonl(&self.done_path)?;
        let mut sched = self.read_scheduler_unlocked();
        let mut counts = primary_counts(&tasks, &done, engines);
        let mut last = sched.get("last_primary").cloned();
        let mut selected = Vec::new();

        for task in tasks.iter_mut() {
            if selected.len() >= max_total {
                break;
            }
            if task.status != STATUS_QUEUED {
                continue;
            }
            if let Some(existing) = &task.batch_id
                && existing != batch_id
            {
                continue;
            }
            let already = task
                .primary_agent
                .as_deref()
                .map(|p| engines.iter().any(|e| e == p))
                .unwrap_or(false);
            if !already {
                let primary = choose_balanced_agent(engines, &counts, last.as_deref());
                task.review_agent = Some(review_agent_for(engines, &primary));
                *counts.entry(primary.clone()).or_insert(0) += 1;
                last = Some(primary.clone());
                task.primary_agent = Some(primary);
            } else if task.review_agent.is_none() {
                // Pre-tagged primary but no reviewer would wedge the batch once
                // the task reaches needs_review (no eligible review agent). Pick
                // a reviewer for the existing primary.
                if let Some(primary) = task.primary_agent.clone() {
                    task.review_agent = Some(review_agent_for(engines, &primary));
                }
            }
            task.batch_id = Some(batch_id.to_string());
            selected.push(task.clone());
        }

        if !selected.is_empty() {
            changed = true;
        }
        if changed {
            self.write_tasks_unlocked(&tasks)?;
            if let Some(l) = last {
                sched.insert("last_primary".to_string(), l);
                self.write_scheduler_unlocked(&sched)?;
            }
        }
        Ok(selected)
    }

    /// Claim the highest-priority ready stage eligible for `engine`, transition
    /// it to its in-progress status under a fresh lease, and return it.
    pub fn claim_next_stage(
        &self,
        engine: &str,
        batch_id: Option<&str>,
        lease_seconds: u64,
        worker_label: &str,
    ) -> Result<Option<Task>> {
        let _g = FlockGuard::acquire(&self.lock_path)?;
        let mut tasks = Self::read_jsonl(&self.tasks_path)?;
        let now = now_epoch();
        let mut changed = reset_stale_leases(&mut tasks, now);

        let mut claimed = None;
        'outer: for status in [STATUS_NEEDS_FIX, STATUS_NEEDS_REVIEW, STATUS_QUEUED] {
            for task in tasks.iter_mut() {
                if let Some(b) = batch_id
                    && task.batch_id.as_deref() != Some(b)
                {
                    continue;
                }
                if !eligible_for_agent(task, engine, status) {
                    continue;
                }
                let next = match stage_for_status(status) {
                    Some(n) => n,
                    None => continue,
                };
                task.previous_status = Some(task.status.clone());
                task.status = next.to_string();
                task.lease_owner = Some(worker_label.to_string());
                task.lease_until = Some(now + lease_seconds);
                claimed = Some(task.clone());
                changed = true;
                break 'outer;
            }
        }

        if changed {
            self.write_tasks_unlocked(&tasks)?;
        }
        Ok(claimed)
    }

    /// Apply `f` to the task with `id` and persist. Returns `true` when a task
    /// with `id` was found and updated, `false` when no such task exists.
    pub fn update_task<F: FnOnce(&mut Task)>(&self, id: &str, f: F) -> Result<bool> {
        let _g = FlockGuard::acquire(&self.lock_path)?;
        let mut tasks = Self::read_jsonl(&self.tasks_path)?;
        if let Some(task) = tasks.iter_mut().find(|t| t.id == id) {
            f(task);
            self.write_tasks_unlocked(&tasks)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Move a task out of the queue into done.jsonl with a terminal status.
    /// Returns `true` when the task was found and moved.
    pub fn complete_done<F: FnOnce(&mut Task)>(
        &self,
        id: &str,
        status: &str,
        f: F,
    ) -> Result<bool> {
        let _g = FlockGuard::acquire(&self.lock_path)?;
        let tasks = Self::read_jsonl(&self.tasks_path)?;
        let mut remaining = Vec::with_capacity(tasks.len());
        let mut completed = None;
        let mut f = Some(f);
        for mut task in tasks {
            if task.id == id {
                if let Some(f) = f.take() {
                    f(&mut task);
                }
                task.status = status.to_string();
                task.lease_owner = None;
                task.lease_until = None;
                task.previous_status = None;
                completed = Some(task);
            } else {
                remaining.push(task);
            }
        }
        let Some(task) = completed else {
            return Ok(false);
        };
        // Durably append to done.jsonl FIRST; only after it is fsynced do we drop
        // the task from tasks.jsonl. A crash in between leaves the task in both
        // files (recoverable) rather than losing it entirely.
        self.append_done_unlocked(&task)?;
        self.write_tasks_unlocked(&remaining)?;
        Ok(true)
    }

    pub fn fail_task(&self, id: &str, reason: &str) -> Result<bool> {
        let reason = truncate(reason, 4000);
        self.update_task(id, |t| {
            t.status = STATUS_FAILED.to_string();
            t.failure = Some(reason);
            t.lease_owner = None;
            t.lease_until = None;
            t.previous_status = None;
        })
    }

    pub fn block_task(&self, id: &str, reason: &str) -> Result<bool> {
        let reason = truncate(reason, 4000);
        self.update_task(id, |t| {
            t.status = STATUS_BLOCKED.to_string();
            t.blocked_reason = Some(reason);
            t.lease_owner = None;
            t.lease_until = None;
            t.previous_status = None;
        })
    }

    /// Whether `batch_id` still has any open (queued/in-progress) work. Also
    /// recovers stale leases as a side effect.
    pub fn batch_has_open_work(&self, batch_id: Option<&str>) -> Result<bool> {
        let _g = FlockGuard::acquire(&self.lock_path)?;
        let mut tasks = Self::read_jsonl(&self.tasks_path)?;
        if reset_stale_leases(&mut tasks, now_epoch()) {
            self.write_tasks_unlocked(&tasks)?;
        }
        Ok(tasks.iter().any(|t| {
            batch_id
                .map(|b| t.batch_id.as_deref() == Some(b))
                .unwrap_or(true)
                && is_open(&t.status)
        }))
    }
}

/// Durably replace `path` with `bytes`: write a sibling temp file, fsync it,
/// atomically rename over `path`, then fsync the parent directory so the rename
/// itself survives a crash.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let mut f =
            fs::File::create(&tmp).with_context(|| format!("Failed to create {:?}", tmp))?;
        f.write_all(bytes)
            .with_context(|| format!("Failed to write {:?}", tmp))?;
        f.flush()?;
        f.sync_all()
            .with_context(|| format!("Failed to fsync {:?}", tmp))?;
    }
    fs::rename(&tmp, path).with_context(|| format!("Failed to replace {:?}", path))?;
    if let Some(parent) = path.parent() {
        // Best-effort: fsync the directory so the rename is durable. Not all
        // platforms allow opening a dir for this; ignore those errors.
        if let Ok(dir) = fs::File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(())
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    // Keep the trailing `max` bytes, but snap the start forward to a char
    // boundary so we never slice through a multibyte UTF-8 sequence.
    let mut start = s.len() - max;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    s[start..].to_string()
}

// ---- pure scheduler logic (unit tested) ----

/// Revert any in-progress task whose lease has expired back to its prior status.
/// Returns whether anything changed.
pub fn reset_stale_leases(tasks: &mut [Task], now: u64) -> bool {
    let mut changed = false;
    for task in tasks.iter_mut() {
        if !is_in_progress(&task.status) {
            continue;
        }
        if let Some(until) = task.lease_until
            && until > now
        {
            continue;
        }
        let fallback = match task.status.as_str() {
            STATUS_IMPLEMENTING => STATUS_QUEUED,
            STATUS_REVIEWING => STATUS_NEEDS_REVIEW,
            STATUS_FIXING => STATUS_NEEDS_FIX,
            _ => STATUS_QUEUED,
        };
        task.status = task
            .previous_status
            .take()
            .unwrap_or_else(|| fallback.to_string());
        task.lease_owner = None;
        task.lease_until = None;
        changed = true;
    }
    changed
}

pub fn eligible_for_agent(task: &Task, engine: &str, status: &str) -> bool {
    if task.status != status {
        return false;
    }
    match status {
        STATUS_QUEUED | STATUS_NEEDS_FIX => task.primary_agent.as_deref() == Some(engine),
        STATUS_NEEDS_REVIEW => task.review_agent.as_deref() == Some(engine),
        _ => false,
    }
}

pub fn stage_for_status(status: &str) -> Option<&'static str> {
    match status {
        STATUS_QUEUED => Some(STATUS_IMPLEMENTING),
        STATUS_NEEDS_REVIEW => Some(STATUS_REVIEWING),
        STATUS_NEEDS_FIX => Some(STATUS_FIXING),
        _ => None,
    }
}

/// Pick the least-loaded engine; on a tie prefer one that isn't `last`.
pub fn choose_balanced_agent(
    engines: &[String],
    counts: &HashMap<String, usize>,
    last: Option<&str>,
) -> String {
    let min = engines
        .iter()
        .map(|e| counts.get(e).copied().unwrap_or(0))
        .min()
        .unwrap_or(0);
    let candidates: Vec<&String> = engines
        .iter()
        .filter(|e| counts.get(*e).copied().unwrap_or(0) == min)
        .collect();
    if let Some(first) = candidates.first() {
        if candidates.len() == 1 {
            return (*first).clone();
        }
        for c in &candidates {
            if Some(c.as_str()) != last {
                return (*c).clone();
            }
        }
        return (*first).clone();
    }
    engines.first().cloned().unwrap_or_default()
}

/// The reviewer for a primary is the next engine in the list (rotation); with a
/// single engine it self-reviews.
pub fn review_agent_for(engines: &[String], primary: &str) -> String {
    if engines.len() <= 1 {
        return primary.to_string();
    }
    let idx = engines.iter().position(|e| e == primary).unwrap_or(0);
    engines[(idx + 1) % engines.len()].clone()
}

pub fn primary_counts(tasks: &[Task], done: &[Task], engines: &[String]) -> HashMap<String, usize> {
    let mut counts: HashMap<String, usize> = engines.iter().map(|e| (e.clone(), 0)).collect();
    for row in tasks.iter().chain(done.iter()) {
        if let Some(p) = &row.primary_agent {
            *counts.entry(p.clone()).or_insert(0) += 1;
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn task(id: &str, status: &str) -> Task {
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

    fn temp_store() -> QueueStore {
        let mut dir = std::env::temp_dir();
        dir.push(format!(
            "agent-loop-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        QueueStore::new(&dir).unwrap()
    }

    #[test]
    fn stale_lease_is_recovered_fresh_lease_kept() {
        let now = 1_000_000u64;
        let mut t_stale = task("a", STATUS_IMPLEMENTING);
        t_stale.lease_until = Some(now - 1);
        t_stale.previous_status = Some(STATUS_QUEUED.to_string());
        let mut t_fresh = task("b", STATUS_REVIEWING);
        t_fresh.lease_until = Some(now + 100);
        let mut tasks = vec![t_stale, t_fresh];

        let changed = reset_stale_leases(&mut tasks, now);
        assert!(changed);
        assert_eq!(tasks[0].status, STATUS_QUEUED); // recovered to previous_status
        assert!(tasks[0].lease_owner.is_none());
        assert_eq!(tasks[1].status, STATUS_REVIEWING); // fresh lease untouched
    }

    #[test]
    fn balanced_agent_picks_least_loaded_then_alternates() {
        let engines = vec!["codex".to_string(), "claude".to_string()];
        let mut counts = HashMap::new();
        counts.insert("codex".to_string(), 2);
        counts.insert("claude".to_string(), 0);
        assert_eq!(choose_balanced_agent(&engines, &counts, None), "claude");

        // tie -> avoid last
        let counts0: HashMap<String, usize> = HashMap::new();
        assert_eq!(
            choose_balanced_agent(&engines, &counts0, Some("codex")),
            "claude"
        );
    }

    #[test]
    fn review_agent_is_the_other_engine() {
        let two = vec!["codex".to_string(), "claude".to_string()];
        assert_eq!(review_agent_for(&two, "codex"), "claude");
        assert_eq!(review_agent_for(&two, "claude"), "codex");
        let one = vec!["codex".to_string()];
        assert_eq!(review_agent_for(&one, "codex"), "codex");
    }

    #[test]
    fn eligibility_matches_stage_owner() {
        let mut t = task("a", STATUS_NEEDS_REVIEW);
        t.primary_agent = Some("codex".to_string());
        t.review_agent = Some("claude".to_string());
        // review stage belongs to the review agent
        assert!(eligible_for_agent(&t, "claude", STATUS_NEEDS_REVIEW));
        assert!(!eligible_for_agent(&t, "codex", STATUS_NEEDS_REVIEW));
        // implement/fix belong to the primary
        t.status = STATUS_NEEDS_FIX.to_string();
        assert!(eligible_for_agent(&t, "codex", STATUS_NEEDS_FIX));
        assert!(!eligible_for_agent(&t, "claude", STATUS_NEEDS_FIX));
    }

    #[test]
    fn store_assigns_claims_and_completes() {
        let store = temp_store();
        let engines = vec!["codex".to_string(), "claude".to_string()];
        store
            .write_tasks_with_lock(&[task("t1", STATUS_QUEUED), task("t2", STATUS_QUEUED)])
            .unwrap();

        let selected = store.assign_batch(&engines, 5, "b1").unwrap();
        assert_eq!(selected.len(), 2);
        // balanced: one codex primary, one claude primary
        let primaries: Vec<String> = selected
            .iter()
            .map(|t| t.primary_agent.clone().unwrap())
            .collect();
        assert!(primaries.contains(&"codex".to_string()));
        assert!(primaries.contains(&"claude".to_string()));

        // claim implement for whichever task has codex as primary
        let claimed = store
            .claim_next_stage("codex", Some("b1"), 3600, "codex#0")
            .unwrap()
            .expect("a queued task for codex");
        assert_eq!(claimed.status, STATUS_IMPLEMENTING);
        assert_eq!(claimed.primary_agent.as_deref(), Some("codex"));

        // advance it through review/fix to done
        let id = claimed.id.clone();
        store
            .update_task(&id, |t| t.status = STATUS_NEEDS_REVIEW.to_string())
            .unwrap();
        store
            .complete_done(&id, STATUS_DONE_CONST, |t| t.final_check_green = Some(true))
            .unwrap();

        let done = store.load_done().unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].id, id);
        let tasks = store.load_tasks().unwrap();
        assert!(tasks.iter().all(|t| t.id != id)); // moved out of the queue
    }

    #[test]
    fn truncate_snaps_to_char_boundary_without_panicking() {
        // "€" is 3 bytes in UTF-8; a naive `s[s.len()-max..]` would slice
        // through a multibyte sequence and panic.
        let s = "€".repeat(10);
        let out = truncate(&s, 4);
        assert!(out.len() <= 4);
        assert!(out.chars().all(|c| c == '€')); // never a broken char
        // Short inputs pass through untouched.
        assert_eq!(truncate("hi", 4000), "hi");
    }

    #[test]
    fn update_task_reports_whether_found() {
        let store = temp_store();
        store
            .write_tasks_with_lock(&[task("t1", STATUS_QUEUED)])
            .unwrap();
        assert!(store.update_task("t1", |t| t.passes = 1).unwrap());
        assert!(!store.update_task("missing", |t| t.passes = 9).unwrap());
    }

    #[test]
    fn complete_done_reports_whether_found_and_persists_done_first() {
        let store = temp_store();
        store
            .write_tasks_with_lock(&[task("t1", STATUS_QUEUED)])
            .unwrap();
        // Absent id -> false, nothing moved.
        assert!(
            !store
                .complete_done("missing", STATUS_DONE_CONST, |_| {})
                .unwrap()
        );
        assert!(store.load_done().unwrap().is_empty());
        // Present id -> true, row appears in done and leaves tasks.
        assert!(
            store
                .complete_done("t1", STATUS_DONE_CONST, |_| {})
                .unwrap()
        );
        let done = store.load_done().unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].id, "t1");
        assert!(store.load_tasks().unwrap().iter().all(|t| t.id != "t1"));
    }

    #[test]
    fn read_jsonl_skips_malformed_lines() {
        let store = temp_store();
        let good = serde_json::to_string(&task("t1", STATUS_QUEUED)).unwrap();
        std::fs::write(
            &store.tasks_path,
            format!("{good}\nnot json at all\n{{\"id\":\"\"}}\n"),
        )
        .unwrap();
        let tasks = store.load_tasks().unwrap();
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].id, "t1");
    }

    #[test]
    fn assign_batch_sets_reviewer_for_pretagged_primary() {
        let store = temp_store();
        let engines = vec!["codex".to_string(), "claude".to_string()];
        let mut pre = task("t1", STATUS_QUEUED);
        pre.primary_agent = Some("codex".to_string()); // pre-tagged, no reviewer
        store.write_tasks_with_lock(&[pre]).unwrap();

        let selected = store.assign_batch(&engines, 5, "b1").unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].primary_agent.as_deref(), Some("codex"));
        // A reviewer must be assigned so the task is claimable at needs_review.
        assert_eq!(selected[0].review_agent.as_deref(), Some("claude"));
    }

    const STATUS_DONE_CONST: &str = crate::state::STATUS_DONE;

    impl QueueStore {
        fn write_tasks_with_lock(&self, tasks: &[Task]) -> Result<()> {
            let _g = FlockGuard::acquire(&self.lock_path)?;
            self.write_tasks_unlocked(tasks)
        }
    }
}
