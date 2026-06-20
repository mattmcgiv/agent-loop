use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct Task {
    pub id: String,
    pub prompt: String,
    pub repos: Vec<String>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct DoneTask {
    pub task: Task,
    pub run_id: String,
    // "done" or "done_red_baseline" (final check failed but baseline was already red).
    pub status: String,
    pub branches: Vec<String>,
    pub implementer: String,
    pub reviewer: Option<String>,
    pub baseline_check_green: bool,
    pub final_check_green: bool,
    pub checklist_path: Option<String>,
    pub passes: usize,
}

#[derive(Clone)]
pub struct StateManager {
    queue_dir: PathBuf,
    // Serializes concurrent appends to done.jsonl across spawned tasks.
    write_lock: Arc<Mutex<()>>,
}

impl StateManager {
    pub fn new(workspace_dir: &Path) -> Result<Self> {
        let loop_dir = workspace_dir.join(".agent-loop");
        let queue_dir = loop_dir.join("queue");
        fs::create_dir_all(&queue_dir)
            .with_context(|| format!("Failed to create queue dir at {:?}", queue_dir))?;
        Ok(Self {
            queue_dir,
            write_lock: Arc::new(Mutex::new(())),
        })
    }

    pub fn load_tasks(&self) -> Result<Vec<Task>> {
        let path = self.queue_dir.join("tasks.jsonl");
        if !path.exists() {
            return Ok(Vec::new());
        }
        let file = fs::File::open(&path)?;
        let reader = BufReader::new(file);
        let mut tasks = Vec::new();
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let task: Task = serde_json::from_str(&line)
                .with_context(|| format!("Failed to parse task: {}", line))?;
            tasks.push(task);
        }
        Ok(tasks)
    }

    pub fn append_done_task(&self, done_task: &DoneTask) -> Result<()> {
        let path = self.queue_dir.join("done.jsonl");
        // Build the full line first, then write it under the lock in a single
        // call so concurrent tasks can't interleave partial lines.
        let mut line = serde_json::to_string(done_task)?;
        line.push('\n');
        let _guard = self
            .write_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("Failed to open {:?} for append", path))?;
        file.write_all(line.as_bytes())?;
        Ok(())
    }

    // Consumed by the e2e and merge loops (src/e2e.rs, src/merge.rs).
    #[allow(dead_code)]
    pub fn load_done_tasks(&self) -> Result<Vec<DoneTask>> {
        let path = self.queue_dir.join("done.jsonl");
        if !path.exists() {
            return Ok(Vec::new());
        }
        let file = fs::File::open(&path)?;
        let reader = BufReader::new(file);
        let mut tasks = Vec::new();
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let task: DoneTask = serde_json::from_str(&line)
                .with_context(|| format!("Failed to parse done task: {}", line))?;
            tasks.push(task);
        }
        Ok(tasks)
    }
}
