use serde::{Deserialize, Serialize};

// Task lifecycle. queued -> implementing -> needs_review -> reviewing
// -> needs_fix -> fixing -> done/done_red_baseline. failed/blocked_agent_limit
// are terminal-but-retained (left in tasks.jsonl for inspection).
pub const STATUS_QUEUED: &str = "queued";
pub const STATUS_IMPLEMENTING: &str = "implementing";
pub const STATUS_NEEDS_REVIEW: &str = "needs_review";
pub const STATUS_REVIEWING: &str = "reviewing";
pub const STATUS_NEEDS_FIX: &str = "needs_fix";
pub const STATUS_FIXING: &str = "fixing";
pub const STATUS_DONE: &str = "done";
pub const STATUS_DONE_RED_BASELINE: &str = "done_red_baseline";
pub const STATUS_FAILED: &str = "failed";
pub const STATUS_BLOCKED: &str = "blocked_agent_limit";

/// Statuses that mean a worker holds the task mid-stage (lease applies).
pub fn is_in_progress(status: &str) -> bool {
    matches!(
        status,
        STATUS_IMPLEMENTING | STATUS_REVIEWING | STATUS_FIXING
    )
}

/// Statuses that still have work to do in a batch.
pub fn is_open(status: &str) -> bool {
    matches!(
        status,
        STATUS_QUEUED
            | STATUS_NEEDS_REVIEW
            | STATUS_NEEDS_FIX
            | STATUS_IMPLEMENTING
            | STATUS_REVIEWING
            | STATUS_FIXING
    )
}

fn default_status() -> String {
    STATUS_QUEUED.to_string()
}

/// A task flows through the queue accumulating scheduler and run metadata. The
/// minimal input form ({id, prompt, repos}) parses via serde defaults; done
/// rows are tasks in a terminal state appended to done.jsonl.
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct Task {
    pub id: String,
    pub prompt: String,
    pub repos: Vec<String>,

    // --- scheduler state ---
    #[serde(default = "default_status")]
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_agent: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_agent: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_owner: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_until: Option<u64>, // unix epoch seconds
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_status: Option<String>,

    // --- run results ---
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branches: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub implementer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reviewer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_check_green: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_check_green: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<String>,
    #[serde(default)]
    pub passes: usize,
}
