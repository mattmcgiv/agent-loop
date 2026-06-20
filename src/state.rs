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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_predicates_match_lifecycle_groups() {
        for status in [STATUS_IMPLEMENTING, STATUS_REVIEWING, STATUS_FIXING] {
            assert!(is_in_progress(status));
            assert!(is_open(status));
        }

        for status in [STATUS_QUEUED, STATUS_NEEDS_REVIEW, STATUS_NEEDS_FIX] {
            assert!(!is_in_progress(status));
            assert!(is_open(status));
        }

        for status in [
            STATUS_DONE,
            STATUS_DONE_RED_BASELINE,
            STATUS_FAILED,
            STATUS_BLOCKED,
            "unknown",
        ] {
            assert!(!is_in_progress(status));
            assert!(!is_open(status));
        }
    }

    #[test]
    fn minimal_task_deserializes_with_scheduler_defaults() {
        let task: Task =
            serde_json::from_str(r#"{"id":"t1","prompt":"ship it","repos":[".","api"]}"#).unwrap();

        assert_eq!(task.id, "t1");
        assert_eq!(task.status, STATUS_QUEUED);
        assert_eq!(task.repos, vec![".", "api"]);
        assert_eq!(task.branches.len(), 0);
        assert_eq!(task.passes, 0);
        assert!(task.primary_agent.is_none());
        assert!(task.failure.is_none());
    }

    #[test]
    fn optional_empty_fields_are_skipped_when_serializing() {
        let task = Task {
            id: "t1".to_string(),
            prompt: "ship it".to_string(),
            repos: vec![".".to_string()],
            status: STATUS_DONE.to_string(),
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
            final_check_green: Some(true),
            failure: None,
            blocked_reason: None,
            passes: 2,
        };

        let json = serde_json::to_string(&task).unwrap();

        assert!(json.contains("\"final_check_green\":true"));
        assert!(json.contains("\"passes\":2"));
        assert!(!json.contains("primary_agent"));
        assert!(!json.contains("branches"));
        assert!(!json.contains("failure"));
    }
}
