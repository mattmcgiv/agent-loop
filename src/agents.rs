use anyhow::{Context, Result};
use regex::Regex;
use serde_json::Value;
use std::io::IsTerminal;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;
use tracing::info;

// Env vars that force Claude onto an external API key. We strip them so the
// local Claude Code OAuth/subscription login is used instead (zsh startup on
// this machine exports ANTHROPIC_API_KEY).
const CLAUDE_API_ENV_KEYS: &[&str] = &[
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_API_URL",
    "CLAUDE_API_KEY",
];

// Claude api_retry event errors that mean "stop, don't retry" (auth/billing).
const CLAUDE_BLOCKING_EVENT_ERRORS: &[&str] = &[
    "authentication_failed",
    "oauth_org_not_allowed",
    "billing_error",
    "rate_limit",
];

fn usage_limit_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(usage limit|limit reached|rate[-_ ]?limit|too many requests|billing[_ -]?error|insufficient credits?|credit balance|quota|resets? (?:at|in)|authentication[_ -]?failed|oauth_org_not_allowed|429|402|payment required)\b",
        )
        .expect("valid usage-limit regex")
    })
}

fn ansi_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\x1b\[[0-?]*[ -/]*[@-~]").expect("valid ansi regex"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentStatus {
    Ok,
    AgentFailed,
    UsageLimit,
}

pub struct Classification {
    pub status: AgentStatus,
    pub reason: String,
}

/// Captured result of an agent invocation: combined output + exit code.
pub struct AgentRun {
    pub output: String,
    pub code: Option<i32>,
}

pub struct AgentExecutor {
    engine: String,
}

impl AgentExecutor {
    pub fn new(engine: &str) -> Self {
        Self {
            engine: engine.to_string(),
        }
    }

    /// Map a logical engine name to its non-interactive command. The bare
    /// aliases (`c` = `codex --yolo`, `agy`) are interactive TUIs that require a
    /// TTY and emit no machine-readable output, so unattended orchestration uses
    /// the headless subcommands that stream JSON events. Unknown engine strings
    /// are passed through verbatim (useful for tests/custom tools).
    fn command(&self) -> String {
        match self.engine.as_str() {
            "codex" => "c exec --json -m gpt-5.5 -c 'reasoning_effort=\"xhigh\"'".to_string(),
            "claude" => {
                "cl -p --output-format stream-json --verbose --model claude-opus-4-8 --effort max"
                    .to_string()
            }
            other => other.to_string(),
        }
    }

    pub fn run(&self, prompt: &str, cwd: &Path) -> Result<AgentRun> {
        info!("Running agent '{}' in {:?}", self.engine, cwd);

        let escaped = prompt.replace('\'', "'\\''");
        let mut shell_command = format!("{} '{}'", self.command(), escaped);

        // Claude must use the local Code subscription, not an API key: drop the
        // forcing env vars from the child AND unset them inside the login shell
        // (zsh startup re-exports them after the child env is set).
        let strip_claude_env = self.engine == "claude";
        if strip_claude_env {
            shell_command = format!("unset {}; {}", CLAUDE_API_ENV_KEYS.join(" "), shell_command);
        }

        // Use `script` for a pty only on macOS with a real terminal on stdin
        // (`script` calls tcgetattr on stdin and fails otherwise). The agents
        // are headless, so `zsh -lic` directly is fine everywhere else; both
        // paths go through an interactive login shell so aliases load.
        let use_script = cfg!(target_os = "macos") && std::io::stdin().is_terminal();
        let mut cmd = if use_script {
            let mut c = Command::new("script");
            c.args(["-q", "/dev/null", "zsh", "-lic", &shell_command]);
            c
        } else {
            let mut c = Command::new("zsh");
            c.args(["-lic", &shell_command]);
            c
        };

        if strip_claude_env {
            for key in CLAUDE_API_ENV_KEYS {
                cmd.env_remove(key);
            }
        }

        let output = cmd
            .current_dir(cwd)
            .output()
            .with_context(|| format!("Failed to execute agent engine: {}", self.engine))?;

        // The JSON event stream goes to stdout; merge stderr so the classifier
        // also sees diagnostics (mirrors stderr=STDOUT in the original loop).
        let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !stderr.is_empty() {
            combined.push('\n');
            combined.push_str(&stderr);
        }

        Ok(AgentRun {
            output: combined,
            code: output.status.code(),
        })
    }
}

fn clean_output_line(line: &str) -> String {
    ansi_re().replace_all(line, "").trim().to_string()
}

fn iter_json_events(output: &str) -> Vec<Value> {
    let mut events = Vec::new();
    for line in output.lines() {
        let cleaned = clean_output_line(line);
        if cleaned.is_empty() {
            continue;
        }
        // Tolerate leading noise before the JSON object on a line.
        let slice = match cleaned.find('{') {
            Some(i) if i > 0 => &cleaned[i..],
            _ => cleaned.as_str(),
        };
        if let Ok(value) = serde_json::from_str::<Value>(slice) {
            events.push(value);
        }
    }
    events
}

/// Classify an agent run from its output and exit code rather than trusting the
/// exit code alone — some agents print an error (auth/billing/usage limit, or a
/// codex `turn.failed` event) and still exit 0. Ported from the Python loop's
/// `classify_agent_result`.
pub fn classify_agent_result(engine: &str, run: &AgentRun) -> Classification {
    let events = iter_json_events(&run.output);
    let mut combined = run.output.clone();
    for event in &events {
        combined.push('\n');
        combined.push_str(&event.to_string());
    }

    if engine == "codex" {
        let codex_failure_event = events.iter().any(|e| {
            matches!(
                e.get("type").and_then(Value::as_str),
                Some("turn.failed") | Some("error")
            )
        });
        if codex_failure_event && usage_limit_re().is_match(&combined) {
            return Classification {
                status: AgentStatus::UsageLimit,
                reason: "codex output matched usage-limit/auth/billing signature".into(),
            };
        }
        if codex_failure_event {
            return Classification {
                status: AgentStatus::AgentFailed,
                reason: "codex emitted failure event".into(),
            };
        }
    }

    if run.code == Some(0) {
        return Classification {
            status: AgentStatus::Ok,
            reason: "agent completed successfully".into(),
        };
    }

    if engine == "codex" && usage_limit_re().is_match(&combined) {
        return Classification {
            status: AgentStatus::UsageLimit,
            reason: "codex output matched usage-limit/auth/billing signature".into(),
        };
    }

    if engine == "claude" {
        for event in &events {
            if event.get("type").and_then(Value::as_str) == Some("system")
                && event.get("subtype").and_then(Value::as_str) == Some("api_retry")
                && let Some(err) = event.get("error").and_then(Value::as_str)
                && CLAUDE_BLOCKING_EVENT_ERRORS.contains(&err)
            {
                return Classification {
                    status: AgentStatus::UsageLimit,
                    reason: format!("claude api_retry error={err}"),
                };
            }
        }
        if usage_limit_re().is_match(&combined) {
            return Classification {
                status: AgentStatus::UsageLimit,
                reason: "claude output matched usage-limit/auth/billing signature".into(),
            };
        }
    }

    if usage_limit_re().is_match(&combined) {
        return Classification {
            status: AgentStatus::UsageLimit,
            reason: "agent output matched usage-limit/auth/billing signature".into(),
        };
    }

    Classification {
        status: AgentStatus::AgentFailed,
        reason: format!("agent exited with code {:?}", run.code),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(output: &str, code: Option<i32>) -> AgentRun {
        AgentRun {
            output: output.to_string(),
            code,
        }
    }

    #[test]
    fn codex_failure_event_overrides_zero_exit() {
        // The exact false-positive scenario: agent "succeeds" (exit 0) but its
        // output says it failed.
        let r = run(r#"{"type":"turn.failed","message":"boom"}"#, Some(0));
        assert_eq!(
            classify_agent_result("codex", &r).status,
            AgentStatus::AgentFailed
        );
    }

    #[test]
    fn codex_usage_limit_from_output() {
        let r = run("{\"type\":\"error\"}\nrate limit reached", Some(1));
        assert_eq!(
            classify_agent_result("codex", &r).status,
            AgentStatus::UsageLimit
        );
    }

    #[test]
    fn claude_api_retry_auth_is_blocking() {
        let r = run(
            r#"{"type":"system","subtype":"api_retry","error":"authentication_failed"}"#,
            Some(1),
        );
        assert_eq!(
            classify_agent_result("claude", &r).status,
            AgentStatus::UsageLimit
        );
    }

    #[test]
    fn clean_exit_is_ok_and_nonzero_is_failed() {
        assert_eq!(
            classify_agent_result("codex", &run("{\"type\":\"item.completed\"}", Some(0))).status,
            AgentStatus::Ok
        );
        assert_eq!(
            classify_agent_result("true", &run("", Some(0))).status,
            AgentStatus::Ok
        );
        assert_eq!(
            classify_agent_result("true", &run("nope", Some(1))).status,
            AgentStatus::AgentFailed
        );
    }
}
