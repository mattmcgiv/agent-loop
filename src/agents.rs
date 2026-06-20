use anyhow::{Context, Result};
use regex::Regex;
use serde_json::Value;
use std::io::{IsTerminal, Read};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};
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
    Timeout,
}

impl AgentStatus {
    /// Blocking results are external limits (not the code's fault) and are what
    /// trigger a fallback to a different provider.
    pub fn is_blocking(self) -> bool {
        matches!(self, AgentStatus::UsageLimit | AgentStatus::Timeout)
    }
}

pub struct Classification {
    pub status: AgentStatus,
    pub reason: String,
}

/// What a stage should do given the primary agent's classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageDecision {
    Ok,
    Fallback,
    Block,
    Fail,
}

/// Decide a stage's fate: success, try the deepseek fallback, park as blocked,
/// or fail. Mirrors the Python loop's run_agent_stage branching.
pub fn decide_stage(
    primary: AgentStatus,
    fallback_enabled: bool,
    has_deepseek: bool,
) -> StageDecision {
    if primary == AgentStatus::Ok {
        return StageDecision::Ok;
    }
    if primary.is_blocking() {
        if fallback_enabled && has_deepseek {
            return StageDecision::Fallback;
        }
        return StageDecision::Block;
    }
    StageDecision::Fail
}

/// Captured result of an agent invocation: combined output, exit code, timeout.
pub struct AgentRun {
    pub output: String,
    pub code: Option<i32>,
    pub timed_out: bool,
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
    /// (e.g. the deepseek command, or test stubs) are passed through verbatim.
    fn command(&self) -> String {
        match self.engine.as_str() {
            "codex" => "c exec --json -m gpt-5.5 -c 'reasoning_effort=\"xhigh\"'".to_string(),
            "claude" => {
                "cl -p --output-format stream-json --verbose --model claude-opus-4-8 --effort xhigh"
                    .to_string()
            }
            other => other.to_string(),
        }
    }

    /// Build the shell command string from engine + prompt, handling single-
    /// quote escaping and, for the `claude` engine, prepending `unset` of API
    /// key env vars so the local subscription is used.
    fn build_shell_command(&self, prompt: &str) -> String {
        let escaped = prompt.replace('\'', "'\\''");
        let mut shell_command = format!("{} '{}'", self.command(), escaped);

        // Claude must use the local Code subscription, not an API key: drop the
        // forcing env vars from the child AND unset them inside the login shell
        // (zsh startup re-exports them after the child env is set).
        if self.engine == "claude" {
            shell_command = format!("unset {}; {}", CLAUDE_API_ENV_KEYS.join(" "), shell_command);
        }
        shell_command
    }

    pub fn run(&self, prompt: &str, cwd: &Path, timeout: Option<Duration>) -> Result<AgentRun> {
        info!("Running agent '{}' in {:?}", self.engine, cwd);

        let shell_command = self.build_shell_command(prompt);
        let strip_claude_env = self.engine == "claude";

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

        cmd.current_dir(cwd)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        // Put the child in its own session/process group so a timeout can kill
        // the whole tree (shell + agent + its children), not just the shell.
        unsafe {
            cmd.pre_exec(|| {
                // New session => new process group with pgid == child pid.
                libc::setsid();
                Ok(())
            });
        }

        spawn_and_wait(cmd, timeout, &self.engine)
    }
}

/// Spawn the command, drain its pipes, and wait — killing the whole process
/// group if `timeout` elapses (SIGTERM, then SIGKILL after a 5s grace).
fn spawn_and_wait(mut cmd: Command, timeout: Option<Duration>, engine: &str) -> Result<AgentRun> {
    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed to execute agent engine: {engine}"))?;
    let pid = child.id() as i32;

    let mut stdout = child.stdout.take().expect("piped stdout");
    let mut stderr = child.stderr.take().expect("piped stderr");
    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout.read_to_end(&mut buf);
        buf
    });
    let err_handle = std::thread::spawn(move || {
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
        if let Some(limit) = timeout
            && start.elapsed() >= limit
        {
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
    let mut combined = String::from_utf8_lossy(&out).into_owned();
    let stderr_text = String::from_utf8_lossy(&err);
    if !stderr_text.is_empty() {
        combined.push('\n');
        combined.push_str(&stderr_text);
    }

    Ok(AgentRun {
        output: combined,
        code: status.code(),
        timed_out,
    })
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
/// exit code alone. Ported from the Python loop's `classify_agent_result`.
pub fn classify_agent_result(engine: &str, run: &AgentRun) -> Classification {
    if run.timed_out {
        return Classification {
            status: AgentStatus::Timeout,
            reason: "agent timed out".into(),
        };
    }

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
            timed_out: false,
        }
    }

    #[test]
    fn codex_failure_event_overrides_zero_exit() {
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

    #[test]
    fn timed_out_run_classifies_as_timeout() {
        let mut r = run("", Some(0));
        r.timed_out = true;
        assert_eq!(
            classify_agent_result("codex", &r).status,
            AgentStatus::Timeout
        );
    }

    #[test]
    fn decide_stage_branches() {
        use AgentStatus::*;
        assert!(UsageLimit.is_blocking());
        assert!(Timeout.is_blocking());
        assert!(!Ok.is_blocking());
        assert!(!AgentFailed.is_blocking());
        assert_eq!(decide_stage(Ok, true, true), StageDecision::Ok);
        assert_eq!(
            decide_stage(UsageLimit, true, true),
            StageDecision::Fallback
        );
        assert_eq!(decide_stage(Timeout, true, true), StageDecision::Fallback);
        assert_eq!(decide_stage(UsageLimit, false, true), StageDecision::Block);
        assert_eq!(decide_stage(UsageLimit, true, false), StageDecision::Block);
        assert_eq!(decide_stage(AgentFailed, true, true), StageDecision::Fail);
    }

    #[test]
    fn logical_engine_commands_are_mapped_to_headless_forms() {
        assert!(
            AgentExecutor::new("codex")
                .command()
                .contains("exec --json")
        );
        assert!(
            AgentExecutor::new("claude")
                .command()
                .contains("stream-json")
        );
        assert_eq!(
            AgentExecutor::new("sh -c 'true' --").command(),
            "sh -c 'true' --"
        );
    }

    #[test]
    fn build_shell_command_escapes_prompt_and_prefixes_claude_api_unset() {
        // Non-claude engine: just command + escaped prompt (no unset prefix).
        let executor = AgentExecutor::new("echo");
        assert_eq!(executor.build_shell_command("hello"), "echo 'hello'");
        assert_eq!(executor.build_shell_command("it's"), "echo 'it'\\''s'");

        // Claude engine: must prepend `unset` of API-key env vars.
        let claude = AgentExecutor::new("claude");
        let cmd = claude.build_shell_command("hello");
        assert!(
            cmd.starts_with("unset "),
            "claude command should begin with unset, got: {cmd}"
        );
        for key in CLAUDE_API_ENV_KEYS {
            assert!(
                cmd.contains(*key),
                "claude command should unset {key}, got: {cmd}"
            );
        }
        assert!(
            cmd.ends_with(" 'hello'"),
            "claude command should end with the escaped prompt, got: {cmd}"
        );
        assert!(
            cmd.contains("cl -p --output-format stream-json"),
            "claude command should contain headless subcommand, got: {cmd}"
        );
    }

    #[test]
    fn json_event_iterator_strips_ansi_and_prefix_text() {
        let output =
            "\u{1b}[31mprefix {\"type\":\"error\",\"message\":\"quota\"}\u{1b}[0m\nnot json";
        let events = iter_json_events(output);

        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["type"], "error");
        assert_eq!(clean_output_line("\u{1b}[32m ok \u{1b}[0m"), "ok");
    }

    #[test]
    fn textual_usage_limits_are_blocking_for_claude_and_generic_agents() {
        assert_eq!(
            classify_agent_result("claude", &run("billing_error: payment required", Some(1)))
                .status,
            AgentStatus::UsageLimit
        );
        assert_eq!(
            classify_agent_result("other", &run("too many requests", Some(1))).status,
            AgentStatus::UsageLimit
        );
    }

    #[test]
    fn timeout_kills_long_running_agent() {
        // engine string is passed through verbatim; `# ...` swallows the prompt.
        let exec = AgentExecutor::new("sleep 30 #");
        let start = Instant::now();
        let r = exec
            .run("x", Path::new("."), Some(Duration::from_secs(1)))
            .expect("spawns");
        assert!(r.timed_out, "should have timed out");
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "killed promptly, took {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn captures_output_and_exit_code() {
        let exec = AgentExecutor::new("sh -c 'printf OUTPUT; exit 0' --");
        let r = exec.run("x", Path::new("."), None).expect("spawns");
        assert!(!r.timed_out);
        assert_eq!(r.code, Some(0));
        assert!(r.output.contains("OUTPUT"), "got: {:?}", r.output);
    }
}
