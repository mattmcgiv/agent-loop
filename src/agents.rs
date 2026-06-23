use anyhow::{Context, Result};
use regex::Regex;
use serde_json::Value;
use std::io::{IsTerminal, Read};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;
use std::sync::mpsc;
use std::time::{Duration, Instant};
use tracing::{info, warn};

/// Hard cap on captured stdout/stderr (each) so a runaway agent can't exhaust
/// memory. Beyond this we keep the first `OUTPUT_CAP` bytes and drop the rest
/// (still draining the pipe so the child never blocks on a full buffer).
const OUTPUT_CAP: usize = 8 * 1024 * 1024;

/// Marker appended when a stream exceeded `OUTPUT_CAP` and was truncated.
const TRUNCATION_MARKER: &str = "\n[...output truncated: exceeded capture limit...]\n";

/// How long to wait for a reader thread to finish after the child has exited
/// before giving up on it. If a grandchild escaped the killed process group and
/// is still holding the pipe open, blocking on the join forever would wedge the
/// worker, so we bound it and accept a possibly-partial capture.
const READER_JOIN_TIMEOUT: Duration = Duration::from_secs(10);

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

/// Owns the spawned child so that EVERY exit path (including early `?` errors)
/// kills its process group and reaps it. Without this, an error from `try_wait`
/// would drop the `Child` without reaping, leaving a zombie and an orphaned
/// process tree, and would skip joining the reader threads.
struct ChildGuard {
    child: Child,
    pid: i32,
    reaped: bool,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        let pid = child.id() as i32;
        Self {
            child,
            pid,
            reaped: false,
        }
    }

    /// SIGKILL the whole process group, then the child directly as a fallback,
    /// and reap it so no zombie remains. Idempotent.
    fn kill_group_and_reap(&mut self) {
        if self.reaped {
            return;
        }
        // Kill the process group (negative pid). The immediate child is the
        // group leader via `setsid` in `pre_exec`, so this reaches the shell,
        // the agent, and the agent's children in one shot. Under the macOS
        // `script` (PTY) path the leader is `script` itself; `script` does not
        // start a new session for its child, so the agent stays in `script`'s
        // group and is covered here. We also signal the leader pid directly as
        // belt-and-suspenders in case the group send raced the child's setsid.
        unsafe {
            libc::kill(-self.pid, libc::SIGKILL);
            libc::kill(self.pid, libc::SIGKILL);
        }
        let _ = self.child.wait();
        self.reaped = true;
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill_group_and_reap();
    }
}

/// Drain a pipe into a byte buffer, but cap the retained bytes at `OUTPUT_CAP`.
/// Once the cap is hit we keep reading (so the child never blocks on a full pipe
/// buffer) but discard the overflow, recording that truncation occurred.
fn read_capped<R: Read>(mut reader: R) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    let mut truncated = false;
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if buf.len() < OUTPUT_CAP {
                    let room = OUTPUT_CAP - buf.len();
                    buf.extend_from_slice(&chunk[..n.min(room)]);
                    if n > room {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    if truncated {
        buf.extend_from_slice(TRUNCATION_MARKER.as_bytes());
    }
    buf
}

/// Join a reader thread, but give up after `READER_JOIN_TIMEOUT` so a grandchild
/// that escaped the killed process group (and is still holding the pipe open)
/// cannot wedge the worker forever. On timeout we return an empty capture and
/// detach the thread.
fn join_reader(rx: &mpsc::Receiver<Vec<u8>>) -> Vec<u8> {
    match rx.recv_timeout(READER_JOIN_TIMEOUT) {
        Ok(buf) => buf,
        Err(_) => {
            warn!("agent output reader did not finish within join timeout; capture may be partial");
            Vec::new()
        }
    }
}

/// Spawn the command, drain its pipes, and wait — killing the whole process
/// group if `timeout` elapses (SIGTERM, then SIGKILL after a 5s grace).
fn spawn_and_wait(mut cmd: Command, timeout: Option<Duration>, engine: &str) -> Result<AgentRun> {
    let child = cmd
        .spawn()
        .with_context(|| format!("Failed to execute agent engine: {engine}"))?;
    let mut guard = ChildGuard::new(child);
    let pid = guard.pid;

    let stdout = guard.child.stdout.take().expect("piped stdout");
    let stderr = guard.child.stderr.take().expect("piped stderr");
    // Reader threads send their (capped) capture over a channel so the wait loop
    // can bound the join with a timeout instead of blocking forever.
    let (out_tx, out_rx) = mpsc::channel();
    let (err_tx, err_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = out_tx.send(read_capped(stdout));
    });
    std::thread::spawn(move || {
        let _ = err_tx.send(read_capped(stderr));
    });

    let start = Instant::now();
    let mut timed_out = false;
    // Run the wait loop in a closure so any `?` propagates through the guard's
    // Drop (kill + reap), keeping every error path clean.
    let wait_result: Result<Option<i32>> = (|| {
        loop {
            if let Some(status) = guard.child.try_wait()? {
                // `try_wait` reaped the child; record it so Drop neither waits
                // again nor signals a possibly-reused pid/group.
                guard.reaped = true;
                return Ok(status.code());
            }
            if let Some(limit) = timeout
                && start.elapsed() >= limit
            {
                // SIGTERM the group, grace, then SIGKILL.
                unsafe { libc::kill(-pid, libc::SIGTERM) };
                let grace = Instant::now();
                while grace.elapsed() < Duration::from_secs(5) {
                    if guard.child.try_wait()?.is_some() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                if guard.child.try_wait()?.is_none() {
                    unsafe {
                        libc::kill(-pid, libc::SIGKILL);
                        // Fallback: also kill the leader directly.
                        libc::kill(pid, libc::SIGKILL);
                    }
                }
                timed_out = true;
                let status = guard.child.wait()?;
                guard.reaped = true;
                return Ok(status.code());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    })();
    let code = wait_result?;

    let out = join_reader(&out_rx);
    let err = join_reader(&err_rx);
    let mut combined = String::from_utf8_lossy(&out).into_owned();
    let stderr_text = String::from_utf8_lossy(&err);
    if !stderr_text.is_empty() {
        combined.push('\n');
        combined.push_str(&stderr_text);
    }

    Ok(AgentRun {
        output: combined,
        code,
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

/// Scan the raw output and the parsed events for a usage-limit/auth/billing
/// signature WITHOUT building one large `output + every event re-serialized`
/// buffer. We match the raw output once, then each event's serialized form in
/// turn, short-circuiting on the first hit. This preserves the original
/// behavior (events are re-serialized so signatures buried in JSON string values
/// stripped of ANSI on their source line are still seen) while avoiding the
/// clone + per-event concatenation amplification.
fn matches_usage_limit(output: &str, events: &[Value]) -> bool {
    let re = usage_limit_re();
    if re.is_match(output) {
        return true;
    }
    events.iter().any(|event| re.is_match(&event.to_string()))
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

    if engine == "codex" {
        let codex_failure_event = events.iter().any(|e| {
            matches!(
                e.get("type").and_then(Value::as_str),
                Some("turn.failed") | Some("error")
            )
        });
        if codex_failure_event && matches_usage_limit(&run.output, &events) {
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

    if engine == "codex" && matches_usage_limit(&run.output, &events) {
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
        if matches_usage_limit(&run.output, &events) {
            return Classification {
                status: AgentStatus::UsageLimit,
                reason: "claude output matched usage-limit/auth/billing signature".into(),
            };
        }
    }

    if matches_usage_limit(&run.output, &events) {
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

    #[test]
    fn read_capped_keeps_small_output_verbatim_without_marker() {
        let data = b"hello world";
        let out = read_capped(&data[..]);
        assert_eq!(out, data);
        assert!(!String::from_utf8_lossy(&out).contains("truncated"));
    }

    #[test]
    fn read_capped_truncates_oversized_output_with_marker() {
        // One byte over the cap: retained bytes are capped and the marker is set.
        let big = vec![b'a'; OUTPUT_CAP + 1024];
        let out = read_capped(&big[..]);
        assert_eq!(&out[..OUTPUT_CAP], &big[..OUTPUT_CAP]);
        assert!(
            String::from_utf8_lossy(&out).contains("output truncated"),
            "expected truncation marker"
        );
        // Retained payload is the cap, plus the (short) marker — never the whole input.
        assert!(out.len() < big.len());
        assert_eq!(out.len(), OUTPUT_CAP + TRUNCATION_MARKER.len());
    }

    #[test]
    fn matches_usage_limit_scans_raw_output_and_events() {
        // Hit in raw output.
        assert!(matches_usage_limit("rate limit reached", &[]));
        // No hit anywhere.
        assert!(!matches_usage_limit("all good", &[]));
        // Hit only inside a re-serialized event (source line could carry ANSI).
        let events = iter_json_events(r#"{"type":"error","message":"quota exceeded"}"#);
        assert!(matches_usage_limit("clean prose", &events));
    }
}
