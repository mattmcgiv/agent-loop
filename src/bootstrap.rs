use crate::agents::{AgentExecutor, AgentStatus, classify_agent_result};
use anyhow::{Result, bail};
use std::path::Path;
use tracing::{info, warn};

pub fn run_bootstrap(workspace_dir: &Path) -> Result<()> {
    // Use a non-interactive engine so bootstrap works unattended.
    run_bootstrap_with_engine(workspace_dir, "codex")
}

fn run_bootstrap_with_engine(workspace_dir: &Path, engine: &str) -> Result<()> {
    let agent = AgentExecutor::new(engine);

    // Best-effort about the agent run itself: a non-zero exit or dirty output is
    // logged, not fatal here, so any partial config it did write is preserved.
    let run = agent.run(bootstrap_prompt(), workspace_dir, None)?;
    let classification = classify_agent_result(engine, &run);
    let agent_ok = classification.status == AgentStatus::Ok;
    if !agent_ok {
        warn!(
            "Bootstrap agent did not complete cleanly: {}",
            classification.reason
        );
    }

    // Surface real failure via the exit code: bootstrap is only a success if a
    // usable agent-loop.toml was actually produced. A blank green gate from a
    // failed or no-op run must not look like success.
    let config_written = workspace_dir.join("agent-loop.toml").exists();
    if !config_written {
        bail!(
            "Bootstrap did not produce an agent-loop.toml ({})",
            classification.reason
        );
    }
    if !agent_ok {
        bail!(
            "Bootstrap agent failed but left an agent-loop.toml; review it before use ({})",
            classification.reason
        );
    }

    info!("Bootstrap completed. Check agent-loop.toml for the generated configuration.");

    Ok(())
}

fn bootstrap_prompt() -> &'static str {
    "Analyze the structure of this project and determine the optimal configuration for an agent-loop methodology.
You must create and write an `agent-loop.toml` file in the root of the project.

The `agent-loop.toml` can configure:
- `agent_engines`: Array of agent tools to use (default: [\"codex\", \"claude\"])
- `container_engine`: Container CLI to use (e.g., \"container\", \"docker\")
- `check_cmd`: The command that acts as the green gate. For example, if it's a Rust project, this might be `cargo fmt --check && cargo clippy && cargo test`. If it's JS, maybe `npm run lint && npm test`. Default is `./dev/check.sh`.

Review the files and directories to make a best reasoned hypothesis for the `check_cmd` and create the `agent-loop.toml` file. Please briefly summarize your reasoning when done."
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::temp_dir;

    #[test]
    fn prompt_mentions_config_fields_and_green_gate() {
        let prompt = bootstrap_prompt();
        assert!(prompt.contains("agent-loop.toml"));
        assert!(prompt.contains("agent_engines"));
        assert!(prompt.contains("container_engine"));
        assert!(prompt.contains("check_cmd"));
    }

    #[test]
    fn bootstrap_accepts_successful_fake_engine_that_writes_config() {
        let temp = temp_dir("agent-loop-bootstrap-ok");
        // The fake engine both signals completion and writes the config file the
        // real agent is expected to produce.
        let engine =
            "sh -c 'printf \"{\\\"type\\\":\\\"item.completed\\\"}\\n\"; : > agent-loop.toml' --";

        run_bootstrap_with_engine(temp.path(), engine).unwrap();
        assert!(temp.join("agent-loop.toml").exists());
    }

    #[test]
    fn bootstrap_errors_when_no_config_is_written() {
        let temp = temp_dir("agent-loop-bootstrap-no-config");
        // Completes cleanly but produces no agent-loop.toml: a no-op success that
        // must be surfaced as a failure.
        let engine = "sh -c 'printf \"{\\\"type\\\":\\\"item.completed\\\"}\\n\"' --";

        let err = run_bootstrap_with_engine(temp.path(), engine).unwrap_err();
        assert!(format!("{err:#}").contains("did not produce an agent-loop.toml"));
    }

    #[test]
    fn bootstrap_errors_when_failed_engine_left_partial_config() {
        let temp = temp_dir("agent-loop-bootstrap-failed");
        // Writes a partial config but exits non-zero: the file is preserved but
        // the failure is surfaced via the exit code.
        let engine = "sh -c ': > agent-loop.toml; printf failure; exit 7' --";

        let err = run_bootstrap_with_engine(temp.path(), engine).unwrap_err();
        assert!(format!("{err:#}").contains("Bootstrap agent failed"));
        // Whatever it wrote is preserved.
        assert!(temp.join("agent-loop.toml").exists());
    }
}
