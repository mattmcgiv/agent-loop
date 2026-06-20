use crate::agents::{AgentExecutor, AgentStatus, classify_agent_result};
use anyhow::Result;
use std::path::Path;
use tracing::{info, warn};

pub fn run_bootstrap(workspace_dir: &Path) -> Result<()> {
    // Use a non-interactive engine so bootstrap works unattended.
    run_bootstrap_with_engine(workspace_dir, "codex")
}

fn run_bootstrap_with_engine(workspace_dir: &Path, engine: &str) -> Result<()> {
    let agent = AgentExecutor::new(engine);

    let run = agent.run(bootstrap_prompt(), workspace_dir, None)?;
    let classification = classify_agent_result(engine, &run);
    if classification.status != AgentStatus::Ok {
        warn!(
            "Bootstrap agent did not complete cleanly: {}",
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
    fn bootstrap_accepts_successful_fake_engine() {
        let temp = temp_dir("agent-loop-bootstrap-ok");
        let engine = "sh -c 'printf \"{\\\"type\\\":\\\"item.completed\\\"}\\n\"' --";

        run_bootstrap_with_engine(temp.path(), engine).unwrap();
    }

    #[test]
    fn bootstrap_logs_failed_fake_engine_without_erroring() {
        let temp = temp_dir("agent-loop-bootstrap-failed");
        let engine = "sh -c 'printf failure; exit 7' --";

        run_bootstrap_with_engine(temp.path(), engine).unwrap();
    }
}
