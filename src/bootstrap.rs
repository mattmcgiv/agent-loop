use crate::agents::{AgentExecutor, AgentStatus, classify_agent_result};
use anyhow::Result;
use std::path::Path;
use tracing::{info, warn};

pub fn run_bootstrap(workspace_dir: &Path) -> Result<()> {
    // Use a non-interactive engine so bootstrap works unattended.
    let engine = "codex";
    let agent = AgentExecutor::new(engine);

    let prompt = "Analyze the structure of this project and determine the optimal configuration for an agent-loop methodology.
You must create and write an `agent-loop.toml` file in the root of the project.

The `agent-loop.toml` can configure:
- `agent_engines`: Array of agent tools to use (default: [\"codex\", \"claude\"])
- `container_engine`: Container CLI to use (e.g., \"container\", \"docker\")
- `check_cmd`: The command that acts as the green gate. For example, if it's a Rust project, this might be `cargo fmt --check && cargo clippy && cargo test`. If it's JS, maybe `npm run lint && npm test`. Default is `./dev/check.sh`.

Review the files and directories to make a best reasoned hypothesis for the `check_cmd` and create the `agent-loop.toml` file. Please briefly summarize your reasoning when done.";

    let run = agent.run(prompt, workspace_dir, None)?;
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
