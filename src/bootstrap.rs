use crate::agents::AgentExecutor;
use anyhow::Result;
use std::path::Path;
use tracing::info;

pub fn run_bootstrap(workspace_dir: &Path) -> Result<()> {
    let agent = AgentExecutor::new("ag");

    let prompt = "Analyze the structure of this project and determine the optimal configuration for an agent-loop methodology.
You must create and write an `agent-loop.toml` file in the root of the project.

The `agent-loop.toml` can configure:
- `agent_engines`: Array of agent tools to use (default: [\"c\", \"cl\", \"ag\"])
- `container_engine`: Container CLI to use (e.g., \"container\", \"docker\")
- `check_cmd`: The command that acts as the green gate. For example, if it's a Rust project, this might be `cargo fmt --check && cargo clippy && cargo test`. If it's JS, maybe `npm run lint && npm test`. Default is `./dev/check.sh`.

Review the files and directories to make a best reasoned hypothesis for the `check_cmd` and create the `agent-loop.toml` file. Please briefly summarize your reasoning when done.";

    agent.run(prompt, workspace_dir)?;
    info!("Bootstrap completed. Check agent-loop.toml for the generated configuration.");

    Ok(())
}
