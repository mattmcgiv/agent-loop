use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct AgentLoopConfig {
    #[serde(default = "default_agent_engines")]
    pub agent_engines: Vec<String>,
    #[serde(default = "default_container_engine")]
    pub container_engine: String,
    #[serde(default = "default_check_cmd")]
    pub check_cmd: String,
    /// Command for the deepseek fallback used when a primary agent is blocked by
    /// a usage limit / timeout. None disables the fallback by config.
    #[serde(default = "default_deepseek_cmd")]
    pub deepseek_cmd: Option<String>,
}

fn default_agent_engines() -> Vec<String> {
    // Logical engine names mapped to non-interactive commands in agents.rs.
    vec!["codex".to_string(), "claude".to_string()]
}

fn default_deepseek_cmd() -> Option<String> {
    Some(
        "pi --provider deepseek --model deepseek-v4-pro --thinking xhigh --mode json \
         --no-session --no-extensions --no-skills --no-prompt-templates --no-themes -p"
            .to_string(),
    )
}

fn default_container_engine() -> String {
    "container".to_string()
}

fn default_check_cmd() -> String {
    "./dev/check.sh".to_string()
}

impl AgentLoopConfig {
    pub fn load(workspace_dir: &Path) -> Result<Self> {
        let config_path = workspace_dir.join("agent-loop.toml");
        if config_path.exists() {
            let contents = fs::read_to_string(&config_path)
                .with_context(|| format!("Failed to read config file at {:?}", config_path))?;
            let config: AgentLoopConfig = toml::from_str(&contents)
                .with_context(|| format!("Failed to parse config file at {:?}", config_path))?;
            Ok(config)
        } else {
            // Default config
            Ok(AgentLoopConfig {
                agent_engines: default_agent_engines(),
                container_engine: default_container_engine(),
                check_cmd: default_check_cmd(),
                deepseek_cmd: default_deepseek_cmd(),
            })
        }
    }
}
