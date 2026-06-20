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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::temp_dir;

    #[test]
    fn load_returns_defaults_when_config_is_absent() {
        let temp = temp_dir("agent-loop-config-defaults");

        let config = AgentLoopConfig::load(temp.path()).unwrap();

        assert_eq!(config.agent_engines, vec!["codex", "claude"]);
        assert_eq!(config.container_engine, "container");
        assert_eq!(config.check_cmd, "./dev/check.sh");
        assert!(config.deepseek_cmd.as_deref().unwrap().contains("deepseek"));
    }

    #[test]
    fn load_parses_explicit_config_and_fills_omitted_defaults() {
        let temp = temp_dir("agent-loop-config-explicit");
        std::fs::write(
            temp.join("agent-loop.toml"),
            r#"
agent_engines = ["one", "two"]
container_engine = "docker"
check_cmd = "cargo test"
"#,
        )
        .unwrap();

        let config = AgentLoopConfig::load(temp.path()).unwrap();

        assert_eq!(config.agent_engines, vec!["one", "two"]);
        assert_eq!(config.container_engine, "docker");
        assert_eq!(config.check_cmd, "cargo test");
        assert!(config.deepseek_cmd.is_some());
    }

    #[test]
    fn load_reports_invalid_toml_with_path_context() {
        let temp = temp_dir("agent-loop-config-invalid");
        std::fs::write(temp.join("agent-loop.toml"), "agent_engines = [").unwrap();

        let err = AgentLoopConfig::load(temp.path()).unwrap_err();

        assert!(format!("{err:#}").contains("Failed to parse config file"));
        assert!(format!("{err:#}").contains("agent-loop.toml"));
    }
}
