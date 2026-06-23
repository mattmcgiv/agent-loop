use anyhow::{Context, Result, bail};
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
    #[serde(default = "default_check_scope")]
    pub check_scope: CheckScope,
    /// Command for the deepseek fallback used when a primary agent is blocked by
    /// a usage limit / timeout. None disables the fallback by config.
    #[serde(default = "default_deepseek_cmd")]
    pub deepseek_cmd: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CheckScope {
    /// Run the configured check once in each repo worktree. This preserves the
    /// original behavior and works well for single-repo tasks.
    EachRepo,
    /// Run the configured check once from the same cwd the agent sees. For
    /// multi-repo tasks this is the run directory containing all repo worktrees.
    AgentCwd,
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

fn default_check_scope() -> CheckScope {
    CheckScope::EachRepo
}

impl AgentLoopConfig {
    pub fn load(workspace_dir: &Path) -> Result<Self> {
        let config_path = workspace_dir.join("agent-loop.toml");
        let config = if config_path.exists() {
            let contents = fs::read_to_string(&config_path)
                .with_context(|| format!("Failed to read config file at {:?}", config_path))?;
            toml::from_str::<AgentLoopConfig>(&contents)
                .with_context(|| format!("Failed to parse config file at {:?}", config_path))?
        } else {
            // Default config
            AgentLoopConfig {
                agent_engines: default_agent_engines(),
                container_engine: default_container_engine(),
                check_cmd: default_check_cmd(),
                check_scope: default_check_scope(),
                deepseek_cmd: default_deepseek_cmd(),
            }
        };
        config
            .validate()
            .with_context(|| format!("Invalid configuration at {:?}", config_path))?;
        Ok(config)
    }

    /// Reject configurations that would silently break the loop, most notably a
    /// blank `check_cmd` (which becomes a no-op green gate: `sh -c ""` exits 0).
    pub fn validate(&self) -> Result<()> {
        if self.agent_engines.is_empty() {
            bail!("agent_engines must list at least one engine");
        }
        if self.agent_engines.iter().any(|e| e.trim().is_empty()) {
            bail!("agent_engines must not contain blank entries");
        }
        if self.check_cmd.trim().is_empty() {
            bail!("check_cmd must not be blank (a blank green gate always passes)");
        }
        if let Some(cmd) = &self.deepseek_cmd
            && cmd.trim().is_empty()
        {
            bail!("deepseek_cmd must not be blank when set; omit it to disable the fallback");
        }
        Ok(())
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
        assert_eq!(config.check_scope, CheckScope::EachRepo);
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
check_scope = "agent_cwd"
"#,
        )
        .unwrap();

        let config = AgentLoopConfig::load(temp.path()).unwrap();

        assert_eq!(config.agent_engines, vec!["one", "two"]);
        assert_eq!(config.container_engine, "docker");
        assert_eq!(config.check_cmd, "cargo test");
        assert_eq!(config.check_scope, CheckScope::AgentCwd);
        assert!(config.deepseek_cmd.is_some());
    }

    #[test]
    fn load_rejects_blank_check_cmd() {
        let temp = temp_dir("agent-loop-config-blank-check");
        std::fs::write(temp.join("agent-loop.toml"), "check_cmd = \"   \"\n").unwrap();

        let err = AgentLoopConfig::load(temp.path()).unwrap_err();

        assert!(format!("{err:#}").contains("check_cmd must not be blank"));
    }

    #[test]
    fn load_rejects_empty_agent_engines() {
        let temp = temp_dir("agent-loop-config-empty-engines");
        std::fs::write(temp.join("agent-loop.toml"), "agent_engines = []\n").unwrap();

        let err = AgentLoopConfig::load(temp.path()).unwrap_err();

        assert!(format!("{err:#}").contains("agent_engines must list at least one engine"));
    }

    #[test]
    fn load_rejects_blank_deepseek_cmd() {
        let temp = temp_dir("agent-loop-config-blank-deepseek");
        std::fs::write(temp.join("agent-loop.toml"), "deepseek_cmd = \"\"\n").unwrap();

        let err = AgentLoopConfig::load(temp.path()).unwrap_err();

        assert!(format!("{err:#}").contains("deepseek_cmd must not be blank"));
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
