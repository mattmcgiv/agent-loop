use anyhow::{Context, Result};
use std::io::IsTerminal;
use std::path::Path;
use std::process::{Command, Stdio};
use tracing::info;

pub struct AgentExecutor {
    engine: String,
}

impl AgentExecutor {
    pub fn new(engine: &str) -> Self {
        Self {
            engine: engine.to_string(),
        }
    }

    pub fn run(&self, prompt: &str, cwd: &Path) -> Result<()> {
        info!("Running agent '{}' in {:?}", self.engine, cwd);

        let escaped = prompt.replace('\'', "'\\''");
        let agent_cmd = match self.engine.as_str() {
            "c" => format!("c '{escaped}'"),
            "cl" => format!("cl -p --effort max '{escaped}'"),
            "ag" => format!("ag '{escaped}'"), // ag is aliased to agy
            other => format!("{other} '{escaped}'"),
        };

        // The agent CLIs behave best with a pty, so when we have a real terminal
        // we wrap the command in `script` to emulate one. But `script` itself
        // requires a controlling terminal — in a headless/piped/CI context it
        // fails with "tcgetattr/ioctl: Operation not supported on socket" and
        // every agent invocation would die. So when stdout is not a terminal we
        // run the login shell directly (aliases still load via `zsh -lic`).
        let mut cmd = if std::io::stdout().is_terminal() {
            let mut c = Command::new("script");
            #[cfg(target_os = "macos")]
            c.args(["-q", "/dev/null", "zsh", "-lic", &agent_cmd]);
            #[cfg(not(target_os = "macos"))]
            c.args(["-q", "-c", &agent_cmd, "/dev/null"]);
            c
        } else {
            let mut c = Command::new("zsh");
            c.args(["-lic", &agent_cmd]);
            c
        };

        let status = cmd
            .current_dir(cwd)
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .with_context(|| format!("Failed to execute agent engine: {}", self.engine))?;

        if !status.success() {
            anyhow::bail!("Agent {} exited with non-zero status", self.engine);
        }

        Ok(())
    }
}
