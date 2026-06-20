use anyhow::{Context, Result};
use std::path::Path;

pub struct Container {
    engine: String,
}

impl Container {
    pub fn new(engine: &str) -> Self {
        Self {
            engine: engine.to_string(),
        }
    }

    /// Write the `dev/` helper scripts into a worktree:
    /// - `check.sh` mirrors the configured green gate so the agent (and humans)
    ///   can reproduce exactly what the loop checks.
    /// - `up.sh` / `sh.sh` start and exec into a container for isolated work.
    pub fn write_wrappers(&self, target_dir: &Path, check_cmd: &str) -> Result<()> {
        let dev_dir = target_dir.join("dev");
        std::fs::create_dir_all(&dev_dir)
            .with_context(|| format!("Failed to create dev dir at {:?}", dev_dir))?;

        let check_sh = format!("#!/bin/sh\nset -e\n{check_cmd}\n");
        let up_sh = format!(
            "#!/bin/sh\n{} run -d -v $(pwd):/app -w /app alpine sleep infinity\n",
            self.engine
        );
        let sh_sh = format!(
            "#!/bin/sh\n{} exec -it $(cat .container_id) /bin/sh\n",
            self.engine
        );

        let files = [("check.sh", check_sh), ("up.sh", up_sh), ("sh.sh", sh_sh)];
        for (name, contents) in &files {
            std::fs::write(dev_dir.join(name), contents)
                .with_context(|| format!("Failed to write dev/{name}"))?;
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for (name, _) in &files {
                let path = dev_dir.join(name);
                let mut perms = std::fs::metadata(&path)?.permissions();
                perms.set_mode(0o755);
                std::fs::set_permissions(&path, perms)?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::temp_dir;

    #[test]
    fn write_wrappers_creates_executable_dev_scripts() {
        let temp = temp_dir("agent-loop-container");
        let container = Container::new("docker");

        container.write_wrappers(temp.path(), "cargo test").unwrap();

        let check = std::fs::read_to_string(temp.join("dev/check.sh")).unwrap();
        let up = std::fs::read_to_string(temp.join("dev/up.sh")).unwrap();
        let sh = std::fs::read_to_string(temp.join("dev/sh.sh")).unwrap();

        assert_eq!(check, "#!/bin/sh\nset -e\ncargo test\n");
        assert!(up.contains("docker run -d"));
        assert!(up.contains("-v $(pwd):/app"));
        assert!(sh.contains("docker exec -it $(cat .container_id) /bin/sh"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for name in ["check.sh", "up.sh", "sh.sh"] {
                let mode = std::fs::metadata(temp.join(format!("dev/{name}")))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777;
                assert_eq!(mode, 0o755);
            }
        }
    }
}
