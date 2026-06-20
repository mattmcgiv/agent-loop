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
