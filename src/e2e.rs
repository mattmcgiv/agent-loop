use crate::config::AgentLoopConfig;
use crate::queue::QueueStore;
use anyhow::Result;
use std::path::Path;
use tracing::info;

pub async fn run_e2e_loop(
    _config: &AgentLoopConfig,
    _store: &QueueStore,
    passes: usize,
    workers: usize,
    _workspace_dir: &Path,
) -> Result<()> {
    info!(
        "E2E loop running with passes={} workers={}",
        passes, workers
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AgentLoopConfig;
    use crate::queue::QueueStore;
    use crate::test_utils::temp_dir;

    #[tokio::test]
    async fn e2e_loop_stub_returns_success_for_requested_parallelism() {
        let temp = temp_dir("agent-loop-e2e");
        let config = AgentLoopConfig::load(temp.path()).unwrap();
        let store = QueueStore::new(temp.path()).unwrap();

        run_e2e_loop(&config, &store, 3, 2, temp.path())
            .await
            .unwrap();
    }
}
