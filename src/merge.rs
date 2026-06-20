use crate::config::AgentLoopConfig;
use crate::queue::QueueStore;
use anyhow::Result;
use std::path::Path;
use tracing::info;

pub async fn run_merge_loop(
    _config: &AgentLoopConfig,
    _store: &QueueStore,
    workers: usize,
    _workspace_dir: &Path,
) -> Result<()> {
    info!("Merge loop running with workers={}", workers);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AgentLoopConfig;
    use crate::queue::QueueStore;
    use crate::test_utils::temp_dir;

    #[tokio::test]
    async fn merge_loop_stub_returns_success_for_worker_count() {
        let temp = temp_dir("agent-loop-merge");
        let config = AgentLoopConfig::load(temp.path()).unwrap();
        let store = QueueStore::new(temp.path()).unwrap();

        run_merge_loop(&config, &store, 4, temp.path())
            .await
            .unwrap();
    }
}
