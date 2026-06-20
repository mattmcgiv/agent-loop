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
