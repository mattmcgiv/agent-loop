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
