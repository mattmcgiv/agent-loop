use crate::config::AgentLoopConfig;
use crate::state::StateManager;
use anyhow::Result;
use std::path::Path;
use tracing::info;

pub async fn run_merge_loop(
    _config: &AgentLoopConfig,
    _state_manager: &mut StateManager,
    workers: usize,
    _workspace_dir: &Path,
) -> Result<()> {
    info!("Merge loop running with workers={}", workers);
    Ok(())
}
