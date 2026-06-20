use anyhow::Result;
use clap::{Parser, Subcommand};
use std::env;
use tracing::{Level, info};
use tracing_subscriber::FmtSubscriber;

mod agents;
mod bootstrap;
mod config;
mod container;
mod e2e;
mod implement;
mod merge;
mod state;
mod workspace;

use config::AgentLoopConfig;
use state::StateManager;

#[derive(Parser)]
#[command(name = "agent-loop", about = "AI Agent Development Loop")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Bootstrap agent-loop.toml using codex based on project structure
    Bootstrap,
    /// Implementation loop: implement tasks in isolated worktrees
    RunImplement {
        /// Maximum number of parallel tasks
        #[arg(long, default_value_t = 1)]
        max_total: usize,
    },
    /// E2E test loop: validate done items
    RunE2e {
        /// Number of passes for each task
        #[arg(long, default_value_t = 1)]
        passes: usize,
        /// Maximum number of parallel workers
        #[arg(long, default_value_t = 1)]
        workers: usize,
    },
    /// Merge tournament: combine local branches
    RunMerge {
        /// Maximum number of parallel workers
        #[arg(long, default_value_t = 1)]
        workers: usize,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();
    tracing::subscriber::set_global_default(subscriber).expect("setting default subscriber failed");

    let cli = Cli::parse();

    let current_dir = env::current_dir()?;
    let config = AgentLoopConfig::load(&current_dir)?;
    let mut state_manager = StateManager::new(&current_dir)?;

    match &cli.command {
        Commands::Bootstrap => {
            info!("Bootstrapping project configuration with Codex...");
            bootstrap::run_bootstrap(&current_dir)?;
        }
        Commands::RunImplement { max_total } => {
            info!("Starting implementation loop with max_total={}", max_total);
            let tasks = state_manager.load_tasks()?;
            info!("Loaded {} tasks to implement", tasks.len());
            implement::run_implement_loop(
                &config,
                &mut state_manager,
                tasks,
                *max_total,
                &current_dir,
            )
            .await?;
        }
        Commands::RunE2e { passes, workers } => {
            info!(
                "Starting E2E loop with passes={} workers={}",
                passes, workers
            );
            e2e::run_e2e_loop(&config, &mut state_manager, *passes, *workers, &current_dir).await?;
        }
        Commands::RunMerge { workers } => {
            info!("Starting merge loop with workers={}", workers);
            merge::run_merge_loop(&config, &mut state_manager, *workers, &current_dir).await?;
        }
    }

    Ok(())
}
