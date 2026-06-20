use anyhow::Result;
use clap::{Parser, Subcommand};
use std::env;
use std::time::Duration;
use tracing::{Level, info};
use tracing_subscriber::FmtSubscriber;

mod agents;
mod bootstrap;
mod config;
mod container;
mod e2e;
mod implement;
mod merge;
mod queue;
mod state;
mod workspace;

use config::AgentLoopConfig;
use queue::QueueStore;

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
    /// Implementation loop: implement tasks through implement -> review -> fix
    RunImplement {
        /// Maximum number of queued tasks to assign to this batch
        #[arg(long, default_value_t = 1)]
        max_total: usize,
        /// Worker threads per engine
        #[arg(long, default_value_t = 1)]
        workers: usize,
        /// Lease duration before a stuck stage is recovered (seconds)
        #[arg(long, default_value_t = 12 * 60 * 60)]
        lease_seconds: u64,
        /// Poll interval when idle waiting for work (seconds)
        #[arg(long, default_value_t = 5)]
        poll_seconds: u64,
        /// Per-agent timeout (seconds); 0 disables
        #[arg(long, default_value_t = 6 * 60 * 60)]
        agent_timeout_seconds: u64,
        /// Disable the deepseek fallback for blocked agents
        #[arg(long, default_value_t = false)]
        disable_deepseek_fallback: bool,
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
    let store = QueueStore::new(&current_dir)?;

    match &cli.command {
        Commands::Bootstrap => {
            info!("Bootstrapping project configuration with Codex...");
            bootstrap::run_bootstrap(&current_dir)?;
        }
        Commands::RunImplement {
            max_total,
            workers,
            lease_seconds,
            poll_seconds,
            agent_timeout_seconds,
            disable_deepseek_fallback,
        } => {
            info!(
                "Starting implementation loop (max_total={} workers/engine={})",
                max_total, workers
            );
            let opts = implement::LoopOpts {
                workers_per_agent: *workers,
                lease_seconds: *lease_seconds,
                poll: Duration::from_secs(*poll_seconds),
                timeout: if *agent_timeout_seconds == 0 {
                    None
                } else {
                    Some(Duration::from_secs(*agent_timeout_seconds))
                },
                fallback_enabled: !*disable_deepseek_fallback,
                deepseek_cmd: config.deepseek_cmd.clone(),
            };
            implement::run_implement_loop(&config, &store, *max_total, opts, &current_dir)?;
        }
        Commands::RunE2e { passes, workers } => {
            info!(
                "Starting E2E loop with passes={} workers={}",
                passes, workers
            );
            e2e::run_e2e_loop(&config, &store, *passes, *workers, &current_dir).await?;
        }
        Commands::RunMerge { workers } => {
            info!("Starting merge loop with workers={}", workers);
            merge::run_merge_loop(&config, &store, *workers, &current_dir).await?;
        }
    }

    Ok(())
}
