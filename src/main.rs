use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use std::env;
use std::path::PathBuf;
use std::time::Duration;
use tracing::{Level, info, warn};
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
#[cfg(test)]
mod test_utils;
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
    init_tracing();
    let cli = Cli::parse();
    spawn_shutdown_listener();
    run_cli(cli, env::current_dir()?).await
}

/// On SIGINT/SIGTERM, request a cooperative shutdown so the loops exit between
/// stages (releasing leases) instead of being killed mid-stage. Runs on a
/// separate runtime task so it fires even while a sync loop blocks a worker.
fn spawn_shutdown_listener() {
    tokio::spawn(async {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigint = match signal(SignalKind::interrupt()) {
            Ok(s) => s,
            Err(_) => return,
        };
        let mut sigterm = match signal(SignalKind::terminate()) {
            Ok(s) => s,
            Err(_) => return,
        };
        tokio::select! {
            _ = sigint.recv() => {}
            _ = sigterm.recv() => {}
        }
        warn!("shutdown signal received; requesting cooperative stop (loops exit between stages)");
        queue::request_shutdown();
    });
}

fn init_tracing() {
    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();
    // Ignore the error when a global subscriber is already set (e.g. when called
    // a second time from tests): initializing tracing must never panic.
    let _ = tracing::subscriber::set_global_default(subscriber);
}

async fn run_cli(cli: Cli, current_dir: PathBuf) -> Result<()> {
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
            // A lease must outlast the agent timeout: otherwise a stage can run
            // past its lease, get force-recovered, and be re-claimed and run by a
            // second worker concurrently. Reject the unsafe combination up front.
            if *agent_timeout_seconds != 0 && *lease_seconds <= *agent_timeout_seconds {
                bail!(
                    "lease_seconds ({lease_seconds}) must exceed agent_timeout_seconds ({agent_timeout_seconds}) so a lease cannot expire while an agent is still running"
                );
            }
            if *agent_timeout_seconds == 0 {
                warn!(
                    "agent_timeout_seconds=0 disables the per-agent timeout; with a finite lease_seconds={lease_seconds} a long stage can outlive its lease (terminal writes stay lease-ownership guarded). Consider a finite timeout."
                );
            }
            let opts = implement_opts(
                *workers,
                *lease_seconds,
                *poll_seconds,
                *agent_timeout_seconds,
                *disable_deepseek_fallback,
                config.deepseek_cmd.clone(),
            );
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

fn implement_opts(
    workers: usize,
    lease_seconds: u64,
    poll_seconds: u64,
    agent_timeout_seconds: u64,
    disable_deepseek_fallback: bool,
    deepseek_cmd: Option<String>,
) -> implement::LoopOpts {
    implement::LoopOpts {
        workers_per_agent: workers,
        lease_seconds,
        poll: Duration::from_secs(poll_seconds),
        timeout: timeout_from_seconds(agent_timeout_seconds),
        fallback_enabled: !disable_deepseek_fallback,
        deepseek_cmd,
    }
}

fn timeout_from_seconds(seconds: u64) -> Option<Duration> {
    if seconds == 0 {
        None
    } else {
        Some(Duration::from_secs(seconds))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::temp_dir;
    use clap::CommandFactory;

    #[test]
    fn cli_parses_all_subcommands() {
        Cli::command().debug_assert();

        let implement = Cli::parse_from([
            "agent-loop",
            "run-implement",
            "--max-total",
            "7",
            "--workers",
            "3",
            "--lease-seconds",
            "99",
            "--poll-seconds",
            "2",
            "--agent-timeout-seconds",
            "0",
            "--disable-deepseek-fallback",
        ]);
        match implement.command {
            Commands::RunImplement {
                max_total,
                workers,
                lease_seconds,
                poll_seconds,
                agent_timeout_seconds,
                disable_deepseek_fallback,
            } => {
                assert_eq!(max_total, 7);
                assert_eq!(workers, 3);
                assert_eq!(lease_seconds, 99);
                assert_eq!(poll_seconds, 2);
                assert_eq!(agent_timeout_seconds, 0);
                assert!(disable_deepseek_fallback);
            }
            _ => panic!("expected run-implement"),
        }

        assert!(matches!(
            Cli::parse_from(["agent-loop", "bootstrap"]).command,
            Commands::Bootstrap
        ));
        assert!(matches!(
            Cli::parse_from(["agent-loop", "run-e2e", "--passes", "2"]).command,
            Commands::RunE2e {
                passes: 2,
                workers: 1
            }
        ));
        assert!(matches!(
            Cli::parse_from(["agent-loop", "run-merge", "--workers", "4"]).command,
            Commands::RunMerge { workers: 4 }
        ));
    }

    #[test]
    fn implement_options_translate_cli_flags() {
        let opts = implement_opts(2, 30, 4, 0, true, Some("deep".to_string()));
        assert_eq!(opts.workers_per_agent, 2);
        assert_eq!(opts.lease_seconds, 30);
        assert_eq!(opts.poll, Duration::from_secs(4));
        assert_eq!(opts.timeout, None);
        assert!(!opts.fallback_enabled);
        assert_eq!(opts.deepseek_cmd.as_deref(), Some("deep"));

        assert_eq!(timeout_from_seconds(12), Some(Duration::from_secs(12)));
    }

    #[tokio::test]
    async fn dispatches_non_bootstrap_commands() {
        let temp = temp_dir("agent-loop-main");
        std::fs::write(
            temp.join("agent-loop.toml"),
            "agent_engines = [\"fake\"]\ncheck_cmd = \"true\"\n",
        )
        .unwrap();

        run_cli(
            Cli {
                command: Commands::RunE2e {
                    passes: 2,
                    workers: 3,
                },
            },
            temp.path().to_path_buf(),
        )
        .await
        .unwrap();

        run_cli(
            Cli {
                command: Commands::RunMerge { workers: 2 },
            },
            temp.path().to_path_buf(),
        )
        .await
        .unwrap();

        run_cli(
            Cli {
                command: Commands::RunImplement {
                    max_total: 1,
                    workers: 1,
                    lease_seconds: 10,
                    poll_seconds: 0,
                    agent_timeout_seconds: 0,
                    disable_deepseek_fallback: true,
                },
            },
            temp.path().to_path_buf(),
        )
        .await
        .unwrap();
    }

    #[test]
    fn run_cli_reports_empty_engine_config() {
        let temp = temp_dir("agent-loop-main-empty-engines");
        std::fs::write(temp.join("agent-loop.toml"), "agent_engines = []\n").unwrap();
        let rt = tokio::runtime::Runtime::new().unwrap();

        let err = rt
            .block_on(run_cli(
                Cli {
                    command: Commands::RunImplement {
                        max_total: 1,
                        workers: 1,
                        lease_seconds: 10,
                        poll_seconds: 0,
                        agent_timeout_seconds: 0,
                        disable_deepseek_fallback: true,
                    },
                },
                temp.path().to_path_buf(),
            ))
            .unwrap_err();

        assert!(format!("{err:#}").contains("agent_engines must list at least one engine"));
    }
}
