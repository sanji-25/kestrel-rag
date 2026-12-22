use anyhow::{Context, Result};
use clap::Parser;
use kestrel::api::{build_router, AppState};
use kestrel::embedder::{Embedder, FastEmbedEngine, MockEmbedder};
use kestrel::ingest::{ingest_directory, WatchManager};
use kestrel::rag::LlmConfig;
use kestrel::store::Store;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "kestrel",
    version,
    about = "Kestrel — Local-first Multimodal Semantic Search & Hybrid RAG Engine"
)]
struct Cli {
    /// TCP port to listen on
    #[arg(long, env = "PORT", default_value_t = 8090)]
    port: u16,

    /// Bind host address
    #[arg(long, env = "HOST", default_value = "127.0.0.1")]
    host: String,

    /// SQLite database path (WAL + FTS5)
    #[arg(long, env = "KESTREL_DB_PATH", default_value = "data/kestrel.db")]
    db: PathBuf,

    /// Directory containing Kestrel Console static assets
    #[arg(long, env = "KESTREL_STATIC_DIR")]
    static_dir: Option<PathBuf>,

    /// ONNX model cache directory for fastembed
    #[arg(
        long,
        env = "KESTREL_MODEL_CACHE",
        default_value = ".fastembed_cache"
    )]
    cache_dir: PathBuf,

    /// Embedder backend: "fastembed" (ONNX) or "mock" (offline deterministic)
    #[arg(long, env = "KESTREL_EMBEDDER", default_value = "fastembed")]
    embedder: String,

    /// Preload all ONNX models on startup instead of lazy loading
    #[arg(long, env = "KESTREL_PRELOAD_MODELS", default_value_t = false)]
    preload_models: bool,

    /// Optional directory to ingest on startup
    #[arg(long, env = "KESTREL_INGEST_DIR")]
    ingest: Option<PathBuf>,

    /// Optional directory to watch live on startup
    #[arg(long, env = "KESTREL_WATCH_DIR")]
    watch: Option<PathBuf>,

    /// OpenAI-compatible LLM base URL (e.g. http://localhost:11434/v1)
    #[arg(long, env = "LLM_BASE_URL")]
    llm_base_url: Option<String>,

    /// LLM model identifier passed to LLM_BASE_URL
    #[arg(long, env = "LLM_MODEL", default_value = "llama3.2")]
    llm_model: String,

    /// Optional bearer token for LLM_BASE_URL
    #[arg(long, env = "LLM_API_KEY")]
    llm_api_key: Option<String>,

    /// Optional API key protecting all /api/* routes except /api/health
    #[arg(long, env = "KESTREL_API_KEY")]
    api_key: Option<String>,
}

fn resolve_static_dir(configured: Option<PathBuf>) -> PathBuf {
    if let Some(p) = configured {
        return p;
    }
    for candidate in ["static", "rust/static"] {
        let p = PathBuf::from(candidate);
        if p.join("index.html").is_file() {
            return p;
        }
    }
    PathBuf::from("static")
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("kestrel=info,tower_http=info")),
        )
        .init();

    let cli = Cli::parse();
    let static_dir = resolve_static_dir(cli.static_dir);
    if !static_dir.join("index.html").is_file() {
        tracing::warn!(
            static_dir = %static_dir.display(),
            "index.html not found; UI routes will return 404 until static assets exist"
        );
    }

    let store = Arc::new(Store::open(&cli.db)?);
    let journal = store.journal_mode().unwrap_or_else(|_| "unknown".into());
    tracing::info!(
        db = %cli.db.display(),
        journal_mode = %journal,
        "initialized SQLite FTS5 hybrid store"
    );

    let embedder: Arc<dyn Embedder> = match cli.embedder.to_ascii_lowercase().as_str() {
        "mock" => {
            tracing::warn!("running with deterministic MockEmbedder (offline mode)");
            Arc::new(MockEmbedder::new())
        }
        "fastembed" | "onnx" => {
            let engine = Arc::new(FastEmbedEngine::new(cli.cache_dir.clone()));
            if cli.preload_models {
                tracing::info!("preloading ONNX models into {}", cli.cache_dir.display());
                engine.preload_all()?;
            }
            engine
        }
        other => anyhow::bail!("unsupported embedder backend '{other}' (expected 'fastembed' or 'mock')"),
    };

    let watcher = Arc::new(WatchManager::new(Arc::clone(&store), Arc::clone(&embedder)));

    if let Some(ref dir) = cli.ingest {
        tracing::info!(dir = %dir.display(), "running startup ingestion");
        let report = ingest_directory(dir, &store, embedder.as_ref())?;
        tracing::info!(?report, "startup ingestion complete");
    }

    if let Some(ref dir) = cli.watch {
        tracing::info!(dir = %dir.display(), "starting startup directory watch");
        watcher.start(dir)?;
    }

    let llm_config = LlmConfig {
        base_url: cli.llm_base_url,
        model: cli.llm_model,
        api_key: cli.llm_api_key,
    };

    let api_key = cli
        .api_key
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty());
    let is_loopback = matches!(cli.host.as_str(), "127.0.0.1" | "localhost" | "::1");
    if api_key.is_some() {
        tracing::info!("KESTREL_API_KEY enabled: protecting all /api/* routes except /api/health");
    } else if !is_loopback {
        tracing::warn!(
            host = %cli.host,
            "binding non-loopback address without KESTREL_API_KEY — place TLS/auth in front before exposing publicly"
        );
    }

    let state = Arc::new(AppState {
        store,
        embedder,
        watcher: Arc::clone(&watcher),
        static_dir: static_dir.clone(),
        llm_config,
        api_key,
        started_at: Instant::now(),
    });

    let app = build_router(state);
    let addr: SocketAddr = format!("{}:{}", cli.host, cli.port)
        .parse()
        .context("invalid bind host/port")?;
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed binding to {addr}"))?;

    tracing::info!(
        url = %format!("http://{addr}"),
        static_dir = %static_dir.display(),
        embedder = %cli.embedder,
        "Kestrel server listening"
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("server exited with error")?;

    watcher.stop();
    tracing::info!("Kestrel shutdown complete");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("received shutdown signal");
}
