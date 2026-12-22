use axum::{
    extract::{Query, State},
    http::{header, StatusCode, Uri},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{delete, get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::convert::Infallible;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;

use crate::embedder::Embedder;
use crate::ingest::{ingest_directory, WatchManager};
use crate::rag::{stream_rag_response, LlmConfig};
use crate::search::{execute_search, validate_path_in_roots, SearchRequest};
use crate::store::Store;

const MAX_SERVED_FILE_BYTES: u64 = 25 * 1024 * 1024;
const CONSOLE_CSP: &str = "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'";

pub struct AppState {
    pub store: Arc<Store>,
    pub embedder: Arc<dyn Embedder>,
    pub watcher: Arc<WatchManager>,
    pub static_dir: PathBuf,
    pub llm_config: LlmConfig,
    pub started_at: Instant,
}

#[derive(Debug, Deserialize)]
pub struct DirectoryRequest {
    pub directory: String,
}

#[derive(Debug, Deserialize)]
pub struct FileQuery {
    pub path: String,
}

#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: String,
}

fn json_error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(ErrorResponse { error: msg.into() })).into_response()
}

fn search_error_response(err: anyhow::Error) -> Response {
    let msg = err.to_string();
    if msg.contains("forbidden") || msg.contains("outside authorized") {
        json_error(StatusCode::FORBIDDEN, msg)
    } else {
        json_error(StatusCode::BAD_REQUEST, msg)
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/api/health", get(health_handler))
        .route("/api/ingest", post(ingest_handler))
        .route("/api/watch", post(watch_start_handler))
        .route("/api/watch", delete(watch_stop_handler))
        .route("/api/search", post(search_handler))
        .route("/api/ask", post(ask_handler))
        .route("/api/file", get(file_handler))
        .route("/api/index", delete(clear_index_handler))
        .fallback(static_handler)
        .with_state(state)
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Response {
    let stats = match state.store.stats() {
        Ok(s) => s,
        Err(err) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed reading index stats: {err}"),
            );
        }
    };
    let llm_configured = state
        .llm_config
        .base_url
        .as_deref()
        .map(str::trim)
        .map(|s| !s.is_empty())
        .unwrap_or(false);

    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "uptime_secs": state.started_at.elapsed().as_secs(),
        "models": state.embedder.model_status(),
        "index": stats,
        "watcher": state.watcher.status(),
        "llm": {
            "configured": llm_configured,
            "model": if llm_configured {
                state.llm_config.model.as_str()
            } else {
                "offline-extractive"
            }
        }
    }))
    .into_response()
}

async fn ingest_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DirectoryRequest>,
) -> Response {
    let dir = req.directory.trim().to_string();
    if dir.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "directory must not be empty");
    }

    let store = Arc::clone(&state.store);
    let embedder = Arc::clone(&state.embedder);
    let result =
        tokio::task::spawn_blocking(move || ingest_directory(Path::new(&dir), &store, embedder.as_ref()))
            .await;

    match result {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(err)) => json_error(StatusCode::BAD_REQUEST, err.to_string()),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("ingest task panicked: {err}"),
        ),
    }
}

async fn watch_start_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DirectoryRequest>,
) -> Response {
    let dir = req.directory.trim().to_string();
    if dir.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "directory must not be empty");
    }

    let store = Arc::clone(&state.store);
    let embedder = Arc::clone(&state.embedder);
    let watcher = Arc::clone(&state.watcher);
    let dir_path = PathBuf::from(&dir);

    let result = tokio::task::spawn_blocking(move || {
        let initial = ingest_directory(&dir_path, &store, embedder.as_ref())?;
        let status = watcher.start(&dir_path)?;
        Ok::<_, anyhow::Error>((status, initial))
    })
    .await;

    match result {
        Ok(Ok((status, initial))) => Json(json!({
            "active": status.active,
            "directory": status.directory,
            "started_at": status.started_at,
            "last_sync_at": status.last_sync_at,
            "events_processed": status.events_processed,
            "initial_ingest": initial,
        }))
        .into_response(),
        Ok(Err(err)) => json_error(StatusCode::BAD_REQUEST, err.to_string()),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("watch task panicked: {err}"),
        ),
    }
}

async fn watch_stop_handler(State(state): State<Arc<AppState>>) -> Response {
    let status = state.watcher.stop();
    Json(status).into_response()
}

async fn search_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SearchRequest>,
) -> Response {
    let store = Arc::clone(&state.store);
    let embedder = Arc::clone(&state.embedder);
    let result = tokio::task::spawn_blocking(move || execute_search(&req, &store, embedder.as_ref()))
        .await;

    match result {
        Ok(Ok(resp)) => Json(resp).into_response(),
        Ok(Err(err)) => search_error_response(err),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("search task panicked: {err}"),
        ),
    }
}

async fn ask_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SearchRequest>,
) -> Response {
    let query = req.query.trim().to_string();
    if query.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "query must not be empty");
    }

    let store = Arc::clone(&state.store);
    let embedder = Arc::clone(&state.embedder);
    let search_res =
        tokio::task::spawn_blocking(move || execute_search(&req, &store, embedder.as_ref())).await;

    let search_resp = match search_res {
        Ok(Ok(resp)) => resp,
        Ok(Err(err)) => return search_error_response(err),
        Err(err) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("rag retrieval panicked: {err}"),
            );
        }
    };

    let (tx, rx) = mpsc::channel(64);
    let llm_config = state.llm_config.clone();
    tokio::spawn(async move {
        stream_rag_response(query, search_resp, llm_config, tx).await;
    });

    let stream = ReceiverStream::new(rx).map(|msg| {
        Ok::<Event, Infallible>(Event::default().event(msg.event).data(msg.data))
    });

    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

/// Safely serve indexed file previews / image thumbnails strictly restricted
/// to canonicalized ingested root directories (rejects `..` and symlink escapes with 403).
async fn file_handler(
    State(state): State<Arc<AppState>>,
    Query(params): Query<FileQuery>,
) -> Response {
    let roots = match state.store.list_roots() {
        Ok(r) => r,
        Err(err) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed reading authorized roots: {err}"),
            );
        }
    };

    let raw_path = params.path.trim();
    if raw_path.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "path parameter is required");
    }

    // Explicit pre-check so `..` always returns 403 even if target doesn't exist.
    if raw_path.contains('\0')
        || Path::new(raw_path)
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return json_error(StatusCode::FORBIDDEN, "path traversal forbidden");
    }

    let canonical = match validate_path_in_roots(raw_path, &roots) {
        Ok(p) => p,
        Err(err) => {
            let msg = err.to_string();
            if msg.contains("does not exist") {
                return json_error(StatusCode::NOT_FOUND, msg);
            }
            return json_error(StatusCode::FORBIDDEN, msg);
        }
    };

    if !canonical.is_file() {
        return json_error(StatusCode::NOT_FOUND, "target is not a file");
    }

    match tokio::fs::metadata(&canonical).await {
        Ok(meta) if meta.len() > MAX_SERVED_FILE_BYTES => {
            return json_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!("file exceeds {MAX_SERVED_FILE_BYTES}-byte preview limit"),
            );
        }
        Ok(_) => {}
        Err(err) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed inspecting file: {err}"),
            );
        }
    }

    match tokio::fs::read(&canonical).await {
        Ok(bytes) => {
            let mime = mime_guess::from_path(&canonical).first_or_octet_stream();
            (
                StatusCode::OK,
                [
                    (header::CONTENT_TYPE, mime.as_ref().to_string()),
                    (header::CONTENT_SECURITY_POLICY, "sandbox".to_string()),
                    (header::X_CONTENT_TYPE_OPTIONS, "nosniff".to_string()),
                    (header::CACHE_CONTROL, "private, max-age=300".to_string()),
                ],
                bytes,
            )
                .into_response()
        }
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed reading file: {err}"),
        ),
    }
}

async fn clear_index_handler(State(state): State<Arc<AppState>>) -> Response {
    let watcher = state.watcher.stop();
    if let Err(err) = state.store.clear() {
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed clearing index: {err}"),
        );
    }
    let index = match state.store.stats() {
        Ok(s) => s,
        Err(err) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed reading cleared stats: {err}"),
            );
        }
    };
    Json(json!({
        "cleared": true,
        "index": index,
        "watcher": watcher,
    }))
    .into_response()
}

/// Serve static assets from `static_dir`, returning true HTTP 404 for missing
/// assets (`.css`, `.js`, `.woff2`, `/styles/*`, or any nonexistent path).
async fn static_handler(State(state): State<Arc<AppState>>, uri: Uri) -> Response {
    let req_path = uri.path();
    let trimmed = req_path.trim_start_matches('/');
    let rel = if trimmed.is_empty() {
        "index.html"
    } else {
        trimmed
    };

    if rel.contains('\0')
        || rel.contains('\\')
        || Path::new(rel)
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return json_error(StatusCode::FORBIDDEN, "invalid static path");
    }

    let base_canonical = match state.static_dir.canonicalize() {
        Ok(b) => b,
        Err(_) => return (StatusCode::NOT_FOUND, "static directory not found").into_response(),
    };
    let target = state.static_dir.join(rel);
    let target_canonical = match target.canonicalize() {
        Ok(t) => t,
        Err(_) => return (StatusCode::NOT_FOUND, "not found").into_response(),
    };

    if !target_canonical.starts_with(&base_canonical) || !target_canonical.is_file() {
        return (StatusCode::NOT_FOUND, "not found").into_response();
    }

    match tokio::fs::read(&target_canonical).await {
        Ok(bytes) => {
            let mime = mime_guess::from_path(&target_canonical).first_or_octet_stream();
            (
                StatusCode::OK,
                [
                    (header::CONTENT_TYPE, mime.as_ref().to_string()),
                    (header::CONTENT_SECURITY_POLICY, CONSOLE_CSP.to_string()),
                    (header::X_FRAME_OPTIONS, "DENY".to_string()),
                    (header::X_CONTENT_TYPE_OPTIONS, "nosniff".to_string()),
                ],
                bytes,
            )
                .into_response()
        }
        Err(_) => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::MockEmbedder;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use std::fs;
    use tower::ServiceExt;

    fn test_app() -> (Router, tempfile::TempDir, tempfile::TempDir) {
        let data_dir = tempfile::tempdir().unwrap();
        let static_dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(static_dir.path().join("styles")).unwrap();
        fs::write(static_dir.path().join("index.html"), "<h1>Kestrel</h1>").unwrap();
        fs::write(static_dir.path().join("styles/base.css"), "body{}").unwrap();

        let store = Arc::new(Store::open(&data_dir.path().join("kestrel.db")).unwrap());
        let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder::new());
        let watcher = Arc::new(WatchManager::new(Arc::clone(&store), Arc::clone(&embedder)));

        let state = Arc::new(AppState {
            store,
            embedder,
            watcher,
            static_dir: static_dir.path().to_path_buf(),
            llm_config: LlmConfig::default(),
            started_at: Instant::now(),
        });

        (build_router(state), data_dir, static_dir)
    }

    #[tokio::test]
    async fn full_api_lifecycle_and_security_guards() {
        let (app, _data_dir, _static_dir) = test_app();
        let corpus_dir = tempfile::tempdir().unwrap();
        let secret_dir = tempfile::tempdir().unwrap();

        let md_path = corpus_dir.path().join("architecture.md");
        fs::write(
            &md_path,
            "# Architecture\n\n## Vector Store\nBinary f32 BLOB storage in SQLite WAL mode.\n",
        )
        .unwrap();

        let img_path = corpus_dir.path().join("diagram.png");
        image::RgbImage::from_fn(16, 16, |x, y| image::Rgb([x as u8 * 10, y as u8 * 10, 200]))
            .save(&img_path)
            .unwrap();

        // Symlink inside corpus pointing to secret file outside corpus -> must return 403.
        let secret_file = secret_dir.path().join("secret.txt");
        fs::write(&secret_file, "TOP_SECRET").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&secret_file, corpus_dir.path().join("escape_link.txt"))
            .unwrap();

        // 1. Health check.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let health: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(health["status"], "ok");
        assert_eq!(health["models"]["backend"], "mock");

        // 2. Ingest corpus.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/ingest")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "directory": corpus_dir.path() }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let ingest: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(ingest["added"], 2);
        assert_eq!(ingest["images_indexed"], 1);

        // 3. Hybrid search.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/search")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "query": "SQLite WAL BLOB",
                            "modality": "all",
                            "top_k": 5,
                            "rerank": true,
                            "weights": { "bm25": 1.0, "dense": 1.0, "clip": 0.6 }
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let search: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(search["reranked"], true);
        assert!(search["hits"].as_array().unwrap().len() >= 1);
        assert!(search["latency"]["total_ms"].as_f64().unwrap() >= 0.0);

        // 4. Ask (SSE streaming grounded citations).
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/ask")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "query": "How does Kestrel store vectors?", "top_k": 3 }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp
            .headers()
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert!(ct.contains("text/event-stream"));
        let sse_body = resp.into_body().collect().await.unwrap().to_bytes();
        let sse_text = String::from_utf8_lossy(&sse_body);
        assert!(sse_text.contains("event: retrieval"));
        assert!(sse_text.contains("event: prompt"));
        assert!(sse_text.contains("event: token"));
        assert!(sse_text.contains("event: done"));

        // 5. Safe /api/file serving for indexed image.
        let encoded_ok = format!(
            "/api/file?path={}",
            img_path.to_string_lossy().replace('/', "%2F")
        );
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(encoded_ok).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(header::CONTENT_TYPE).unwrap(), "image/png");

        // 6. Path traversal with `..` rejected with 403.
        let trav = format!(
            "/api/file?path={}/../secret.txt",
            corpus_dir.path().to_string_lossy()
        );
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(trav).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // 7. Outside-root absolute path rejected with 403.
        let outside = format!("/api/file?path={}", secret_file.to_string_lossy());
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(outside).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // 8. Symlink escape rejected with 403.
        #[cfg(unix)]
        {
            let link_uri = format!(
                "/api/file?path={}",
                corpus_dir.path().join("escape_link.txt").to_string_lossy()
            );
            let resp = app
                .clone()
                .oneshot(Request::builder().uri(link_uri).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        }

        // 9. Missing static assets return true HTTP 404; root sets CSP + X-Frame-Options.
        let root_resp = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(root_resp.status(), StatusCode::OK);
        assert!(root_resp.headers().get(header::CONTENT_SECURITY_POLICY).is_some());
        assert_eq!(root_resp.headers().get(header::X_FRAME_OPTIONS).unwrap(), "DENY");
        assert!(root_resp.headers().get(header::ACCESS_CONTROL_ALLOW_ORIGIN).is_none());

        for missing in ["/styles/missing.css", "/missing.js", "/fonts/inter.woff2"] {
            let resp = app
                .clone()
                .oneshot(Request::builder().uri(missing).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::NOT_FOUND, "expected 404 for {missing}");
        }

        // 9b. /api/file sets sandbox CSP and nosniff; /api/ask returns 403 on image_path traversal.
        let safe_file_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/file?path={}", img_path.to_string_lossy().replace('/', "%2F")))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(safe_file_resp.status(), StatusCode::OK);
        assert_eq!(safe_file_resp.headers().get(header::CONTENT_SECURITY_POLICY).unwrap(), "sandbox");
        assert_eq!(safe_file_resp.headers().get(header::X_CONTENT_TYPE_OPTIONS).unwrap(), "nosniff");

        let ask_trav = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/ask")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "query": "describe image",
                            "image_path": format!("{}/../secret.txt", corpus_dir.path().display())
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ask_trav.status(), StatusCode::FORBIDDEN);

        // 10. Clear index resets counts to 0.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri("/api/index")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let cleared: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(cleared["cleared"], true);
        assert_eq!(cleared["index"]["file_count"], 0);
        assert_eq!(cleared["index"]["chunk_count"], 0);
    }
}
