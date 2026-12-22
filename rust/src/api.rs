use axum::{
    extract::{Path as AxumPath, Query, Request as AxumRequest, State},
    http::{header, HeaderMap, HeaderValue, StatusCode, Uri},
    middleware::{self, Next},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{delete, get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::convert::Infallible;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;

use crate::embedder::Embedder;
use crate::ingest::{ingest_directory, ingest_directory_with_progress, WatchManager};
use crate::rag::{
    contextualize_query, export_session_markdown, stream_rag_response, HistoryTurn, LlmConfig,
};
use crate::search::{execute_search, validate_path_in_roots, SearchRequest};
use crate::store::Store;

const MAX_SERVED_FILE_BYTES: u64 = 25 * 1024 * 1024;
const SESSION_COOKIE_NAME: &str = "kestrel_session";
const CONSOLE_CSP: &str = "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'";

pub struct AppState {
    pub store: Arc<Store>,
    pub embedder: Arc<dyn Embedder>,
    pub watcher: Arc<WatchManager>,
    pub static_dir: PathBuf,
    pub llm_config: LlmConfig,
    pub api_key: Option<String>,
    pub started_at: Instant,
}

#[derive(Debug, Deserialize)]
pub struct AuthLoginRequest {
    pub api_key: String,
}

#[derive(Debug, Deserialize)]
pub struct DirectoryRequest {
    pub directory: String,
}

#[derive(Debug, Deserialize)]
pub struct WatchStopQuery {
    pub directory: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct SavePresetRequest {
    pub name: String,
    pub config: serde_json::Value,
}

#[derive(Debug, Deserialize)]
pub struct FileQuery {
    pub path: String,
}

#[derive(Debug, Deserialize)]
pub struct FilesListQuery {
    pub modality: Option<String>,
    pub ext: Option<String>,
    pub prefix: Option<String>,
    pub limit: Option<usize>,
    pub offset: Option<usize>,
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

/// Compare byte slices in constant time by hashing both sides to 32 bytes first
/// so neither content nor length leaks via early-exit timing.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let ha = Sha256::digest(a);
    let hb = Sha256::digest(b);
    let mut diff = 0u8;
    for (x, y) in ha.iter().zip(hb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn session_token_for(api_key: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"kestrel-session:");
    hasher.update(api_key.as_bytes());
    hex::encode(hasher.finalize())
}

fn extract_cookie<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|raw| raw.split(';'))
        .find_map(|part| {
            let (k, v) = part.trim().split_once('=')?;
            (k.trim() == name).then(|| v.trim())
        })
}

fn is_authorized(headers: &HeaderMap, configured_key: Option<&str>) -> bool {
    let Some(expected) = configured_key else {
        return true;
    };
    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        if auth.len() >= 7 && auth[..7].eq_ignore_ascii_case("bearer ") {
            if constant_time_eq(auth[7..].trim().as_bytes(), expected.as_bytes()) {
                return true;
            }
        }
    }
    if let Some(x_key) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        if constant_time_eq(x_key.trim().as_bytes(), expected.as_bytes()) {
            return true;
        }
    }
    if let Some(cookie_val) = extract_cookie(headers, SESSION_COOKIE_NAME) {
        let expected_tok = session_token_for(expected);
        if constant_time_eq(cookie_val.as_bytes(), expected_tok.as_bytes()) {
            return true;
        }
    }
    false
}

fn build_session_cookie(value: &str, max_age_secs: u64, headers: &HeaderMap) -> String {
    let is_https = headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.split(',').next().unwrap_or("").trim().eq_ignore_ascii_case("https"))
        .unwrap_or(false);
    let secure = if is_https { "; Secure" } else { "" };
    format!(
        "{SESSION_COOKIE_NAME}={value}; HttpOnly; SameSite=Strict; Path=/; Max-Age={max_age_secs}{secure}"
    )
}

async fn require_api_key(
    State(state): State<Arc<AppState>>,
    req: AxumRequest,
    next: Next,
) -> Response {
    if is_authorized(req.headers(), state.api_key.as_deref()) {
        next.run(req).await
    } else {
        let mut resp = json_error(StatusCode::UNAUTHORIZED, "API key required");
        resp.headers_mut().insert(
            header::WWW_AUTHENTICATE,
            HeaderValue::from_static("Bearer realm=\"kestrel\""),
        );
        resp
    }
}

async fn auth_login_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<AuthLoginRequest>,
) -> Response {
    let Some(expected) = state.api_key.as_deref() else {
        return Json(json!({ "authenticated": true, "auth_required": false })).into_response();
    };
    if !constant_time_eq(req.api_key.trim().as_bytes(), expected.as_bytes()) {
        return json_error(StatusCode::UNAUTHORIZED, "invalid API key");
    }
    let token = session_token_for(expected);
    let cookie = build_session_cookie(&token, 604_800, &headers);
    let mut resp = Json(json!({ "authenticated": true, "auth_required": true })).into_response();
    if let Ok(val) = HeaderValue::from_str(&cookie) {
        resp.headers_mut().insert(header::SET_COOKIE, val);
    }
    resp
}

async fn auth_logout_handler(headers: HeaderMap) -> Response {
    let cookie = build_session_cookie("", 0, &headers);
    let mut resp = Json(json!({ "authenticated": false })).into_response();
    if let Ok(val) = HeaderValue::from_str(&cookie) {
        resp.headers_mut().insert(header::SET_COOKIE, val);
    }
    resp
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let protected_api = Router::new()
        .route("/api/ingest", post(ingest_handler))
        .route("/api/ingest/stream", post(ingest_stream_handler))
        .route("/api/watch", post(watch_start_handler))
        .route("/api/watch", delete(watch_stop_handler))
        .route("/api/search", post(search_handler))
        .route("/api/ask", post(ask_handler))
        .route("/api/file", get(file_handler))
        .route("/api/files", get(files_list_handler))
        .route("/api/chunk/{id}", get(chunk_context_handler))
        .route("/api/analytics", get(analytics_handler))
        .route("/api/presets", get(presets_list_handler).post(preset_save_handler))
        .route("/api/presets/{id}", delete(preset_delete_handler))
        .route("/api/sessions", get(sessions_list_handler))
        .route("/api/sessions/{id}", get(session_get_handler).delete(session_delete_handler))
        .route("/api/sessions/{id}/export", get(session_export_handler))
        .route("/api/index", delete(clear_index_handler))
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            require_api_key,
        ));

    Router::new()
        .route("/api/health", get(health_handler))
        .route("/api/auth/login", post(auth_login_handler))
        .route("/api/auth/logout", post(auth_logout_handler))
        .merge(protected_api)
        .fallback(static_handler)
        .with_state(state)
}

async fn health_handler(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let auth_required = state.api_key.is_some();
    let authenticated = is_authorized(&headers, state.api_key.as_deref());
    if auth_required && !authenticated {
        return Json(json!({
            "status": "ok",
            "version": env!("CARGO_PKG_VERSION"),
            "auth_required": true,
            "authenticated": false
        }))
        .into_response();
    }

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
        "auth_required": auth_required,
        "authenticated": true,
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

async fn ingest_stream_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DirectoryRequest>,
) -> Response {
    let dir = req.directory.trim().to_string();
    if dir.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "directory must not be empty");
    }

    let store = Arc::clone(&state.store);
    let embedder = Arc::clone(&state.embedder);
    let (tx, rx) = mpsc::channel::<Event>(64);

    tokio::task::spawn_blocking(move || {
        let tx_prog = tx.clone();
        let res = ingest_directory_with_progress(
            Path::new(&dir),
            &store,
            embedder.as_ref(),
            move |progress| {
                if let Ok(data) = serde_json::to_string(&progress) {
                    let _ = tx_prog.blocking_send(Event::default().event("progress").data(data));
                }
            },
        );
        match res {
            Ok(report) => {
                if let Ok(data) = serde_json::to_string(&report) {
                    let _ = tx.blocking_send(Event::default().event("done").data(data));
                }
            }
            Err(err) => {
                let data = json!({ "message": err.to_string() }).to_string();
                let _ = tx.blocking_send(Event::default().event("error").data(data));
            }
        }
    });

    let stream = ReceiverStream::new(rx).map(Ok::<Event, Infallible>);
    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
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
            "watchers": status.watchers,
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

async fn watch_stop_handler(
    State(state): State<Arc<AppState>>,
    Query(query): Query<WatchStopQuery>,
) -> Response {
    match query.directory.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(dir) => match state.watcher.stop_path(Path::new(dir)) {
            Ok(status) => Json(status).into_response(),
            Err(err) => json_error(StatusCode::BAD_REQUEST, err.to_string()),
        },
        None => Json(state.watcher.stop()).into_response(),
    }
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
        Ok(Ok(resp)) => {
            if let Err(err) = state.store.record_search(
                &resp.query,
                &resp.modality,
                resp.hits.len(),
                resp.latency.total_ms,
                resp.reranked,
            ) {
                tracing::warn!(error = %err, "failed recording search analytics");
            }
            Json(resp).into_response()
        }
        Ok(Err(err)) => search_error_response(err),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("search task panicked: {err}"),
        ),
    }
}

async fn ask_handler(
    State(state): State<Arc<AppState>>,
    Json(mut req): Json<SearchRequest>,
) -> Response {
    let query = req.query.trim().to_string();
    if query.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "query must not be empty");
    }

    // Resolve or create persistent conversation session and gather prior turns.
    let (session_id, history) = if let Some(sid) = req.session_id {
        match state.store.get_session_messages(sid) {
            Ok(Some((_, msgs))) => {
                let turns: Vec<HistoryTurn> = msgs
                    .into_iter()
                    .map(|m| HistoryTurn {
                        role: m.role,
                        content: m.content,
                    })
                    .collect();
                (sid, turns)
            }
            Ok(None) => return json_error(StatusCode::NOT_FOUND, "session not found"),
            Err(err) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed loading session: {err}"),
                );
            }
        }
    } else {
        let title: String = query.chars().take(72).collect();
        match state.store.create_session(&title) {
            Ok(s) => (s.id, Vec::new()),
            Err(err) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed creating session: {err}"),
                );
            }
        }
    };

    // Use contextualized follow-up query for retrieval while keeping clean original prompt text.
    let retrieval_query = contextualize_query(&query, &history);
    req.query = retrieval_query;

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

    if let Err(err) = state
        .store
        .append_message(session_id, "user", &query, None, None, None)
    {
        tracing::warn!(error = %err, session_id, "failed persisting user RAG message");
    }
    let _ = state.store.record_search(
        &query,
        &search_resp.modality,
        search_resp.hits.len(),
        search_resp.latency.total_ms,
        search_resp.reranked,
    );

    let (tx, rx) = mpsc::channel(64);
    let llm_config = state.llm_config.clone();
    let store_for_stream = Arc::clone(&state.store);
    tokio::spawn(async move {
        stream_rag_response(
            query,
            search_resp,
            llm_config,
            history,
            Some((session_id, store_for_stream)),
            tx,
        )
        .await;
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

async fn files_list_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<FilesListQuery>,
) -> Response {
    let limit = q.limit.unwrap_or(100).clamp(1, 500);
    let offset = q.offset.unwrap_or(0);
    match state.store.list_files(
        q.modality.as_deref(),
        q.ext.as_deref(),
        q.prefix.as_deref(),
        limit,
        offset,
    ) {
        Ok((files, total)) => Json(json!({
            "files": files,
            "total": total,
            "limit": limit,
            "offset": offset,
        }))
        .into_response(),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed listing indexed files: {err}"),
        ),
    }
}

async fn chunk_context_handler(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<i64>,
) -> Response {
    match state.store.get_chunk_context(id) {
        Ok(Some(ctx)) => Json(ctx).into_response(),
        Ok(None) => json_error(StatusCode::NOT_FOUND, "chunk not found"),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed loading chunk context: {err}"),
        ),
    }
}

async fn analytics_handler(State(state): State<Arc<AppState>>) -> Response {
    match state.store.analytics() {
        Ok(report) => Json(report).into_response(),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed computing analytics: {err}"),
        ),
    }
}

async fn presets_list_handler(State(state): State<Arc<AppState>>) -> Response {
    match state.store.list_presets() {
        Ok(presets) => Json(json!({ "presets": presets })).into_response(),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed listing presets: {err}"),
        ),
    }
}

async fn preset_save_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SavePresetRequest>,
) -> Response {
    match state.store.save_preset(&req.name, &req.config) {
        Ok(preset) => Json(preset).into_response(),
        Err(err) => json_error(StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn preset_delete_handler(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<i64>,
) -> Response {
    match state.store.delete_preset(id) {
        Ok(true) => Json(json!({ "deleted": true, "id": id })).into_response(),
        Ok(false) => json_error(StatusCode::NOT_FOUND, "preset not found"),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed deleting preset: {err}"),
        ),
    }
}

async fn sessions_list_handler(State(state): State<Arc<AppState>>) -> Response {
    match state.store.list_sessions(50) {
        Ok(sessions) => Json(json!({ "sessions": sessions })).into_response(),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed listing sessions: {err}"),
        ),
    }
}

async fn session_get_handler(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<i64>,
) -> Response {
    match state.store.get_session_messages(id) {
        Ok(Some((session, messages))) => Json(json!({
            "session": session,
            "messages": messages,
        }))
        .into_response(),
        Ok(None) => json_error(StatusCode::NOT_FOUND, "session not found"),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed loading session: {err}"),
        ),
    }
}

async fn session_delete_handler(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<i64>,
) -> Response {
    match state.store.delete_session(id) {
        Ok(true) => Json(json!({ "deleted": true, "id": id })).into_response(),
        Ok(false) => json_error(StatusCode::NOT_FOUND, "session not found"),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed deleting session: {err}"),
        ),
    }
}

async fn session_export_handler(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<i64>,
) -> Response {
    match state.store.get_session_messages(id) {
        Ok(Some((session, messages))) => {
            let markdown = export_session_markdown(&session.title, &messages);
            let slug = slugify_filename(&session.title);
            let disposition = format!("attachment; filename=\"kestrel-{slug}.md\"");
            (
                StatusCode::OK,
                [
                    (header::CONTENT_TYPE, "text/markdown; charset=utf-8".to_string()),
                    (header::CONTENT_DISPOSITION, disposition),
                    (header::X_CONTENT_TYPE_OPTIONS, "nosniff".to_string()),
                ],
                markdown,
            )
                .into_response()
        }
        Ok(None) => json_error(StatusCode::NOT_FOUND, "session not found"),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed exporting session: {err}"),
        ),
    }
}

fn slugify_filename(raw: &str) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !out.is_empty() {
            out.push('-');
            last_dash = true;
        }
        if out.len() >= 48 {
            break;
        }
    }
    let trimmed = out.trim_end_matches('-');
    if trimmed.is_empty() {
        "session".to_string()
    } else {
        trimmed.to_string()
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
        test_app_with_key(None)
    }

    fn test_app_with_key(api_key: Option<&str>) -> (Router, tempfile::TempDir, tempfile::TempDir) {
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
            api_key: api_key.map(str::to_string),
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

    #[tokio::test]
    async fn explorer_context_analytics_and_multi_turn_session_apis() {
        let (app, _data_dir, _static_dir) = test_app();
        let corpus_dir = tempfile::tempdir().unwrap();
        let code_file = corpus_dir.path().join("engine.rs");
        fs::write(
            &code_file,
            "pub fn alpha() {\n    // sqlite wal store\n}\n\npub fn beta() {\n    // hybrid rrf\n}\n",
        )
        .unwrap();
        let md_file = corpus_dir.path().join("notes.md");
        fs::write(&md_file, "# Notes\nFollow-up notes on sqlite wal.\n").unwrap();

        // Ingest corpus.
        let _ = app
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

        // Explorer /api/files?ext=rs
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/files?ext=rs")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let files_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(files_json["total"], 1);
        assert_eq!(files_json["files"][0]["extension"], "rs");

        // Search with scope + MMR diversity + max_per_file.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/search")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "query": "sqlite wal",
                            "extensions": ["rs", "md"],
                            "max_per_file": 1,
                            "mmr_lambda": 0.7,
                            "top_k": 5
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let srch: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(srch["hits"].as_array().unwrap().len() >= 1);
        let first_chunk_id = srch["hits"][0]["chunk_id"].as_i64().unwrap();

        // Chunk context /api/chunk/{id}
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/chunk/{first_chunk_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let ctx_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(ctx_json["chunk"]["id"], first_chunk_id);

        // Multi-turn /api/ask creating a session then continuing it.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/ask")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "query": "How does SQLite WAL work?", "top_k": 2 }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let sse1 = String::from_utf8_lossy(&resp.into_body().collect().await.unwrap().to_bytes())
            .to_string();
        assert!(sse1.contains("\"session_id\":"));

        // Fetch sessions list.
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/api/sessions").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let sess_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let sid = sess_json["sessions"][0]["id"].as_i64().unwrap();
        assert_eq!(sess_json["sessions"][0]["message_count"], 2);

        // Follow-up turn on same session_id.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/ask")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "query": "Tell me more about it",
                            "session_id": sid,
                            "top_k": 2
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let sse2 = String::from_utf8_lossy(&resp.into_body().collect().await.unwrap().to_bytes())
            .to_string();
        assert!(sse2.contains("Prior Conversation:"));

        // Export Markdown.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/sessions/{sid}/export"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp
            .headers()
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/markdown"));
        let md = String::from_utf8_lossy(&resp.into_body().collect().await.unwrap().to_bytes())
            .to_string();
        assert!(md.contains("How does SQLite WAL work?"));
        assert!(md.contains("Tell me more about it"));

        // Analytics includes recorded searches.
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/api/analytics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let analytics: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(analytics["total_queries"].as_u64().unwrap() >= 3);
        assert_eq!(analytics["total_files"], 2);

        // Delete session.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/sessions/{sid}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn streaming_ingest_multi_watch_and_presets_apis() {
        let (app, _data_dir, _static_dir) = test_app();
        let dir1 = tempfile::tempdir().unwrap();
        let dir2 = tempfile::tempdir().unwrap();
        fs::write(dir1.path().join("alpha.md"), "# Alpha\nStreaming ingest test.\n").unwrap();
        fs::write(dir2.path().join("beta.rs"), "pub fn beta() -> usize { 42 }\n").unwrap();

        // 1. Streaming ingest SSE.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/ingest/stream")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "directory": dir1.path() }).to_string()))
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
        let sse_text = String::from_utf8_lossy(&resp.into_body().collect().await.unwrap().to_bytes())
            .to_string();
        assert!(sse_text.contains("event: progress"));
        assert!(sse_text.contains("event: done"));
        assert!(sse_text.contains("\"added\":1"));

        // 2. Multi-root watch start + single-root stop + stop all.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/watch")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "directory": dir1.path() }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/watch")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "directory": dir2.path() }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let w_body = resp.into_body().collect().await.unwrap().to_bytes();
        let w_json: serde_json::Value = serde_json::from_slice(&w_body).unwrap();
        assert_eq!(w_json["active"], true);
        assert_eq!(w_json["watchers"].as_array().unwrap().len(), 2);

        let encoded_dir1 = dir1.path().to_string_lossy().replace('/', "%2F");
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/watch?directory={encoded_dir1}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let w_after: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(w_after["active"], true);
        assert_eq!(w_after["watchers"].as_array().unwrap().len(), 1);

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri("/api/watch")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let w_stopped: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(w_stopped["active"], false);
        assert_eq!(w_stopped["watchers"].as_array().unwrap().len(), 0);

        // 3. Saved search presets CRUD.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/presets")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "name": "Code Only",
                            "config": {
                                "modality": "text",
                                "rerank": true,
                                "extensions": "rs",
                                "weights": { "bm25": 1.5, "dense": 1.0, "clip": 0.0 }
                            }
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let created: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let pid = created["id"].as_i64().unwrap();

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/presets")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let listed: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(listed["presets"].as_array().unwrap().len(), 1);
        assert_eq!(listed["presets"][0]["name"], "Code Only");

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/presets/{pid}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/presets/{pid}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn constant_time_eq_handles_matches_and_length_diffs() {
        assert!(constant_time_eq(b"secret-key", b"secret-key"));
        assert!(!constant_time_eq(b"secret-key", b"secret-kez"));
        assert!(!constant_time_eq(b"secret", b"secret-longer"));
    }

    #[tokio::test]
    async fn api_key_auth_protects_routes_and_session_cookie() {
        let secret = "kestrel-test-token-42";
        let (app, _data_dir, _static_dir) = test_app_with_key(Some(secret));

        // 1. Unauthenticated /api/health returns 200 with redacted liveness payload only.
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/api/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let h_json: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(h_json["auth_required"], true);
        assert_eq!(h_json["authenticated"], false);
        assert!(h_json.get("index").is_none());
        assert!(h_json.get("watcher").is_none());

        // 2. Protected routes reject missing and wrong keys with 401.
        for (method, uri) in [
            ("GET", "/api/files"),
            ("GET", "/api/analytics"),
            ("GET", "/api/presets"),
            ("DELETE", "/api/index"),
        ] {
            let resp = app
                .clone()
                .oneshot(Request::builder().method(method).uri(uri).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "expected 401 for {method} {uri}");
        }

        let bad_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/files")
                    .header(header::AUTHORIZATION, "Bearer wrong-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_resp.status(), StatusCode::UNAUTHORIZED);

        // 3. Bearer and X-API-Key succeed.
        let bearer_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/files")
                    .header(header::AUTHORIZATION, format!("Bearer {secret}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bearer_resp.status(), StatusCode::OK);

        let header_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/presets")
                    .header("x-api-key", secret)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(header_resp.status(), StatusCode::OK);

        // 4. Login issues HttpOnly SameSite=Strict cookie (with Secure under HTTPS proxy)
        // and does not embed the raw API key.
        let bad_login = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/auth/login")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "api_key": "nope" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_login.status(), StatusCode::UNAUTHORIZED);

        let login_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/auth/login")
                    .header("content-type", "application/json")
                    .header("x-forwarded-proto", "https")
                    .body(Body::from(json!({ "api_key": secret }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(login_resp.status(), StatusCode::OK);
        let set_cookie = login_resp
            .headers()
            .get(header::SET_COOKIE)
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert!(set_cookie.contains("HttpOnly"));
        assert!(set_cookie.contains("SameSite=Strict"));
        assert!(set_cookie.contains("Secure"));
        assert!(!set_cookie.contains(secret));
        let cookie_pair = set_cookie.split(';').next().unwrap().to_string();

        let authed_health = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .header(header::COOKIE, &cookie_pair)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(authed_health.status(), StatusCode::OK);
        let ah_json: serde_json::Value = serde_json::from_slice(
            &authed_health.into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        assert_eq!(ah_json["authenticated"], true);
        assert!(ah_json.get("index").is_some());

        let authed_files = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/files")
                    .header(header::COOKIE, &cookie_pair)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(authed_files.status(), StatusCode::OK);

        // 5. Logout expires the session cookie.
        let logout_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/auth/logout")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(logout_resp.status(), StatusCode::OK);
        let cleared_cookie = logout_resp
            .headers()
            .get(header::SET_COOKIE)
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert!(cleared_cookie.contains("Max-Age=0"));
    }
}
