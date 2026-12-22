use anyhow::{Context, Result};
use notify_debouncer_mini::notify::RecursiveMode;
use notify_debouncer_mini::{new_debouncer, DebounceEventResult, DebouncedEventBatch, Debouncer};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use walkdir::{DirEntry, WalkDir};

use crate::chunker::{chunk_file, detect_modality, ChunkDraft, Modality};
use crate::embedder::Embedder;
use crate::store::{NewChunk, Store};

pub const IGNORED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "data",
    ".fastembed_cache",
    "__pycache__",
];

const IGNORE_FILE_NAME: &str = ".kestrelignore";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestReport {
    pub directory: String,
    pub added: usize,
    pub updated: usize,
    pub skipped: usize,
    pub pruned: usize,
    pub chunks_created: usize,
    pub images_indexed: usize,
    pub errors: Vec<String>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestProgress {
    pub phase: String,
    pub completed: usize,
    pub total: usize,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchEntry {
    pub directory: String,
    pub started_at: String,
    pub last_sync_at: Option<String>,
    pub events_processed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchStatus {
    pub active: bool,
    pub directory: Option<String>,
    pub started_at: Option<String>,
    pub last_sync_at: Option<String>,
    pub events_processed: u64,
    pub watchers: Vec<WatchEntry>,
}

struct ActiveWatcher {
    directory: PathBuf,
    started_at: String,
    last_sync_at: Arc<Mutex<Option<String>>>,
    events_processed: Arc<Mutex<u64>>,
    _debouncer: Debouncer<notify_debouncer_mini::notify::RecommendedWatcher>,
}

/// Manages debounced live filesystem watching across multiple roots via `notify`.
pub struct WatchManager {
    store: Arc<Store>,
    embedder: Arc<dyn Embedder>,
    active: Mutex<HashMap<PathBuf, ActiveWatcher>>,
    last_sync_at: Arc<Mutex<Option<String>>>,
    events_processed: Arc<Mutex<u64>>,
}

impl WatchManager {
    pub fn new(store: Arc<Store>, embedder: Arc<dyn Embedder>) -> Self {
        Self {
            store,
            embedder,
            active: Mutex::new(HashMap::new()),
            last_sync_at: Arc::new(Mutex::new(None)),
            events_processed: Arc::new(Mutex::new(0)),
        }
    }

    pub fn start(&self, directory: &Path) -> Result<WatchStatus> {
        let canonical = directory
            .canonicalize()
            .with_context(|| format!("watch directory not found: {}", directory.display()))?;
        if !canonical.is_dir() {
            anyhow::bail!("watch target is not a directory: {}", canonical.display());
        }

        // Replace only an existing watcher for this same root; keep other roots active.
        {
            let mut guard = self.active.lock().unwrap();
            guard.remove(&canonical);
        }

        let store = Arc::clone(&self.store);
        let embedder = Arc::clone(&self.embedder);
        let root_for_cb = canonical.clone();
        let global_last_sync = Arc::clone(&self.last_sync_at);
        let global_events_counter = Arc::clone(&self.events_processed);
        let root_last_sync = Arc::new(Mutex::new(None));
        let root_events_counter = Arc::new(Mutex::new(0u64));
        let cb_last_sync = Arc::clone(&root_last_sync);
        let cb_events_counter = Arc::clone(&root_events_counter);

        let mut debouncer = new_debouncer(
            Duration::from_millis(600),
            move |result: DebounceEventResult| {
                let should_sync = match result {
                    Ok(DebouncedEventBatch::Events(events)) => {
                        let rules = IgnoreRules::load(&root_for_cb);
                        events.iter().any(|ev| {
                            if ev.path.file_name() == Some(OsStr::new(IGNORE_FILE_NAME)) {
                                return true;
                            }
                            !is_ignored_path(&ev.path, &root_for_cb, &rules)
                                && (ev.path.is_dir()
                                    || detect_modality(&ev.path).is_some()
                                    || !ev.path.exists())
                        })
                    }
                    Ok(DebouncedEventBatch::Rescan) => true,
                    Ok(_) => false,
                    Err(err) => {
                        tracing::warn!(error = %err, "file watcher error");
                        false
                    }
                };
                if !should_sync {
                    return;
                }
                match ingest_directory(&root_for_cb, &store, embedder.as_ref()) {
                    Ok(report) => {
                        if report.added > 0 || report.updated > 0 || report.pruned > 0 {
                            tracing::info!(
                                dir = %root_for_cb.display(),
                                added = report.added,
                                updated = report.updated,
                                pruned = report.pruned,
                                "watcher incrementally re-indexed changes"
                            );
                        }
                        let ts = chrono::Utc::now().to_rfc3339();
                        *cb_last_sync.lock().unwrap() = Some(ts.clone());
                        *cb_events_counter.lock().unwrap() += 1;
                        *global_last_sync.lock().unwrap() = Some(ts);
                        *global_events_counter.lock().unwrap() += 1;
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "watcher re-index failed");
                    }
                }
            },
        )
        .context("failed creating debounced filesystem watcher")?;

        debouncer
            .watcher()
            .watch(&canonical, RecursiveMode::Recursive)
            .with_context(|| format!("failed watching {}", canonical.display()))?;

        let started_at = chrono::Utc::now().to_rfc3339();
        self.active.lock().unwrap().insert(
            canonical.clone(),
            ActiveWatcher {
                directory: canonical,
                started_at,
                last_sync_at: root_last_sync,
                events_processed: root_events_counter,
                _debouncer: debouncer,
            },
        );

        Ok(self.status())
    }

    pub fn stop_path(&self, directory: &Path) -> Result<WatchStatus> {
        let key = directory
            .canonicalize()
            .unwrap_or_else(|_| directory.to_path_buf());
        let mut guard = self.active.lock().unwrap();
        guard.remove(&key);
        drop(guard);
        Ok(self.status())
    }

    pub fn stop(&self) -> WatchStatus {
        let mut guard = self.active.lock().unwrap();
        guard.clear();
        drop(guard);
        self.status()
    }

    pub fn status(&self) -> WatchStatus {
        let guard = self.active.lock().unwrap();
        let last_sync_at = self.last_sync_at.lock().unwrap().clone();
        let events_processed = *self.events_processed.lock().unwrap();

        let mut watchers: Vec<WatchEntry> = guard
            .values()
            .map(|w| WatchEntry {
                directory: w.directory.to_string_lossy().to_string(),
                started_at: w.started_at.clone(),
                last_sync_at: w.last_sync_at.lock().unwrap().clone(),
                events_processed: *w.events_processed.lock().unwrap(),
            })
            .collect();
        watchers.sort_by(|a, b| a.directory.cmp(&b.directory));

        let first = watchers.first();
        WatchStatus {
            active: !watchers.is_empty(),
            directory: first.map(|w| w.directory.clone()),
            started_at: first.map(|w| w.started_at.clone()),
            last_sync_at,
            events_processed,
            watchers,
        }
    }
}

struct ScannedFile {
    canonical_path: PathBuf,
    path_str: String,
    modality: Modality,
    size_bytes: u64,
    sha256: String,
}

struct PreparedFile {
    scanned: ScannedFile,
    is_update: bool,
    drafts: Vec<ChunkDraft>,
}

/// Incrementally walk `dir` with `walkdir` + `rayon`, diff SHA-256 content hashes
/// against SQLite, skip unchanged files, re-index modified files, and prune deleted files.
pub fn ingest_directory(
    dir: &Path,
    store: &Store,
    embedder: &dyn Embedder,
) -> Result<IngestReport> {
    ingest_directory_with_progress(dir, store, embedder, |_| {})
}

/// Same as `ingest_directory`, invoking `on_progress` at each indexing stage.
pub fn ingest_directory_with_progress<F>(
    dir: &Path,
    store: &Store,
    embedder: &dyn Embedder,
    mut on_progress: F,
) -> Result<IngestReport>
where
    F: FnMut(IngestProgress),
{
    let start = Instant::now();
    let canonical_root = dir
        .canonicalize()
        .with_context(|| format!("directory does not exist: {}", dir.display()))?;
    if !canonical_root.is_dir() {
        anyhow::bail!("path is not a directory: {}", canonical_root.display());
    }
    let root_str = canonical_root.to_string_lossy().to_string();
    store.register_root(&root_str)?;
    let ignore_rules = IgnoreRules::load(&canonical_root);

    let mut emit = |phase: &str, completed: usize, total: usize, message: String| {
        on_progress(IngestProgress {
            phase: phase.to_string(),
            completed,
            total,
            message,
        });
    };

    // Step 1: Collect supported files while skipping ignored dirs and .kestrelignore patterns.
    emit("walk", 0, 0, "Scanning directory…".to_string());
    let candidates: Vec<(PathBuf, Modality)> = WalkDir::new(&canonical_root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| should_visit(entry, &canonical_root, &ignore_rules))
        .filter_map(|res| res.ok())
        .filter(|entry| entry.file_type().is_file())
        .filter_map(|entry| {
            let p = entry.into_path();
            detect_modality(&p).map(|m| (p, m))
        })
        .collect();
    let candidate_count = candidates.len();
    emit(
        "walk",
        candidate_count,
        candidate_count,
        format!("Found {candidate_count} supported file(s)"),
    );

    // Step 2: Parallel SHA-256 hashing via rayon.
    emit(
        "hash",
        0,
        candidate_count,
        format!("Computing SHA-256 hashes for {candidate_count} file(s)…"),
    );
    let scanned_results: Vec<Result<ScannedFile, String>> = candidates
        .into_par_iter()
        .map(|(path, modality)| {
            let canonical_path = path
                .canonicalize()
                .map_err(|e| format!("{}: canonicalize failed: {e}", path.display()))?;
            let meta = fs::metadata(&canonical_path)
                .map_err(|e| format!("{}: stat failed: {e}", canonical_path.display()))?;
            let hash = sha256_file(&canonical_path)
                .map_err(|e| format!("{}: hash failed: {e}", canonical_path.display()))?;
            Ok(ScannedFile {
                path_str: canonical_path.to_string_lossy().to_string(),
                canonical_path,
                modality,
                size_bytes: meta.len(),
                sha256: hash,
            })
        })
        .collect();

    let mut errors = Vec::new();
    let mut scanned_files = Vec::with_capacity(scanned_results.len());
    for res in scanned_results {
        match res {
            Ok(f) => scanned_files.push(f),
            Err(msg) => errors.push(msg),
        }
    }
    emit(
        "hash",
        scanned_files.len(),
        candidate_count,
        format!("Hashed {} file(s)", scanned_files.len()),
    );

    // Step 3: Diff against stored hashes under this root.
    let existing = store.file_hashes_under(&canonical_root)?;
    let seen_paths: HashSet<String> = scanned_files.iter().map(|f| f.path_str.clone()).collect();

    let mut pruned = 0usize;
    for old_path in existing.keys() {
        if !seen_paths.contains(old_path) {
            if store.delete_file(old_path)? {
                pruned += 1;
            }
        }
    }

    let mut skipped = 0usize;
    let mut to_process: Vec<(ScannedFile, bool)> = Vec::new();
    let total_seen = scanned_files.len();
    for file in scanned_files {
        match existing.get(&file.path_str) {
            Some(prev_hash) if prev_hash == &file.sha256 => {
                skipped += 1;
            }
            Some(_) => to_process.push((file, true)),
            None => to_process.push((file, false)),
        }
    }
    let to_process_len = to_process.len();
    emit(
        "prune",
        skipped,
        total_seen,
        format!("{to_process_len} to index · {skipped} unchanged · {pruned} pruned"),
    );

    // Step 4: Parallel structure-aware chunking via rayon.
    emit(
        "chunk",
        0,
        to_process_len,
        format!("Chunking {to_process_len} changed file(s)…"),
    );
    let chunk_results: Vec<Result<PreparedFile, String>> = to_process
        .into_par_iter()
        .map(|(scanned, is_update)| match chunk_file(&scanned.canonical_path, scanned.modality) {
            Ok(drafts) => Ok(PreparedFile {
                scanned,
                is_update,
                drafts,
            }),
            Err(err) => Err(format!("{}: chunking failed: {err}", scanned.path_str)),
        })
        .collect();

    let mut prepared = Vec::new();
    for res in chunk_results {
        match res {
            Ok(p) => prepared.push(p),
            Err(msg) => errors.push(msg),
        }
    }
    emit(
        "chunk",
        prepared.len(),
        to_process_len,
        format!("Chunked {} file(s)", prepared.len()),
    );

    // Step 5: Batch embeddings (dense BGE-Small + CLIP text + CLIP image).
    let mut text_inputs: Vec<String> = Vec::new();
    let mut text_refs: Vec<(usize, usize)> = Vec::new(); // (prepared_idx, draft_idx)
    let mut image_paths: Vec<PathBuf> = Vec::new();
    let mut image_refs: Vec<(usize, usize)> = Vec::new();

    for (p_idx, pf) in prepared.iter().enumerate() {
        for (d_idx, draft) in pf.drafts.iter().enumerate() {
            if draft.modality.is_image() {
                image_paths.push(pf.scanned.canonical_path.clone());
                image_refs.push((p_idx, d_idx));
            } else {
                let file_name = Path::new(&pf.scanned.path_str)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("");
                let contextual = match &draft.heading_or_symbol {
                    Some(hs) => format!("{file_name} | {hs}\n{}", draft.content),
                    None => format!("{file_name}\n{}", draft.content),
                };
                text_inputs.push(contextual);
                text_refs.push((p_idx, d_idx));
            }
        }
    }

    let total_embed_items = text_inputs.len() + image_paths.len();
    if total_embed_items > 0 {
        emit(
            "embed",
            0,
            total_embed_items,
            format!(
                "Embedding {} text chunk(s) and {} image(s)…",
                text_inputs.len(),
                image_paths.len()
            ),
        );
    }

    let dense_vecs: Vec<Option<Vec<f32>>> = if !text_inputs.is_empty() {
        match embedder.embed_texts(&text_inputs) {
            Ok(vs) => vs.into_iter().map(Some).collect(),
            Err(err) => {
                errors.push(format!("dense embedding failed: {err}"));
                vec![None; text_inputs.len()]
            }
        }
    } else {
        Vec::new()
    };

    // Embed text chunks in CLIP space as well so image-to-code/doc queries work.
    let clip_text_vecs: Vec<Option<Vec<f32>>> = if !text_inputs.is_empty() {
        match embedder.embed_clip_texts(&text_inputs) {
            Ok(vs) => vs.into_iter().map(Some).collect(),
            Err(err) => {
                tracing::warn!(error = %err, "CLIP text embedding skipped for text chunks");
                vec![None; text_inputs.len()]
            }
        }
    } else {
        Vec::new()
    };

    let clip_image_vecs: Vec<Option<Vec<f32>>> = if !image_paths.is_empty() {
        match embedder.embed_clip_images(&image_paths) {
            Ok(vs) => vs.into_iter().map(Some).collect(),
            Err(err) => {
                errors.push(format!("CLIP image embedding failed: {err}"));
                vec![None; image_paths.len()]
            }
        }
    } else {
        Vec::new()
    };

    if total_embed_items > 0 {
        emit(
            "embed",
            total_embed_items,
            total_embed_items,
            format!("Generated embeddings for {total_embed_items} item(s)"),
        );
    }

    // Build NewChunk buffers per file.
    let mut file_chunks: Vec<Vec<NewChunk>> = prepared
        .iter()
        .map(|pf| {
            pf.drafts
                .iter()
                .map(|d| NewChunk {
                    file_path: pf.scanned.path_str.clone(),
                    modality: d.modality,
                    heading_or_symbol: d.heading_or_symbol.clone(),
                    start_line: d.start_line,
                    end_line: d.end_line,
                    page_number: d.page_number,
                    content: d.content.clone(),
                    dense_vec: None,
                    clip_vec: None,
                })
                .collect()
        })
        .collect();

    for (i, &(p_idx, d_idx)) in text_refs.iter().enumerate() {
        file_chunks[p_idx][d_idx].dense_vec = dense_vecs.get(i).and_then(|v| v.clone());
        file_chunks[p_idx][d_idx].clip_vec = clip_text_vecs.get(i).and_then(|v| v.clone());
    }
    for (i, &(p_idx, d_idx)) in image_refs.iter().enumerate() {
        file_chunks[p_idx][d_idx].clip_vec = clip_image_vecs.get(i).and_then(|v| v.clone());
    }

    // Step 6: Persist transactionally to SQLite (WAL + FTS5 triggers).
    let mut added = 0usize;
    let mut updated = 0usize;
    let mut chunks_created = 0usize;
    let mut images_indexed = 0usize;
    let prepared_len = prepared.len();
    let store_step = (prepared_len / 20).max(1);

    for (idx, (pf, chunks)) in prepared.iter().zip(file_chunks.iter()).enumerate() {
        store.upsert_file_with_chunks(
            &pf.scanned.path_str,
            &pf.scanned.sha256,
            pf.scanned.modality,
            pf.scanned.size_bytes,
            chunks,
        )?;
        if pf.is_update {
            updated += 1;
        } else {
            added += 1;
        }
        chunks_created += chunks.len();
        if pf.scanned.modality.is_image() {
            images_indexed += 1;
        }
        let done_count = idx + 1;
        if done_count % store_step == 0 || done_count == prepared_len {
            emit(
                "store",
                done_count,
                prepared_len,
                format!("Stored {done_count}/{prepared_len} file(s) in SQLite"),
            );
        }
    }

    let elapsed_ms = (start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    emit(
        "done",
        prepared_len,
        prepared_len,
        format!("Complete in {elapsed_ms:.1} ms"),
    );

    Ok(IngestReport {
        directory: root_str,
        added,
        updated,
        skipped,
        pruned,
        chunks_created,
        images_indexed,
        errors,
        elapsed_ms,
    })
}

/// Lightweight `.kestrelignore` matcher supporting comments, directory suffixes (`dir/`),
/// path prefixes (`a/b/`), and `*` wildcard globs (`*.min.js`, `gen_*`).
#[derive(Debug, Default)]
struct IgnoreRules {
    patterns: Vec<String>,
}

impl IgnoreRules {
    fn load(root: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(root.join(IGNORE_FILE_NAME)) else {
            return Self::default();
        };
        let patterns = raw
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .map(|line| {
                let normalized = line.replace('\\', "/");
                normalized
                    .strip_prefix("./")
                    .unwrap_or(&normalized)
                    .trim_start_matches('/')
                    .to_string()
            })
            .filter(|line| !line.is_empty())
            .collect();
        Self { patterns }
    }

    fn is_ignored(&self, path: &Path, root: &Path, is_dir: bool) -> bool {
        if self.patterns.is_empty() {
            return false;
        }
        let Ok(rel) = path.strip_prefix(root) else {
            return false;
        };
        let rel_str = rel
            .components()
            .filter_map(|c| c.as_os_str().to_str())
            .collect::<Vec<_>>()
            .join("/");
        if rel_str.is_empty() {
            return false;
        }
        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");

        self.patterns.iter().any(|pat| {
            if let Some(dir_pat) = pat.strip_suffix('/') {
                if dir_pat.contains('/') {
                    rel_str == dir_pat || rel_str.starts_with(&format!("{dir_pat}/"))
                } else {
                    rel.components()
                        .filter_map(|c| c.as_os_str().to_str())
                        .any(|c| wildcard_match(dir_pat, c))
                }
            } else if pat.contains('/') {
                wildcard_match(pat, &rel_str)
                    || (is_dir && rel_str == *pat)
                    || rel_str.starts_with(&format!("{pat}/"))
            } else {
                wildcard_match(pat, file_name)
                    || rel
                        .components()
                        .filter_map(|c| c.as_os_str().to_str())
                        .any(|c| wildcard_match(pat, c))
            }
        })
    }
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0usize;

    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn should_visit(entry: &DirEntry, root: &Path, rules: &IgnoreRules) -> bool {
    if entry.path() == root {
        return true;
    }
    let is_dir = entry.file_type().is_dir();
    if is_dir {
        if let Some(name) = entry.file_name().to_str() {
            if IGNORED_DIRS.contains(&name) {
                return false;
            }
        }
    }
    !rules.is_ignored(entry.path(), root, is_dir)
}

fn is_ignored_path(path: &Path, root: &Path, rules: &IgnoreRules) -> bool {
    let rel = path.strip_prefix(root).unwrap_or(path);
    let builtin_ignored = rel.components().any(|comp| {
        comp.as_os_str()
            .to_str()
            .map(|s| IGNORED_DIRS.contains(&s))
            .unwrap_or(false)
    });
    builtin_ignored || rules.is_ignored(path, root, path.is_dir())
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path)?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::MockEmbedder;

    #[test]
    fn incremental_ingestion_skips_unchanged_updates_modified_and_prunes_deleted() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        // Create ignored dir that must never be indexed.
        fs::create_dir_all(root.join("node_modules")).unwrap();
        fs::write(root.join("node_modules/ignored.js"), "export function x() {}").unwrap();
        fs::create_dir_all(root.join("data")).unwrap();
        fs::write(root.join("data/ignored.md"), "# Ignore me").unwrap();

        let doc = root.join("guide.md");
        let code = root.join("lib.rs");
        fs::write(&doc, "# Intro\nKestrel hybrid search engine.\n").unwrap();
        fs::write(&code, "pub fn hello() -> usize { 1 }\n").unwrap();

        let store = Store::open_in_memory().unwrap();
        let emb = MockEmbedder::new();

        // First run: 2 files added.
        let r1 = ingest_directory(root, &store, &emb).unwrap();
        assert_eq!(r1.added, 2);
        assert_eq!(r1.updated, 0);
        assert_eq!(r1.skipped, 0);
        assert_eq!(r1.pruned, 0);

        // Second run with no changes: 2 skipped.
        let r2 = ingest_directory(root, &store, &emb).unwrap();
        assert_eq!(r2.added, 0);
        assert_eq!(r2.updated, 0);
        assert_eq!(r2.skipped, 2);
        assert_eq!(r2.pruned, 0);

        // Modify one file, delete the other.
        fs::write(&doc, "# Intro\nUpdated content with WAL and FTS5.\n").unwrap();
        fs::remove_file(&code).unwrap();

        let r3 = ingest_directory(root, &store, &emb).unwrap();
        assert_eq!(r3.added, 0);
        assert_eq!(r3.updated, 1);
        assert_eq!(r3.skipped, 0);
        assert_eq!(r3.pruned, 1);
        assert_eq!(store.stats().unwrap().file_count, 1);
    }

    #[test]
    fn kestrelignore_filters_dirs_globs_and_prefixes_and_emits_progress() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        fs::write(
            root.join(".kestrelignore"),
            "# Ignore generated assets\nmodel_prep/artifacts/\n*.min.js\nscratch_*\n",
        )
        .unwrap();
        fs::create_dir_all(root.join("model_prep/artifacts")).unwrap();
        fs::write(
            root.join("model_prep/artifacts/tokenizer.md"),
            "# Generated\nshould not index",
        )
        .unwrap();
        fs::create_dir_all(root.join("web")).unwrap();
        fs::write(root.join("web/bundle.min.js"), "export const x = 1;").unwrap();
        fs::write(root.join("web/app.js"), "export function main() { return 1; }").unwrap();
        fs::write(root.join("scratch_notes.md"), "# Temp").unwrap();
        fs::write(root.join("keep.md"), "# Keep\nVisible document.").unwrap();

        let store = Store::open_in_memory().unwrap();
        let emb = MockEmbedder::new();
        let mut phases = Vec::new();
        let report = ingest_directory_with_progress(root, &store, &emb, |p| {
            phases.push(p.phase);
        })
        .unwrap();

        assert_eq!(report.added, 2);
        let (files, _) = store.list_files(None, None, None, 20, 0).unwrap();
        let paths: Vec<&str> = files.iter().map(|f| f.path.as_str()).collect();
        assert!(paths.iter().any(|p| p.ends_with("keep.md")));
        assert!(paths.iter().any(|p| p.ends_with("web/app.js")));
        assert!(!paths.iter().any(|p| p.contains("artifacts")));
        assert!(!paths.iter().any(|p| p.ends_with("bundle.min.js")));
        assert!(!paths.iter().any(|p| p.ends_with("scratch_notes.md")));

        assert_eq!(phases.first().map(String::as_str), Some("walk"));
        assert!(phases.iter().any(|p| p == "hash"));
        assert!(phases.iter().any(|p| p == "prune"));
        assert!(phases.iter().any(|p| p == "chunk"));
        assert!(phases.iter().any(|p| p == "embed"));
        assert!(phases.iter().any(|p| p == "store"));
        assert_eq!(phases.last().map(String::as_str), Some("done"));
    }

    #[test]
    fn watcher_auto_indexes_newly_saved_file() {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(Store::open_in_memory().unwrap());
        let emb: Arc<dyn Embedder> = Arc::new(MockEmbedder::new());
        let manager = WatchManager::new(Arc::clone(&store), Arc::clone(&emb));

        let status = manager.start(dir.path()).unwrap();
        assert!(status.active);
        assert_eq!(status.watchers.len(), 1);

        let new_file = dir.path().join("live_note.md");
        fs::write(&new_file, "# Live\nAuto indexed by notify watcher.\n").unwrap();

        let mut indexed = false;
        for _ in 0..50 {
            if store.stats().unwrap().file_count >= 1 {
                indexed = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }

        let stopped = manager.stop();
        assert!(!stopped.active);
        assert!(stopped.watchers.is_empty());
        assert!(indexed, "expected live watcher to index newly created file within 5s");
    }

    #[test]
    fn multi_root_watcher_tracks_and_stops_roots_independently() {
        let dir1 = tempfile::tempdir().unwrap();
        let dir2 = tempfile::tempdir().unwrap();
        let store = Arc::new(Store::open_in_memory().unwrap());
        let emb: Arc<dyn Embedder> = Arc::new(MockEmbedder::new());
        let manager = WatchManager::new(Arc::clone(&store), Arc::clone(&emb));

        let s1 = manager.start(dir1.path()).unwrap();
        assert_eq!(s1.watchers.len(), 1);

        let s2 = manager.start(dir2.path()).unwrap();
        assert!(s2.active);
        assert_eq!(s2.watchers.len(), 2);

        let after_remove = manager.stop_path(dir1.path()).unwrap();
        assert!(after_remove.active);
        assert_eq!(after_remove.watchers.len(), 1);
        let dir2_canon = dir2.path().canonicalize().unwrap();
        assert_eq!(
            after_remove.watchers[0].directory,
            dir2_canon.to_string_lossy()
        );

        let stopped = manager.stop();
        assert!(!stopped.active);
        assert!(stopped.watchers.is_empty());
    }
}
