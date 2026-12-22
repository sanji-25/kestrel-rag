use anyhow::{Context, Result};
use notify_debouncer_mini::notify::RecursiveMode;
use notify_debouncer_mini::{new_debouncer, DebounceEventResult, DebouncedEventBatch, Debouncer};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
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
pub struct WatchStatus {
    pub active: bool,
    pub directory: Option<String>,
    pub started_at: Option<String>,
    pub last_sync_at: Option<String>,
    pub events_processed: u64,
}

struct ActiveWatcher {
    directory: PathBuf,
    started_at: String,
    _debouncer: Debouncer<notify_debouncer_mini::notify::RecommendedWatcher>,
}

/// Manages debounced live filesystem watching via `notify` + `notify-debouncer-mini`.
pub struct WatchManager {
    store: Arc<Store>,
    embedder: Arc<dyn Embedder>,
    active: Mutex<Option<ActiveWatcher>>,
    last_sync_at: Arc<Mutex<Option<String>>>,
    events_processed: Arc<Mutex<u64>>,
}

impl WatchManager {
    pub fn new(store: Arc<Store>, embedder: Arc<dyn Embedder>) -> Self {
        Self {
            store,
            embedder,
            active: Mutex::new(None),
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

        // Stop any previous watcher before starting a new one.
        self.stop();

        let store = Arc::clone(&self.store);
        let embedder = Arc::clone(&self.embedder);
        let root_for_cb = canonical.clone();
        let last_sync = Arc::clone(&self.last_sync_at);
        let events_counter = Arc::clone(&self.events_processed);

        let mut debouncer = new_debouncer(
            Duration::from_millis(600),
            move |result: DebounceEventResult| {
                let should_sync = match result {
                    Ok(DebouncedEventBatch::Events(events)) => events.iter().any(|ev| {
                        !is_ignored_path(&ev.path, &root_for_cb)
                            && (ev.path.is_dir()
                                || detect_modality(&ev.path).is_some()
                                || !ev.path.exists())
                    }),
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
                        *last_sync.lock().unwrap() = Some(chrono::Utc::now().to_rfc3339());
                        *events_counter.lock().unwrap() += 1;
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
        *self.active.lock().unwrap() = Some(ActiveWatcher {
            directory: canonical,
            started_at,
            _debouncer: debouncer,
        });

        Ok(self.status())
    }

    pub fn stop(&self) -> WatchStatus {
        let mut guard = self.active.lock().unwrap();
        *guard = None;
        drop(guard);
        self.status()
    }

    pub fn status(&self) -> WatchStatus {
        let guard = self.active.lock().unwrap();
        let last_sync_at = self.last_sync_at.lock().unwrap().clone();
        let events_processed = *self.events_processed.lock().unwrap();
        match &*guard {
            Some(w) => WatchStatus {
                active: true,
                directory: Some(w.directory.to_string_lossy().to_string()),
                started_at: Some(w.started_at.clone()),
                last_sync_at,
                events_processed,
            },
            None => WatchStatus {
                active: false,
                directory: None,
                started_at: None,
                last_sync_at,
                events_processed,
            },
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
    let start = Instant::now();
    let canonical_root = dir
        .canonicalize()
        .with_context(|| format!("directory does not exist: {}", dir.display()))?;
    if !canonical_root.is_dir() {
        anyhow::bail!("path is not a directory: {}", canonical_root.display());
    }
    let root_str = canonical_root.to_string_lossy().to_string();
    store.register_root(&root_str)?;

    // Step 1: Collect supported files while skipping ignored dirs.
    let candidates: Vec<(PathBuf, Modality)> = WalkDir::new(&canonical_root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| should_visit(entry, &canonical_root))
        .filter_map(|res| res.ok())
        .filter(|entry| entry.file_type().is_file())
        .filter_map(|entry| {
            let p = entry.into_path();
            detect_modality(&p).map(|m| (p, m))
        })
        .collect();

    // Step 2: Parallel SHA-256 hashing via rayon.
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
    for file in scanned_files {
        match existing.get(&file.path_str) {
            Some(prev_hash) if prev_hash == &file.sha256 => {
                skipped += 1;
            }
            Some(_) => to_process.push((file, true)),
            None => to_process.push((file, false)),
        }
    }

    // Step 4: Parallel structure-aware chunking via rayon.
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

    for (pf, chunks) in prepared.iter().zip(file_chunks.iter()) {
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
    }

    Ok(IngestReport {
        directory: root_str,
        added,
        updated,
        skipped,
        pruned,
        chunks_created,
        images_indexed,
        errors,
        elapsed_ms: (start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
    })
}

fn should_visit(entry: &DirEntry, root: &Path) -> bool {
    if entry.path() == root {
        return true;
    }
    if entry.file_type().is_dir() {
        if let Some(name) = entry.file_name().to_str() {
            if IGNORED_DIRS.contains(&name) {
                return false;
            }
        }
    }
    true
}

fn is_ignored_path(path: &Path, root: &Path) -> bool {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components().any(|comp| {
        comp.as_os_str()
            .to_str()
            .map(|s| IGNORED_DIRS.contains(&s))
            .unwrap_or(false)
    })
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
    fn watcher_auto_indexes_newly_saved_file() {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(Store::open_in_memory().unwrap());
        let emb: Arc<dyn Embedder> = Arc::new(MockEmbedder::new());
        let manager = WatchManager::new(Arc::clone(&store), Arc::clone(&emb));

        let status = manager.start(dir.path()).unwrap();
        assert!(status.active);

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
        assert!(indexed, "expected live watcher to index newly created file within 5s");
    }
}
