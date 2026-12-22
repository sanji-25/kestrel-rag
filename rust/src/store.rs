use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::chunker::Modality;

#[derive(Debug, Clone)]
pub struct NewChunk {
    pub file_path: String,
    pub modality: Modality,
    pub heading_or_symbol: Option<String>,
    pub start_line: Option<usize>,
    pub end_line: Option<usize>,
    pub page_number: Option<usize>,
    pub content: String,
    pub dense_vec: Option<Vec<f32>>,
    pub clip_vec: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct StoredChunk {
    pub id: i64,
    pub file_path: String,
    pub modality: Modality,
    pub heading_or_symbol: Option<String>,
    pub start_line: Option<usize>,
    pub end_line: Option<usize>,
    pub page_number: Option<usize>,
    pub content: String,
    pub dense_vec: Option<Vec<f32>>,
    pub clip_vec: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct Bm25Hit {
    pub chunk_id: i64,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStats {
    pub file_count: u64,
    pub chunk_count: u64,
    pub image_count: u64,
    pub db_size_bytes: u64,
    pub roots: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileRecord {
    pub path: String,
    pub modality: String,
    pub extension: String,
    pub size_bytes: u64,
    pub sha256_short: String,
    pub chunk_count: u64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkPreview {
    pub id: i64,
    pub file_path: String,
    pub modality: String,
    pub heading_or_symbol: Option<String>,
    pub start_line: Option<usize>,
    pub end_line: Option<usize>,
    pub page_number: Option<usize>,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkContext {
    pub chunk: ChunkPreview,
    pub prev: Option<ChunkPreview>,
    pub next: Option<ChunkPreview>,
    pub sibling_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BucketStat {
    pub key: String,
    pub file_count: u64,
    pub chunk_count: u64,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchLogEntry {
    pub query: String,
    pub modality: String,
    pub hit_count: usize,
    pub total_ms: f64,
    pub reranked: bool,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyticsReport {
    pub total_files: u64,
    pub total_chunks: u64,
    pub total_bytes: u64,
    pub db_size_bytes: u64,
    pub total_queries: u64,
    pub zero_hit_queries: u64,
    pub avg_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub by_modality: Vec<BucketStat>,
    pub by_extension: Vec<BucketStat>,
    pub recent_queries: Vec<SearchLogEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSessionSummary {
    pub id: i64,
    pub title: String,
    pub message_count: u64,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessageRecord {
    pub id: i64,
    pub session_id: i64,
    pub role: String,
    pub content: String,
    pub citations_json: Option<String>,
    pub mode: Option<String>,
    pub total_ms: Option<f64>,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchPreset {
    pub id: i64,
    pub name: String,
    pub config: serde_json::Value,
    pub created_at: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModalityFilter {
    All,
    Text,
    Image,
}

impl ModalityFilter {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "text" | "code" | "docs" | "markdown" | "pdf" => ModalityFilter::Text,
            "image" | "images" => ModalityFilter::Image,
            _ => ModalityFilter::All,
        }
    }

    pub fn matches(&self, modality: Modality) -> bool {
        match self {
            ModalityFilter::All => true,
            ModalityFilter::Text => modality.is_text_like(),
            ModalityFilter::Image => modality.is_image(),
        }
    }
}

/// Encode f32 slice as compact little-endian raw bytes for SQLite BLOB storage.
pub fn f32_slice_to_bytes(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Decode compact little-endian raw bytes back to Vec<f32>.
pub fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

pub struct Store {
    conn: Mutex<Connection>,
    db_path: Option<PathBuf>,
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("failed creating DB dir {}", parent.display()))?;
            }
        }
        let conn = Connection::open(path)
            .with_context(|| format!("failed opening SQLite DB at {}", path.display()))?;
        Self::init_conn(conn, Some(path.to_path_buf()))
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("failed opening in-memory SQLite DB")?;
        Self::init_conn(conn, None)
    }

    fn init_conn(conn: Connection, db_path: Option<PathBuf>) -> Result<Self> {
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                modality TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                modality TEXT NOT NULL,
                heading_or_symbol TEXT,
                start_line INTEGER,
                end_line INTEGER,
                page_number INTEGER,
                content TEXT NOT NULL,
                dense_vec BLOB,
                clip_vec BLOB
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_file_path ON chunks(file_path);
            CREATE INDEX IF NOT EXISTS idx_chunks_modality ON chunks(modality);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                file_path,
                heading_or_symbol,
                content,
                content='chunks',
                content_rowid='id',
                tokenize='unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, file_path, heading_or_symbol, content)
                VALUES (new.id, new.file_path, COALESCE(new.heading_or_symbol, ''), new.content);
            END;

            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, file_path, heading_or_symbol, content)
                VALUES ('delete', old.id, old.file_path, COALESCE(old.heading_or_symbol, ''), old.content);
            END;

            CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, file_path, heading_or_symbol, content)
                VALUES ('delete', old.id, old.file_path, COALESCE(old.heading_or_symbol, ''), old.content);
                INSERT INTO chunks_fts(rowid, file_path, heading_or_symbol, content)
                VALUES (new.id, new.file_path, COALESCE(new.heading_or_symbol, ''), new.content);
            END;

            CREATE TABLE IF NOT EXISTS roots (
                path TEXT PRIMARY KEY,
                added_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS search_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                modality TEXT NOT NULL,
                hit_count INTEGER NOT NULL,
                total_ms REAL NOT NULL,
                reranked INTEGER NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                citations_json TEXT,
                mode TEXT,
                total_ms REAL,
                created_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id);

            CREATE TABLE IF NOT EXISTS presets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                config_json TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            ",
        )
        .context("failed initializing SQLite schema and FTS5 tables")?;

        Ok(Self {
            conn: Mutex::new(conn),
            db_path,
        })
    }

    pub fn journal_mode(&self) -> Result<String> {
        let conn = self.conn.lock().expect("store lock poisoned");
        let mode: String = conn.query_row("PRAGMA journal_mode;", [], |r| r.get(0))?;
        Ok(mode)
    }

    pub fn register_root(&self, canonical_root: &str) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        let conn = self.conn.lock().expect("store lock poisoned");
        conn.execute(
            "INSERT INTO roots (path, added_at) VALUES (?1, ?2)
             ON CONFLICT(path) DO UPDATE SET added_at = excluded.added_at",
            params![canonical_root, now],
        )?;
        Ok(())
    }

    pub fn list_roots(&self) -> Result<Vec<PathBuf>> {
        let conn = self.conn.lock().expect("store lock poisoned");
        let mut stmt = conn.prepare("SELECT path FROM roots ORDER BY added_at DESC")?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows.into_iter().map(PathBuf::from).collect())
    }

    /// Return map of `path -> sha256` for all currently indexed files.
    pub fn file_hashes(&self) -> Result<HashMap<String, String>> {
        let conn = self.conn.lock().expect("store lock poisoned");
        let mut stmt = conn.prepare("SELECT path, sha256 FROM files")?;
        let mut map = HashMap::new();
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        for row in rows {
            let (p, h) = row?;
            map.insert(p, h);
        }
        Ok(map)
    }

    /// Return map of `path -> sha256` for files located under `root_prefix`.
    pub fn file_hashes_under(&self, root_prefix: &Path) -> Result<HashMap<String, String>> {
        let all = self.file_hashes()?;
        let filtered = all
            .into_iter()
            .filter(|(p, _)| Path::new(p).starts_with(root_prefix))
            .collect();
        Ok(filtered)
    }

    /// Transactionally upsert a file row and replace all of its chunks (keeping FTS5 in sync).
    pub fn upsert_file_with_chunks(
        &self,
        path: &str,
        sha256: &str,
        modality: Modality,
        size_bytes: u64,
        chunks: &[NewChunk],
    ) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        let mut conn = self.conn.lock().expect("store lock poisoned");
        let tx = conn.transaction()?;

        // Explicitly delete chunks first so AFTER DELETE triggers always fire for FTS5.
        tx.execute("DELETE FROM chunks WHERE file_path = ?1", params![path])?;

        tx.execute(
            "INSERT INTO files (path, sha256, modality, size_bytes, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(path) DO UPDATE SET
                 sha256 = excluded.sha256,
                 modality = excluded.modality,
                 size_bytes = excluded.size_bytes,
                 updated_at = excluded.updated_at",
            params![path, sha256, modality.as_str(), size_bytes as i64, now],
        )?;

        {
            let mut stmt = tx.prepare(
                "INSERT INTO chunks (
                    file_path, modality, heading_or_symbol, start_line, end_line,
                    page_number, content, dense_vec, clip_vec
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            )?;

            for chunk in chunks {
                let dense_blob = chunk.dense_vec.as_deref().map(f32_slice_to_bytes);
                let clip_blob = chunk.clip_vec.as_deref().map(f32_slice_to_bytes);
                stmt.execute(params![
                    chunk.file_path,
                    chunk.modality.as_str(),
                    chunk.heading_or_symbol,
                    chunk.start_line.map(|v| v as i64),
                    chunk.end_line.map(|v| v as i64),
                    chunk.page_number.map(|v| v as i64),
                    chunk.content,
                    dense_blob,
                    clip_blob,
                ])?;
            }
        }

        tx.commit()?;
        Ok(())
    }

    pub fn delete_file(&self, path: &str) -> Result<bool> {
        let mut conn = self.conn.lock().expect("store lock poisoned");
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM chunks WHERE file_path = ?1", params![path])?;
        let affected = tx.execute("DELETE FROM files WHERE path = ?1", params![path])?;
        tx.commit()?;
        Ok(affected > 0)
    }

    pub fn clear(&self) -> Result<()> {
        let mut conn = self.conn.lock().expect("store lock poisoned");
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM chunks", [])?;
        tx.execute("DELETE FROM files", [])?;
        tx.execute("DELETE FROM roots", [])?;
        tx.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')", [])?;
        tx.commit()?;
        Ok(())
    }

    /// Run BM25 lexical retrieval over SQLite FTS5.
    /// Converts negative FTS5 `bm25()` scores to positive values where higher is better.
    pub fn search_bm25(
        &self,
        query: &str,
        modality_filter: ModalityFilter,
        limit: usize,
    ) -> Result<Vec<Bm25Hit>> {
        let fts_query = build_fts_query(query);
        if fts_query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        let conn = self.conn.lock().expect("store lock poisoned");
        let sql = match modality_filter {
            ModalityFilter::All => {
                "SELECT c.id, -bm25(chunks_fts, 1.5, 2.0, 1.0) AS score
                 FROM chunks_fts
                 JOIN chunks c ON c.id = chunks_fts.rowid
                 WHERE chunks_fts MATCH ?1
                 ORDER BY score DESC
                 LIMIT ?2"
            }
            ModalityFilter::Text => {
                "SELECT c.id, -bm25(chunks_fts, 1.5, 2.0, 1.0) AS score
                 FROM chunks_fts
                 JOIN chunks c ON c.id = chunks_fts.rowid
                 WHERE chunks_fts MATCH ?1 AND c.modality != 'image'
                 ORDER BY score DESC
                 LIMIT ?2"
            }
            ModalityFilter::Image => {
                "SELECT c.id, -bm25(chunks_fts, 1.5, 2.0, 1.0) AS score
                 FROM chunks_fts
                 JOIN chunks c ON c.id = chunks_fts.rowid
                 WHERE chunks_fts MATCH ?1 AND c.modality = 'image'
                 ORDER BY score DESC
                 LIMIT ?2"
            }
        };

        let mut stmt = conn.prepare(sql)?;
        let rows = stmt
            .query_map(params![fts_query, limit as i64], |row| {
                Ok(Bm25Hit {
                    chunk_id: row.get(0)?,
                    score: row.get(1)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        Ok(rows)
    }

    /// Load chunks (with binary BLOB vectors decoded) matching modality filter.
    pub fn load_chunks(&self, modality_filter: ModalityFilter) -> Result<Vec<StoredChunk>> {
        let conn = self.conn.lock().expect("store lock poisoned");
        let sql = match modality_filter {
            ModalityFilter::All => {
                "SELECT id, file_path, modality, heading_or_symbol, start_line, end_line,
                        page_number, content, dense_vec, clip_vec
                 FROM chunks"
            }
            ModalityFilter::Text => {
                "SELECT id, file_path, modality, heading_or_symbol, start_line, end_line,
                        page_number, content, dense_vec, clip_vec
                 FROM chunks WHERE modality != 'image'"
            }
            ModalityFilter::Image => {
                "SELECT id, file_path, modality, heading_or_symbol, start_line, end_line,
                        page_number, content, dense_vec, clip_vec
                 FROM chunks WHERE modality = 'image'"
            }
        };

        let mut stmt = conn.prepare(sql)?;
        let rows = stmt
            .query_map([], map_stored_chunk)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn get_chunk(&self, id: i64) -> Result<Option<StoredChunk>> {
        let conn = self.conn.lock().expect("store lock poisoned");
        let row = conn
            .query_row(
                "SELECT id, file_path, modality, heading_or_symbol, start_line, end_line,
                        page_number, content, dense_vec, clip_vec
                 FROM chunks WHERE id = ?1",
                params![id],
                map_stored_chunk,
            )
            .optional()?;
        Ok(row)
    }

    pub fn stats(&self) -> Result<IndexStats> {
        let conn = self.conn.lock().expect("store lock poisoned");
        let file_count: i64 = conn.query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0))?;
        let chunk_count: i64 = conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))?;
        let image_count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM files WHERE modality = 'image'",
            [],
            |r| r.get(0),
        )?;
        let mut stmt = conn.prepare("SELECT path FROM roots ORDER BY added_at DESC")?;
        let roots = stmt
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        drop(stmt);
        drop(conn);

        Ok(IndexStats {
            file_count: file_count.max(0) as u64,
            chunk_count: chunk_count.max(0) as u64,
            image_count: image_count.max(0) as u64,
            db_size_bytes: self.db_size_bytes(),
            roots,
        })
    }

    pub fn db_size_bytes(&self) -> u64 {
        let Some(ref path) = self.db_path else {
            return 0;
        };
        let mut total = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        for suffix in ["-wal", "-shm"] {
            let sidecar = PathBuf::from(format!("{}{}", path.display(), suffix));
            total += fs::metadata(sidecar).map(|m| m.len()).unwrap_or(0);
        }
        total
    }

    /// List indexed files with chunk counts and optional modality, extension, or path-prefix filters.
    pub fn list_files(
        &self,
        modality_filter: Option<&str>,
        extension: Option<&str>,
        prefix: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<FileRecord>, u64)> {
        let conn = self.conn.lock().expect("store lock poisoned");
        let mut stmt = conn.prepare(
            "SELECT f.path, f.modality, f.size_bytes, f.sha256, f.updated_at, COUNT(c.id) AS chunk_count
             FROM files f
             LEFT JOIN chunks c ON c.file_path = f.path
             GROUP BY f.path
             ORDER BY f.path ASC",
        )?;

        let mod_norm = modality_filter
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "all")
            .map(|s| s.to_ascii_lowercase());
        let ext_norm = extension
            .map(|s| s.trim().trim_start_matches('.'))
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());
        let prefix_norm = prefix
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());

        let mut records = Vec::new();
        let rows = stmt.query_map([], |row| {
            let path: String = row.get(0)?;
            let modality: String = row.get(1)?;
            let size_bytes: i64 = row.get(2)?;
            let sha256: String = row.get(3)?;
            let updated_at: i64 = row.get(4)?;
            let chunk_count: i64 = row.get(5)?;
            let ext = Path::new(&path)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let sha256_short: String = sha256.chars().take(12).collect();
            Ok(FileRecord {
                path,
                modality,
                extension: ext,
                size_bytes: size_bytes.max(0) as u64,
                sha256_short,
                chunk_count: chunk_count.max(0) as u64,
                updated_at,
            })
        })?;

        for row in rows {
            let rec = row?;
            if let Some(ref m) = mod_norm {
                if m == "text" {
                    if rec.modality == "image" {
                        continue;
                    }
                } else if &rec.modality != m {
                    continue;
                }
            }
            if let Some(ref e) = ext_norm {
                if &rec.extension != e {
                    continue;
                }
            }
            if let Some(ref p) = prefix_norm {
                if !rec.path.to_ascii_lowercase().contains(p) {
                    continue;
                }
            }
            records.push(rec);
        }

        let total = records.len() as u64;
        let capped_limit = limit.clamp(1, 500);
        let paged = records
            .into_iter()
            .skip(offset)
            .take(capped_limit)
            .collect();
        Ok((paged, total))
    }

    /// Return a chunk together with its immediate previous and next sibling chunks from the same file.
    pub fn get_chunk_context(&self, id: i64) -> Result<Option<ChunkContext>> {
        let Some(target) = self.get_chunk(id)? else {
            return Ok(None);
        };
        let conn = self.conn.lock().expect("store lock poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, file_path, modality, heading_or_symbol, start_line, end_line, page_number, content
             FROM chunks
             WHERE file_path = ?1
             ORDER BY COALESCE(page_number, 0) ASC, COALESCE(start_line, 0) ASC, id ASC",
        )?;
        let siblings = stmt
            .query_map(params![target.file_path], map_chunk_preview)?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        let Some(pos) = siblings.iter().position(|c| c.id == id) else {
            return Ok(None);
        };
        let prev = pos.checked_sub(1).and_then(|i| siblings.get(i).cloned());
        let next = siblings.get(pos + 1).cloned();
        let chunk = siblings[pos].clone();
        Ok(Some(ChunkContext {
            chunk,
            prev,
            next,
            sibling_count: siblings.len(),
        }))
    }

    /// Append a search log entry and cap history to the latest 500 queries.
    pub fn record_search(
        &self,
        query: &str,
        modality: &str,
        hit_count: usize,
        total_ms: f64,
        reranked: bool,
    ) -> Result<()> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let now = chrono::Utc::now().timestamp();
        let conn = self.conn.lock().expect("store lock poisoned");
        conn.execute(
            "INSERT INTO search_logs (query, modality, hit_count, total_ms, reranked, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                trimmed,
                modality,
                hit_count as i64,
                total_ms,
                if reranked { 1i64 } else { 0i64 },
                now
            ],
        )?;
        conn.execute(
            "DELETE FROM search_logs
             WHERE id NOT IN (SELECT id FROM search_logs ORDER BY id DESC LIMIT 500)",
            [],
        )?;
        Ok(())
    }

    /// Aggregate corpus modality/extension breakdown and recent query latency percentiles.
    pub fn analytics(&self) -> Result<AnalyticsReport> {
        let (files, _) = self.list_files(None, None, None, 500, 0)?;
        let mut by_mod: HashMap<String, BucketStat> = HashMap::new();
        let mut by_ext: HashMap<String, BucketStat> = HashMap::new();
        let mut total_bytes = 0u64;

        for f in &files {
            total_bytes += f.size_bytes;
            let mod_entry = by_mod.entry(f.modality.clone()).or_insert_with(|| BucketStat {
                key: f.modality.clone(),
                file_count: 0,
                chunk_count: 0,
                size_bytes: 0,
            });
            mod_entry.file_count += 1;
            mod_entry.chunk_count += f.chunk_count;
            mod_entry.size_bytes += f.size_bytes;

            let ext_key = if f.extension.is_empty() {
                "(none)".to_string()
            } else {
                format!(".{}", f.extension)
            };
            let ext_entry = by_ext.entry(ext_key.clone()).or_insert_with(|| BucketStat {
                key: ext_key,
                file_count: 0,
                chunk_count: 0,
                size_bytes: 0,
            });
            ext_entry.file_count += 1;
            ext_entry.chunk_count += f.chunk_count;
            ext_entry.size_bytes += f.size_bytes;
        }

        let mut by_modality: Vec<BucketStat> = by_mod.into_values().collect();
        by_modality.sort_by(|a, b| b.chunk_count.cmp(&a.chunk_count).then(a.key.cmp(&b.key)));

        let mut by_extension: Vec<BucketStat> = by_ext.into_values().collect();
        by_extension.sort_by(|a, b| b.chunk_count.cmp(&a.chunk_count).then(a.key.cmp(&b.key)));

        let conn = self.conn.lock().expect("store lock poisoned");
        let mut stmt = conn.prepare(
            "SELECT query, modality, hit_count, total_ms, reranked, created_at
             FROM search_logs
             ORDER BY id DESC
             LIMIT 500",
        )?;
        let logs = stmt
            .query_map([], |row| {
                let reranked_int: i64 = row.get(4)?;
                let hit_count: i64 = row.get(2)?;
                Ok(SearchLogEntry {
                    query: row.get(0)?,
                    modality: row.get(1)?,
                    hit_count: hit_count.max(0) as usize,
                    total_ms: row.get(3)?,
                    reranked: reranked_int != 0,
                    created_at: row.get(5)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        drop(stmt);

        let total_files: i64 = conn.query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0))?;
        let exact_chunks: i64 = conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))?;
        drop(conn);

        let total_queries = logs.len() as u64;
        let zero_hit_queries = logs.iter().filter(|l| l.hit_count == 0).count() as u64;
        let mut latencies: Vec<f64> = logs.iter().map(|l| l.total_ms).collect();
        latencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let avg_ms = if latencies.is_empty() {
            0.0
        } else {
            latencies.iter().sum::<f64>() / latencies.len() as f64
        };
        let p50_ms = percentile_sorted(&latencies, 50.0);
        let p95_ms = percentile_sorted(&latencies, 95.0);
        let recent_queries = logs.into_iter().take(20).collect();

        Ok(AnalyticsReport {
            total_files: total_files.max(0) as u64,
            total_chunks: exact_chunks.max(0) as u64,
            total_bytes,
            db_size_bytes: self.db_size_bytes(),
            total_queries,
            zero_hit_queries,
            avg_ms: (avg_ms * 100.0).round() / 100.0,
            p50_ms: (p50_ms * 100.0).round() / 100.0,
            p95_ms: (p95_ms * 100.0).round() / 100.0,
            by_modality,
            by_extension,
            recent_queries,
        })
    }

    pub fn create_session(&self, title: &str) -> Result<ChatSessionSummary> {
        let now = chrono::Utc::now().timestamp();
        let clean_title: String = title.trim().chars().take(120).collect();
        let final_title = if clean_title.is_empty() {
            "Untitled thread".to_string()
        } else {
            clean_title
        };
        let conn = self.conn.lock().expect("store lock poisoned");
        conn.execute(
            "INSERT INTO chat_sessions (title, created_at, updated_at) VALUES (?1, ?2, ?3)",
            params![final_title, now, now],
        )?;
        let id = conn.last_insert_rowid();
        Ok(ChatSessionSummary {
            id,
            title: final_title,
            message_count: 0,
            created_at: now,
            updated_at: now,
        })
    }

    pub fn list_sessions(&self, limit: usize) -> Result<Vec<ChatSessionSummary>> {
        let conn = self.conn.lock().expect("store lock poisoned");
        let mut stmt = conn.prepare(
            "SELECT s.id, s.title, s.created_at, s.updated_at, COUNT(m.id) AS message_count
             FROM chat_sessions s
             LEFT JOIN chat_messages m ON m.session_id = s.id
             GROUP BY s.id
             ORDER BY s.updated_at DESC, s.id DESC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 200) as i64], |row| {
                let count: i64 = row.get(4)?;
                Ok(ChatSessionSummary {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    created_at: row.get(2)?,
                    updated_at: row.get(3)?,
                    message_count: count.max(0) as u64,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn get_session_messages(
        &self,
        session_id: i64,
    ) -> Result<Option<(ChatSessionSummary, Vec<ChatMessageRecord>)>> {
        let conn = self.conn.lock().expect("store lock poisoned");
        let session = conn
            .query_row(
                "SELECT s.id, s.title, s.created_at, s.updated_at, COUNT(m.id)
                 FROM chat_sessions s
                 LEFT JOIN chat_messages m ON m.session_id = s.id
                 WHERE s.id = ?1
                 GROUP BY s.id",
                params![session_id],
                |row| {
                    let count: i64 = row.get(4)?;
                    Ok(ChatSessionSummary {
                        id: row.get(0)?,
                        title: row.get(1)?,
                        created_at: row.get(2)?,
                        updated_at: row.get(3)?,
                        message_count: count.max(0) as u64,
                    })
                },
            )
            .optional()?;
        let Some(summary) = session else {
            return Ok(None);
        };
        let mut stmt = conn.prepare(
            "SELECT id, session_id, role, content, citations_json, mode, total_ms, created_at
             FROM chat_messages
             WHERE session_id = ?1
             ORDER BY id ASC",
        )?;
        let messages = stmt
            .query_map(params![session_id], |row| {
                Ok(ChatMessageRecord {
                    id: row.get(0)?,
                    session_id: row.get(1)?,
                    role: row.get(2)?,
                    content: row.get(3)?,
                    citations_json: row.get(4)?,
                    mode: row.get(5)?,
                    total_ms: row.get(6)?,
                    created_at: row.get(7)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(Some((summary, messages)))
    }

    pub fn append_message(
        &self,
        session_id: i64,
        role: &str,
        content: &str,
        citations_json: Option<&str>,
        mode: Option<&str>,
        total_ms: Option<f64>,
    ) -> Result<ChatMessageRecord> {
        let now = chrono::Utc::now().timestamp();
        let conn = self.conn.lock().expect("store lock poisoned");
        conn.execute(
            "INSERT INTO chat_messages (session_id, role, content, citations_json, mode, total_ms, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![session_id, role, content, citations_json, mode, total_ms, now],
        )?;
        let id = conn.last_insert_rowid();
        conn.execute(
            "UPDATE chat_sessions SET updated_at = ?1 WHERE id = ?2",
            params![now, session_id],
        )?;
        Ok(ChatMessageRecord {
            id,
            session_id,
            role: role.to_string(),
            content: content.to_string(),
            citations_json: citations_json.map(str::to_string),
            mode: mode.map(str::to_string),
            total_ms,
            created_at: now,
        })
    }

    pub fn delete_session(&self, session_id: i64) -> Result<bool> {
        let conn = self.conn.lock().expect("store lock poisoned");
        conn.execute(
            "DELETE FROM chat_messages WHERE session_id = ?1",
            params![session_id],
        )?;
        let affected = conn.execute(
            "DELETE FROM chat_sessions WHERE id = ?1",
            params![session_id],
        )?;
        Ok(affected > 0)
    }

    pub fn save_preset(&self, name: &str, config: &serde_json::Value) -> Result<SearchPreset> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            anyhow::bail!("preset name must not be empty");
        }
        if trimmed.chars().count() > 80 {
            anyhow::bail!("preset name must be 80 characters or fewer");
        }
        if !config.is_object() {
            anyhow::bail!("preset config must be a JSON object");
        }
        let config_json = serde_json::to_string(config)?;
        let now = chrono::Utc::now().timestamp();
        let conn = self.conn.lock().expect("store lock poisoned");
        conn.execute(
            "INSERT INTO presets (name, config_json, created_at) VALUES (?1, ?2, ?3)
             ON CONFLICT(name) DO UPDATE SET
                 config_json = excluded.config_json,
                 created_at = excluded.created_at",
            params![trimmed, config_json, now],
        )?;
        let id: i64 = conn.query_row(
            "SELECT id FROM presets WHERE name = ?1",
            params![trimmed],
            |r| r.get(0),
        )?;
        Ok(SearchPreset {
            id,
            name: trimmed.to_string(),
            config: config.clone(),
            created_at: now,
        })
    }

    pub fn list_presets(&self) -> Result<Vec<SearchPreset>> {
        let conn = self.conn.lock().expect("store lock poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, name, config_json, created_at
             FROM presets
             ORDER BY name COLLATE NOCASE ASC",
        )?;
        let rows = stmt
            .query_map([], |row| {
                let raw_json: String = row.get(2)?;
                let config: serde_json::Value =
                    serde_json::from_str(&raw_json).unwrap_or_else(|_| serde_json::json!({}));
                Ok(SearchPreset {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    config,
                    created_at: row.get(3)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn delete_preset(&self, id: i64) -> Result<bool> {
        let conn = self.conn.lock().expect("store lock poisoned");
        let affected = conn.execute("DELETE FROM presets WHERE id = ?1", params![id])?;
        Ok(affected > 0)
    }
}

fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (sorted.len() - 1) as f64 * (pct / 100.0);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

fn map_chunk_preview(row: &rusqlite::Row<'_>) -> rusqlite::Result<ChunkPreview> {
    let start_line: Option<i64> = row.get(4)?;
    let end_line: Option<i64> = row.get(5)?;
    let page_number: Option<i64> = row.get(6)?;
    Ok(ChunkPreview {
        id: row.get(0)?,
        file_path: row.get(1)?,
        modality: row.get(2)?,
        heading_or_symbol: row.get(3)?,
        start_line: start_line.map(|v| v as usize),
        end_line: end_line.map(|v| v as usize),
        page_number: page_number.map(|v| v as usize),
        content: row.get(7)?,
    })
}

fn map_stored_chunk(row: &rusqlite::Row<'_>) -> rusqlite::Result<StoredChunk> {
    let modality_str: String = row.get(2)?;
    let start_line: Option<i64> = row.get(4)?;
    let end_line: Option<i64> = row.get(5)?;
    let page_number: Option<i64> = row.get(6)?;
    let dense_blob: Option<Vec<u8>> = row.get(8)?;
    let clip_blob: Option<Vec<u8>> = row.get(9)?;

    Ok(StoredChunk {
        id: row.get(0)?,
        file_path: row.get(1)?,
        modality: Modality::from_db_str(&modality_str),
        heading_or_symbol: row.get(3)?,
        start_line: start_line.map(|v| v as usize),
        end_line: end_line.map(|v| v as usize),
        page_number: page_number.map(|v| v as usize),
        content: row.get(7)?,
        dense_vec: dense_blob.as_deref().map(bytes_to_f32_vec),
        clip_vec: clip_blob.as_deref().map(bytes_to_f32_vec),
    })
}

/// Sanitize arbitrary user query text into a safe FTS5 MATCH expression.
/// Splits on non-alphanumeric boundaries so code punctuation (`::`, `()`, `"`)
/// never triggers FTS5 syntax errors.
pub fn build_fts_query(raw: &str) -> String {
    let mut terms = Vec::new();
    for part in raw.split(|c: char| !c.is_alphanumeric()) {
        let lower = part.trim().to_ascii_lowercase();
        if lower.is_empty() {
            continue;
        }
        if !terms.contains(&lower) {
            terms.push(lower);
        }
        if terms.len() >= 24 {
            break;
        }
    }
    terms
        .into_iter()
        .map(|t| format!("\"{t}\""))
        .collect::<Vec<_>>()
        .join(" OR ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_vector_round_trip_is_exact_and_compact() {
        let vec = vec![0.125_f32, -0.5, 0.0, 1.234_567_9, -3.141_592_7];
        let bytes = f32_slice_to_bytes(&vec);
        assert_eq!(bytes.len(), vec.len() * 4);
        let decoded = bytes_to_f32_vec(&bytes);
        assert_eq!(decoded, vec);
    }

    #[test]
    fn wal_mode_and_fts5_bm25_and_trigger_sync() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("kestrel.db");
        let store = Store::open(&db_path).unwrap();

        assert_eq!(store.journal_mode().unwrap().to_ascii_lowercase(), "wal");

        let dense = vec![0.6_f32, 0.8_f32];
        store
            .upsert_file_with_chunks(
                "/tmp/repo/search.rs",
                "abc123",
                Modality::Code,
                120,
                &[NewChunk {
                    file_path: "/tmp/repo/search.rs".into(),
                    modality: Modality::Code,
                    heading_or_symbol: Some("fn reciprocal_rank_fusion".into()),
                    start_line: Some(10),
                    end_line: Some(25),
                    page_number: None,
                    content: "fn reciprocal_rank_fusion(k: f64) { /* RRF fusion */ }".into(),
                    dense_vec: Some(dense.clone()),
                    clip_vec: None,
                }],
            )
            .unwrap();

        let hits = store
            .search_bm25("reciprocal_rank_fusion::RRF", ModalityFilter::Text, 5)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].score > 0.0);

        let loaded = store.load_chunks(ModalityFilter::All).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].dense_vec.as_deref(), Some(dense.as_slice()));

        // Deleting removes from both chunks and FTS5 via triggers.
        assert!(store.delete_file("/tmp/repo/search.rs").unwrap());
        let after = store
            .search_bm25("reciprocal", ModalityFilter::All, 5)
            .unwrap();
        assert!(after.is_empty());
        assert_eq!(store.stats().unwrap().chunk_count, 0);
    }

    #[test]
    fn fts_query_sanitizes_punctuation() {
        assert_eq!(
            build_fts_query("auth::verify(\"token\" - expired!)"),
            "\"auth\" OR \"verify\" OR \"token\" OR \"expired\""
        );
        assert_eq!(build_fts_query("!!! ---"), "");
    }

    #[test]
    fn explorer_context_analytics_and_sessions_round_trip() {
        let store = Store::open_in_memory().unwrap();
        store
            .upsert_file_with_chunks(
                "/repo/src/lib.rs",
                "1234567890abcdef",
                Modality::Code,
                300,
                &[
                    NewChunk {
                        file_path: "/repo/src/lib.rs".into(),
                        modality: Modality::Code,
                        heading_or_symbol: Some("fn one".into()),
                        start_line: Some(1),
                        end_line: Some(5),
                        page_number: None,
                        content: "fn one() {}".into(),
                        dense_vec: None,
                        clip_vec: None,
                    },
                    NewChunk {
                        file_path: "/repo/src/lib.rs".into(),
                        modality: Modality::Code,
                        heading_or_symbol: Some("fn two".into()),
                        start_line: Some(7),
                        end_line: Some(12),
                        page_number: None,
                        content: "fn two() {}".into(),
                        dense_vec: None,
                        clip_vec: None,
                    },
                    NewChunk {
                        file_path: "/repo/src/lib.rs".into(),
                        modality: Modality::Code,
                        heading_or_symbol: Some("fn three".into()),
                        start_line: Some(14),
                        end_line: Some(20),
                        page_number: None,
                        content: "fn three() {}".into(),
                        dense_vec: None,
                        clip_vec: None,
                    },
                ],
            )
            .unwrap();
        store
            .upsert_file_with_chunks(
                "/repo/docs/guide.md",
                "fedcba9876543210",
                Modality::Markdown,
                120,
                &[NewChunk {
                    file_path: "/repo/docs/guide.md".into(),
                    modality: Modality::Markdown,
                    heading_or_symbol: Some("Guide".into()),
                    start_line: Some(1),
                    end_line: Some(4),
                    page_number: None,
                    content: "# Guide".into(),
                    dense_vec: None,
                    clip_vec: None,
                }],
            )
            .unwrap();

        let (rs_files, rs_total) = store.list_files(None, Some("rs"), Some("/src/"), 10, 0).unwrap();
        assert_eq!(rs_total, 1);
        assert_eq!(rs_files[0].chunk_count, 3);
        assert_eq!(rs_files[0].sha256_short, "1234567890ab");

        let chunks = store.load_chunks(ModalityFilter::All).unwrap();
        let middle = chunks
            .iter()
            .find(|c| c.heading_or_symbol.as_deref() == Some("fn two"))
            .unwrap();
        let ctx = store.get_chunk_context(middle.id).unwrap().unwrap();
        assert_eq!(ctx.sibling_count, 3);
        assert_eq!(ctx.prev.unwrap().heading_or_symbol.as_deref(), Some("fn one"));
        assert_eq!(ctx.next.unwrap().heading_or_symbol.as_deref(), Some("fn three"));

        store.record_search("alpha", "all", 2, 10.0, false).unwrap();
        store.record_search("beta", "text", 0, 20.0, true).unwrap();
        store.record_search("gamma", "text", 5, 30.0, true).unwrap();
        let report = store.analytics().unwrap();
        assert_eq!(report.total_files, 2);
        assert_eq!(report.total_chunks, 4);
        assert_eq!(report.total_queries, 3);
        assert_eq!(report.zero_hit_queries, 1);
        assert!((report.p50_ms - 20.0).abs() < 0.01);

        let session = store.create_session("Architecture Q&A").unwrap();
        store
            .append_message(session.id, "user", "How is data stored?", None, None, None)
            .unwrap();
        store
            .append_message(
                session.id,
                "assistant",
                "In SQLite WAL [1].",
                Some("[]"),
                Some("extractive"),
                Some(3.2),
            )
            .unwrap();
        let list = store.list_sessions(10).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].message_count, 2);
        let (_, msgs) = store.get_session_messages(session.id).unwrap().unwrap();
        assert_eq!(msgs.len(), 2);
        assert!(store.delete_session(session.id).unwrap());
        assert!(store.get_session_messages(session.id).unwrap().is_none());
    }

    #[test]
    fn presets_crud_round_trip() {
        let store = Store::open_in_memory().unwrap();
        let cfg1 = serde_json::json!({
            "modality": "text",
            "rerank": true,
            "weights": { "bm25": 1.5, "dense": 1.0, "clip": 0.0 },
            "extensions": "rs, md"
        });
        let p1 = store.save_preset("Rust Docs", &cfg1).unwrap();
        assert_eq!(p1.name, "Rust Docs");

        // Upsert by same name updates config while keeping a single row.
        let cfg2 = serde_json::json!({
            "modality": "text",
            "rerank": false,
            "weights": { "bm25": 2.0, "dense": 0.5, "clip": 0.0 },
            "extensions": "rs"
        });
        let p1_upd = store.save_preset("Rust Docs", &cfg2).unwrap();
        assert_eq!(p1_upd.id, p1.id);
        assert_eq!(p1_upd.config["rerank"], false);

        // Second preset ordered alphabetically.
        store
            .save_preset("Alpha Images", &serde_json::json!({ "modality": "image" }))
            .unwrap();
        let list = store.list_presets().unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].name, "Alpha Images");
        assert_eq!(list[1].name, "Rust Docs");

        // Presets survive clearing the file index.
        store.clear().unwrap();
        assert_eq!(store.list_presets().unwrap().len(), 2);

        // Validation errors on empty name or non-object config.
        assert!(store.save_preset("   ", &cfg2).is_err());
        assert!(store.save_preset("Bad", &serde_json::json!([1, 2])).is_err());

        assert!(store.delete_preset(p1.id).unwrap());
        assert!(!store.delete_preset(p1.id).unwrap());
        assert_eq!(store.list_presets().unwrap().len(), 1);
    }
}
