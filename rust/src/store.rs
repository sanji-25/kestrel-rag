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
}
