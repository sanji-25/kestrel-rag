use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::chunker::Modality;
use crate::embedder::{cosine_similarity, Embedder};
use crate::store::{ModalityFilter, Store, StoredChunk};

pub const DEFAULT_RRF_K: f64 = 60.0;
pub const DEFAULT_TOP_K: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchWeights {
    #[serde(default = "default_bm25_weight")]
    pub bm25: f64,
    #[serde(default = "default_dense_weight")]
    pub dense: f64,
    #[serde(default = "default_clip_weight")]
    pub clip: f64,
}

fn default_bm25_weight() -> f64 {
    1.0
}
fn default_dense_weight() -> f64 {
    1.0
}
fn default_clip_weight() -> f64 {
    0.6
}

impl Default for SearchWeights {
    fn default() -> Self {
        Self {
            bm25: default_bm25_weight(),
            dense: default_dense_weight(),
            clip: default_clip_weight(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRequest {
    #[serde(default)]
    pub query: String,
    #[serde(default = "default_modality")]
    pub modality: String,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_rerank")]
    pub rerank: bool,
    #[serde(default)]
    pub weights: SearchWeights,
    #[serde(default)]
    pub image_path: Option<String>,
    #[serde(default)]
    pub rrf_k: Option<f64>,
}

fn default_modality() -> String {
    "all".to_string()
}
fn default_top_k() -> usize {
    DEFAULT_TOP_K
}
fn default_rerank() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencyBreakdown {
    pub embed_ms: f64,
    pub bm25_ms: f64,
    pub vector_ms: f64,
    pub rerank_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub chunk_id: i64,
    pub file_path: String,
    pub modality: String,
    pub heading_or_symbol: Option<String>,
    pub start_line: Option<usize>,
    pub end_line: Option<usize>,
    pub page_number: Option<usize>,
    pub citation_label: String,
    pub snippet: String,
    pub content: String,
    pub bm25_score: Option<f64>,
    pub dense_score: Option<f64>,
    pub clip_score: Option<f64>,
    pub rrf_score: f64,
    pub rerank_score: Option<f64>,
    pub final_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponse {
    pub query: String,
    pub modality: String,
    pub reranked: bool,
    pub rrf_k: f64,
    pub weights: SearchWeights,
    pub total_candidates: usize,
    pub latency: LatencyBreakdown,
    pub hits: Vec<SearchHit>,
}

/// Pure Reciprocal Rank Fusion helper:
/// `rrf(doc) = sum_i(weight_i / (k + rank_i))` where `rank_i` is 1-based.
pub fn reciprocal_rank_fusion(channels: &[(f64, &[i64])], k: f64) -> HashMap<i64, f64> {
    let mut scores: HashMap<i64, f64> = HashMap::new();
    let safe_k = k.max(1.0);
    for &(weight, ranked_ids) in channels {
        if weight <= 0.0 {
            continue;
        }
        for (idx, &doc_id) in ranked_ids.iter().enumerate() {
            let rank = (idx + 1) as f64;
            *scores.entry(doc_id).or_insert(0.0) += weight / (safe_k + rank);
        }
    }
    scores
}

/// Validate an optional image query path against canonicalized ingested roots
/// so image-to-image / image-to-code queries cannot traverse outside indexed folders.
pub fn validate_path_in_roots(raw_path: &str, roots: &[PathBuf]) -> Result<PathBuf> {
    if raw_path.contains('\0') {
        anyhow::bail!("forbidden null byte in path");
    }
    let path = Path::new(raw_path);
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        anyhow::bail!("path traversal segments ('..') are forbidden");
    }
    let canonical = path
        .canonicalize()
        .with_context(|| format!("path does not exist or cannot be resolved: {raw_path}"))?;
    let allowed = roots.iter().any(|root| {
        root.canonicalize()
            .map(|r| canonical.starts_with(&r))
            .unwrap_or_else(|_| canonical.starts_with(root))
    });
    if !allowed {
        anyhow::bail!("path is outside authorized indexed root directories");
    }
    Ok(canonical)
}

/// Execute the full multi-stage hybrid retrieval pipeline:
/// BM25 (SQLite FTS5) + Dense (BGE-Small 384-d) + CLIP (ViT-B-32 512-d) -> RRF -> Cross-Encoder Rerank.
pub fn execute_search(
    req: &SearchRequest,
    store: &Store,
    embedder: &dyn Embedder,
) -> Result<SearchResponse> {
    let total_start = Instant::now();
    let filter = ModalityFilter::parse(&req.modality);
    let top_k = req.top_k.clamp(1, 50);
    let rrf_k = req.rrf_k.unwrap_or(DEFAULT_RRF_K).max(1.0);
    let query_trimmed = req.query.trim();
    let weights = SearchWeights {
        bm25: req.weights.bm25.max(0.0),
        dense: req.weights.dense.max(0.0),
        clip: req.weights.clip.max(0.0),
    };

    let validated_image = if let Some(ref raw_img) = req.image_path {
        let trimmed = raw_img.trim();
        if !trimmed.is_empty() {
            let roots = store.list_roots()?;
            Some(validate_path_in_roots(trimmed, &roots)?)
        } else {
            None
        }
    } else {
        None
    };

    if query_trimmed.is_empty() && validated_image.is_none() {
        return Ok(SearchResponse {
            query: req.query.clone(),
            modality: req.modality.clone(),
            reranked: false,
            rrf_k,
            weights,
            total_candidates: 0,
            latency: LatencyBreakdown {
                embed_ms: 0.0,
                bm25_ms: 0.0,
                vector_ms: 0.0,
                rerank_ms: 0.0,
                total_ms: total_start.elapsed().as_secs_f64() * 1000.0,
            },
            hits: Vec::new(),
        });
    }

    let candidate_limit = (top_k * 8).clamp(40, 200);

    // Stage 1: Query embedding (BGE-Small dense text + CLIP text or CLIP image).
    let embed_start = Instant::now();
    let dense_query_vec = if weights.dense > 0.0
        && !query_trimmed.is_empty()
        && filter != ModalityFilter::Image
    {
        Some(embedder.embed_query_dense(query_trimmed)?)
    } else {
        None
    };

    let clip_query_vec = if weights.clip > 0.0 || validated_image.is_some() {
        if let Some(ref img_path) = validated_image {
            let mut vecs = embedder.embed_clip_images(&[img_path.clone()])?;
            vecs.pop()
        } else if !query_trimmed.is_empty() {
            let mut vecs = embedder.embed_clip_texts(&[query_trimmed.to_string()])?;
            vecs.pop()
        } else {
            None
        }
    } else {
        None
    };
    let embed_ms = embed_start.elapsed().as_secs_f64() * 1000.0;

    // Stage 2: Lexical retrieval (BM25 via SQLite FTS5).
    let bm25_start = Instant::now();
    let mut bm25_score_map: HashMap<i64, f64> = HashMap::new();
    let mut bm25_ranked_ids: Vec<i64> = Vec::new();
    if weights.bm25 > 0.0 && !query_trimmed.is_empty() {
        let bm25_hits = store.search_bm25(query_trimmed, filter, candidate_limit)?;
        for h in bm25_hits {
            bm25_score_map.insert(h.chunk_id, h.score);
            bm25_ranked_ids.push(h.chunk_id);
        }
    }
    let bm25_ms = bm25_start.elapsed().as_secs_f64() * 1000.0;

    // Stage 3: Dense + CLIP vector scan over compact SQLite BLOBs.
    let vector_start = Instant::now();
    let all_chunks = store.load_chunks(filter)?;
    let mut chunk_map: HashMap<i64, StoredChunk> = HashMap::with_capacity(all_chunks.len());
    let mut dense_scored: Vec<(i64, f64)> = Vec::new();
    let mut clip_scored: Vec<(i64, f64)> = Vec::new();
    let mut dense_score_map: HashMap<i64, f64> = HashMap::new();
    let mut clip_score_map: HashMap<i64, f64> = HashMap::new();

    for chunk in all_chunks {
        if let Some(ref qv) = dense_query_vec {
            if let Some(ref dv) = chunk.dense_vec {
                let sim = cosine_similarity(qv, dv) as f64;
                dense_score_map.insert(chunk.id, sim);
                dense_scored.push((chunk.id, sim));
            }
        }
        if let Some(ref qv) = clip_query_vec {
            if let Some(ref cv) = chunk.clip_vec {
                let sim = cosine_similarity(qv, cv) as f64;
                clip_score_map.insert(chunk.id, sim);
                clip_scored.push((chunk.id, sim));
            }
        }
        chunk_map.insert(chunk.id, chunk);
    }

    dense_scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    clip_scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    dense_scored.truncate(candidate_limit);
    clip_scored.truncate(candidate_limit);

    let dense_ranked_ids: Vec<i64> = dense_scored.iter().map(|&(id, _)| id).collect();
    let clip_ranked_ids: Vec<i64> = clip_scored.iter().map(|&(id, _)| id).collect();

    let clip_effective_weight = if validated_image.is_some() && weights.clip <= 0.0 {
        1.0
    } else {
        weights.clip
    };

    let rrf_map = reciprocal_rank_fusion(
        &[
            (weights.bm25, &bm25_ranked_ids),
            (weights.dense, &dense_ranked_ids),
            (clip_effective_weight, &clip_ranked_ids),
        ],
        rrf_k,
    );

    let mut fused: Vec<(i64, f64)> = rrf_map.into_iter().collect();
    fused.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let total_candidates = fused.len();
    let vector_ms = vector_start.elapsed().as_secs_f64() * 1000.0;

    // Build candidate pool for optional reranking.
    let pool_len = (top_k * 3).clamp(15, 30).min(fused.len());
    let mut hits: Vec<SearchHit> = fused
        .iter()
        .take(pool_len)
        .filter_map(|&(chunk_id, rrf_score)| {
            let chunk = chunk_map.get(&chunk_id)?;
            Some(build_hit(
                chunk,
                query_trimmed,
                bm25_score_map.get(&chunk_id).copied(),
                dense_score_map.get(&chunk_id).copied(),
                clip_score_map.get(&chunk_id).copied(),
                rrf_score,
            ))
        })
        .collect();

    // Stage 4: Optional Cross-Encoder Reranking on top-N RRF text candidates.
    let rerank_start = Instant::now();
    let mut reranked = false;
    if req.rerank && !query_trimmed.is_empty() && !hits.is_empty() {
        let text_indices: Vec<usize> = hits
            .iter()
            .enumerate()
            .filter(|(_, h)| h.modality != Modality::Image.as_str())
            .map(|(i, _)| i)
            .collect();

        if !text_indices.is_empty() {
            let docs: Vec<String> = text_indices
                .iter()
                .map(|&i| {
                    let h = &hits[i];
                    match h.heading_or_symbol {
                        Some(ref hs) => format!("{hs}\n{}", h.content),
                        None => h.content.clone(),
                    }
                })
                .collect();

            match embedder.rerank(query_trimmed, &docs, docs.len()) {
                Ok(scores) => {
                    reranked = true;
                    // Capture ordered text hits by cross-encoder score while preserving
                    // image positions inside mixed-modality (`all`) results.
                    let mut ordered_text_hits = Vec::with_capacity(scores.len());
                    for rs in scores {
                        if let Some(&orig_idx) = text_indices.get(rs.index) {
                            let mut h = hits[orig_idx].clone();
                            let rounded = round4(rs.score);
                            h.rerank_score = Some(rounded);
                            h.final_score = rounded;
                            ordered_text_hits.push(h);
                        }
                    }
                    let mut iter = ordered_text_hits.into_iter();
                    for &slot in &text_indices {
                        if let Some(replacement) = iter.next() {
                            hits[slot] = replacement;
                        }
                    }
                }
                Err(err) => {
                    tracing::warn!(error = %err, "reranker failed; falling back to RRF ordering");
                }
            }
        }
    }
    let rerank_ms = if req.rerank && !query_trimmed.is_empty() {
        rerank_start.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    };

    hits.truncate(top_k);

    let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
    Ok(SearchResponse {
        query: req.query.clone(),
        modality: req.modality.clone(),
        reranked,
        rrf_k,
        weights,
        total_candidates,
        latency: LatencyBreakdown {
            embed_ms: round2(embed_ms),
            bm25_ms: round2(bm25_ms),
            vector_ms: round2(vector_ms),
            rerank_ms: round2(rerank_ms),
            total_ms: round2(total_ms),
        },
        hits,
    })
}

fn build_hit(
    chunk: &StoredChunk,
    query: &str,
    bm25_score: Option<f64>,
    dense_score: Option<f64>,
    clip_score: Option<f64>,
    rrf_score: f64,
) -> SearchHit {
    let citation_label = format_citation_label(
        &chunk.file_path,
        chunk.start_line,
        chunk.end_line,
        chunk.page_number,
    );
    SearchHit {
        chunk_id: chunk.id,
        file_path: chunk.file_path.clone(),
        modality: chunk.modality.as_str().to_string(),
        heading_or_symbol: chunk.heading_or_symbol.clone(),
        start_line: chunk.start_line,
        end_line: chunk.end_line,
        page_number: chunk.page_number,
        citation_label,
        snippet: extract_snippet(&chunk.content, query, 280),
        content: chunk.content.clone(),
        bm25_score: bm25_score.map(round4),
        dense_score: dense_score.map(round4),
        clip_score: clip_score.map(round4),
        rrf_score: round4(rrf_score),
        rerank_score: None,
        final_score: round4(rrf_score),
    }
}

pub fn format_citation_label(
    file_path: &str,
    start_line: Option<usize>,
    end_line: Option<usize>,
    page_number: Option<usize>,
) -> String {
    let short = Path::new(file_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(file_path);
    if let Some(page) = page_number {
        format!("{short}#p{page}")
    } else if let (Some(s), Some(e)) = (start_line, end_line) {
        if s == e {
            format!("{short}:L{s}")
        } else {
            format!("{short}:L{s}-L{e}")
        }
    } else {
        short.to_string()
    }
}

fn extract_snippet(content: &str, query: &str, max_chars: usize) -> String {
    let compact = content.replace('\r', "");
    if compact.chars().count() <= max_chars {
        return compact;
    }

    let lower = compact.to_ascii_lowercase();
    let best_byte = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 2)
        .filter_map(|term| lower.find(&term.to_ascii_lowercase()))
        .min()
        .unwrap_or(0);

    // Convert byte position safely to char index.
    let match_char = compact[..best_byte.min(compact.len())].chars().count();
    let chars: Vec<char> = compact.chars().collect();
    let start = match_char.saturating_sub(max_chars / 3);
    let end = (start + max_chars).min(chars.len());
    let mut snippet: String = chars[start..end].iter().collect();
    if start > 0 {
        snippet.insert_str(0, "…");
    }
    if end < chars.len() {
        snippet.push('…');
    }
    snippet
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::MockEmbedder;
    use crate::store::NewChunk;

    #[test]
    fn rrf_math_and_weight_sensitivity() {
        let bm25 = vec![10, 20, 30];
        let dense = vec![20, 30, 10];
        let k = 60.0;

        // Equal weights: doc 20 has rank 2 + rank 1, beating doc 10 (1 + 3).
        let equal = reciprocal_rank_fusion(&[(1.0, &bm25), (1.0, &dense)], k);
        let expected_20 = 1.0 / 62.0 + 1.0 / 61.0;
        let expected_10 = 1.0 / 61.0 + 1.0 / 63.0;
        assert!((equal[&20] - expected_20).abs() < 1e-12);
        assert!((equal[&10] - expected_10).abs() < 1e-12);
        assert!(equal[&20] > equal[&10]);

        // Heavy BM25 weight flips doc 10 above doc 20.
        let bm25_heavy = reciprocal_rank_fusion(&[(5.0, &bm25), (0.1, &dense)], k);
        assert!(bm25_heavy[&10] > bm25_heavy[&20]);

        // Zero weight disables a channel completely.
        let dense_only = reciprocal_rank_fusion(&[(0.0, &bm25), (1.0, &dense)], k);
        assert!(dense_only[&20] > dense_only[&30]);
        assert!(dense_only[&30] > dense_only[&10]);
    }

    #[test]
    fn hybrid_search_fuses_bm25_dense_and_clip() {
        let store = Store::open_in_memory().unwrap();
        let emb = MockEmbedder::new();

        let text_a = "Reciprocal Rank Fusion combines BM25 and dense cosine rankings with k=60.";
        let text_b = "SQLite WAL mode stores binary f32 vectors cleanly without containers.";
        let dense_vecs = emb
            .embed_texts(&[text_a.to_string(), text_b.to_string()])
            .unwrap();
        let clip_text_vecs = emb
            .embed_clip_texts(&[text_a.to_string(), text_b.to_string()])
            .unwrap();

        store
            .upsert_file_with_chunks(
                "/repo/search.rs",
                "h1",
                Modality::Code,
                100,
                &[NewChunk {
                    file_path: "/repo/search.rs".into(),
                    modality: Modality::Code,
                    heading_or_symbol: Some("fn rrf_fuse".into()),
                    start_line: Some(12),
                    end_line: Some(30),
                    page_number: None,
                    content: text_a.into(),
                    dense_vec: Some(dense_vecs[0].clone()),
                    clip_vec: Some(clip_text_vecs[0].clone()),
                }],
            )
            .unwrap();

        store
            .upsert_file_with_chunks(
                "/repo/store.rs",
                "h2",
                Modality::Code,
                100,
                &[NewChunk {
                    file_path: "/repo/store.rs".into(),
                    modality: Modality::Code,
                    heading_or_symbol: Some("struct Store".into()),
                    start_line: Some(1),
                    end_line: Some(20),
                    page_number: None,
                    content: text_b.into(),
                    dense_vec: Some(dense_vecs[1].clone()),
                    clip_vec: Some(clip_text_vecs[1].clone()),
                }],
            )
            .unwrap();

        let resp = execute_search(
            &SearchRequest {
                query: "Reciprocal Rank Fusion".into(),
                modality: "text".into(),
                top_k: 5,
                rerank: true,
                weights: SearchWeights::default(),
                image_path: None,
                rrf_k: Some(60.0),
            },
            &store,
            &emb,
        )
        .unwrap();

        assert!(resp.reranked);
        assert_eq!(resp.hits.len(), 2);
        assert_eq!(resp.hits[0].file_path, "/repo/search.rs");
        assert!(resp.hits[0].bm25_score.is_some());
        assert!(resp.hits[0].dense_score.is_some());
        assert!(resp.hits[0].rerank_score.is_some());
        assert_eq!(resp.hits[0].citation_label, "search.rs:L12-L30");
    }

    #[test]
    fn clip_image_query_retrieves_similar_image_and_guards_roots() {
        let dir = tempfile::tempdir().unwrap();
        let img_a = dir.path().join("arch_blue.png");
        image::RgbImage::from_fn(24, 24, |_, _| image::Rgb([30, 80, 220]))
            .save(&img_a)
            .unwrap();
        let img_b = dir.path().join("sunset_red.png");
        image::RgbImage::from_fn(24, 24, |_, _| image::Rgb([220, 60, 40]))
            .save(&img_b)
            .unwrap();

        let store = Store::open_in_memory().unwrap();
        let emb = MockEmbedder::new();
        crate::ingest::ingest_directory(dir.path(), &store, &emb).unwrap();

        let resp = execute_search(
            &SearchRequest {
                query: String::new(),
                modality: "image".into(),
                top_k: 2,
                rerank: false,
                weights: SearchWeights {
                    bm25: 0.0,
                    dense: 0.0,
                    clip: 1.0,
                },
                image_path: Some(img_a.to_string_lossy().to_string()),
                rrf_k: Some(60.0),
            },
            &store,
            &emb,
        )
        .unwrap();

        assert_eq!(resp.hits.len(), 2);
        assert!(resp.hits[0].file_path.ends_with("arch_blue.png"));
        assert!((resp.hits[0].clip_score.unwrap() - 1.0).abs() < 1e-3);

        let err = execute_search(
            &SearchRequest {
                query: String::new(),
                modality: "image".into(),
                top_k: 2,
                rerank: false,
                weights: SearchWeights::default(),
                image_path: Some(format!("{}/../escape.png", dir.path().display())),
                rrf_k: Some(60.0),
            },
            &store,
            &emb,
        );
        assert!(err.is_err());
    }
}
