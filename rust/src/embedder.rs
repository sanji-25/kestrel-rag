use anyhow::{Context, Result};
use fastembed::{
    EmbeddingModel, ImageEmbedding, ImageEmbeddingModel, ImageInitOptions, RerankInitOptions,
    RerankerModel, TextEmbedding, TextInitOptions, TextRerank,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const DENSE_DIM: usize = 384;
pub const CLIP_DIM: usize = 512;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStatus {
    pub backend: String,
    pub dense_model: String,
    pub dense_state: String,
    pub clip_text_model: String,
    pub clip_text_state: String,
    pub clip_image_model: String,
    pub clip_image_state: String,
    pub reranker_model: String,
    pub reranker_state: String,
}

#[derive(Debug, Clone)]
pub struct RerankScore {
    pub index: usize,
    pub score: f64,
}

/// Trait abstracting local ONNX embedding & reranking engines so automated tests
/// can run deterministically with `MockEmbedder` without downloading model weights.
pub trait Embedder: Send + Sync {
    fn model_status(&self) -> ModelStatus;
    fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    fn embed_query_dense(&self, query: &str) -> Result<Vec<f32>>;
    fn embed_clip_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    fn embed_clip_images(&self, paths: &[PathBuf]) -> Result<Vec<Vec<f32>>>;
    fn rerank(&self, query: &str, documents: &[String], top_k: usize) -> Result<Vec<RerankScore>>;
}

/// Cosine similarity between two equal-length float vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= 1e-8 {
        0.0
    } else {
        dot / denom
    }
}

pub fn l2_normalize(vec: &mut [f32]) {
    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

/// Deterministic, offline-safe embedder used by `cargo test` and optional `--mock-embedder` runs.
#[derive(Debug, Default)]
pub struct MockEmbedder;

impl MockEmbedder {
    pub fn new() -> Self {
        Self
    }

    fn hash_tokens(text: &str, dim: usize, salt: u64) -> Vec<f32> {
        let mut vec = vec![0.0_f32; dim];
        let tokens = tokenize_for_mock(text);
        if tokens.is_empty() {
            return vec;
        }

        for token in &tokens {
            add_signed_feature(&mut vec, token, 1.0, salt);
            // Expand lightweight domain concepts so semantic paraphrases align in mock mode.
            for concept in expand_concept(token) {
                add_signed_feature(&mut vec, concept, 0.55, salt.wrapping_add(17));
            }
            // Character trigrams give partial-identifier matching.
            if token.len() >= 4 {
                let chars: Vec<char> = token.chars().collect();
                for win in chars.windows(3) {
                    let gram: String = win.iter().collect();
                    add_signed_feature(&mut vec, &gram, 0.25, salt.wrapping_add(31));
                }
            }
        }
        // Adjacent token bigrams capture short phrases.
        for pair in tokens.windows(2) {
            let bigram = format!("{}_{}", pair[0], pair[1]);
            add_signed_feature(&mut vec, &bigram, 0.7, salt.wrapping_add(53));
        }

        l2_normalize(&mut vec);
        vec
    }

    fn embed_image_mock(path: &Path) -> Result<Vec<f32>> {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("image");
        let parent = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("");
        let label = format!("{parent} {stem} image diagram picture visual");
        let mut vec = Self::hash_tokens(&label, CLIP_DIM, 0xC11F_512D);

        // Blend simple image color/aspect descriptors into the vector tail for image-to-image similarity.
        if let Ok(img) = image::open(path) {
            let rgb = img.to_rgb8();
            let (w, h) = rgb.dimensions();
            let step_x = (w / 16).max(1);
            let step_y = (h / 16).max(1);
            let mut r_sum = 0.0_f32;
            let mut g_sum = 0.0_f32;
            let mut b_sum = 0.0_f32;
            let mut count = 0.0_f32;
            for y in (0..h).step_by(step_y as usize) {
                for x in (0..w).step_by(step_x as usize) {
                    let px = rgb.get_pixel(x, y);
                    r_sum += px[0] as f32 / 255.0;
                    g_sum += px[1] as f32 / 255.0;
                    b_sum += px[2] as f32 / 255.0;
                    count += 1.0;
                }
            }
            if count > 0.0 {
                let aspect = (w as f32 / h.max(1) as f32).clamp(0.1, 4.0) / 4.0;
                let base = CLIP_DIM - 4;
                vec[base] += (r_sum / count) * 0.4;
                vec[base + 1] += (g_sum / count) * 0.4;
                vec[base + 2] += (b_sum / count) * 0.4;
                vec[base + 3] += aspect * 0.4;
            }
        }
        l2_normalize(&mut vec);
        Ok(vec)
    }
}

impl Embedder for MockEmbedder {
    fn model_status(&self) -> ModelStatus {
        ModelStatus {
            backend: "mock".to_string(),
            dense_model: "mock/bge-small-384".to_string(),
            dense_state: "mock".to_string(),
            clip_text_model: "mock/clip-vit-b32-512".to_string(),
            clip_text_state: "mock".to_string(),
            clip_image_model: "mock/clip-vit-b32-512".to_string(),
            clip_image_state: "mock".to_string(),
            reranker_model: "mock/bge-reranker-base".to_string(),
            reranker_state: "mock".to_string(),
        }
    }

    fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| Self::hash_tokens(t, DENSE_DIM, 0xB6E5_384D))
            .collect())
    }

    fn embed_query_dense(&self, query: &str) -> Result<Vec<f32>> {
        Ok(Self::hash_tokens(query, DENSE_DIM, 0xB6E5_384D))
    }

    fn embed_clip_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| Self::hash_tokens(t, CLIP_DIM, 0xC11F_512D))
            .collect())
    }

    fn embed_clip_images(&self, paths: &[PathBuf]) -> Result<Vec<Vec<f32>>> {
        paths.iter().map(|p| Self::embed_image_mock(p)).collect()
    }

    fn rerank(&self, query: &str, documents: &[String], top_k: usize) -> Result<Vec<RerankScore>> {
        let q_lower = query.to_ascii_lowercase();
        let q_tokens: Vec<String> = tokenize_for_mock(query);
        let q_set: HashSet<&str> = q_tokens.iter().map(|s| s.as_str()).collect();
        let q_vec = Self::hash_tokens(query, DENSE_DIM, 0xB6E5_384D);

        let mut scored: Vec<RerankScore> = documents
            .iter()
            .enumerate()
            .map(|(index, doc)| {
                let d_lower = doc.to_ascii_lowercase();
                let d_tokens = tokenize_for_mock(doc);
                let d_set: HashSet<&str> = d_tokens.iter().map(|s| s.as_str()).collect();
                let overlap = if q_set.is_empty() {
                    0.0
                } else {
                    q_set.intersection(&d_set).count() as f64 / q_set.len() as f64
                };
                let phrase_boost = if !q_lower.trim().is_empty() && d_lower.contains(q_lower.trim())
                {
                    0.45
                } else {
                    0.0
                };
                let d_vec = Self::hash_tokens(doc, DENSE_DIM, 0xB6E5_384D);
                let cos = cosine_similarity(&q_vec, &d_vec) as f64;
                // Reward focused, concise matches slightly over huge noisy blocks.
                let density = 1.0 / (1.0 + (doc.len() as f64 / 2400.0));
                let raw = (overlap * 0.55) + (cos * 0.35) + phrase_boost + (density * 0.10);
                // Sigmoid-like mapping into (0, 1) similar to calibrated reranker outputs.
                let score = 1.0 / (1.0 + (-(raw * 4.0 - 1.2)).exp());
                RerankScore { index, score }
            })
            .collect();

        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);
        Ok(scored)
    }
}

fn fnv1a_64(s: &str, salt: u64) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64 ^ salt;
    for b in s.bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn add_signed_feature(vec: &mut [f32], feature: &str, weight: f32, salt: u64) {
    let h = fnv1a_64(feature, salt);
    let idx = (h as usize) % vec.len();
    let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
    vec[idx] += sign * weight;
}

fn tokenize_for_mock(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for part in text.split(|c: char| !c.is_alphanumeric()) {
        let lower = part.trim().to_ascii_lowercase();
        if lower.len() >= 2 && !is_stopword(&lower) {
            out.push(lower);
        }
    }
    out
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "the" | "and" | "for" | "are" | "but" | "not" | "you" | "all" | "can" | "was" | "one"
            | "our" | "out" | "day" | "get" | "has" | "him" | "his" | "how" | "its" | "may"
            | "new" | "now" | "old" | "see" | "two" | "who" | "did" | "with" | "from" | "this"
            | "that" | "have" | "will" | "what" | "when" | "where" | "which" | "into" | "about"
            | "there" | "their"
    )
}

fn expand_concept(token: &str) -> &'static [&'static str] {
    match token {
        "sqlite" | "sql" | "wal" | "database" | "db" | "storage" | "persist" | "persistence" => {
            &["__concept_storage", "__concept_db"]
        }
        "fts5" | "bm25" | "lexical" | "keyword" | "fulltext" => {
            &["__concept_lexical", "__concept_search"]
        }
        "vector" | "vectors" | "embedding" | "embeddings" | "dense" | "semantic" | "cosine" => {
            &["__concept_vector", "__concept_semantic"]
        }
        "rrf" | "fusion" | "reciprocal" | "hybrid" | "rerank" | "reranker" | "cross" => {
            &["__concept_ranking", "__concept_search"]
        }
        "clip" | "image" | "images" | "diagram" | "chart" | "screenshot" | "architecture"
        | "visual" | "thumbnail" | "png" | "jpeg" => &["__concept_visual"],
        "rag" | "citation" | "citations" | "llm" | "prompt" | "sse" | "stream" | "streaming"
        | "grounded" => &["__concept_rag"],
        "watch" | "watcher" | "notify" | "debounce" | "incremental" | "sha256" | "hash" => {
            &["__concept_ingest"]
        }
        "pdf" | "page" | "pages" | "document" => &["__concept_pdf"],
        "auth" | "security" | "traversal" | "symlink" | "canonical" | "guard" => {
            &["__concept_security"]
        }
        _ => &[],
    }
}

/// Real local ONNX engine powered by `fastembed` (BAAI/bge-small-en-v1.5,
/// CLIP-ViT-B-32 text+image, and BAAI/bge-reranker-base). Models initialize lazily
/// on first use (or eagerly via `preload_all()`).
pub struct FastEmbedEngine {
    cache_dir: PathBuf,
    dense: Mutex<Option<TextEmbedding>>,
    clip_text: Mutex<Option<TextEmbedding>>,
    clip_image: Mutex<Option<ImageEmbedding>>,
    reranker: Mutex<Option<TextRerank>>,
    status: Mutex<ModelStatus>,
}

impl FastEmbedEngine {
    pub fn new(cache_dir: PathBuf) -> Self {
        Self {
            cache_dir,
            dense: Mutex::new(None),
            clip_text: Mutex::new(None),
            clip_image: Mutex::new(None),
            reranker: Mutex::new(None),
            status: Mutex::new(ModelStatus {
                backend: "fastembed-onnx".to_string(),
                dense_model: "BAAI/bge-small-en-v1.5".to_string(),
                dense_state: "lazy".to_string(),
                clip_text_model: "Qdrant/clip-ViT-B-32-text".to_string(),
                clip_text_state: "lazy".to_string(),
                clip_image_model: "Qdrant/clip-ViT-B-32-vision".to_string(),
                clip_image_state: "lazy".to_string(),
                reranker_model: "BAAI/bge-reranker-base".to_string(),
                reranker_state: "lazy".to_string(),
            }),
        }
    }

    pub fn preload_all(&self) -> Result<()> {
        let _ = self.ensure_dense()?;
        let _ = self.ensure_clip_text()?;
        let _ = self.ensure_clip_image()?;
        let _ = self.ensure_reranker()?;
        Ok(())
    }

    fn ensure_dense(&self) -> Result<()> {
        let mut guard = self.dense.lock().expect("dense lock poisoned");
        if guard.is_some() {
            return Ok(());
        }
        std::fs::create_dir_all(&self.cache_dir).ok();
        let opts = TextInitOptions::new(EmbeddingModel::BGESmallENV15)
            .with_cache_dir(self.cache_dir.clone())
            .with_show_download_progress(true);
        match TextEmbedding::try_new(opts) {
            Ok(model) => {
                *guard = Some(model);
                self.status.lock().unwrap().dense_state = "ready".to_string();
                Ok(())
            }
            Err(err) => {
                self.status.lock().unwrap().dense_state = format!("error: {err}");
                Err(err).context("failed initializing BAAI/bge-small-en-v1.5 ONNX model")
            }
        }
    }

    fn ensure_clip_text(&self) -> Result<()> {
        let mut guard = self.clip_text.lock().expect("clip_text lock poisoned");
        if guard.is_some() {
            return Ok(());
        }
        std::fs::create_dir_all(&self.cache_dir).ok();
        let opts = TextInitOptions::new(EmbeddingModel::ClipVitB32)
            .with_cache_dir(self.cache_dir.clone())
            .with_show_download_progress(true);
        match TextEmbedding::try_new(opts) {
            Ok(model) => {
                *guard = Some(model);
                self.status.lock().unwrap().clip_text_state = "ready".to_string();
                Ok(())
            }
            Err(err) => {
                self.status.lock().unwrap().clip_text_state = format!("error: {err}");
                Err(err).context("failed initializing CLIP-ViT-B-32 text ONNX model")
            }
        }
    }

    fn ensure_clip_image(&self) -> Result<()> {
        let mut guard = self.clip_image.lock().expect("clip_image lock poisoned");
        if guard.is_some() {
            return Ok(());
        }
        std::fs::create_dir_all(&self.cache_dir).ok();
        let opts = ImageInitOptions::new(ImageEmbeddingModel::ClipVitB32)
            .with_cache_dir(self.cache_dir.clone())
            .with_show_download_progress(true);
        match ImageEmbedding::try_new(opts) {
            Ok(model) => {
                *guard = Some(model);
                self.status.lock().unwrap().clip_image_state = "ready".to_string();
                Ok(())
            }
            Err(err) => {
                self.status.lock().unwrap().clip_image_state = format!("error: {err}");
                Err(err).context("failed initializing CLIP-ViT-B-32 vision ONNX model")
            }
        }
    }

    fn ensure_reranker(&self) -> Result<()> {
        let mut guard = self.reranker.lock().expect("reranker lock poisoned");
        if guard.is_some() {
            return Ok(());
        }
        std::fs::create_dir_all(&self.cache_dir).ok();
        let opts = RerankInitOptions::new(RerankerModel::BGERerankerBase)
            .with_cache_dir(self.cache_dir.clone())
            .with_show_download_progress(true);
        match TextRerank::try_new(opts) {
            Ok(model) => {
                *guard = Some(model);
                self.status.lock().unwrap().reranker_state = "ready".to_string();
                Ok(())
            }
            Err(err) => {
                self.status.lock().unwrap().reranker_state = format!("error: {err}");
                Err(err).context("failed initializing BAAI/bge-reranker-base ONNX model")
            }
        }
    }
}

impl Embedder for FastEmbedEngine {
    fn model_status(&self) -> ModelStatus {
        self.status.lock().unwrap().clone()
    }

    fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_dense()?;
        let mut guard = self.dense.lock().expect("dense lock poisoned");
        let model = guard.as_mut().expect("dense model loaded");
        model
            .embed(texts, Some(32))
            .context("dense text embedding failed")
    }

    fn embed_query_dense(&self, query: &str) -> Result<Vec<f32>> {
        let prefixed = format!("Represent this sentence for searching relevant passages: {query}");
        let mut out = self.embed_texts(&[prefixed])?;
        Ok(out.pop().unwrap_or_default())
    }

    fn embed_clip_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_clip_text()?;
        let mut guard = self.clip_text.lock().expect("clip_text lock poisoned");
        let model = guard.as_mut().expect("clip text model loaded");
        model
            .embed(texts, Some(32))
            .context("CLIP text embedding failed")
    }

    fn embed_clip_images(&self, paths: &[PathBuf]) -> Result<Vec<Vec<f32>>> {
        if paths.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_clip_image()?;
        let mut guard = self.clip_image.lock().expect("clip_image lock poisoned");
        let model = guard.as_mut().expect("clip image model loaded");
        model
            .embed(paths, Some(16))
            .context("CLIP image embedding failed")
    }

    fn rerank(&self, query: &str, documents: &[String], top_k: usize) -> Result<Vec<RerankScore>> {
        if documents.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        self.ensure_reranker()?;
        let mut guard = self.reranker.lock().expect("reranker lock poisoned");
        let model = guard.as_mut().expect("reranker model loaded");
        let doc_refs: Vec<&str> = documents.iter().map(|s| s.as_str()).collect();
        let results = model
            .rerank(query, doc_refs, false, Some(16))
            .context("cross-encoder rerank failed")?;
        let mut scored: Vec<RerankScore> = results
            .into_iter()
            .map(|r| RerankScore {
                index: r.index,
                score: r.score as f64,
            })
            .collect();
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);
        Ok(scored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_embedder_is_deterministic_and_normalized() {
        let emb = MockEmbedder::new();
        let a = emb.embed_query_dense("hybrid BM25 and dense vector fusion").unwrap();
        let b = emb.embed_query_dense("hybrid BM25 and dense vector fusion").unwrap();
        let c = emb.embed_query_dense("baking sourdough bread recipe").unwrap();
        assert_eq!(a.len(), DENSE_DIM);
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-5);
        assert!(cosine_similarity(&a, &c) < 0.5);
    }

    #[test]
    fn mock_reranker_prioritizes_exact_match() {
        let emb = MockEmbedder::new();
        let docs = vec![
            "unrelated gardening notes about tomatoes".to_string(),
            "reciprocal rank fusion combines bm25 and dense scores with k=60".to_string(),
            "general notes on ranking systems".to_string(),
        ];
        let ranked = emb.rerank("reciprocal rank fusion", &docs, 3).unwrap();
        assert_eq!(ranked[0].index, 1);
        assert!(ranked[0].score > ranked[1].score);
    }
}
