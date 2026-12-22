use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Instant;
use tokio::sync::mpsc;

use crate::search::{LatencyBreakdown, SearchHit, SearchResponse};

#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub base_url: Option<String>,
    pub model: String,
    pub api_key: Option<String>,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            base_url: None,
            model: "llama3.2".to_string(),
            api_key: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Citation {
    pub index: usize,
    pub chunk_id: i64,
    pub file_path: String,
    pub label: String,
    pub modality: String,
    pub heading_or_symbol: Option<String>,
    pub start_line: Option<usize>,
    pub end_line: Option<usize>,
    pub page_number: Option<usize>,
    pub snippet: String,
    pub rrf_score: f64,
    pub rerank_score: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptPayload {
    pub system: String,
    pub user: String,
}

#[derive(Debug, Clone)]
pub struct RagSseMessage {
    pub event: &'static str,
    pub data: String,
}

/// Build numbered citations and strict citation-grounded prompts from retrieval hits.
pub fn build_grounded_prompt(query: &str, hits: &[SearchHit]) -> (PromptPayload, Vec<Citation>) {
    let citations: Vec<Citation> = hits
        .iter()
        .enumerate()
        .map(|(idx, h)| Citation {
            index: idx + 1,
            chunk_id: h.chunk_id,
            file_path: h.file_path.clone(),
            label: h.citation_label.clone(),
            modality: h.modality.clone(),
            heading_or_symbol: h.heading_or_symbol.clone(),
            start_line: h.start_line,
            end_line: h.end_line,
            page_number: h.page_number,
            snippet: h.snippet.clone(),
            rrf_score: h.rrf_score,
            rerank_score: h.rerank_score,
        })
        .collect();

    let mut context_blocks = Vec::with_capacity(citations.len());
    for (cite, hit) in citations.iter().zip(hits.iter()) {
        let header = match &hit.heading_or_symbol {
            Some(hs) => format!("[{}] {} ({hs})", cite.index, cite.label),
            None => format!("[{}] {}", cite.index, cite.label),
        };
        let body: String = hit.content.chars().take(1200).collect();
        context_blocks.push(format!("{header}\n{body}"));
    }

    let system = "You are Kestrel, a grounded technical research assistant. \
Answer ONLY using the numbered source passages provided in the context. \
Cite every factual claim inline using square brackets like [1] or [2]. \
If the retrieved context does not contain enough evidence to answer, state that clearly \
and do not invent details."
        .to_string();

    let user = if context_blocks.is_empty() {
        format!("Question: {query}\n\nContext: (no matching indexed passages found)")
    } else {
        format!(
            "Question: {query}\n\nRetrieved Context:\n{}\n\n\
Write a concise, well-grounded answer with inline citations.",
            context_blocks.join("\n\n---\n\n")
        )
    };

    (PromptPayload { system, user }, citations)
}

/// Produce a deterministic offline extractive synthesis when no LLM endpoint is configured.
pub fn build_extractive_synthesis(query: &str, citations: &[Citation], hits: &[SearchHit]) -> String {
    if hits.is_empty() {
        return format!(
            "No indexed passages matched \"{query}\". Try indexing a directory or broadening your query."
        );
    }

    let mut out = String::new();
    out.push_str(&format!(
        "Grounded summary for \"{query}\" from {} retrieved source(s) (offline extractive mode):\n\n",
        hits.len()
    ));

    for (cite, hit) in citations.iter().zip(hits.iter()) {
        let single_line = hit
            .snippet
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(3)
            .collect::<Vec<_>>()
            .join(" ");
        let detail = match &hit.heading_or_symbol {
            Some(hs) => format!("**{hs}** — "),
            None => String::new(),
        };
        out.push_str(&format!(
            "- {detail}{single_line} [{}]\n",
            cite.index
        ));
    }

    out.push_str("\nCitation Map:\n");
    for cite in citations {
        out.push_str(&format!("- [{}] `{}`\n", cite.index, cite.label));
    }
    out.push_str(
        "\nSet `LLM_BASE_URL` (e.g. `http://localhost:11434/v1`) and `LLM_MODEL` to stream generative answers from a local OpenAI-compatible model.",
    );
    out
}

/// Stream grounded RAG events (`retrieval`, `prompt`, `token`..., `done`) over `tx`.
pub async fn stream_rag_response(
    query: String,
    search_resp: SearchResponse,
    llm_config: LlmConfig,
    tx: mpsc::Sender<RagSseMessage>,
) {
    let start = Instant::now();
    let (prompt, citations) = build_grounded_prompt(&query, &search_resp.hits);
    let llm_url = llm_config
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());
    let mode = if llm_url.is_some() {
        "llm"
    } else {
        "extractive"
    };
    let model_label = if llm_url.is_some() {
        llm_config.model.clone()
    } else {
        "offline-extractive".to_string()
    };

    let retrieval_payload = json!({
        "query": query,
        "mode": mode,
        "model": model_label,
        "reranked": search_resp.reranked,
        "total_candidates": search_resp.total_candidates,
        "latency": search_resp.latency,
        "citations": citations,
        "hits": search_resp.hits,
    });
    if tx
        .send(RagSseMessage {
            event: "retrieval",
            data: retrieval_payload.to_string(),
        })
        .await
        .is_err()
    {
        return;
    }

    if tx
        .send(RagSseMessage {
            event: "prompt",
            data: json!(prompt).to_string(),
        })
        .await
        .is_err()
    {
        return;
    }

    if let Some(base_url) = llm_url {
        match stream_from_openai_compatible(
            &base_url,
            &llm_config.model,
            llm_config.api_key.as_deref(),
            &prompt,
            &tx,
        )
        .await
        {
            Ok(()) => {}
            Err(err) => {
                let _ = tx
                    .send(RagSseMessage {
                        event: "error",
                        data: json!({
                            "message": format!("LLM proxy error: {err}; emitting extractive fallback.")
                        })
                        .to_string(),
                    })
                    .await;
                let fallback = build_extractive_synthesis(&query, &citations, &search_resp.hits);
                emit_chunked_tokens(&fallback, &tx).await;
            }
        }
    } else {
        let synthesis = build_extractive_synthesis(&query, &citations, &search_resp.hits);
        emit_chunked_tokens(&synthesis, &tx).await;
    }

    let _ = tx
        .send(RagSseMessage {
            event: "done",
            data: json!({
                "mode": mode,
                "model": model_label,
                "citation_count": citations.len(),
                "total_ms": ((start.elapsed().as_secs_f64() * 1000.0 + search_resp.latency.total_ms) * 100.0).round() / 100.0,
                "retrieval_ms": search_resp.latency.total_ms,
            })
            .to_string(),
        })
        .await;
}

async fn emit_chunked_tokens(text: &str, tx: &mpsc::Sender<RagSseMessage>) {
    let mut buf = String::new();
    for ch in text.chars() {
        buf.push(ch);
        if buf.len() >= 24 || ch == '\n' {
            if tx
                .send(RagSseMessage {
                    event: "token",
                    data: json!({ "text": buf }).to_string(),
                })
                .await
                .is_err()
            {
                return;
            }
            buf.clear();
        }
    }
    if !buf.is_empty() {
        let _ = tx
            .send(RagSseMessage {
                event: "token",
                data: json!({ "text": buf }).to_string(),
            })
            .await;
    }
}

async fn stream_from_openai_compatible(
    base_url: &str,
    model: &str,
    api_key: Option<&str>,
    prompt: &PromptPayload,
    tx: &mpsc::Sender<RagSseMessage>,
) -> anyhow::Result<()> {
    let endpoint = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()?;

    let mut req = client.post(&endpoint).json(&json!({
        "model": model,
        "stream": true,
        "temperature": 0.1,
        "messages": [
            { "role": "system", "content": prompt.system },
            { "role": "user", "content": prompt.user },
        ]
    }));

    if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
        req = req.bearer_auth(key);
    }

    let resp = req.send().await?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("HTTP {status}: {body}");
    }

    let mut stream = resp.bytes_stream();
    let mut pending = String::new();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        pending.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = pending.find('\n') {
            let line = pending[..pos].trim().to_string();
            pending.drain(..=pos);
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                return Ok(());
            }
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(data) {
                if let Some(delta) = parsed
                    .pointer("/choices/0/delta/content")
                    .and_then(|v| v.as_str())
                {
                    if !delta.is_empty()
                        && tx
                            .send(RagSseMessage {
                                event: "token",
                                data: json!({ "text": delta }).to_string(),
                            })
                            .await
                            .is_err()
                    {
                        return Ok(());
                    }
                }
            }
        }
    }
    Ok(())
}

// Re-export LatencyBreakdown for convenience in tests if needed.
#[allow(dead_code)]
fn _assert_latency_send(_: LatencyBreakdown) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_hit() -> SearchHit {
        SearchHit {
            chunk_id: 1,
            file_path: "/repo/docs/arch.md".into(),
            modality: "markdown".into(),
            heading_or_symbol: Some("Architecture > Vector Store".into()),
            start_line: Some(12),
            end_line: Some(28),
            page_number: None,
            citation_label: "arch.md:L12-L28".into(),
            snippet: "Kestrel stores f32 vectors as little-endian BLOBs in SQLite WAL.".into(),
            content: "Kestrel stores f32 vectors as little-endian BLOBs in SQLite WAL.".into(),
            bm25_score: Some(2.1),
            dense_score: Some(0.81),
            clip_score: None,
            rrf_score: 0.032,
            rerank_score: Some(0.92),
            final_score: 0.92,
        }
    }

    #[test]
    fn grounded_prompt_includes_numbered_citations() {
        let hits = vec![
            sample_hit(),
            SearchHit {
                chunk_id: 2,
                file_path: "/repo/spec.pdf".into(),
                modality: "pdf".into(),
                heading_or_symbol: Some("Page 3".into()),
                start_line: None,
                end_line: None,
                page_number: Some(3),
                citation_label: "spec.pdf#p3".into(),
                snippet: "Cross-encoder reranking executes over top-N RRF text candidates.".into(),
                content: "Cross-encoder reranking executes over top-N RRF text candidates.".into(),
                bm25_score: Some(1.4),
                dense_score: Some(0.75),
                clip_score: None,
                rrf_score: 0.029,
                rerank_score: Some(0.88),
                final_score: 0.88,
            },
        ];
        let (prompt, cites) = build_grounded_prompt("How are vectors stored?", &hits);
        assert_eq!(cites.len(), 2);
        assert!(prompt.user.contains("[1] arch.md:L12-L28"));
        assert!(prompt.user.contains("[2] spec.pdf#p3"));
        let synth = build_extractive_synthesis("How are vectors stored?", &cites, &hits);
        assert!(synth.contains("[1]"));
        assert!(synth.contains("[2]"));
        assert!(synth.contains("arch.md:L12-L28"));
    }
}
