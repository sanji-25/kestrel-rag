use anyhow::{Context, Result};
use lopdf::Document;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const MAX_CHUNK_CHARS: usize = 1800;
pub const CHUNK_OVERLAP_LINES: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Modality {
    Markdown,
    Code,
    Pdf,
    Image,
    Text,
}

impl Modality {
    pub fn as_str(&self) -> &'static str {
        match self {
            Modality::Markdown => "markdown",
            Modality::Code => "code",
            Modality::Pdf => "pdf",
            Modality::Image => "image",
            Modality::Text => "text",
        }
    }

    pub fn from_db_str(s: &str) -> Self {
        match s {
            "markdown" => Modality::Markdown,
            "code" => Modality::Code,
            "pdf" => Modality::Pdf,
            "image" => Modality::Image,
            _ => Modality::Text,
        }
    }

    pub fn is_image(&self) -> bool {
        matches!(self, Modality::Image)
    }

    pub fn is_text_like(&self) -> bool {
        !self.is_image()
    }
}

#[derive(Debug, Clone)]
pub struct ChunkDraft {
    pub modality: Modality,
    pub heading_or_symbol: Option<String>,
    pub start_line: Option<usize>,
    pub end_line: Option<usize>,
    pub page_number: Option<usize>,
    pub content: String,
    pub image_width: Option<u32>,
    pub image_height: Option<u32>,
}

/// Detect supported modality from a file extension.
pub fn detect_modality(path: &Path) -> Option<Modality> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())?;

    match ext.as_str() {
        "md" | "markdown" => Some(Modality::Markdown),
        "rs" | "py" | "ts" | "js" => Some(Modality::Code),
        "pdf" => Some(Modality::Pdf),
        "png" | "jpg" | "jpeg" | "webp" => Some(Modality::Image),
        "txt" | "toml" | "yaml" | "yml" | "json" => Some(Modality::Text),
        _ => None,
    }
}

/// Entry point for structure-aware chunking across all supported modalities.
pub fn chunk_file(path: &Path, modality: Modality) -> Result<Vec<ChunkDraft>> {
    match modality {
        Modality::Markdown => {
            let text = fs::read_to_string(path)
                .with_context(|| format!("failed reading markdown file {}", path.display()))?;
            Ok(chunk_markdown(&text))
        }
        Modality::Code => {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let text = fs::read_to_string(path)
                .with_context(|| format!("failed reading source file {}", path.display()))?;
            Ok(chunk_code(&text, &ext))
        }
        Modality::Pdf => chunk_pdf(path),
        Modality::Image => chunk_image(path),
        Modality::Text => {
            let text = fs::read_to_string(path)
                .with_context(|| format!("failed reading text file {}", path.display()))?;
            Ok(chunk_plain_text(&text, None))
        }
    }
}

/// Split Markdown along `#` / `##` / `###` (up to `######`) headings while
/// preserving breadcrumb paths (e.g. `Architecture > Vector Store`) and ignoring
/// `#` comments inside fenced code blocks.
pub fn chunk_markdown(text: &str) -> Vec<ChunkDraft> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut current_start = 1usize;
    let mut current_lines: Vec<&str> = Vec::new();
    let mut in_fence = false;
    let mut fence_char = '`';

    let flush = |chunks: &mut Vec<ChunkDraft>,
                 lines_buf: &mut Vec<&str>,
                 start_line: usize,
                 stack: &[(usize, String)]| {
        if lines_buf.iter().all(|l| l.trim().is_empty()) {
            lines_buf.clear();
            return;
        }
        let end_line = start_line + lines_buf.len() - 1;
        let heading = if stack.is_empty() {
            None
        } else {
            Some(
                stack
                    .iter()
                    .map(|(_, title)| title.as_str())
                    .collect::<Vec<_>>()
                    .join(" > "),
            )
        };
        let split = split_oversized_lines(
            lines_buf,
            start_line,
            Modality::Markdown,
            heading,
            None,
            MAX_CHUNK_CHARS,
        );
        chunks.extend(split);
        let _ = end_line;
        lines_buf.clear();
    };

    for (idx, line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let trimmed = line.trim_start();

        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            let fc = trimmed.chars().next().unwrap_or('`');
            if !in_fence {
                in_fence = true;
                fence_char = fc;
            } else if fc == fence_char {
                in_fence = false;
            }
            current_lines.push(line);
            continue;
        }

        if !in_fence {
            if let Some((level, title)) = parse_markdown_heading(line) {
                if !current_lines.is_empty() {
                    flush(&mut chunks, &mut current_lines, current_start, &heading_stack);
                }
                while let Some((prev_level, _)) = heading_stack.last() {
                    if *prev_level >= level {
                        heading_stack.pop();
                    } else {
                        break;
                    }
                }
                heading_stack.push((level, title));
                current_start = line_no;
                current_lines.push(line);
                continue;
            }
        }

        if current_lines.is_empty() {
            current_start = line_no;
        }
        current_lines.push(line);
    }

    if !current_lines.is_empty() {
        flush(&mut chunks, &mut current_lines, current_start, &heading_stack);
    }

    chunks
}

fn parse_markdown_heading(line: &str) -> Option<(usize, String)> {
    if line.starts_with("    ") || line.starts_with('\t') {
        return None;
    }
    let trimmed = line.trim_start();
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) {
        let rest = &trimmed[hashes..];
        if rest.starts_with(' ') || rest.starts_with('\t') {
            let title = rest.trim().trim_end_matches('#').trim();
            if !title.is_empty() {
                return Some((hashes, title.to_string()));
            }
        }
    }
    None
}

/// Structure-aware splitter for `.rs`, `.py`, `.ts`, and `.js`.
/// Splits on top-level `fn `, `struct `, `impl `, `def `, `class `, `export `
/// (and common modifier variants) while keeping doc comments/attributes attached.
pub fn chunk_code(text: &str, ext: &str) -> Vec<ChunkDraft> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut boundaries: Vec<(usize, String)> = Vec::new();
    let mut in_block_comment = false;

    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();

        if in_block_comment {
            if trimmed.contains("*/") {
                in_block_comment = false;
            }
            continue;
        }
        if trimmed.starts_with("/*") && !trimmed.contains("*/") {
            in_block_comment = true;
            continue;
        }

        // Only consider top-level declarations (column 0).
        if line.starts_with(' ') || line.starts_with('\t') {
            continue;
        }

        if let Some(symbol) = detect_code_symbol(trimmed, ext) {
            // Pull contiguous leading attributes/decorators/doc-comments into this symbol chunk.
            let mut start = idx;
            while start > 0 {
                let prev = lines[start - 1].trim();
                let is_attachment = match ext {
                    "rs" => {
                        prev.starts_with("///")
                            || prev.starts_with("#[")
                            || prev.starts_with("//")
                    }
                    "py" => prev.starts_with('@') || prev.starts_with("# "),
                    "ts" | "js" => {
                        prev.starts_with("//")
                            || prev.starts_with("/**")
                            || prev.starts_with('*')
                            || prev.ends_with("*/")
                            || prev.starts_with('@')
                    }
                    _ => false,
                };
                if is_attachment {
                    if let Some((prev_start, _)) = boundaries.last() {
                        if start - 1 <= *prev_start {
                            break;
                        }
                    }
                    start -= 1;
                } else {
                    break;
                }
            }
            boundaries.push((start, symbol));
        }
    }

    if boundaries.is_empty() {
        return split_oversized_lines(
            &lines,
            1,
            Modality::Code,
            Some("module".to_string()),
            None,
            MAX_CHUNK_CHARS,
        );
    }

    let mut chunks = Vec::new();

    // Preamble before first top-level symbol (imports, module docs, constants).
    let first_start = boundaries[0].0;
    if first_start > 0 {
        let slice = &lines[0..first_start];
        if !slice.iter().all(|l| l.trim().is_empty()) {
            chunks.extend(split_oversized_lines(
                slice,
                1,
                Modality::Code,
                Some("preamble".to_string()),
                None,
                MAX_CHUNK_CHARS,
            ));
        }
    }

    for i in 0..boundaries.len() {
        let (start_idx, ref symbol) = boundaries[i];
        let end_idx = if i + 1 < boundaries.len() {
            boundaries[i + 1].0
        } else {
            lines.len()
        };
        if start_idx >= end_idx {
            continue;
        }
        let slice = &lines[start_idx..end_idx];
        if slice.iter().all(|l| l.trim().is_empty()) {
            continue;
        }
        chunks.extend(split_oversized_lines(
            slice,
            start_idx + 1,
            Modality::Code,
            Some(symbol.clone()),
            None,
            MAX_CHUNK_CHARS,
        ));
    }

    chunks
}

fn detect_code_symbol(line: &str, ext: &str) -> Option<String> {
    match ext {
        "rs" => {
            let stripped = strip_rust_visibility(line);
            for kw in ["fn ", "struct ", "impl ", "impl<", "enum ", "trait "] {
                if let Some(rest) = stripped.strip_prefix(kw) {
                    let kw_name = kw.trim_end_matches(|c: char| c == ' ' || c == '<');
                    if kw_name == "impl" {
                        let header = line
                            .split('{')
                            .next()
                            .unwrap_or(line)
                            .trim();
                        return Some(header.chars().take(80).collect());
                    }
                    let name = take_ident(rest);
                    if !name.is_empty() {
                        return Some(format!("{kw_name} {name}"));
                    }
                }
            }
            None
        }
        "py" => {
            let stripped = line.strip_prefix("async ").unwrap_or(line);
            for kw in ["def ", "class "] {
                if let Some(rest) = stripped.strip_prefix(kw) {
                    let name = take_ident(rest);
                    if !name.is_empty() {
                        return Some(format!("{} {name}", kw.trim()));
                    }
                }
            }
            None
        }
        "ts" | "js" => {
            if let Some(rest) = line.strip_prefix("export ") {
                let inner = rest
                    .strip_prefix("default ")
                    .unwrap_or(rest)
                    .strip_prefix("async ")
                    .unwrap_or(rest.strip_prefix("default ").unwrap_or(rest));
                for kw in ["function ", "class ", "interface ", "type ", "const ", "let ", "enum "] {
                    if let Some(after) = inner.strip_prefix(kw) {
                        let name = take_ident(after);
                        if !name.is_empty() {
                            return Some(format!("export {} {name}", kw.trim()));
                        }
                    }
                }
                let fallback = rest.split('{').next().unwrap_or(rest).trim();
                return Some(format!("export {}", fallback.chars().take(60).collect::<String>()));
            }
            let inner = line.strip_prefix("async ").unwrap_or(line);
            for kw in ["function ", "class ", "interface "] {
                if let Some(after) = inner.strip_prefix(kw) {
                    let name = take_ident(after);
                    if !name.is_empty() {
                        return Some(format!("{} {name}", kw.trim()));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn strip_rust_visibility(line: &str) -> &str {
    let mut s = line;
    if let Some(rest) = s.strip_prefix("pub(crate) ") {
        s = rest;
    } else if let Some(rest) = s.strip_prefix("pub(super) ") {
        s = rest;
    } else if let Some(rest) = s.strip_prefix("pub(in ") {
        if let Some(pos) = rest.find(") ") {
            s = &rest[pos + 2..];
        }
    } else if let Some(rest) = s.strip_prefix("pub ") {
        s = rest;
    }
    for modifier in ["const ", "async ", "unsafe ", "extern \"C\" "] {
        if let Some(rest) = s.strip_prefix(modifier) {
            s = rest;
        }
    }
    s
}

fn take_ident(s: &str) -> &str {
    let end = s
        .find(|c: char| !c.is_alphanumeric() && c != '_' && c != '$')
        .unwrap_or(s.len());
    &s[..end]
}

/// Extract text page-by-page from a PDF using `lopdf`, preserving `page_number`.
pub fn chunk_pdf(path: &Path) -> Result<Vec<ChunkDraft>> {
    let doc = Document::load(path)
        .with_context(|| format!("failed loading PDF {}", path.display()))?;
    let pages = doc.get_pages();
    if pages.is_empty() {
        return Ok(Vec::new());
    }

    let mut chunks = Vec::new();
    for &page_num in pages.keys() {
        let raw = match doc.extract_text(&[page_num]) {
            Ok(t) => t,
            Err(err) => {
                tracing::warn!(
                    file = %path.display(),
                    page = page_num,
                    error = %err,
                    "skipping unreadable PDF page"
                );
                continue;
            }
        };
        let cleaned = normalize_pdf_text(&raw);
        if cleaned.is_empty() {
            continue;
        }
        let lines: Vec<&str> = cleaned.lines().collect();
        chunks.extend(split_oversized_lines(
            &lines,
            1,
            Modality::Pdf,
            Some(format!("Page {page_num}")),
            Some(page_num as usize),
            MAX_CHUNK_CHARS,
        ));
    }

    Ok(chunks)
}

fn normalize_pdf_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut blank_run = 0usize;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !out.is_empty() {
                out.push('\n');
            }
        } else {
            blank_run = 0;
            out.push_str(trimmed);
            out.push('\n');
        }
    }
    out.trim().to_string()
}

/// Extract image metadata (dimensions, format, file size) for CLIP indexing.
pub fn chunk_image(path: &Path) -> Result<Vec<ChunkDraft>> {
    let meta = fs::metadata(path)
        .with_context(|| format!("failed stating image {}", path.display()))?;
    let size_bytes = meta.len();
    let (width, height) = image::image_dimensions(path)
        .with_context(|| format!("failed reading image dimensions {}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("img")
        .to_ascii_uppercase();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("image");
    let stem_words = file_name
        .split(['.', '_', '-', ' '])
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let size_kb = size_bytes as f64 / 1024.0;
    let content = format!(
        "Image {file_name} ({width}x{height} {ext}, {size_kb:.1} KB) — {stem_words}"
    );
    Ok(vec![ChunkDraft {
        modality: Modality::Image,
        heading_or_symbol: Some(format!("{file_name} ({width}×{height} {ext})")),
        start_line: None,
        end_line: None,
        page_number: None,
        content,
        image_width: Some(width),
        image_height: Some(height),
    }])
}

pub fn chunk_plain_text(text: &str, label: Option<String>) -> Vec<ChunkDraft> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() || lines.iter().all(|l| l.trim().is_empty()) {
        return Vec::new();
    }
    split_oversized_lines(&lines, 1, Modality::Text, label, None, MAX_CHUNK_CHARS)
}

fn split_oversized_lines(
    lines: &[&str],
    base_start_line: usize,
    modality: Modality,
    heading_or_symbol: Option<String>,
    page_number: Option<usize>,
    max_chars: usize,
) -> Vec<ChunkDraft> {
    if lines.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut start_idx = 0usize;

    while start_idx < lines.len() {
        let mut char_count = 0usize;
        let mut end_idx = start_idx;

        while end_idx < lines.len() {
            let line_len = lines[end_idx].len() + 1;
            if end_idx > start_idx && char_count + line_len > max_chars {
                break;
            }
            char_count += line_len;
            end_idx += 1;
        }

        // Trim trailing blank lines for cleaner snippets & line ranges.
        let mut trimmed_end = end_idx;
        while trimmed_end > start_idx && lines[trimmed_end - 1].trim().is_empty() {
            trimmed_end -= 1;
        }
        let mut trimmed_start = start_idx;
        while trimmed_start < trimmed_end && lines[trimmed_start].trim().is_empty() {
            trimmed_start += 1;
        }

        if trimmed_start < trimmed_end {
            let content = lines[trimmed_start..trimmed_end].join("\n");
            let start_line = if page_number.is_some() {
                None
            } else {
                Some(base_start_line + trimmed_start)
            };
            let end_line = if page_number.is_some() {
                None
            } else {
                Some(base_start_line + trimmed_end - 1)
            };
            out.push(ChunkDraft {
                modality,
                heading_or_symbol: heading_or_symbol.clone(),
                start_line,
                end_line,
                page_number,
                content,
                image_width: None,
                image_height: None,
            });
        }

        if end_idx >= lines.len() {
            break;
        }

        // Ensure forward progress even for single huge lines.
        let overlap = CHUNK_OVERLAP_LINES.min(end_idx - start_idx - 1);
        start_idx = end_idx - overlap;
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_preserves_heading_breadcrumbs_and_ignores_code_fence_hashes() {
        let md = "\
# Architecture
High-level system overview.

## Vector Store
We store binary f32 vectors in SQLite WAL mode.

```bash
# Not a heading comment
echo ok
```

### FTS5 Index
BM25 full-text search index.

## Ingestion
Parallel walking with rayon.
";
        let chunks = chunk_markdown(md);
        assert_eq!(chunks.len(), 4);
        assert_eq!(chunks[0].heading_or_symbol.as_deref(), Some("Architecture"));
        assert_eq!(chunks[0].start_line, Some(1));
        assert_eq!(chunks[0].end_line, Some(2));

        assert_eq!(
            chunks[1].heading_or_symbol.as_deref(),
            Some("Architecture > Vector Store")
        );
        assert!(chunks[1].content.contains("# Not a heading comment"));

        assert_eq!(
            chunks[2].heading_or_symbol.as_deref(),
            Some("Architecture > Vector Store > FTS5 Index")
        );
        assert_eq!(
            chunks[3].heading_or_symbol.as_deref(),
            Some("Architecture > Ingestion")
        );
    }

    #[test]
    fn rust_code_splits_on_top_level_items_with_line_numbers() {
        let src = "\
use std::collections::HashMap;

/// Doc comment for config.
pub struct EngineConfig {
    pub k: f64,
}

impl EngineConfig {
    pub fn default_k() -> f64 {
        60.0
    }
}

pub async fn fuse_scores(map: HashMap<String, f64>) -> usize {
    map.len()
}
";
        let chunks = chunk_code(src, "rs");
        assert_eq!(chunks.len(), 4);
        assert_eq!(chunks[0].heading_or_symbol.as_deref(), Some("preamble"));
        assert_eq!(chunks[0].start_line, Some(1));
        assert_eq!(
            chunks[1].heading_or_symbol.as_deref(),
            Some("struct EngineConfig")
        );
        assert_eq!(chunks[1].start_line, Some(3));
        assert_eq!(chunks[1].end_line, Some(6));
        assert_eq!(
            chunks[2].heading_or_symbol.as_deref(),
            Some("impl EngineConfig")
        );
        assert_eq!(
            chunks[3].heading_or_symbol.as_deref(),
            Some("fn fuse_scores")
        );
        assert_eq!(chunks[3].start_line, Some(14));
        assert_eq!(chunks[3].end_line, Some(16));
    }

    #[test]
    fn python_and_ts_code_split_cleanly() {
        let py = "\
import math

@staticmethod
def cosine(a, b):
    return math.fsum(x*y for x, y in zip(a, b))

class HybridIndex:
    def search(self):
        return []
";
        let py_chunks = chunk_code(py, "py");
        assert_eq!(py_chunks.len(), 3);
        assert_eq!(py_chunks[1].heading_or_symbol.as_deref(), Some("def cosine"));
        assert!(py_chunks[1].content.contains("@staticmethod"));
        assert_eq!(
            py_chunks[2].heading_or_symbol.as_deref(),
            Some("class HybridIndex")
        );

        let ts = "\
import { foo } from './foo';

export function computeRrf(rank: number, k = 60): number {
  return 1 / (k + rank);
}

export class SearchClient {
  query() {}
}
";
        let ts_chunks = chunk_code(ts, "ts");
        assert_eq!(ts_chunks.len(), 3);
        assert_eq!(
            ts_chunks[1].heading_or_symbol.as_deref(),
            Some("export function computeRrf")
        );
        assert_eq!(
            ts_chunks[2].heading_or_symbol.as_deref(),
            Some("export class SearchClient")
        );
    }

    #[test]
    fn image_chunk_records_dimensions_and_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("arch_diagram.png");
        let img = image::RgbImage::from_fn(32, 16, |x, y| {
            image::Rgb([(x * 8) as u8, (y * 16) as u8, 128])
        });
        img.save(&img_path).unwrap();

        let chunks = chunk_image(&img_path).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].modality, Modality::Image);
        assert_eq!(chunks[0].image_width, Some(32));
        assert_eq!(chunks[0].image_height, Some(16));
        assert!(chunks[0].content.contains("32x16 PNG"));
        assert!(chunks[0].content.contains("arch diagram"));
    }

    #[test]
    fn pdf_extracts_page_by_page_with_page_numbers() {
        use lopdf::content::{Content, Operation};
        use lopdf::{dictionary, Document, Object, Stream};

        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        });
        let resources_id = doc.add_object(dictionary! {
            "Font" => dictionary! { "F1" => font_id },
        });

        let make_page = |doc: &mut Document, text: &str| {
            let content = Content {
                operations: vec![
                    Operation::new("BT", vec![]),
                    Operation::new("Tf", vec!["F1".into(), 12.into()]),
                    Operation::new("Td", vec![50.into(), 700.into()]),
                    Operation::new("Tj", vec![Object::string_literal(text)]),
                    Operation::new("ET", vec![]),
                ],
            };
            let content_id = doc.add_object(Stream::new(dictionary! {}, content.encode().unwrap()));
            doc.add_object(dictionary! {
                "Type" => "Page",
                "Parent" => pages_id,
                "Contents" => content_id,
            })
        };

        let p1 = make_page(&mut doc, "First page overview of Kestrel");
        let p2 = make_page(&mut doc, "Second page vector BLOB design");

        let pages = dictionary! {
            "Type" => "Pages",
            "Kids" => vec![p1.into(), p2.into()],
            "Count" => 2,
            "Resources" => resources_id,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        };
        doc.objects.insert(pages_id, Object::Dictionary(pages));
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        });
        doc.trailer.set("Root", catalog_id);

        let dir = tempfile::tempdir().unwrap();
        let pdf_path = dir.path().join("spec.pdf");
        doc.save(&pdf_path).unwrap();

        let chunks = chunk_pdf(&pdf_path).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].modality, Modality::Pdf);
        assert_eq!(chunks[0].page_number, Some(1));
        assert!(chunks[0].content.contains("First page overview"));
        assert_eq!(chunks[1].page_number, Some(2));
        assert!(chunks[1].content.contains("Second page vector BLOB"));
    }
}
