use anyhow::{anyhow, Result};
use std::path::Path;
use std::process::{Command, Stdio};

/// Max chars per embedding chunk. llama-embedding hard-fails ("number of
/// tokens in input line exceeds batch size") past 2048 tokens per input, and
/// real meeting transcripts run ~4 chars/token (worst realistic English is
/// ~3), so 4000 chars stays comfortably under the limit with headroom for
/// the task-instruction prefix.
pub const CHUNK_MAX_CHARS: usize = 4000;

/// Splits `text` into chunks of at most `max_chars` characters, breaking on
/// whitespace so words are never split. A single word longer than
/// `max_chars` (pathological input) is split mid-word rather than producing
/// an oversized chunk.
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::new();
    for word in text.split_whitespace() {
        let word_chars = word.chars().count();
        let current_chars = current.chars().count();
        if !current.is_empty() && current_chars + 1 + word_chars > max_chars {
            chunks.push(std::mem::take(&mut current));
        }
        if word_chars > max_chars {
            // Flush anything pending, then hard-split the oversized word.
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            let cs: Vec<char> = word.chars().collect();
            for piece in cs.chunks(max_chars) {
                chunks.push(piece.iter().collect());
            }
            continue;
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(word);
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Chunks a document and embeds every chunk with the "search_document: "
/// prefix. Returns (chunk_text, embedding) pairs in document order. Any
/// chunk failing to embed fails the whole document, so callers never end up
/// with a partially indexed meeting.
pub fn embed_document(
    llama_embedding_bin: &Path,
    model_path: &Path,
    text: &str,
) -> Result<Vec<(String, Vec<f32>)>> {
    chunk_text(text, CHUNK_MAX_CHARS)
        .into_iter()
        .map(|chunk| {
            let vec = embed(llama_embedding_bin, model_path, &chunk, "search_document: ")?;
            Ok((chunk, vec))
        })
        .collect()
}

/// Embeds `text` using llama-embedding (nomic-embed-text-v1.5).
///
/// `prefix` must be "search_document: " when embedding content to be
/// indexed/searched, or "search_query: " when embedding a user's search
/// question — nomic-embed-text-v1.5 requires this task-instruction prefix
/// per its model card; omitting it measurably degrades retrieval quality
/// for this model family.
pub fn embed(llama_embedding_bin: &Path, model_path: &Path, text: &str, prefix: &str) -> Result<Vec<f32>> {
    // embedding.cpp splits the prompt on '\n' and embeds each line as a
    // separate document (confirmed empirically) — collapse newlines so a
    // multi-paragraph transcript comes back as one vector, not several.
    let single_line = format!("{prefix}{}", text.replace('\n', " "));

    let output = Command::new(llama_embedding_bin)
        .args([
            "-m",
            model_path.to_str().ok_or_else(|| anyhow!("Invalid model path"))?,
            "-p",
            &single_line,
            "--pooling",
            "mean",
            "--embd-normalize",
            "2",
            "--embd-output-format",
            "raw",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| anyhow!("Failed to run llama-embedding: {e}"))?;

    if !output.status.success() {
        return Err(anyhow!(
            "llama-embedding exited with error: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    parse_raw_embedding_output(&String::from_utf8_lossy(&output.stdout))
}

// Confirmed empirically: --embd-output-format raw prints exactly one line
// of whitespace-separated floats (768-dim for nomic-embed-text-v1.5).
fn parse_raw_embedding_output(stdout: &str) -> Result<Vec<f32>> {
    let line = stdout
        .lines()
        .find(|l| !l.trim().is_empty())
        .ok_or_else(|| anyhow!("llama-embedding produced no output"))?;
    let vec: Vec<f32> = line
        .split_whitespace()
        .map(|tok| tok.parse::<f32>())
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| anyhow!("Failed to parse embedding floats: {e}"))?;
    if vec.is_empty() {
        return Err(anyhow!("Parsed empty embedding vector"));
    }
    Ok(vec)
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm_a = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

pub fn serialize_embedding(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

pub fn deserialize_embedding(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_empty_text() {
        assert!(chunk_text("", 100).is_empty());
        assert!(chunk_text("   \n\t ", 100).is_empty());
    }

    #[test]
    fn chunk_short_text_is_single_chunk() {
        let chunks = chunk_text("hello world", 100);
        assert_eq!(chunks, vec!["hello world"]);
    }

    #[test]
    fn chunk_long_text_respects_limit_and_keeps_words_whole() {
        let text = (0..500).map(|i| format!("word{i}")).collect::<Vec<_>>().join(" ");
        let chunks = chunk_text(&text, 80);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(chunk.chars().count() <= 80, "chunk over limit: {chunk}");
        }
        // No word split across chunks, none dropped: rejoining reproduces input.
        assert_eq!(chunks.join(" "), text);
    }

    #[test]
    fn chunk_oversized_word_is_hard_split() {
        let word = "x".repeat(250);
        let chunks = chunk_text(&format!("start {word} end"), 100);
        assert!(chunks.iter().all(|c| c.chars().count() <= 100));
        assert_eq!(chunks.concat().matches('x').count(), 250);
    }

    #[test]
    fn chunk_is_char_boundary_safe() {
        // Multi-byte chars (em-dashes, curly quotes appear in cleaned
        // transcripts) must not panic or split mid-character.
        let text = "“quoted” — text ".repeat(50);
        let chunks = chunk_text(&text, 30);
        for chunk in &chunks {
            assert!(chunk.chars().count() <= 30);
        }
    }
}
