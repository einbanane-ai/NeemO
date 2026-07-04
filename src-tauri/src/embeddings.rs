use anyhow::{anyhow, Result};
use std::path::Path;
use std::process::{Command, Stdio};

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
