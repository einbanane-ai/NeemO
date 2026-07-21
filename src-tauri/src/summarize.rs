use crate::llm;
use anyhow::{anyhow, Result};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Runs on the polished `cleaned_text` (not raw_text — raw text still has
/// filler words/false starts that would pollute a summary). `on_token` and
/// `on_phase` are wired to real progress feedback by the caller — this step
/// used to run with no-op callbacks, so a long or CPU-bound completion
/// (this call is a single uncapped shot at the whole transcript, unlike
/// cleanup's chunked/adaptive-context calls) looked identical to a genuine
/// hang: one static "Generating summary…" message for however long it took.
pub fn run(
    cleaned_text: &str,
    llama_bin: &Path,
    model_path: &Path,
    pid_store: Arc<Mutex<Option<u32>>>,
    on_token: impl Fn(&str),
    on_phase: impl Fn(&str),
) -> Result<(String, String)> {
    let system_prompt = "You are a meeting-notes assistant. Read the transcript and produce \
        exactly this structure, nothing else:\n\
        SUMMARY:\n\
        <2-4 sentence summary>\n\
        ACTION_ITEMS:\n\
        - <item>\n\
        - <item>\n\
        If there are no clear action items, write a single line: None identified.";

    let output = llm::complete(
        llama_bin,
        model_path,
        system_prompt,
        cleaned_text,
        pid_store,
        llm::CompletionOptions::default(),
        on_token,
        on_phase,
    )?;

    let action_idx = output
        .find("ACTION_ITEMS:")
        .ok_or_else(|| anyhow!("LLM summary output missing ACTION_ITEMS: marker"))?;
    let summary = output[..action_idx]
        .trim_start_matches("SUMMARY:")
        .trim()
        .to_string();
    let action_items = output[action_idx + "ACTION_ITEMS:".len()..].trim().to_string();
    Ok((summary, action_items))
}
