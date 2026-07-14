use crate::llm;
use anyhow::Result;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub fn run_streaming(
    raw_text: &str,
    uncertain_words: &[String],
    glossary: &str,
    speaker_labeled: bool,
    llama_bin: &Path,
    model_path: &Path,
    pid_store: Arc<Mutex<Option<u32>>>,
    on_token: impl Fn(&str),
    on_section: impl Fn(usize, usize),
    on_phase: impl Fn(usize, usize, &str),
) -> Result<String> {
    let uncertain_section = if uncertain_words.is_empty() {
        String::new()
    } else {
        format!(
            "\n\nThe following words had low recognition confidence — correct them if context makes the intent clear:\n{}",
            uncertain_words.join(", ")
        )
    };

    let glossary_section = if glossary.is_empty() {
        String::new()
    } else {
        format!("\n\nKnown company terms (use these exact spellings):\n{glossary}")
    };

    let speaker_section = if speaker_labeled {
        "\n\nThe input is already split into speaker turns formatted as 'Name: spoken text', \
         separated by blank lines. Clean up the spoken text after each colon (grammar, \
         punctuation, filler words) but you MUST preserve the exact 'Name: ' prefix, the exact \
         number and order of turns, and must not merge, reorder, drop, or invent turns."
    } else {
        ""
    };

    let system_prompt = format!(
        "You are a professional transcription editor. Clean up the following speech-to-text transcript.\n\nRules:\n1. Fix punctuation, capitalization, and sentence structure\n2. Remove filler words (um, uh, like, you know, actually, basically)\n3. Fix repeated words from false starts\n4. Use the provided glossary for exact spellings of company terms\n5. Do NOT add information not in the transcript\n6. Return ONLY the cleaned transcript text, nothing else{glossary_section}{uncertain_section}{speaker_section}"
    );

    let chunks = split_for_cleanup(raw_text, 10_000);
    let total = chunks.len();
    let mut cleaned_chunks = Vec::with_capacity(total);

    for (index, chunk) in chunks.iter().enumerate() {
        on_section(index + 1, total);
        if index > 0 {
            on_token("\n\n");
        }

        // Reserve only what this section needs. The old fixed 16K context
        // consumed the maximum KV cache even for much smaller prompts.
        let estimated_prompt_tokens = (system_prompt.len() + chunk.len()) / 3;
        let max_tokens = (chunk.len() / 3 + 512).clamp(1024, 4096);
        let required = estimated_prompt_tokens + max_tokens + 512;
        let context_size = required.next_power_of_two().clamp(4096, 8192);
        let options = llm::CompletionOptions { context_size, max_tokens };

        let cleaned = llm::complete(
            llama_bin,
            model_path,
            &system_prompt,
            chunk,
            pid_store.clone(),
            options,
            |token| on_token(token),
            |phase| on_phase(index + 1, total, phase),
        )?;
        cleaned_chunks.push(cleaned);
    }

    Ok(cleaned_chunks.join("\n\n"))
}

/// Split at whitespace while retaining all text. Bounded sections make model
/// loading/prompt evaluation predictable and let cleaned text begin streaming
/// well before a long meeting's entire transcript has been consumed.
fn split_for_cleanup(text: &str, max_chars: usize) -> Vec<&str> {
    if text.len() <= max_chars {
        return vec![text];
    }

    let mut chunks = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let desired_end = (start + max_chars).min(text.len());
        let mut end = desired_end;
        while end > start && !text.is_char_boundary(end) {
            end -= 1;
        }
        if end < text.len() {
            if let Some(offset) = text[start..end].rfind(char::is_whitespace) {
                end = start + offset;
            }
        }
        if end == start {
            end = desired_end;
            while end < text.len() && !text.is_char_boundary(end) {
                end += 1;
            }
        }
        chunks.push(text[start..end].trim());
        start = end;
        while start < text.len() {
            let ch = text[start..].chars().next().unwrap();
            if !ch.is_whitespace() { break; }
            start += ch.len_utf8();
        }
    }
    chunks
}
