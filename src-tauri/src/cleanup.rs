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

    llm::complete(llama_bin, model_path, &system_prompt, raw_text, pid_store, on_token)
}
