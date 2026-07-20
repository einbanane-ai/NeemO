use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::Arc;
use whisper_rs::{
    DtwMode, DtwModelPreset, DtwParameters, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters,
};

const UNCERTAIN_THRESHOLD: f32 = 0.70;

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct WordToken {
    pub text: String,
    pub start_ms: i64,
    pub end_ms: i64,
    pub confidence: f32,
    pub uncertain: bool,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct TranscriptSegment {
    pub text: String,
    pub start_ms: i64,
    pub end_ms: i64,
    pub tokens: Vec<WordToken>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct TranscriptionResult {
    pub segments: Vec<TranscriptSegment>,
    pub raw_text: String,
    pub uncertain_count: usize,
    #[serde(default)]
    pub omitted_ranges: Vec<OmittedRange>,
}

impl TranscriptionResult {
    /// Combine a resumed checkpoint's already-decoded prefix with newly
    /// decoded content, preserving real per-word token data on both sides
    /// (unlike the old coarse-text-blob resume path) — `self` is the newly
    /// decoded portion, `prefix` came before it chronologically.
    pub fn prepend(self, prefix: TranscriptionResult) -> Self {
        let mut segments = prefix.segments;
        segments.extend(self.segments);
        let raw_text = match (prefix.raw_text.is_empty(), self.raw_text.is_empty()) {
            (true, _) => self.raw_text,
            (false, true) => prefix.raw_text,
            (false, false) => format!("{} {}", prefix.raw_text, self.raw_text),
        };
        let mut omitted_ranges = prefix.omitted_ranges;
        omitted_ranges.extend(self.omitted_ranges);
        TranscriptionResult {
            segments,
            raw_text,
            uncertain_count: prefix.uncertain_count + self.uncertain_count,
            omitted_ranges,
        }
    }
}

/// A stretch where whisper got stuck in a hallucination loop (see
/// MAX_CONSECUTIVE_REPEATS below) and its repeated output was dropped rather
/// than kept — surfaced to the user instead of just silently vanishing from
/// the transcript, since a long dropped span reads identically to "the
/// recording just stops" otherwise.
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct OmittedRange {
    pub start_ms: i64,
    pub end_ms: i64,
    pub dropped_segments: usize,
}

// Metal needs genuinely free unified memory to allocate its compute buffers
// and is the first thing to fail when the system is tight (confirmed: a
// failure here happened with only ~200MB free system-wide, while the CPU/BLAS
// path kept working via paging). Rather than always attempting GPU first —
// paying for a failed allocation *and* a full second 3GB model reload on
// fallback — check available memory up front and skip straight to CPU when
// there isn't enough headroom for Metal to realistically succeed.
// large-v3 itself is roughly 3 GB and Metal also needs room for compute
// buffers plus the decoded recording. A 2.5 GB cutoff still allowed GPU
// startup in the exact low-headroom state that repeatedly failed before the
// first checkpoint. Prefer the slower CPU path until there is a real margin.
const MIN_FREE_MB_FOR_FULL_MODEL_GPU: u64 = 5000;
const MIN_FREE_MB_FOR_COMPACT_MODEL_GPU: u64 = 1500;
const GPU_RETRY_ATTEMPTS: usize = 2;
const GPU_RETRY_DELAY_MS: u64 = 2000;

// Matches audio::TARGET_SAMPLE_RATE — samples handed to whisper are always
// resampled to 16kHz mono before they get here.
const SAMPLE_RATE_HZ: i64 = 16_000;

// whisper.cpp's tuned DTW alignment heads for large-v3-turbo (its
// g_aheads_large_v3_turbo table) — whisper-rs 0.13's DtwModelPreset enum
// predates the turbo model, so the heads are passed as a custom list.
const LARGE_V3_TURBO_AHEADS: [whisper_rs::whisper_rs_sys::whisper_ahead; 6] = [
    whisper_rs::whisper_rs_sys::whisper_ahead { n_text_layer: 2, n_head: 4 },
    whisper_rs::whisper_rs_sys::whisper_ahead { n_text_layer: 2, n_head: 11 },
    whisper_rs::whisper_rs_sys::whisper_ahead { n_text_layer: 3, n_head: 3 },
    whisper_rs::whisper_rs_sys::whisper_ahead { n_text_layer: 3, n_head: 6 },
    whisper_rs::whisper_rs_sys::whisper_ahead { n_text_layer: 3, n_head: 11 },
    whisper_rs::whisper_rs_sys::whisper_ahead { n_text_layer: 3, n_head: 14 },
];

/// One decoded BPE piece straight out of whisper, before word merging.
pub struct TokenPiece {
    pub text: String,
    /// Heuristic (signal-energy) timestamps — whisper's default, often
    /// hundreds of ms off. Kept as the fallback when DTW is unavailable.
    pub start_ms: i64,
    pub end_ms: i64,
    /// DTW-aligned time at which the decoder moved *past* this piece
    /// (≈ the piece's end), when the model's alignment heads are known.
    pub dtw_end_ms: Option<i64>,
    pub confidence: f32,
}

/// Snap a decode-chunk boundary to the quietest 200ms in the last few
/// seconds before it.
///
/// Fixed 30-second cuts land mid-word often enough to garble the word on
/// both sides of every boundary (whisper gets no cross-chunk context — see
/// the chunking rationale in run_once). Cutting at the lowest-energy point
/// in the final 5s window instead lands in an inter-word pause when one
/// exists, and in continuous speech picks the least-destructive spot —
/// never worse than the blind fixed cut. Deterministic for a given sample
/// slice, so checkpoint resume recomputes identical boundaries.
fn snap_chunk_boundary(samples: &[f32], chunk_start: usize, ideal_end: usize) -> usize {
    const QUIET_WIN_MS: usize = 200;
    const SEARCH_BACK_MS: usize = 5000;
    const STEP_MS: usize = 50;
    let sr = SAMPLE_RATE_HZ as usize;
    let win = QUIET_WIN_MS * sr / 1000;

    if ideal_end >= samples.len() {
        // Final partial chunk — nothing after it to protect.
        return samples.len();
    }
    let lo = ideal_end
        .saturating_sub(SEARCH_BACK_MS * sr / 1000)
        .max(chunk_start + win);
    if ideal_end <= lo + win {
        return ideal_end;
    }

    let step = STEP_MS * sr / 1000;
    let mut best_pos = ideal_end;
    let mut best_energy = f32::MAX;
    let mut pos = lo;
    while pos + win <= ideal_end {
        let energy: f32 = samples[pos..pos + win].iter().map(|s| s * s).sum();
        if energy < best_energy {
            best_energy = energy;
            best_pos = pos + win / 2;
        }
        pos += step;
    }
    best_pos
}

/// Merge whisper's BPE pieces into whole-word tokens.
///
/// Whisper emits sub-word *pieces*, not words — "Appfit" arrives as " App" +
/// "fit", where a leading space marks the piece that starts a new word.
/// Rendering pieces directly made single words split into separately
/// clickable/editable fragments in the UI. A merged word keeps its leading
/// space (the UI joins token texts with no separator), takes its weakest
/// piece's confidence, and spans from the previous word's end (DTW) or its
/// first piece's heuristic start (no DTW) to its last piece's end.
pub fn merge_pieces_into_words(pieces: Vec<TokenPiece>, seg_start_ms: i64) -> Vec<WordToken> {
    let mut words: Vec<WordToken> = Vec::new();
    let mut prev_word_end_ms = seg_start_ms;
    for piece in pieces {
        let piece_end_ms = piece.dtw_end_ms.unwrap_or(piece.end_ms);
        let starts_new_word = words.is_empty() || piece.text.starts_with(char::is_whitespace);
        if starts_new_word {
            // DTW's per-piece time marks where the alignment moved past the
            // piece, so a word starts where the previous one ended. Without
            // DTW, chaining heuristic ends would compound their error —
            // keep whisper's own heuristic start instead.
            let start_ms = if piece.dtw_end_ms.is_some() {
                prev_word_end_ms.min(piece_end_ms)
            } else {
                piece.start_ms
            };
            words.push(WordToken {
                text: piece.text,
                start_ms,
                end_ms: piece_end_ms,
                confidence: piece.confidence,
                uncertain: false,
            });
        } else if let Some(word) = words.last_mut() {
            word.text.push_str(&piece.text);
            word.end_ms = word.end_ms.max(piece_end_ms);
            word.confidence = word.confidence.min(piece.confidence);
        }
        if let Some(word) = words.last() {
            prev_word_end_ms = word.end_ms;
        }
    }
    for word in &mut words {
        word.uncertain = word.confidence < UNCERTAIN_THRESHOLD;
    }
    words
}

/// Called once per completed chunk (see the chunking loop below) with the
/// *absolute* end timestamp, the fully-tokenized result accumulated so far,
/// and the full recording's total duration — enough to checkpoint "resume
/// from here" with real per-word data intact, and show rough progress. Real
/// token data (not just coarse text) because each chunk already goes
/// through full per-token extraction before this fires, so the resumed
/// portion stays editable word-by-word exactly like the rest of the
/// transcript instead of falling back to a single uneditable text blob.
pub type OnCheckpoint = Box<dyn FnMut(i64, &TranscriptionResult, i64) + 'static>;

/// Called on *every* completed segment, unthrottled (unlike OnCheckpoint,
/// which is throttled to avoid hammering SQLite) — for live-updating the
/// raw transcript in the UI while Whisper is still running, well before the
/// full TranscriptionResult is ready.
pub type OnSegment = Box<dyn FnMut(&str, i64, i64) + 'static>;

pub fn run<F: FnMut(i32) + 'static>(
    samples: &[f32],
    model_path: &Path,
    initial_prompt: &str,
    abort: Arc<AtomicBool>,
    time_offset_ms: i64,
    on_progress: F,
    on_checkpoint: OnCheckpoint,
    on_segment: OnSegment,
) -> Result<TranscriptionResult> {
    let total_duration_ms = time_offset_ms + (samples.len() as i64 * 1000 / SAMPLE_RATE_HZ);

    // Leaked once, reused across both attempts below — safe since only one
    // attempt ever runs at a time (never called concurrently).
    let on_progress_ptr = Box::into_raw(Box::new(on_progress));
    let on_checkpoint_ptr = Box::into_raw(Box::new(on_checkpoint));
    let on_segment_ptr = Box::into_raw(Box::new(on_segment));

    // Confirmed by measurement (not guessed): a real failure happened with
    // only ~200MB system-wide free, while CPU/BLAS kept working via paging.
    // Attempting GPU when memory is already this tight both fails *and*
    // wastes a full 3GB model reload before falling back — skip straight to
    // CPU in that case instead of paying that cost every time.
    let model_size_bytes = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(u64::MAX);
    let min_free_mb_for_gpu = if model_size_bytes < 1_000_000_000 {
        MIN_FREE_MB_FOR_COMPACT_MODEL_GPU
    } else {
        MIN_FREE_MB_FOR_FULL_MODEL_GPU
    };
    let attempt_gpu = crate::sysinfo::free_memory_mb()
        .is_none_or(|mb| mb >= min_free_mb_for_gpu);
    if !attempt_gpu {
        eprintln!("Low free memory detected, skipping GPU attempt and going straight to CPU…");
        return run_once::<F>(
            samples, model_path, initial_prompt, abort, on_progress_ptr, on_checkpoint_ptr, on_segment_ptr,
            time_offset_ms, total_duration_ms, false,
        )
        .map_err(|e| anyhow!("Whisper failed on CPU: {e}"));
    }

    // Also confirmed by measurement: a GPU failure can happen *mid-run* on a
    // long recording even though memory looked fine at the start — pressure
    // from something else on the system building up over the several
    // minutes a long transcription takes. That's a transient condition, not
    // a persistent one (process memory dropped back down and freed memory
    // recovered immediately after the failed attempt released its buffers),
    // so a short pause-and-retry on GPU itself recovers the common case
    // without abandoning GPU for the whole run over a brief spike.
    let mut last_gpu_err: Option<anyhow::Error> = None;
    for attempt in 1..=GPU_RETRY_ATTEMPTS {
        match run_once::<F>(
            samples, model_path, initial_prompt, abort.clone(), on_progress_ptr, on_checkpoint_ptr, on_segment_ptr,
            time_offset_ms, total_duration_ms, true,
        ) {
            Ok(result) => return Ok(result),
            Err(e) => {
                if abort.load(Ordering::Relaxed) {
                    return Err(e);
                }
                eprintln!("Whisper GPU inference failed (attempt {attempt}/{GPU_RETRY_ATTEMPTS}): {e}");
                last_gpu_err = Some(e);
                if attempt < GPU_RETRY_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(GPU_RETRY_DELAY_MS));
                }
            }
        }
    }

    eprintln!("Whisper GPU inference failed after {GPU_RETRY_ATTEMPTS} attempts, falling back to CPU…");
    run_once::<F>(
        samples, model_path, initial_prompt, abort, on_progress_ptr, on_checkpoint_ptr, on_segment_ptr,
        time_offset_ms, total_duration_ms, false,
    )
    .map_err(|e2| {
        anyhow!(
            "needs-restart: Whisper failed on both GPU ({}) and CPU ({e2}). This usually \
             clears up after restarting NeemO.",
            last_gpu_err.map(|e| e.to_string()).unwrap_or_default()
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn run_once<F: FnMut(i32) + 'static>(
    samples: &[f32],
    model_path: &Path,
    initial_prompt: &str,
    abort: Arc<AtomicBool>,
    on_progress_ptr: *mut F,
    on_checkpoint_ptr: *mut OnCheckpoint,
    on_segment_ptr: *mut OnSegment,
    time_offset_ms: i64,
    total_duration_ms: i64,
    use_gpu: bool,
) -> Result<TranscriptionResult> {
    let mut ctx_params = WhisperContextParameters::default();
    ctx_params.use_gpu(use_gpu);

    // Token timestamps default to whisper.cpp's signal-energy heuristic,
    // which routinely lands a word's start hundreds of ms away from the
    // audio — the "play this word" button playing the wrong slice. DTW
    // alignment over the decoder's cross-attention (the same approach as
    // openai-whisper's word_timestamps=True) is far more accurate, but its
    // alignment heads are model-specific: enable it for the two models
    // NeemO ships, and let anything else fall back to the heuristic
    // (t_dtw stays -1, which merge_pieces_into_words treats as no-DTW).
    let model_name = model_path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if model_name.contains("large-v3-turbo") {
        ctx_params.dtw_parameters(DtwParameters {
            mode: DtwMode::Custom { aheads: &LARGE_V3_TURBO_AHEADS },
            ..Default::default()
        });
    } else if model_name.contains("large-v3") {
        ctx_params.dtw_parameters(DtwParameters {
            mode: DtwMode::ModelPreset { model_preset: DtwModelPreset::LargeV3 },
            ..Default::default()
        });
    }

    let ctx = WhisperContext::new_with_params(
        model_path.to_str().ok_or_else(|| anyhow!("Invalid model path"))?,
        ctx_params,
    )
    .map_err(|e| anyhow!("Failed to load whisper model: {e}"))?;

    let mut state = ctx.create_state().map_err(|e| anyhow!("Failed to create whisper state: {e}"))?;

    // Greedy decoding (and, we confirmed, beam search too) can let the
    // decoder fall into a degenerate repetition state that never recovers
    // for the rest of the file — a real recording got stuck on one repeated
    // phrase for 16 straight minutes, silently eating all the genuine speech
    // after it, regardless of sampling strategy. Feeding the whole file to a
    // single `state.full()` call has no way to bound that blast radius, so
    // audio is decoded in fixed windows instead: a stuck loop can now only
    // ever cost at most one window's worth of content, not the rest of the
    // file. Trade-off: whisper loses its own cross-window context, so
    // quality right at a window boundary may be very slightly worse than one
    // continuous pass — a deliberate, much smaller cost than losing 16
    // minutes of real speech outright.
    // Keep chunks short enough that Stop remains responsive without relying
    // on whisper-rs 0.13's broken `set_abort_callback_safe` implementation
    // (it erases the closure type, then reads it back as the original type,
    // which can spuriously abort every encode with error -6).
    const CHUNK_DURATION_MS: i64 = 30_000;
    let chunk_samples = (CHUNK_DURATION_MS * SAMPLE_RATE_HZ / 1000) as usize;

    // Beam search was tried as a mitigation for the repetition-loop problem
    // above, but confirmed WORSE in practice on real recordings: it still
    // fell into the same repetition trap on a real file, AND separately
    // caused a genuine multi-minute GPU hang (a Metal command-buffer
    // timeout — "failed to encode" — on a 60s chunk, reproducing reliably
    // across fresh process restarts). Chunking is what actually bounds the
    // damage regardless of decoding strategy, so there's no proven benefit
    // left to justify beam search's extra compute cost and hang risk.
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    params.set_print_realtime(false);
    params.set_print_progress(false);
    params.set_print_timestamps(false);
    params.set_print_special(false);
    params.set_token_timestamps(true);
    params.set_language(Some("en"));
    // Deliberately NOT set here: initial_prompt primes vocabulary (glossary
    // terms) for whatever audio comes right after it, which made sense for
    // a single whole-file decode — but re-applying it at the start of every
    // 60s chunk (naively cloning params-with-prompt-already-set for each
    // chunk) made whisper sometimes echo the prompt text itself back as
    // "transcribed" content, once per chunk, spamming the transcript with
    // repeated glossary text. It's applied to the first chunk only, below.

    // Segment timestamps whisper reports are relative to whichever chunk is
    // currently being decoded (see the chunking loop below), not the whole
    // file — this is updated right before every state.full() call so the
    // callback below can still report correct absolute positions, which
    // matters for resume accuracy (a wrong, too-small resume point would
    // silently re-decode and duplicate a chunk of already-good transcript).
    let current_chunk_offset_ms = Arc::new(AtomicI64::new(0));
    let chunk_offset_for_cb = current_chunk_offset_ms.clone();

    // Fired for every completed segment so the UI can show words landing
    // live instead of waiting for the whole file to finish. Checkpointing
    // (which needs full token data, not just this raw text) happens at
    // chunk boundaries instead — see the chunking loop below.
    params.set_segment_callback_safe(move |data: whisper_rs::SegmentCallbackData| {
        let chunk_offset_ms = chunk_offset_for_cb.load(Ordering::Relaxed);
        let seg_start = chunk_offset_ms + data.start_timestamp * 10;
        let seg_end = chunk_offset_ms + data.end_timestamp * 10;
        let on_segment = unsafe { &mut *on_segment_ptr };
        on_segment(data.text.trim(), seg_start, seg_end);
    });

    // Do not use whisper-rs 0.13's set_abort_callback_safe here. Its callback
    // pointer has undefined behavior and was observed returning a phantom
    // abort on the first encoder pass. Cancellation is checked safely at each
    // 30-second chunk boundary below instead.

    let mut segments: Vec<TranscriptSegment> = Vec::new();
    let mut raw_parts: Vec<String> = Vec::new();
    let mut uncertain_count = 0;

    // Real speech essentially never repeats an entire segment identically
    // several times in a row, so once the same trimmed text has shown up
    // this many times back to back, treat it as a hallucination loop and
    // drop the rest of the run (persists across chunk boundaries on purpose
    // — a loop that happens to straddle two chunks should still count).
    const MAX_CONSECUTIVE_REPEATS: usize = 2;
    let mut repeat_run = 0usize;
    let mut omitted_ranges: Vec<OmittedRange> = Vec::new();
    let mut pending_omission: Option<OmittedRange> = None;

    let mut chunk_start_sample = 0usize;
    let mut is_first_chunk = true;
    while chunk_start_sample < samples.len() {
        let chunk_end_sample =
            snap_chunk_boundary(samples, chunk_start_sample, chunk_start_sample + chunk_samples);
        let chunk = &samples[chunk_start_sample..chunk_end_sample];
        let chunk_offset_ms = time_offset_ms + (chunk_start_sample as i64 * 1000 / SAMPLE_RATE_HZ);
        current_chunk_offset_ms.store(chunk_offset_ms, Ordering::Relaxed);

        let mut chunk_params = params.clone();
        if is_first_chunk && !initial_prompt.is_empty() {
            chunk_params.set_initial_prompt(initial_prompt);
        }
        is_first_chunk = false;

        state
            .full(chunk_params, chunk)
            .map_err(|e| anyhow!("Whisper inference failed: {e}"))?;

        if abort.load(Ordering::Relaxed) {
            return Err(anyhow!("Aborted"));
        }

        let num_segments = state.full_n_segments().map_err(|e| anyhow!("{e}"))?;

        // Timestamps from whisper are relative to whatever slice of audio
        // was just fed to `state.full()` — offset back to absolute position
        // in the original file so callers never have to think about slicing.
        for i in 0..num_segments {
            let seg_text = state.full_get_segment_text(i).map_err(|e| anyhow!("{e}"))?;
            let seg_start = chunk_offset_ms + state.full_get_segment_t0(i).map_err(|e| anyhow!("{e}"))? * 10;
            let seg_end = chunk_offset_ms + state.full_get_segment_t1(i).map_err(|e| anyhow!("{e}"))? * 10;

            let is_repeat = segments
                .last()
                .is_some_and(|prev: &TranscriptSegment| prev.text.trim().eq_ignore_ascii_case(seg_text.trim()));
            repeat_run = if is_repeat { repeat_run + 1 } else { 0 };
            if repeat_run >= MAX_CONSECUTIVE_REPEATS {
                match &mut pending_omission {
                    Some(range) => {
                        range.end_ms = seg_end;
                        range.dropped_segments += 1;
                    }
                    None => {
                        pending_omission = Some(OmittedRange {
                            start_ms: seg_start,
                            end_ms: seg_end,
                            dropped_segments: 1,
                        });
                    }
                }
                continue;
            }
            if let Some(range) = pending_omission.take() {
                omitted_ranges.push(range);
            }

            let num_tokens = state.full_n_tokens(i).map_err(|e| anyhow!("{e}"))?;
            let mut pieces: Vec<TokenPiece> = Vec::new();

            for j in 0..num_tokens {
                let tok_text = state.full_get_token_text(i, j).map_err(|e| anyhow!("{e}"))?;
                let tok_data = state.full_get_token_data(i, j).map_err(|e| anyhow!("{e}"))?;

                let trimmed = tok_text.trim();
                if trimmed.starts_with('[') || trimmed.is_empty() {
                    continue;
                }

                pieces.push(TokenPiece {
                    text: tok_text,
                    start_ms: chunk_offset_ms + tok_data.t0 * 10,
                    end_ms: chunk_offset_ms + tok_data.t1 * 10,
                    dtw_end_ms: (tok_data.t_dtw >= 0).then(|| chunk_offset_ms + tok_data.t_dtw * 10),
                    confidence: tok_data.p,
                });
            }

            let tokens = merge_pieces_into_words(pieces, seg_start);
            uncertain_count += tokens.iter().filter(|w| w.uncertain).count();

            raw_parts.push(seg_text.trim().to_string());
            segments.push(TranscriptSegment {
                text: seg_text,
                start_ms: seg_start,
                end_ms: seg_end,
                tokens,
            });
        }

        chunk_start_sample = chunk_end_sample;

        // Whisper's own progress callback only ever reports 0-100% *within*
        // one state.full() call, which would now reset every chunk instead
        // of climbing smoothly — report overall file progress ourselves at
        // each chunk boundary instead.
        let on_progress = unsafe { &mut *on_progress_ptr };
        on_progress(((chunk_end_sample as i64 * 100) / (samples.len().max(1) as i64)) as i32);

        // Checkpoint once per completed chunk with the fully-tokenized
        // result accumulated so far — if the app closes here, resuming
        // picks up with real per-word data intact, not a coarse text blob.
        let chunk_end_abs_ms = time_offset_ms + (chunk_end_sample as i64 * 1000 / SAMPLE_RATE_HZ);
        let snapshot = TranscriptionResult {
            segments: segments.clone(),
            raw_text: raw_parts.join(" "),
            uncertain_count,
            omitted_ranges: omitted_ranges.clone(),
        };
        let on_checkpoint = unsafe { &mut *on_checkpoint_ptr };
        on_checkpoint(chunk_end_abs_ms, &snapshot, total_duration_ms);
    }

    if let Some(range) = pending_omission.take() {
        omitted_ranges.push(range);
    }

    Ok(TranscriptionResult {
        segments,
        raw_text: raw_parts.join(" "),
        uncertain_count,
        omitted_ranges,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(text: &str, start: i64, end: i64, dtw: Option<i64>, conf: f32) -> TokenPiece {
        TokenPiece {
            text: text.to_string(),
            start_ms: start,
            end_ms: end,
            dtw_end_ms: dtw,
            confidence: conf,
        }
    }

    #[test]
    fn merges_subword_pieces_into_one_word() {
        // "Appfit" arrives as " App" + "fit" — must come out as one token.
        let words = merge_pieces_into_words(
            vec![
                piece(" App", 100, 300, Some(350), 0.9),
                piece("fit", 300, 500, Some(600), 0.8),
            ],
            0,
        );
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].text, " Appfit");
        assert_eq!(words[0].start_ms, 0); // previous word end = segment start
        assert_eq!(words[0].end_ms, 600); // last piece's DTW end
        assert!((words[0].confidence - 0.8).abs() < 1e-6); // weakest piece
    }

    #[test]
    fn leading_space_starts_a_new_word() {
        let words = merge_pieces_into_words(
            vec![
                piece(" hello", 0, 400, Some(450), 0.95),
                piece(" world", 400, 900, Some(980), 0.9),
            ],
            0,
        );
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, " hello");
        assert_eq!(words[1].text, " world");
        // DTW chaining: second word starts where the first ended.
        assert_eq!(words[1].start_ms, 450);
        assert_eq!(words[1].end_ms, 980);
    }

    #[test]
    fn punctuation_attaches_to_previous_word() {
        let words = merge_pieces_into_words(
            vec![
                piece(" end", 0, 300, Some(320), 0.9),
                piece(".", 300, 350, Some(360), 0.99),
            ],
            0,
        );
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].text, " end.");
        assert_eq!(words[0].end_ms, 360);
    }

    #[test]
    fn without_dtw_keeps_heuristic_start() {
        let words = merge_pieces_into_words(
            vec![
                piece(" one", 100, 500, None, 0.9),
                piece(" two", 700, 1200, None, 0.9),
            ],
            0,
        );
        assert_eq!(words[0].start_ms, 100);
        assert_eq!(words[0].end_ms, 500);
        // No chaining without DTW — heuristic ends overshoot too often.
        assert_eq!(words[1].start_ms, 700);
        assert_eq!(words[1].end_ms, 1200);
    }

    #[test]
    fn word_start_never_after_its_end() {
        // Previous word's DTW end overshoots past this word's own end.
        let words = merge_pieces_into_words(
            vec![
                piece(" long", 0, 900, Some(1000), 0.9),
                piece(" a", 900, 950, Some(950), 0.9),
            ],
            0,
        );
        assert!(words[1].start_ms <= words[1].end_ms);
    }

    #[test]
    fn uncertain_flag_follows_weakest_piece() {
        let words = merge_pieces_into_words(
            vec![
                piece(" App", 0, 300, Some(320), 0.95),
                piece("fit", 300, 500, Some(520), 0.4),
                piece(" sure", 500, 800, Some(830), 0.9),
            ],
            0,
        );
        assert_eq!(words.len(), 2);
        assert!(words[0].uncertain, "weakest piece 0.4 is below threshold");
        assert!(!words[1].uncertain);
    }

    #[test]
    fn first_word_without_leading_space_still_starts_a_word() {
        let words = merge_pieces_into_words(vec![piece("Hi", 0, 200, Some(210), 0.9)], 0);
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].text, "Hi");
    }

    const SR: usize = 16_000;

    fn tone_ms(ms: usize, amp: f32) -> Vec<f32> {
        (0..ms * SR / 1000)
            .map(|i| amp * (i as f32 * 2.0 * std::f32::consts::PI * 220.0 / SR as f32).sin())
            .collect()
    }

    #[test]
    fn boundary_snaps_into_a_silence_gap() {
        // 40s of speech with one 400ms silence at 27.0–27.4s: the 30s cut
        // must move into that gap.
        let mut samples = tone_ms(27_000, 0.3);
        samples.extend(vec![0.0f32; 400 * SR / 1000]);
        samples.extend(tone_ms(13_000, 0.3));
        let cut = snap_chunk_boundary(&samples, 0, 30 * SR);
        let gap = (27_000 * SR / 1000, 27_400 * SR / 1000);
        assert!(
            cut >= gap.0 && cut <= gap.1,
            "cut {cut} not inside gap {gap:?}"
        );
    }

    #[test]
    fn boundary_stays_put_in_continuous_speech_range() {
        // No silence anywhere: the cut may move but only within the search
        // window, and never past the ideal end.
        let samples = tone_ms(40_000, 0.3);
        let ideal = 30 * SR;
        let cut = snap_chunk_boundary(&samples, 0, ideal);
        assert!(cut <= ideal && cut >= ideal - 5 * SR, "cut {cut}");
    }

    #[test]
    fn boundary_clamps_final_chunk_to_len() {
        let samples = tone_ms(10_000, 0.3);
        assert_eq!(snap_chunk_boundary(&samples, 0, 30 * SR), samples.len());
    }

    #[test]
    fn boundary_always_advances() {
        // Pathological tiny remainder: the cut must always move forward
        // from chunk_start or the decode loop would spin forever.
        let samples = vec![0.0f32; 31 * SR];
        let cut = snap_chunk_boundary(&samples, 0, 30 * SR);
        assert!(cut > SR, "cut {cut} barely advanced");
    }

    /// End-to-end check that "play this word" clips actually land on the
    /// word: synthesizes known words with macOS `say`, splices them into a
    /// buffer with exact silence gaps (ground truth), runs the real model,
    /// and measures each transcribed word's playback slice against where
    /// the word truly sits.
    ///
    /// Run: NEEMO_TEST_WHISPER_MODEL=~/.neemo/models/ggml-large-v3.bin \
    ///      cargo test word_timing -- --ignored --nocapture
    #[test]
    #[ignore]
    fn word_timing_against_synthesized_ground_truth() {
        const SR: usize = 16_000;
        let model = std::env::var("NEEMO_TEST_WHISPER_MODEL").unwrap_or_else(|_| {
            format!(
                "{}/.neemo/models/ggml-large-v3.bin",
                std::env::var("HOME").unwrap()
            )
        });
        let model = std::path::PathBuf::from(model);
        assert!(model.exists(), "whisper model not found at {}", model.display());

        // Alphabetic-only words (whisper writes number words as digits,
        // which would break text matching below), all distinct so the
        // hallucination repeat-collapse never triggers. Enough of them that
        // the audio crosses a 30s chunk boundary, exercising boundary
        // snapping and cross-chunk timestamp offsets.
        let words = [
            "hello", "banana", "garden", "purple", "elephant",
            "wednesday", "computer", "orange", "mountain", "yesterday",
            "telephone", "umbrella", "hospital", "triangle", "bicycle",
            "chocolate", "window", "doctor", "january", "harbor",
            "pencil", "stadium",
        ];

        let tmp = tempfile::tempdir().unwrap();
        let silence = |ms: usize| vec![0.0f32; ms * SR / 1000];
        let tight_bounds = |clip: &[f32]| -> (usize, usize) {
            // 10ms RMS windows; speech = above 5% of the clip's peak.
            let win = SR / 100;
            let rms: Vec<f32> = clip
                .chunks(win)
                .map(|w| (w.iter().map(|s| s * s).sum::<f32>() / w.len() as f32).sqrt())
                .collect();
            let peak = rms.iter().cloned().fold(0.0f32, f32::max);
            let thr = peak * 0.05;
            let first = rms.iter().position(|&r| r > thr).unwrap_or(0);
            let last = rms.iter().rposition(|&r| r > thr).unwrap_or(rms.len() - 1);
            (first * win, ((last + 1) * win).min(clip.len()))
        };

        let mut samples: Vec<f32> = silence(1000);
        let mut truth: Vec<(i64, i64)> = Vec::new();
        for (i, w) in words.iter().enumerate() {
            let path = tmp.path().join(format!("w{i}.wav"));
            let status = std::process::Command::new("say")
                .args(["-o", path.to_str().unwrap(), "--data-format=LEI16@22050", w])
                .status()
                .expect("`say` must be runnable (macOS)");
            assert!(status.success(), "say failed for {w}");
            let decoded = crate::audio::decode_to_pcm(&path).expect("decode say output");
            let (s, e) = tight_bounds(&decoded);
            let start_ms = (samples.len() * 1000 / SR) as i64;
            samples.extend_from_slice(&decoded[s..e]);
            let end_ms = (samples.len() * 1000 / SR) as i64;
            truth.push((start_ms, end_ms));
            // Generous gaps push total length past one 30s decode chunk.
            samples.extend(silence(1000));
        }
        samples.extend(silence(500));
        assert!(
            samples.len() > 30 * SR,
            "test audio must cross a chunk boundary ({} samples)",
            samples.len()
        );

        let result = run(
            &samples,
            &model,
            "",
            Arc::new(AtomicBool::new(false)),
            0,
            |_| {},
            Box::new(|_, _, _| {}),
            Box::new(|_, _, _| {}),
        )
        .expect("transcription failed");

        let normalize =
            |t: &str| t.chars().filter(|c| c.is_alphabetic()).collect::<String>().to_lowercase();
        let tokens: Vec<&WordToken> = result.segments.iter().flat_map(|s| &s.tokens).collect();
        println!("\ntranscript: {}", result.raw_text);

        // Two-pointer match of expected words to transcribed tokens (both in
        // chronological order); whisper occasionally drops or rewrites one.
        let mut matches: Vec<(usize, &WordToken)> = Vec::new();
        let mut ti = 0;
        for (wi, w) in words.iter().enumerate() {
            while ti < tokens.len() {
                let tok = tokens[ti];
                ti += 1;
                if normalize(&tok.text) == *w {
                    matches.push((wi, tok));
                    break;
                }
            }
        }
        assert!(
            matches.len() >= words.len() - 3,
            "only {}/{} synthesized words found in transcript: {}",
            matches.len(),
            words.len(),
            result.raw_text
        );

        let mut onset_errs: Vec<i64> = Vec::new();
        let mut end_errs: Vec<i64> = Vec::new();
        let mut coverages: Vec<f64> = Vec::new();
        println!("word          truth(ms)       token(ms)       playback-onset  end-err  coverage");
        for (wi, tok) in &matches {
            let (gt_start, gt_end) = truth[*wi];
            let (ps, pe) = crate::audio::playback_slice_bounds(&samples, tok.start_ms, tok.end_ms);
            let play_start_ms = (ps * 1000 / SR) as i64;
            let play_end_ms = (pe * 1000 / SR) as i64;
            let onset_err = (play_start_ms - gt_start).abs();
            let end_err = (tok.end_ms - gt_end).abs();
            let overlap = (play_end_ms.min(gt_end) - play_start_ms.max(gt_start)).max(0);
            let coverage = overlap as f64 / (gt_end - gt_start).max(1) as f64;
            println!(
                "{:<12}  {:>6}–{:<6}  {:>6}–{:<6}  {:>8}  {:>7}  {:>7.2}",
                words[*wi], gt_start, gt_end, tok.start_ms, tok.end_ms, onset_err, end_err, coverage
            );
            onset_errs.push(onset_err);
            end_errs.push(end_err);
            coverages.push(coverage);
        }
        let mean = |v: &[i64]| v.iter().sum::<i64>() as f64 / v.len().max(1) as f64;
        let mean_onset = mean(&onset_errs);
        let mean_end = mean(&end_errs);
        let mean_cov = coverages.iter().sum::<f64>() / coverages.len().max(1) as f64;
        println!(
            "mean playback-onset error {mean_onset:.0}ms, mean end error {mean_end:.0}ms, mean coverage {mean_cov:.2}"
        );

        // What "the audio matches the word" means in numbers: the clip opens
        // within a syllable of the word and contains almost all of it.
        assert!(mean_onset < 250.0, "mean playback onset error {mean_onset:.0}ms too high");
        assert!(mean_end < 350.0, "mean word-end error {mean_end:.0}ms too high");
        assert!(mean_cov > 0.9, "mean word coverage {mean_cov:.2} too low");
    }
}
