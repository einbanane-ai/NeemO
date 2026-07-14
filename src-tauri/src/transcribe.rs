use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::Arc;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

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
        let chunk_end_sample = (chunk_start_sample + chunk_samples).min(samples.len());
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
            let mut tokens: Vec<WordToken> = Vec::new();

            for j in 0..num_tokens {
                let tok_text = state.full_get_token_text(i, j).map_err(|e| anyhow!("{e}"))?;
                let tok_data = state.full_get_token_data(i, j).map_err(|e| anyhow!("{e}"))?;

                let trimmed = tok_text.trim();
                if trimmed.starts_with('[') || trimmed.is_empty() {
                    continue;
                }

                let confidence = tok_data.p;
                let uncertain = confidence < UNCERTAIN_THRESHOLD;
                if uncertain {
                    uncertain_count += 1;
                }

                tokens.push(WordToken {
                    text: tok_text,
                    start_ms: chunk_offset_ms + tok_data.t0 * 10,
                    end_ms: chunk_offset_ms + tok_data.t1 * 10,
                    confidence,
                    uncertain,
                });
            }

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
