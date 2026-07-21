mod audio;
mod cleanup;
mod database;
mod diarize;
mod embeddings;
mod glossary_import;
mod llm;
mod summarize;
mod sysinfo;
mod transcribe;

use database::GlossaryEntry;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{Emitter, Manager, State};
use transcribe::TranscriptionResult;

struct AppState {
    db: Mutex<rusqlite::Connection>,
    data_dir: PathBuf,
    audio_cache: Mutex<Option<(String, Vec<f32>)>>,
    // Abort signal — set to true to cancel current job
    abort: Arc<AtomicBool>,
    // PID of running llama-cli subprocess (for kill on abort)
    llama_pid: Arc<Mutex<Option<u32>>>,
}

fn data_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".neemo")
}

fn whisper_model_path(dir: &PathBuf) -> PathBuf {
    dir.join("models").join("ggml-large-v3.bin")
}

fn low_memory_whisper_model_path(dir: &PathBuf) -> PathBuf {
    dir.join("models").join("ggml-large-v3-turbo-q5_0.bin")
}

fn llama_model_path(dir: &PathBuf) -> PathBuf {
    dir.join("models").join("qwen2.5-7b-instruct-q4_k_m.gguf")
}

fn llama_bin_path(dir: &PathBuf) -> PathBuf {
    dir.join("bin").join("llama-completion")
}

fn embedding_model_path(dir: &PathBuf) -> PathBuf {
    dir.join("models").join("nomic-embed-text-v1.5.Q4_K_M.gguf")
}

fn llama_embedding_bin_path(dir: &PathBuf) -> PathBuf {
    dir.join("bin").join("llama-embedding")
}

fn recordings_dir(dir: &PathBuf) -> PathBuf {
    dir.join("recordings")
}

fn sherpa_bin_path(dir: &PathBuf) -> PathBuf {
    dir.join("bin").join("sherpa-onnx-offline-speaker-diarization")
}

// Named distinctly from `embedding_model_path`, which is the *semantic
// search* nomic model — a different model for a different purpose.
fn diarization_segmentation_model_path(dir: &PathBuf) -> PathBuf {
    dir.join("models")
        .join("sherpa-onnx-pyannote-segmentation-3-0")
        .join("model.onnx")
}

fn diarization_embedding_model_path(dir: &PathBuf) -> PathBuf {
    dir.join("models").join("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx")
}

// ── Setup status ─────────────────────────────────────────────────────────────

#[derive(Serialize)]
struct SetupStatus {
    whisper_model: bool,
    llama_model: bool,
    llama_binary: bool,
    embedding_model: bool,
    data_dir: String,
    whisper_model_path: String,
    llama_model_path: String,
    llama_binary_path: String,
    embedding_model_path: String,
    // Optional — speaker diarization. Not required for `ready`.
    sherpa_binary: bool,
    diarization_segmentation_model: bool,
    diarization_embedding_model: bool,
    sherpa_binary_path: String,
    diarization_segmentation_model_path: String,
    diarization_embedding_model_path: String,
}

#[tauri::command]
fn check_setup(state: State<AppState>) -> SetupStatus {
    let dir = &state.data_dir;
    let wm = whisper_model_path(dir);
    let lm = llama_model_path(dir);
    let lb = llama_bin_path(dir);
    let leb = llama_embedding_bin_path(dir);
    let em = embedding_model_path(dir);
    let sb = sherpa_bin_path(dir);
    let dsm = diarization_segmentation_model_path(dir);
    let dem = diarization_embedding_model_path(dir);
    SetupStatus {
        whisper_model: wm.exists(),
        llama_model: lm.exists(),
        llama_binary: lb.exists() && leb.exists(),
        embedding_model: em.exists(),
        data_dir: dir.display().to_string(),
        whisper_model_path: wm.display().to_string(),
        llama_model_path: lm.display().to_string(),
        llama_binary_path: lb.display().to_string(),
        embedding_model_path: em.display().to_string(),
        sherpa_binary: sb.exists(),
        diarization_segmentation_model: dsm.exists(),
        diarization_embedding_model: dem.exists(),
        sherpa_binary_path: sb.display().to_string(),
        diarization_segmentation_model_path: dsm.display().to_string(),
        diarization_embedding_model_path: dem.display().to_string(),
    }
}

// ── Restart ───────────────────────────────────────────────────────────────────

// A whisper.cpp GPU (Metal) failure can leave process-global ggml/Metal state
// corrupted for the rest of this process's life, so a same-process CPU retry
// can fail identically even though a genuinely fresh process handles the same
// audio fine. Restarting is the only reliable recovery — exposed as an
// explicit user action rather than done silently, since it drops in-progress
// unsaved work.
#[tauri::command]
fn restart_app(app: tauri::AppHandle) {
    app.restart();
}

// ── Abort ─────────────────────────────────────────────────────────────────────

#[tauri::command]
fn abort_transcription(state: State<AppState>) {
    state.abort.store(true, Ordering::Relaxed);
    // Kill llama-cli subprocess if running
    if let Some(pid) = *state.llama_pid.lock().unwrap() {
        unsafe { libc::kill(pid as i32, libc::SIGKILL); }
    }
}

// ── File dialog ───────────────────────────────────────────────────────────────

#[tauri::command]
async fn pick_audio_file(app: tauri::AppHandle) -> Result<Option<String>, String> {
    use tauri_plugin_dialog::DialogExt;
    let path = app
        .dialog()
        .file()
        .add_filter("Audio", &["mp3", "m4a", "wav", "ogg", "flac", "aac", "mp4"])
        .blocking_pick_file();
    Ok(path.map(|p| p.to_string()))
}

/// Multi-select variant: picking several files starts a batch queue in the
/// frontend (first file transcribes now, the rest wait their turn).
#[tauri::command]
async fn pick_audio_files(app: tauri::AppHandle) -> Result<Vec<String>, String> {
    use tauri_plugin_dialog::DialogExt;
    let paths = app
        .dialog()
        .file()
        .add_filter("Audio", &["mp3", "m4a", "wav", "ogg", "flac", "aac", "mp4"])
        .blocking_pick_files();
    Ok(paths
        .unwrap_or_default()
        .into_iter()
        .map(|p| p.to_string())
        .collect())
}

/// For the glossary's "Import from AI" flow: lets the user pick the
/// Markdown file their cloud AI produced and hands back its text directly,
/// so the frontend doesn't need a second round-trip to read it.
#[tauri::command]
async fn pick_and_read_markdown(app: tauri::AppHandle) -> Result<Option<String>, String> {
    use tauri_plugin_dialog::DialogExt;
    let path = app
        .dialog()
        .file()
        .add_filter("Markdown", &["md", "markdown", "txt"])
        .blocking_pick_file();
    match path {
        Some(p) => {
            let path_buf = p.into_path().map_err(|e| e.to_string())?;
            std::fs::read_to_string(&path_buf).map(Some).map_err(|e| e.to_string())
        }
        None => Ok(None),
    }
}

/// macOS notification via osascript — no extra plugin, no signing
/// requirements, works offline. Best-effort: a user who disabled
/// notifications just doesn't see it.
#[tauri::command]
fn notify_user(title: String, body: String) {
    // {:?} produces double-quoted, escaped strings AppleScript accepts.
    let script = format!("display notification {body:?} with title {title:?}");
    std::process::Command::new("osascript")
        .args(["-e", &script])
        .spawn()
        .ok();
}

// ── Transcription ─────────────────────────────────────────────────────────────

#[derive(Serialize)]
struct TranscribeResponse {
    result: TranscriptionResult,
}

#[derive(Clone, Serialize)]
struct ProgressEvent {
    stage: String,
    percent: i32,
    message: String,
}

#[derive(Clone, Serialize)]
struct LiveSegmentEvent {
    text: String,
    start_ms: i64,
    end_ms: i64,
}

// Matches audio::TARGET_SAMPLE_RATE.
const SAMPLE_RATE_HZ: i64 = 16_000;

#[tauri::command]
async fn transcribe(
    audio_path: String,
    app: tauri::AppHandle,
) -> Result<TranscribeResponse, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<AppState>();
        let dir = &state.data_dir;
        let full_model = whisper_model_path(dir);
        let low_memory_model = low_memory_whisper_model_path(dir);
        // The full large-v3 model needs roughly 4 GB just to begin CPU
        // inference. On a busy 16 GB Mac it can load successfully and then
        // fail on its first encoder allocation. Prefer the official 547 MB
        // quantized Turbo model when available and memory is constrained.
        let free_memory_mb = crate::sysinfo::free_memory_mb();
        let model = if low_memory_model.exists()
            && free_memory_mb.is_some_and(|mb| mb < 7_000)
        {
            low_memory_model
        } else {
            full_model
        };

        if !model.exists() {
            return Err("Whisper model not found. Complete setup first.".into());
        }

        let emit = |stage: &str, percent: i32, message: &str| {
            app.emit("transcription-progress", ProgressEvent {
                stage: stage.into(),
                percent,
                message: message.into(),
            }).ok();
        };

        emit("decoding", 5, "Decoding audio file…");
        let path = std::path::Path::new(&audio_path);
        let samples = audio::decode_to_pcm(path).map_err(|e| e.to_string())?;

        {
            let mut cache = state.audio_cache.lock().unwrap();
            *cache = Some((audio_path.clone(), samples.clone()));
        }

        let prompt = {
            let db = state.db.lock().unwrap();
            database::build_whisper_prompt(&db).unwrap_or_default()
        };

        // Pick up a partial Whisper checkpoint from a previous crash, if any
        // — skip straight to the unfinished remainder instead of redoing the
        // whole (possibly very long) transcription from scratch.
        let (resumed_result, time_offset_ms, resume_start_sample) = {
            let db = state.db.lock().unwrap();
            match database::get_checkpoint(&db, &audio_path).map_err(|e| e.to_string())? {
                Some(cp) if cp.stage == "transcribing" => {
                    let resume_ms = cp.resume_from_ms.unwrap_or(0);
                    let start_sample = ((resume_ms * SAMPLE_RATE_HZ / 1000) as usize).min(samples.len());
                    let prev = match serde_json::from_str::<TranscriptionResult>(&cp.result_json) {
                        Ok(full) => full,
                        // Older checkpoint format (a bare coarse text string,
                        // from before chunked transcription) — fall back to
                        // wrapping it as one token-less segment rather than
                        // failing the resume outright.
                        Err(_) => {
                            let text: String =
                                serde_json::from_str(&cp.result_json).map_err(|e| e.to_string())?;
                            TranscriptionResult {
                                segments: vec![transcribe::TranscriptSegment {
                                    text: text.clone(),
                                    start_ms: 0,
                                    end_ms: resume_ms,
                                    tokens: Vec::new(),
                                }],
                                raw_text: text,
                                uncertain_count: 0,
                                omitted_ranges: Vec::new(),
                            }
                        }
                    };
                    (Some(prev), resume_ms, start_sample)
                }
                _ => (None, 0, 0),
            }
        };

        state.abort.store(false, Ordering::Relaxed);
        if resume_start_sample > 0 {
            emit("transcribing", 10, "Resuming Whisper large-v3 from checkpoint…");
        } else {
            emit("transcribing", 10, "Starting Whisper large-v3…");
        }

        let app_for_cb = app.clone();
        let abort_for_cb = state.abort.clone();
        let app_for_checkpoint = app.clone();
        let audio_path_for_checkpoint = audio_path.clone();
        let app_for_segment = app.clone();
        let mut result = transcribe::run(
            &samples[resume_start_sample..],
            &model,
            &prompt,
            abort_for_cb,
            time_offset_ms,
            move |progress: i32| {
                let pct = 10 + (progress * 65 / 100);
                app_for_cb.emit("transcription-progress", ProgressEvent {
                    stage: "transcribing".into(),
                    percent: pct,
                    message: format!("Transcribing… {progress}%"),
                }).ok();
            },
            Box::new({
                let resumed_result = resumed_result.clone();
                move |resume_ms: i64, partial: &TranscriptionResult, total_ms: i64| {
                    let combined = match resumed_result.clone() {
                        Some(prev) => partial.clone().prepend(prev),
                        None => partial.clone(),
                    };
                    if let Ok(json) = serde_json::to_string(&combined) {
                        let state = app_for_checkpoint.state::<AppState>();
                        let db = state.db.lock().unwrap();
                        let _ = database::save_checkpoint(
                            &db, &audio_path_for_checkpoint, "transcribing", &json, Some(resume_ms), Some(total_ms),
                        );
                    }
                }
            }),
            Box::new(move |text: &str, start_ms: i64, end_ms: i64| {
                app_for_segment.emit("transcript-live-segment", LiveSegmentEvent {
                    text: text.to_string(),
                    start_ms,
                    end_ms,
                }).ok();
            }),
        )
        .map_err(|e| e.to_string())?;

        // Stitch the recovered pre-resume portion back in — real per-word
        // token data on both sides (see TranscriptionResult::prepend),
        // unlike the old coarse-text-blob resume path.
        if let Some(prev) = resumed_result {
            result = result.prepend(prev);
        }

        // Whisper finished end to end, but the frontend now pauses here for
        // the user to review the transcript before cleanup ever runs — if
        // the app closes during that pause, there'd be nothing durable to
        // resume from otherwise. Checkpoint the completed result (same
        // shape/stage cleanup_text itself writes on failure) instead of
        // just deleting the now-stale partial-transcription checkpoint.
        {
            let db = state.db.lock().unwrap();
            if let Ok(json) = serde_json::to_string(&result) {
                let _ = database::save_checkpoint(&db, &audio_path, "cleanup", &json, None, None);
            }
        }

        emit("transcribing", 75, "Whisper done");
        Ok(TranscribeResponse { result })
    })
    .await
    .map_err(|e| e.to_string())?
}

// ── Text cleanup ──────────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct CleanupRequest {
    audio_path: String,
    raw_text: String,
    uncertain_words: Vec<String>,
    // Carried through purely so a cleanup failure can be checkpointed as a
    // complete, restorable TranscriptionResult — not used by the LLM call.
    segments: Vec<transcribe::TranscriptSegment>,
    uncertain_count: usize,
    #[serde(default)]
    omitted_ranges: Vec<transcribe::OmittedRange>,
    #[serde(default)]
    speaker_labeled: bool,
}

#[tauri::command]
async fn cleanup_text(
    req: CleanupRequest,
    app: tauri::AppHandle,
) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<AppState>();
        let dir = &state.data_dir;
        let llama_bin = llama_bin_path(dir);
        let llama_model = llama_model_path(dir);

        if !llama_bin.exists() {
            return Err("llama-completion binary not found. Complete setup first.".into());
        }
        if !llama_model.exists() {
            return Err("LLM model not found. Complete setup first.".into());
        }

        // Whisper playback caching can retain tens or hundreds of MB of
        // decoded PCM. Cleanup no longer needs it, so release it before the
        // much larger Qwen model and KV cache are allocated.
        *state.audio_cache.lock().unwrap() = None;

        let glossary = {
            let db = state.db.lock().unwrap();
            database::build_llm_glossary(&db).unwrap_or_default()
        };

        app.emit("transcription-progress", ProgressEvent {
            stage: "cleaning".into(),
            percent: 80,
            message: "Starting LLM cleanup…".into(),
        }).ok();

        let app_for_tok = app.clone();
        let app_for_section = app.clone();
        let app_for_phase = app.clone();
        let llama_pid_store = state.llama_pid.clone();
        let cleanup_result = cleanup::run_streaming(
            &req.raw_text,
            &req.uncertain_words,
            &glossary,
            req.speaker_labeled,
            &llama_bin,
            &llama_model,
            llama_pid_store,
            move |chunk| {
                app_for_tok.emit("llm-token", chunk).ok();
            },
            move |section, total| {
                let percent = 80 + (((section - 1) * 18) / total.max(1)) as i32;
                app_for_section.emit("transcription-progress", ProgressEvent {
                    stage: "cleaning".into(),
                    percent,
                    message: format!("Loading model and cleaning section {section} of {total}…"),
                }).ok();
            },
            move |section, total, phase| {
                let verb = match phase {
                    "loading" => "Loading Qwen model",
                    "processing" => "Reading transcript section",
                    "generating" => "Generating cleaned text",
                    _ => "Cleaning transcript",
                };
                let percent = 80 + (((section - 1) * 18) / total.max(1)) as i32;
                app_for_phase.emit("transcription-progress", ProgressEvent {
                    stage: "cleaning".into(),
                    percent,
                    message: format!("{verb} — section {section} of {total}"),
                }).ok();
            },
        );

        let result = match cleanup_result {
            Ok(text) => text,
            Err(e) => {
                // The expensive Whisper pass already succeeded — don't let a
                // crash in this step (e.g. GPU+CPU llama failure needing an
                // app restart) throw it away. Checkpoint it so re-dropping
                // the same file skips straight back to this point.
                let checkpoint = TranscriptionResult {
                    segments: req.segments,
                    raw_text: req.raw_text,
                    uncertain_count: req.uncertain_count,
                    omitted_ranges: req.omitted_ranges,
                };
                if let Ok(json) = serde_json::to_string(&checkpoint) {
                    let db = state.db.lock().unwrap();
                    if let Err(save_err) = database::save_checkpoint(&db, &req.audio_path, "cleanup", &json, None, None) {
                        eprintln!("cleanup_text: failed to save checkpoint: {save_err}");
                    }
                }
                return Err(e.to_string());
            }
        };

        // Cleanup succeeded — any earlier checkpoint for this file is stale.
        {
            let db = state.db.lock().unwrap();
            database::delete_checkpoint(&db, &req.audio_path).ok();
        }

        app.emit("transcription-progress", ProgressEvent {
            stage: "done".into(),
            percent: 100,
            message: "Done".into(),
        }).ok();

        Ok(result)
    })
    .await
    .map_err(|e| e.to_string())?
}

// ── Checkpoint recovery ───────────────────────────────────────────────────────

// Only returns a value once Whisper has fully finished (stage="cleanup") —
// a mid-Whisper checkpoint isn't a usable TranscriptionResult yet, it's
// picked up transparently inside the `transcribe` command instead.
#[tauri::command]
fn get_checkpoint(audio_path: String, state: State<AppState>) -> Result<Option<TranscriptionResult>, String> {
    let db = state.db.lock().unwrap();
    let checkpoint = database::get_checkpoint(&db, &audio_path).map_err(|e| e.to_string())?;
    match checkpoint {
        Some(cp) if cp.stage == "cleanup" => {
            serde_json::from_str(&cp.result_json).map(Some).map_err(|e| e.to_string())
        }
        _ => Ok(None),
    }
}

#[derive(Serialize)]
struct CheckpointInfo {
    stage: String,
    percent_done: f64,
}

// Lightweight status check for the frontend's resume banner — doesn't
// deserialize the (potentially large) checkpoint payload.
#[tauri::command]
fn get_checkpoint_info(audio_path: String, state: State<AppState>) -> Result<Option<CheckpointInfo>, String> {
    let db = state.db.lock().unwrap();
    let checkpoint = database::get_checkpoint(&db, &audio_path).map_err(|e| e.to_string())?;
    Ok(checkpoint.map(|cp| {
        let percent_done = if cp.stage == "cleanup" {
            100.0
        } else {
            match (cp.resume_from_ms, cp.total_duration_ms) {
                (Some(resume), Some(total)) if total > 0 => {
                    (resume as f64 / total as f64 * 100.0).clamp(0.0, 99.0)
                }
                _ => 0.0,
            }
        };
        CheckpointInfo { stage: cp.stage, percent_done }
    }))
}

#[tauri::command]
fn discard_checkpoint(audio_path: String, state: State<AppState>) -> Result<(), String> {
    let db = state.db.lock().unwrap();
    database::delete_checkpoint(&db, &audio_path).map_err(|e| e.to_string())
}

#[derive(Serialize)]
struct UnfinishedTranscription {
    audio_path: String,
    stage: String,
    percent_done: f64,
}

/// All live checkpoints, so work switched away from (the user can start a
/// new transcription at any stage) stays resumable from the UI instead of
/// only via the single last-file slot the frontend remembers.
#[tauri::command]
fn list_unfinished_transcriptions(
    state: State<AppState>,
) -> Result<Vec<UnfinishedTranscription>, String> {
    let db = state.db.lock().unwrap();
    let rows = database::list_checkpoints(&db).map_err(|e| e.to_string())?;
    Ok(rows
        .into_iter()
        .map(|cp| {
            let percent_done = if cp.stage == "cleanup" {
                100.0
            } else {
                match (cp.resume_from_ms, cp.total_duration_ms) {
                    (Some(resume), Some(total)) if total > 0 => {
                        (resume as f64 / total as f64 * 100.0).clamp(0.0, 99.0)
                    }
                    _ => 0.0,
                }
            };
            UnfinishedTranscription {
                audio_path: cp.audio_path,
                stage: cp.stage,
                percent_done,
            }
        })
        .collect())
}

// ── Speaker diarization ───────────────────────────────────────────────────────

#[derive(Serialize)]
struct DiarizationResponse {
    segments: Vec<diarize::DiarizedSegment>,
    clips: Vec<diarize::DiarizedSegment>,
}

#[tauri::command]
async fn diarize_audio(audio_path: String, app: tauri::AppHandle) -> Result<DiarizationResponse, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<AppState>();
        let dir = &state.data_dir;
        let sherpa_bin = sherpa_bin_path(dir);
        let seg_model = diarization_segmentation_model_path(dir);
        let emb_model = diarization_embedding_model_path(dir);
        if !sherpa_bin.exists() || !seg_model.exists() || !emb_model.exists() {
            return Err("Speaker identification isn't set up yet. See Setup screen.".into());
        }

        // Reuse audio_cache exactly like get_audio_segment does — avoid
        // re-decoding a file `transcribe` already decoded this session.
        let cache = state.audio_cache.lock().unwrap();
        let samples = if let Some((p, s)) = cache.as_ref() {
            if *p == audio_path {
                s.clone()
            } else {
                drop(cache);
                audio::decode_to_pcm(std::path::Path::new(&audio_path)).map_err(|e| e.to_string())?
            }
        } else {
            drop(cache);
            audio::decode_to_pcm(std::path::Path::new(&audio_path)).map_err(|e| e.to_string())?
        };

        let segments = diarize::run(&samples, &sherpa_bin, &seg_model, &emb_model).map_err(|e| e.to_string())?;
        let clips = diarize::representative_clips(&segments);
        Ok(DiarizationResponse { segments, clips })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Deserialize)]
struct MergeSpeakerLabelsRequest {
    whisper_segments: Vec<transcribe::TranscriptSegment>,
    diarization_segments: Vec<diarize::DiarizedSegment>,
    speaker_names: std::collections::HashMap<String, String>,
}

#[tauri::command]
fn merge_speaker_labels(req: MergeSpeakerLabelsRequest) -> String {
    diarize::merge_speaker_labels(&req.whisper_segments, &req.diarization_segments, &req.speaker_names)
}

// ── Audio segment playback ────────────────────────────────────────────────────

#[derive(Serialize)]
struct AudioSegmentResponse {
    b64: String,
    /// Where the returned clip actually starts in the recording (after
    /// padding and onset-trim) — lets the frontend map clip playback time
    /// back to transcript time for follow-along highlighting.
    clip_start_ms: i64,
}

#[tauri::command]
fn get_audio_segment(
    audio_path: String,
    start_ms: i64,
    end_ms: i64,
    state: State<AppState>,
) -> Result<AudioSegmentResponse, String> {
    let cached = {
        let cache = state.audio_cache.lock().unwrap();
        cache
            .as_ref()
            .and_then(|(p, s)| (*p == audio_path).then(|| s.clone()))
    };
    let samples = match cached {
        Some(s) => s,
        None => {
            let s = audio::decode_to_pcm(std::path::Path::new(&audio_path))
                .map_err(|e| e.to_string())?;
            // Cache what we just decoded: editing a *saved* meeting plays
            // word after word from a file the transcription cache no longer
            // holds, and without this every click re-decoded the entire
            // recording.
            *state.audio_cache.lock().unwrap() = Some((audio_path.clone(), s.clone()));
            s
        }
    };

    let (b64, clip_start_ms) =
        audio::extract_segment_wav(&samples, start_ms, end_ms).map_err(|e| e.to_string())?;
    Ok(AudioSegmentResponse { b64, clip_start_ms })
}

// ── In-app recording ──────────────────────────────────────────────────────────

#[tauri::command]
fn import_recording(temp_path: String, state: State<AppState>) -> Result<String, String> {
    let src = std::path::Path::new(&temp_path);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_secs();
    let dest = recordings_dir(&state.data_dir).join(format!("recording-{ts}.wav"));
    // rename() can fail across filesystems/volumes — fall back to copy+remove.
    if std::fs::rename(src, &dest).is_err() {
        std::fs::copy(src, &dest).map_err(|e| e.to_string())?;
        std::fs::remove_file(src).ok();
    }
    Ok(dest.display().to_string())
}

#[tauri::command]
fn discard_recording(temp_path: String) -> Result<(), String> {
    std::fs::remove_file(&temp_path).ok();
    Ok(())
}

/// Return the newest in-app recording that has not been saved as a meeting.
/// This is intentionally discovered from disk rather than browser storage:
/// an early failure can happen before the frontend has durable retry state.
#[tauri::command]
fn get_latest_unsaved_recording(state: State<AppState>) -> Result<Option<String>, String> {
    let db = state.db.lock().unwrap();
    latest_unsaved_recording(&db, &recordings_dir(&state.data_dir)).map_err(|e| e.to_string())
}

fn latest_unsaved_recording(
    db: &rusqlite::Connection,
    recordings: &std::path::Path,
) -> anyhow::Result<Option<String>> {
    let mut recordings = std::fs::read_dir(recordings)?
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let path = entry.path();
            let is_wav = path.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"));
            if !is_wav {
                return None;
            }
            let modified = entry.metadata().ok()?.modified().ok()?;
            Some((modified, path))
        })
        .collect::<Vec<_>>();
    recordings.sort_by(|a, b| b.0.cmp(&a.0));

    for (_, path) in recordings {
        let path_string = path.display().to_string();
        let saved_count: i64 = db.query_row(
            "SELECT COUNT(*) FROM meetings WHERE audio_path=?1",
            [&path_string],
            |row| row.get(0),
        )?;
        // A dismissed recording was deliberately walked away from — don't
        // re-surface it as unfinished work on every launch.
        if saved_count == 0 && !database::is_recording_dismissed(db, &path_string)? {
            return Ok(Some(path_string));
        }
    }
    Ok(None)
}

/// Permanently silence the resume/retry prompts for one recording: persist
/// the dismissal in the DB (localStorage doesn't survive across dev/packaged
/// webview origins) and drop any checkpoint it left behind.
#[tauri::command]
fn dismiss_recording(audio_path: String, state: State<AppState>) -> Result<(), String> {
    let db = state.db.lock().unwrap();
    database::dismiss_recording(&db, &audio_path).map_err(|e| e.to_string())?;
    database::delete_checkpoint(&db, &audio_path).map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
fn is_recording_dismissed(audio_path: String, state: State<AppState>) -> Result<bool, String> {
    let db = state.db.lock().unwrap();
    database::is_recording_dismissed(&db, &audio_path).map_err(|e| e.to_string())
}

// ── Glossary CRUD ─────────────────────────────────────────────────────────────

#[tauri::command]
fn get_glossary(state: State<AppState>) -> Result<Vec<GlossaryEntry>, String> {
    let db = state.db.lock().unwrap();
    database::list_entries(&db).map_err(|e| e.to_string())
}

#[derive(Deserialize)]
struct AddEntryRequest {
    term: String,
    expansion: String,
    notes: Option<String>,
}

#[tauri::command]
fn add_glossary_entry(req: AddEntryRequest, state: State<AppState>) -> Result<GlossaryEntry, String> {
    let db = state.db.lock().unwrap();
    database::add_entry(&db, &req.term, &req.expansion, req.notes.as_deref())
        .map_err(|e| e.to_string())
}

#[derive(Deserialize)]
struct UpdateEntryRequest {
    id: i64,
    term: String,
    expansion: String,
    notes: Option<String>,
}

#[tauri::command]
fn update_glossary_entry(req: UpdateEntryRequest, state: State<AppState>) -> Result<(), String> {
    let db = state.db.lock().unwrap();
    database::update_entry(&db, req.id, &req.term, &req.expansion, req.notes.as_deref())
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn delete_glossary_entry(id: i64, state: State<AppState>) -> Result<(), String> {
    let db = state.db.lock().unwrap();
    database::delete_entry(&db, id).map_err(|e| e.to_string())
}

#[derive(Serialize)]
struct ImportGlossaryResponse {
    added: usize,
    updated: usize,
    skipped: usize,
}

/// Bulk-populate the glossary from a Markdown table — the format the
/// "Import from AI" prompt template asks an external cloud LLM to produce.
/// Upserts by term (see database::upsert_entry) so re-importing a refined
/// list updates existing rows instead of duplicating them.
#[tauri::command]
fn import_glossary_markdown(markdown: String, state: State<AppState>) -> Result<ImportGlossaryResponse, String> {
    let (parsed, skipped) = glossary_import::parse_markdown_table(&markdown);
    let db = state.db.lock().unwrap();
    let mut added = 0;
    let mut updated = 0;
    for entry in &parsed {
        match database::upsert_entry(&db, &entry.term, &entry.expansion, entry.notes.as_deref()) {
            Ok(true) => updated += 1,
            Ok(false) => added += 1,
            Err(e) => eprintln!("import_glossary_markdown: failed to upsert '{}': {e}", entry.term),
        }
    }
    Ok(ImportGlossaryResponse { added, updated, skipped })
}

/// Every word fix in the transcript editor feeds the learning loop: the
/// corrected form is folded into future whisper prompts (see
/// database::build_whisper_prompt), so vocabulary the user keeps having to
/// fix stops being misheard.
#[tauri::command]
fn record_correction(original: String, corrected: String, state: State<AppState>) -> Result<(), String> {
    let db = state.db.lock().unwrap();
    database::record_correction(&db, &original, &corrected).map_err(|e| e.to_string())
}

// ── Meetings CRUD + export ────────────────────────────────────────────────────

#[derive(Deserialize)]
struct SaveMeetingRequest {
    label: String,
    created_at: String,
    audio_path: Option<String>,
    raw_text: String,
    cleaned_text: String,
    uncertain_count: i64,
    word_count: i64,
    // Auto-saves (switching to a new transcription mid-work) must not stall
    // behind a multi-minute LLM summary — they skip it; the meeting just has
    // no summary, like when llama isn't set up.
    #[serde(default)]
    skip_summary: bool,
    // Timestamped segments from the live result, persisted so SRT/VTT and
    // timestamped-Markdown exports work on saved meetings. Optional: old
    // frontends (and coarse resumed transcripts) simply save without them.
    #[serde(default)]
    segments: Option<serde_json::Value>,
}

#[tauri::command]
async fn save_meeting(
    req: SaveMeetingRequest,
    app: tauri::AppHandle,
) -> Result<database::MeetingSummary, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<AppState>();
        let dir = &state.data_dir;
        let embed_bin = llama_embedding_bin_path(dir);
        let embed_model = embedding_model_path(dir);

        // Embedding is best-effort: if it fails (or setup was skipped), still
        // save the meeting without chunks — it just won't be searchable until
        // the startup backfill retries it. Long transcripts are chunked
        // because llama-embedding rejects inputs over its batch size.
        let chunk_embeddings: Vec<(String, Vec<u8>)> = if embed_bin.exists() && embed_model.exists() {
            match embeddings::embed_document(&embed_bin, &embed_model, &req.cleaned_text) {
                Ok(chunks) => chunks
                    .into_iter()
                    .map(|(text, v)| (text, embeddings::serialize_embedding(&v)))
                    .collect(),
                Err(e) => {
                    eprintln!("save_meeting: embedding failed, saving without search support: {e}");
                    vec![]
                }
            }
        } else {
            vec![]
        };

        let confidence_pct = if req.word_count > 0 {
            100.0 * (1.0 - (req.uncertain_count as f64 / req.word_count as f64))
        } else {
            100.0
        };

        // Summary/action items are best-effort too, same reasoning as the
        // embedding above — never block a save on this.
        let llama_bin = llama_bin_path(dir);
        let llama_model = llama_model_path(dir);
        let (summary, action_items) = if !req.skip_summary && llama_bin.exists() && llama_model.exists() {
            app.emit("save-progress", ProgressEvent {
                stage: "summarizing".into(),
                percent: 50,
                message: "Generating summary…".into(),
            }).ok();
            let app_for_phase = app.clone();
            let app_for_token = app.clone();
            // A single uncapped completion over the whole transcript can take
            // a genuinely long time (especially CPU-only) with no natural
            // midpoint to report — without this, the UI showed one static
            // message for the entire duration, indistinguishable from a
            // stalled/hung process. Token counts trickle in as the reply
            // streams, so surface those directly instead of a silent wait.
            // Throttled — the underlying reads land in small (~64 byte)
            // chunks, and emitting an event for every one would be excessive.
            let chars_seen = Arc::new(AtomicUsize::new(0));
            let chars_seen_for_token = chars_seen.clone();
            let last_emit = Arc::new(Mutex::new(std::time::Instant::now()));
            let last_emit_for_token = last_emit.clone();
            match summarize::run(
                &req.cleaned_text,
                &llama_bin,
                &llama_model,
                state.llama_pid.clone(),
                move |chunk| {
                    let total = chars_seen_for_token.fetch_add(chunk.len(), Ordering::Relaxed) + chunk.len();
                    let mut last = last_emit_for_token.lock().unwrap();
                    if last.elapsed() >= std::time::Duration::from_millis(700) {
                        *last = std::time::Instant::now();
                        app_for_token.emit("save-progress", ProgressEvent {
                            stage: "summarizing".into(),
                            percent: 60,
                            message: format!("Writing summary… ({total} characters so far)"),
                        }).ok();
                    }
                },
                move |phase| {
                    let message = match phase {
                        "loading" => "Loading model for summary…",
                        "processing" => "Reading transcript for summary…",
                        "generating" => "Writing summary…",
                        _ => "Generating summary…",
                    };
                    app_for_phase.emit("save-progress", ProgressEvent {
                        stage: "summarizing".into(),
                        percent: 55,
                        message: message.into(),
                    }).ok();
                },
            ) {
                Ok((s, a)) => (Some(s), Some(a)),
                Err(e) => {
                    eprintln!("save_meeting: summary generation failed: {e}");
                    (None, None)
                }
            }
        } else {
            (None, None)
        };

        let db = state.db.lock().unwrap();
        let record = database::save_meeting(
            &db, &req.label, &req.created_at, req.audio_path.as_deref(),
            &req.raw_text, &req.cleaned_text, req.uncertain_count, req.word_count,
            confidence_pct,
            summary.as_deref(), action_items.as_deref(),
        ).map_err(|e| e.to_string())?;

        if let Some(segments) = &req.segments {
            if let Ok(json) = serde_json::to_string(segments) {
                if let Err(e) = database::set_meeting_segments(&db, record.id, &json) {
                    eprintln!("save_meeting: failed to store segments (timestamped exports unavailable): {e}");
                }
            }
        }

        if !chunk_embeddings.is_empty() {
            if let Err(e) = database::replace_meeting_chunks(&db, record.id, &chunk_embeddings) {
                eprintln!("save_meeting: failed to store search chunks: {e}");
            }
        }

        Ok(database::MeetingSummary {
            id: record.id,
            label: record.label,
            created_at: record.created_at,
            confidence_pct: record.confidence_pct,
            uncertain_count: record.uncertain_count,
            word_count: record.word_count,
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn list_meetings(state: State<AppState>) -> Result<Vec<database::MeetingSummary>, String> {
    let db = state.db.lock().unwrap();
    database::list_meetings(&db).map_err(|e| e.to_string())
}

#[tauri::command]
fn get_meeting(id: i64, state: State<AppState>) -> Result<database::MeetingRecord, String> {
    let db = state.db.lock().unwrap();
    database::get_meeting(&db, id).map_err(|e| e.to_string())
}

#[tauri::command]
fn rename_meeting(id: i64, label: String, state: State<AppState>) -> Result<(), String> {
    let db = state.db.lock().unwrap();
    database::rename_meeting(&db, id, &label).map_err(|e| e.to_string())
}

/// The word-level tokens for a saved meeting, or null for meetings saved
/// before segments were persisted — the frontend uses that to decide
/// whether "Edit transcript" is possible.
#[tauri::command]
fn get_meeting_segments(
    id: i64,
    state: State<AppState>,
) -> Result<Option<Vec<transcribe::TranscriptSegment>>, String> {
    let db = state.db.lock().unwrap();
    let json = database::get_meeting_segments_json(&db, id).map_err(|e| e.to_string())?;
    Ok(json.and_then(|j| serde_json::from_str(&j).ok()))
}

#[derive(Deserialize)]
struct UpdateMeetingTextRequest {
    id: i64,
    raw_text: String,
    cleaned_text: String,
    segments: Vec<transcribe::TranscriptSegment>,
    word_count: i64,
    uncertain_count: i64,
}

/// Persist an edit made to a saved meeting's transcript and re-embed its
/// search chunks so the fixed wording is findable. Embedding is best-effort
/// exactly like save_meeting: a failure leaves stale chunks rather than
/// blocking the edit, and the startup backfill won't touch them (they
/// exist) — acceptable, the text itself is saved.
#[tauri::command]
async fn update_meeting_text(
    req: UpdateMeetingTextRequest,
    app: tauri::AppHandle,
) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<AppState>();
        let dir = &state.data_dir;

        let segments_json = serde_json::to_string(&req.segments).map_err(|e| e.to_string())?;
        let confidence_pct = if req.word_count > 0 {
            100.0 * (1.0 - (req.uncertain_count as f64 / req.word_count as f64))
        } else {
            100.0
        };

        {
            let db = state.db.lock().unwrap();
            database::update_meeting_text(
                &db, req.id, &req.raw_text, &req.cleaned_text, &segments_json,
                req.word_count, req.uncertain_count, confidence_pct,
            )
            .map_err(|e| e.to_string())?;
        }

        let embed_bin = llama_embedding_bin_path(dir);
        let embed_model = embedding_model_path(dir);
        if embed_bin.exists() && embed_model.exists() {
            match embeddings::embed_document(&embed_bin, &embed_model, &req.cleaned_text) {
                Ok(chunks) => {
                    let blobs: Vec<(String, Vec<u8>)> = chunks
                        .into_iter()
                        .map(|(text, v)| (text, embeddings::serialize_embedding(&v)))
                        .collect();
                    let db = state.db.lock().unwrap();
                    if let Err(e) = database::replace_meeting_chunks(&db, req.id, &blobs) {
                        eprintln!("update_meeting_text: chunk re-index failed: {e}");
                    }
                }
                Err(e) => eprintln!("update_meeting_text: re-embedding failed: {e}"),
            }
        }
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn delete_meeting(id: i64, state: State<AppState>) -> Result<(), String> {
    let db = state.db.lock().unwrap();
    database::delete_meeting(&db, id).map_err(|e| e.to_string())
}

fn sanitize_filename(s: &str) -> String {
    s.chars()
        .map(|c| if "/\\:*?\"<>|".contains(c) { '-' } else { c })
        .collect::<String>()
        .trim()
        .to_string()
}

fn format_clock_time(ms: i64, ms_separator: char) -> String {
    let ms = ms.max(0);
    format!(
        "{:02}:{:02}:{:02}{}{:03}",
        ms / 3_600_000,
        (ms / 60_000) % 60,
        (ms / 1000) % 60,
        ms_separator,
        ms % 1000
    )
}

/// Cue list shared by the SRT and VTT builders: (start_ms, end_ms, text) per
/// non-empty segment.
fn subtitle_cues(segments: &[transcribe::TranscriptSegment]) -> Vec<(i64, i64, String)> {
    segments
        .iter()
        .filter_map(|s| {
            let text = s.text.trim();
            if text.is_empty() {
                None
            } else {
                Some((s.start_ms, s.end_ms.max(s.start_ms + 1), text.to_string()))
            }
        })
        .collect()
}

fn build_srt(segments: &[transcribe::TranscriptSegment]) -> String {
    subtitle_cues(segments)
        .iter()
        .enumerate()
        .map(|(i, (start, end, text))| {
            format!(
                "{}\n{} --> {}\n{}\n",
                i + 1,
                format_clock_time(*start, ','),
                format_clock_time(*end, ','),
                text
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn build_vtt(segments: &[transcribe::TranscriptSegment]) -> String {
    let cues = subtitle_cues(segments)
        .iter()
        .map(|(start, end, text)| {
            format!(
                "{} --> {}\n{}\n",
                format_clock_time(*start, '.'),
                format_clock_time(*end, '.'),
                text
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("WEBVTT\n\n{cues}")
}

fn build_markdown(
    meeting: &database::MeetingRecord,
    segments: Option<&[transcribe::TranscriptSegment]>,
) -> String {
    let mut out = format!(
        "# {}\n\n*{}* — {} words, {:.0}% confidence\n",
        meeting.label, meeting.created_at, meeting.word_count, meeting.confidence_pct
    );
    if let Some(summary) = meeting.summary.as_deref().filter(|s| !s.trim().is_empty()) {
        out.push_str(&format!("\n## Summary\n\n{}\n", summary.trim()));
    }
    if let Some(items) = meeting.action_items.as_deref().filter(|s| !s.trim().is_empty()) {
        out.push_str(&format!("\n## Action Items\n\n{}\n", items.trim()));
    }
    out.push_str(&format!("\n## Transcript\n\n{}\n", meeting.cleaned_text.trim()));
    if let Some(segments) = segments {
        let lines: Vec<String> = segments
            .iter()
            .filter(|s| !s.text.trim().is_empty())
            .map(|s| {
                let secs = (s.start_ms.max(0)) / 1000;
                format!("- **[{}:{:02}]** {}", secs / 60, secs % 60, s.text.trim())
            })
            .collect();
        if !lines.is_empty() {
            out.push_str(&format!("\n## Timestamped (raw)\n\n{}\n", lines.join("\n")));
        }
    }
    out
}

#[tauri::command]
fn export_meeting(id: i64, format: String, state: State<AppState>) -> Result<String, String> {
    let db = state.db.lock().unwrap();
    let meeting = database::get_meeting(&db, id).map_err(|e| e.to_string())?;
    let segments_json = database::get_meeting_segments_json(&db, id).map_err(|e| e.to_string())?;
    drop(db);

    let segments: Option<Vec<transcribe::TranscriptSegment>> =
        segments_json.and_then(|j| serde_json::from_str(&j).ok());

    let (extension, content) = match format.as_str() {
        "txt" => ("txt", meeting.cleaned_text.clone()),
        "md" => ("md", build_markdown(&meeting, segments.as_deref())),
        "srt" | "vtt" => {
            let Some(segments) = segments.as_deref().filter(|s| !s.is_empty()) else {
                return Err(
                    "This meeting has no timestamp data (it was saved before timestamped \
                     exports existed) — re-transcribe the audio to export subtitles."
                        .into(),
                );
            };
            if format == "srt" {
                ("srt", build_srt(segments))
            } else {
                ("vtt", build_vtt(segments))
            }
        }
        other => return Err(format!("Unknown export format: {other}")),
    };

    let home = std::env::var("HOME").map_err(|_| "HOME not set".to_string())?;
    let dir = PathBuf::from(home).join("Desktop").join("NeemO Transcripts");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;

    let safe_label = sanitize_filename(&meeting.label);
    let date_part = meeting.created_at.split('T').next().unwrap_or(&meeting.created_at);

    let mut path = dir.join(format!("{safe_label} - {date_part}.{extension}"));
    let mut n = 2;
    while path.exists() {
        path = dir.join(format!("{safe_label} - {date_part} ({n}).{extension}"));
        n += 1;
    }

    std::fs::write(&path, &content).map_err(|e| e.to_string())?;
    Ok(path.display().to_string())
}

// Kept for compatibility with any older frontend build: plain-text export.
#[tauri::command]
fn export_meeting_txt(id: i64, state: State<AppState>) -> Result<String, String> {
    export_meeting(id, "txt".into(), state)
}

// ── Knowledge-base Q&A (semantic search + LLM answer) ─────────────────────────

#[derive(Deserialize)]
struct AskRequest {
    question: String,
    // When present and non-empty, restricts the search to these meetings
    // (the frontend's scope picker); absent/empty means all meetings.
    #[serde(default)]
    meeting_ids: Option<Vec<i64>>,
}

#[derive(Serialize, Deserialize, Clone)]
struct MeetingCitation {
    id: i64,
    label: String,
    similarity: f32,
}

#[derive(Serialize, Clone)]
struct AskResponse {
    answer: String,
    citations: Vec<MeetingCitation>,
}

#[derive(Serialize)]
struct AskHistoryEntry {
    id: i64,
    question: String,
    answer: String,
    citations: Vec<MeetingCitation>,
    created_at: String,
}

const TOP_K: usize = 4;
const MIN_SIMILARITY: f32 = 0.35;
// Full chunk size — truncating below it can cut off the very passage that
// made the chunk match. The ask call raises its llama context window to fit
// TOP_K full excerpts (see ASK_COMPLETION_OPTIONS).
const MAX_CONTEXT_CHARS_PER_MEETING: usize = embeddings::CHUNK_MAX_CHARS;

// ~16K prompt chars of excerpts ≈ 4K tokens, plus instructions and a bounded
// answer — the default 8192 window could overflow mid-generation.
const ASK_COMPLETION_OPTIONS: llm::CompletionOptions =
    llm::CompletionOptions { context_size: 12288, max_tokens: 2048 };

/// Consonants-only fingerprint of a word ("brayden" → "brdn"). Dense
/// embeddings are weakest exactly on proper names, and Whisper spells names
/// however it hears them ("Braden" vs "Brayden") — matching on the
/// consonant skeleton catches those variants where an exact match can't.
fn consonant_skeleton(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_ascii_alphabetic() && !"aeiouy".contains(*c))
        .collect()
}

/// The question's distinctive terms — lowercased, with function words and
/// duplicates dropped — paired with their consonant skeletons.
fn distinctive_terms(question: &str) -> Vec<(String, String)> {
    const COMMON: &[&str] = &[
        "what", "were", "when", "where", "which", "that", "this", "with", "from",
        "have", "does", "will", "would", "could", "should", "about", "there",
        "them", "they", "their", "then", "than", "been", "being", "meeting",
        "anything", "something", "relevant", "related", "regarding", "mention",
        "mentioned", "discussed",
    ];
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut terms = Vec::new();
    for term in question.split(|c: char| !c.is_alphanumeric()) {
        let t = term.to_lowercase();
        if t.len() < 4 || COMMON.contains(&t.as_str()) || !seen.insert(t.clone()) {
            continue;
        }
        let skel = consonant_skeleton(&t);
        terms.push((t, skel));
    }
    terms
}

fn word_matches_term(word_lower: &str, term: &str, term_skel: &str) -> bool {
    word_lower == term
        || (word_lower.len() >= 4
            && term_skel.len() >= 3
            && consonant_skeleton(word_lower) == term_skel)
}

/// Small additive boost when a chunk literally contains the question's
/// distinctive terms (exact or consonant-skeleton match). Capped well below
/// typical cosine gaps so it nudges near-ties — a name-dropping chunk past
/// a thematically-similar one — without letting keyword spam outrank
/// semantics.
fn lexical_bonus(question: &str, chunk_text: &str) -> f32 {
    let terms = distinctive_terms(question);
    if terms.is_empty() {
        return 0.0;
    }
    let chunk_lower = chunk_text.to_lowercase();
    let skeletons: std::collections::HashSet<String> = chunk_lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 4)
        .map(consonant_skeleton)
        .filter(|s| s.len() >= 3)
        .collect();

    let matched = terms
        .iter()
        .filter(|(t, skel)| {
            chunk_lower.contains(t) || (skel.len() >= 3 && skeletons.contains(skel))
        })
        .count();
    (matched as f32 * 0.06).min(0.12)
}

/// Wraps every word in `text` that matches one of the question's
/// distinctive terms (exactly or by consonant skeleton) in **…** markers.
/// A 7B model reliably attends to visible markers where a prose instruction
/// to "check every excerpt" gets ignored — without this it would answer
/// "no mention of Brayden" with the Braden passage sitting in its context.
fn highlight_matches(question: &str, text: &str) -> String {
    let terms = distinctive_terms(question);
    if terms.is_empty() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() + 64);
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        if !word.is_empty() {
            let lower = word.to_lowercase();
            let hit = terms.iter().any(|(t, s)| word_matches_term(&lower, t, s));
            if hit {
                out.push_str("**");
                out.push_str(word);
                out.push_str("**");
            } else {
                out.push_str(word);
            }
            word.clear();
        }
    };
    for c in text.chars() {
        if c.is_alphanumeric() {
            word.push(c);
        } else {
            flush(&mut word, &mut out);
            out.push(c);
        }
    }
    flush(&mut word, &mut out);
    out
}

/// Sentence-bounded windows around every matched term in `text`. Extracted
/// deterministically and quoted back to the model as "Key lines": the 7B
/// answer model repeatedly overlooked a single name mention buried
/// mid-excerpt even when the word was visually highlighted — handing it the
/// exact sentences removes the needle-in-haystack step entirely.
fn extract_key_lines(question: &str, text: &str) -> Vec<String> {
    let terms = distinctive_terms(question);
    if terms.is_empty() {
        return vec![];
    }

    // Byte ranges of matched words.
    let mut hits: Vec<(usize, usize)> = Vec::new();
    let mut word = String::new();
    let mut wstart = 0usize;
    let mut check = |word: &mut String, start: usize, end: usize, hits: &mut Vec<(usize, usize)>| {
        if !word.is_empty() {
            let lower = word.to_lowercase();
            if terms.iter().any(|(t, s)| word_matches_term(&lower, t, s)) {
                hits.push((start, end));
            }
            word.clear();
        }
    };
    for (i, c) in text.char_indices() {
        if c.is_alphanumeric() {
            if word.is_empty() {
                wstart = i;
            }
            word.push(c);
        } else {
            check(&mut word, wstart, i, &mut hits);
        }
    }
    check(&mut word, wstart, text.len(), &mut hits);

    // Expand each hit to its surrounding sentence, capped so a run-on
    // transcript sentence can't blow up the prompt.
    let snap_fwd = |mut i: usize| {
        while i < text.len() && !text.is_char_boundary(i) {
            i += 1;
        }
        i.min(text.len())
    };
    let mut lines: Vec<String> = Vec::new();
    let mut last_end = 0usize;
    for (s, e) in hits {
        if s < last_end {
            continue; // overlaps the previous window — already covered
        }
        let sentence_start = text[..s].rfind(['.', '?', '!', '\n']).map(|p| p + 1).unwrap_or(0);
        let sentence_end = text[e..]
            .find(['.', '?', '!', '\n'])
            .map(|p| e + p + 1)
            .unwrap_or(text.len());
        let from = snap_fwd(sentence_start.max(s.saturating_sub(150)));
        let to = snap_fwd(sentence_end.min(e + 250));
        let line = text[from..to].trim();
        if !line.is_empty() {
            lines.push(line.to_string());
        }
        last_end = to;
        if lines.len() >= 3 {
            break;
        }
    }
    lines
}

/// Assembles the full system prompt for the answer step from the selected
/// (label, created_at, chunk) excerpts.
///
/// Structure matters more than wording for the 7B answer model, which
/// repeatedly overlooked a single name mention buried mid-excerpt no matter
/// how the instructions were phrased: matched terms are visually marked in
/// the excerpts (highlight_matches), and the sentences containing them are
/// re-quoted in a numbered list at the END of the prompt — the position the
/// model attends to most — with an explicit obligation to address each one.
fn build_kb_prompt(question: &str, selected: &[(String, String, String)]) -> String {
    let mut parts = Vec::new();
    let mut quotes: Vec<String> = Vec::new();
    for (label, created_at, chunk) in selected {
        let excerpt = truncate_chars(chunk, MAX_CONTEXT_CHARS_PER_MEETING);
        parts.push(format!(
            "[Meeting: \"{label}\" — {created_at}]\n{}",
            highlight_matches(question, &excerpt)
        ));
        for line in extract_key_lines(question, &excerpt) {
            quotes.push(format!("{}. From \"{label}\": \"{line}\"", quotes.len() + 1));
        }
    }

    // No example names in these instructions: the model leaked an earlier
    // illustrative "Sara"/"Sarah" into an answer as if she were a real
    // meeting attendee. Only ever name people who appear in the excerpts.
    let mut prompt = format!(
        "You are a helpful assistant answering questions about the user's saved meeting \
         transcripts. Use only the meeting excerpts below as context, and only mention \
         people whose names actually appear in them. Words matching the question's key \
         terms are marked like **this** (write them without the markers in your answer). \
         Refer to meetings by their exact labels in quotes. These are voice transcripts, \
         so the same name may be spelled slightly differently between meetings; treat \
         close spelling variants as the same person or thing. When asked about someone's \
         follow-ups, action items, or commitments, count anything they said they would \
         do, planned to do, or were asked to do — stated plans and intentions ARE \
         follow-ups. If none of the excerpts contain the answer, say so clearly — do not \
         make anything up.\n\n{}",
        parts.join("\n\n---\n\n")
    );
    if !quotes.is_empty() {
        prompt.push_str(
            "\n\n---\n\nDirect quotes from the excerpts above that contain the question's \
             key terms. Base your answer on these: report what each substantive quote \
             says (who said or did what), and where a quote is only a passing mention, \
             say that briefly rather than reading meaning into it:\n",
        );
        prompt.push_str(&quotes.join("\n"));
    }
    prompt
}

/// Rank meetings by their best-scoring chunk (hybrid: cosine similarity +
/// lexical term boost). Returns (meeting_id, score, chunk_index) sorted
/// best-first — one entry per meeting, so a single long meeting can't crowd
/// the others out of the context window.
fn rank_meetings_by_chunk(
    query_vec: &[f32],
    question: &str,
    chunks: &[(i64, i64, String, Vec<u8>)],
) -> Vec<(i64, f32, i64)> {
    let mut best_per_meeting: std::collections::HashMap<i64, (f32, i64)> =
        std::collections::HashMap::new();
    for (meeting_id, chunk_index, text, blob) in chunks {
        let v = embeddings::deserialize_embedding(blob);
        let score = embeddings::cosine_similarity(query_vec, &v) + lexical_bonus(question, text);
        let entry = best_per_meeting.entry(*meeting_id).or_insert((score, *chunk_index));
        if score > entry.0 {
            *entry = (score, *chunk_index);
        }
    }
    let mut scored: Vec<(i64, f32, i64)> = best_per_meeting
        .into_iter()
        .map(|(id, (score, chunk_index))| (id, score, chunk_index))
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored
}

fn truncate_chars(s: &str, n: usize) -> String {
    // Char-boundary-safe truncation — cleaned_text can contain multi-byte
    // UTF-8 (curly quotes, em-dashes from LLM cleanup); naive byte slicing
    // would panic if n lands mid-character.
    s.chars().take(n).collect()
}

#[tauri::command]
async fn ask_knowledge_base(req: AskRequest, app: tauri::AppHandle) -> Result<AskResponse, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<AppState>();
        let dir = &state.data_dir;
        let embed_bin = llama_embedding_bin_path(dir);
        let embed_model = embedding_model_path(dir);
        let llama_bin = llama_bin_path(dir);
        let llama_model = llama_model_path(dir);

        if !embed_bin.exists() || !embed_model.exists() {
            return Err("Embedding model not found. Complete setup first.".into());
        }
        if !llama_bin.exists() || !llama_model.exists() {
            return Err("LLM model not found. Complete setup first.".into());
        }
        if req.question.trim().is_empty() {
            return Err("Ask a question first.".into());
        }

        // Every answer this function can produce (including the "nothing
        // relevant" cases) gets saved so the history panel reflects what was
        // actually asked, not just successful lookups.
        let save_history = |resp: &AskResponse| {
            let citations_json = serde_json::to_string(&resp.citations).unwrap_or_default();
            let db = state.db.lock().unwrap();
            let _ = database::save_ask_history(&db, &req.question, &resp.answer, &citations_json);
        };

        let mut all_chunks: Vec<(i64, i64, String, Vec<u8>)> = {
            let db = state.db.lock().unwrap();
            database::get_all_chunks(&db).map_err(|e| e.to_string())?
        };
        if let Some(ids) = req.meeting_ids.as_ref().filter(|ids| !ids.is_empty()) {
            all_chunks.retain(|(meeting_id, ..)| ids.contains(meeting_id));
            if all_chunks.is_empty() {
                let resp = AskResponse {
                    answer: "The selected meetings aren't indexed for search yet. Give it a moment and ask again.".into(),
                    citations: vec![],
                };
                save_history(&resp);
                return Ok(resp);
            }
        }

        if all_chunks.is_empty() {
            let has_meetings = {
                let db = state.db.lock().unwrap();
                !database::list_meetings(&db).map_err(|e| e.to_string())?.is_empty()
            };
            let resp = AskResponse {
                answer: if has_meetings {
                    // Meetings exist but none are indexed — the startup
                    // backfill hasn't finished (or the embedding model is
                    // missing/failing).
                    "Your saved meetings haven't been indexed for search yet. Give it a moment and ask again.".into()
                } else {
                    "You don't have any saved meetings yet. Save a transcript, then ask again.".into()
                },
                citations: vec![],
            };
            save_history(&resp);
            return Ok(resp);
        }

        let query_vec = embeddings::embed(&embed_bin, &embed_model, &req.question, "search_query: ")
            .map_err(|e| e.to_string())?;

        let mut scored = rank_meetings_by_chunk(&query_vec, &req.question, &all_chunks);
        scored.truncate(TOP_K);
        scored.retain(|(_, score, _)| *score >= MIN_SIMILARITY);

        if scored.is_empty() {
            let resp = AskResponse {
                answer: "None of your saved meetings seem related to that question.".into(),
                citations: vec![],
            };
            save_history(&resp);
            return Ok(resp);
        }

        let db = state.db.lock().unwrap();
        let mut selected = Vec::new();
        let mut citations = Vec::new();
        for (id, score, chunk_index) in &scored {
            let meeting = database::get_meeting(&db, *id).map_err(|e| e.to_string())?;
            // Feed the LLM the best-matching chunk, not the head of the
            // transcript — the relevant part of a long meeting is rarely
            // its first few minutes.
            let chunk = database::get_chunk_text(&db, *id, *chunk_index).map_err(|e| e.to_string())?;
            selected.push((meeting.label.clone(), meeting.created_at.clone(), chunk));
            citations.push(MeetingCitation { id: *id, label: meeting.label, similarity: *score });
        }
        drop(db);

        let system_prompt = build_kb_prompt(&req.question, &selected);

        let llama_pid_store = state.llama_pid.clone();
        let app_for_tok = app.clone();
        let answer = llm::complete(
            &llama_bin, &llama_model, &system_prompt, &req.question,
            llama_pid_store,
            ASK_COMPLETION_OPTIONS,
            move |chunk| { app_for_tok.emit("kb-token", chunk).ok(); },
            |_| {},
        ).map_err(|e| e.to_string())?;

        // The model tends to echo the **term** highlight markers from the
        // context despite instructions; the answer renders as plain text in
        // the UI, so strip them rather than show literal asterisks.
        let answer = answer.replace("**", "");

        let resp = AskResponse { answer, citations };
        save_history(&resp);
        Ok(resp)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn list_ask_history(state: State<AppState>) -> Result<Vec<AskHistoryEntry>, String> {
    let db = state.db.lock().unwrap();
    let rows = database::list_ask_history(&db).map_err(|e| e.to_string())?;
    Ok(rows
        .into_iter()
        .map(|r| AskHistoryEntry {
            id: r.id,
            question: r.question,
            answer: r.answer,
            citations: serde_json::from_str(&r.citations_json).unwrap_or_default(),
            created_at: r.created_at,
        })
        .collect())
}

// ── App entry ─────────────────────────────────────────────────────────────────

#[cfg_attr(mobile, tauri::mobile_entry_point)]
/// Indexes every meeting that has no search chunks yet — both meetings whose
/// embedding failed at save time (historically: transcripts over the
/// embedder's 2048-token batch limit, before chunking existed) and meetings
/// saved before chunked indexing. Runs on a background thread at startup;
/// each meeting is embedded without holding the DB lock so the app stays
/// responsive.
fn backfill_search_index(app: &tauri::AppHandle) {
    let state = app.state::<AppState>();
    let dir = &state.data_dir;
    let embed_bin = llama_embedding_bin_path(dir);
    let embed_model = embedding_model_path(dir);
    if !embed_bin.exists() || !embed_model.exists() {
        return;
    }

    let ids = {
        let db = state.db.lock().unwrap();
        match database::meeting_ids_without_chunks(&db) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("backfill_search_index: listing meetings failed: {e}");
                return;
            }
        }
    };

    for id in ids {
        let text = {
            let db = state.db.lock().unwrap();
            match database::get_meeting(&db, id) {
                Ok(m) => m.cleaned_text,
                Err(e) => {
                    eprintln!("backfill_search_index: loading meeting {id} failed: {e}");
                    continue;
                }
            }
        };
        match embeddings::embed_document(&embed_bin, &embed_model, &text) {
            Ok(chunks) => {
                let blobs: Vec<(String, Vec<u8>)> = chunks
                    .into_iter()
                    .map(|(t, v)| (t, embeddings::serialize_embedding(&v)))
                    .collect();
                if blobs.is_empty() {
                    continue;
                }
                let n = blobs.len();
                let db = state.db.lock().unwrap();
                match database::replace_meeting_chunks(&db, id, &blobs) {
                    Ok(()) => eprintln!("backfill_search_index: indexed meeting {id} ({n} chunks)"),
                    Err(e) => eprintln!("backfill_search_index: storing chunks for meeting {id} failed: {e}"),
                }
            }
            Err(e) => eprintln!("backfill_search_index: embedding meeting {id} failed: {e}"),
        }
    }
}

pub fn run() {
    let dir = data_dir();
    std::fs::create_dir_all(dir.join("models")).ok();
    std::fs::create_dir_all(dir.join("bin")).ok();
    std::fs::create_dir_all(recordings_dir(&dir)).ok();

    let db = database::open(&dir.join("knowledge.db")).expect("Failed to open knowledge database");

    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_mic_recorder::init())
        .manage(AppState {
            db: Mutex::new(db),
            data_dir: dir,
            audio_cache: Mutex::new(None),
            abort: Arc::new(AtomicBool::new(false)),
            llama_pid: Arc::new(Mutex::new(None)),
        })
        .setup(|app| {
            let handle = app.handle().clone();
            std::thread::spawn(move || backfill_search_index(&handle));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            check_setup,
            restart_app,
            pick_audio_file,
            abort_transcription,
            transcribe,
            cleanup_text,
            get_checkpoint,
            get_checkpoint_info,
            discard_checkpoint,
            diarize_audio,
            merge_speaker_labels,
            get_audio_segment,
            import_recording,
            discard_recording,
            get_latest_unsaved_recording,
            dismiss_recording,
            is_recording_dismissed,
            list_unfinished_transcriptions,
            get_glossary,
            add_glossary_entry,
            update_glossary_entry,
            delete_glossary_entry,
            import_glossary_markdown,
            pick_and_read_markdown,
            record_correction,
            pick_audio_files,
            notify_user,
            save_meeting,
            list_meetings,
            get_meeting,
            get_meeting_segments,
            update_meeting_text,
            rename_meeting,
            delete_meeting,
            export_meeting,
            export_meeting_txt,
            ask_knowledge_base,
            list_ask_history,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(test)]
mod resume_prompt_tests {
    use crate::database;

    #[test]
    fn unsaved_recording_discovery_respects_saves_and_dismissals() {
        let dir = std::env::temp_dir().join(format!("neemo_test_{}", std::process::id()));
        let rec_dir = dir.join("recordings");
        std::fs::create_dir_all(&rec_dir).unwrap();
        let db = database::open(&dir.join("test.db")).unwrap();

        let older = rec_dir.join("recording-1.wav");
        let newer = rec_dir.join("recording-2.wav");
        std::fs::write(&older, b"x").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        std::fs::write(&newer, b"x").unwrap();

        // Newest unsaved recording wins.
        let found = crate::latest_unsaved_recording(&db, &rec_dir).unwrap();
        assert_eq!(found.as_deref(), Some(newer.to_str().unwrap()));

        // Saving it as a meeting makes discovery fall back to the older one —
        // this is exactly the "orphan recording nags forever" scenario.
        database::save_meeting(
            &db, "m", "2026-07-14T00:00:00Z", Some(newer.to_str().unwrap()),
            "raw", "clean", 0, 1, 100.0, None, None,
        ).unwrap();
        let found = crate::latest_unsaved_recording(&db, &rec_dir).unwrap();
        assert_eq!(found.as_deref(), Some(older.to_str().unwrap()));

        // Dismissing the orphan silences discovery for good.
        database::dismiss_recording(&db, older.to_str().unwrap()).unwrap();
        assert!(database::is_recording_dismissed(&db, older.to_str().unwrap()).unwrap());
        let found = crate::latest_unsaved_recording(&db, &rec_dir).unwrap();
        assert_eq!(found, None);

        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod kb_search_tests {
    use crate::{database, embeddings};
    use std::path::Path;

    /// Manual end-to-end harness for the knowledge-base search index. Needs
    /// the local embedding model from setup and a throwaway copy of a real
    /// knowledge.db (it writes chunk rows into it):
    ///
    ///   sqlite3 ~/.neemo/knowledge.db ".backup '/tmp/kb_copy.db'"
    ///   NEEMO_TEST_DB=/tmp/kb_copy.db NEEMO_TEST_QUERIES='q1|q2' \
    ///     cargo test backfill_and_search_real_db -- --ignored --nocapture
    ///
    /// Backfills every un-indexed meeting, then ranks meetings for each
    /// query and asserts the results aren't degenerate (different queries
    /// must be able to surface different meetings).
    #[test]
    #[ignore]
    fn backfill_and_search_real_db() {
        let db_path = std::env::var("NEEMO_TEST_DB")
            .expect("set NEEMO_TEST_DB to a copy of knowledge.db");
        let queries_raw = std::env::var("NEEMO_TEST_QUERIES")
            .expect("set NEEMO_TEST_QUERIES to |-separated test questions");
        let queries: Vec<&str> = queries_raw.split('|').collect();

        let dir = crate::data_dir();
        let embed_bin = crate::llama_embedding_bin_path(&dir);
        let embed_model = crate::embedding_model_path(&dir);
        assert!(embed_bin.exists() && embed_model.exists(), "embedding model not set up");

        let conn = database::open(Path::new(&db_path)).unwrap();

        // Backfill exactly like backfill_search_index does at startup.
        let ids = database::meeting_ids_without_chunks(&conn).unwrap();
        println!("meetings to index: {ids:?}");
        for id in &ids {
            let m = database::get_meeting(&conn, *id).unwrap();
            let chunks = embeddings::embed_document(&embed_bin, &embed_model, &m.cleaned_text)
                .unwrap_or_else(|e| panic!("embedding meeting {id} failed: {e}"));
            let blobs: Vec<(String, Vec<u8>)> = chunks
                .into_iter()
                .map(|(t, v)| {
                    assert_eq!(v.len(), 768, "unexpected embedding dimension");
                    (t, embeddings::serialize_embedding(&v))
                })
                .collect();
            assert!(!blobs.is_empty(), "meeting {id} produced no chunks");
            database::replace_meeting_chunks(&conn, *id, &blobs).unwrap();
            println!("indexed meeting {id} ({} chunks)", blobs.len());
        }
        assert!(
            database::meeting_ids_without_chunks(&conn).unwrap().is_empty(),
            "backfill left meetings un-indexed"
        );

        // Rank meetings per query with the exact scorer ask_knowledge_base uses.
        let all = database::get_all_chunks(&conn).unwrap();
        println!("total indexed chunks: {}", all.len());
        let mut top_meetings = std::collections::HashSet::new();
        for q in &queries {
            let qv = embeddings::embed(&embed_bin, &embed_model, q, "search_query: ").unwrap();
            let ranked = crate::rank_meetings_by_chunk(&qv, q, &all);
            println!("\nQ: {q}");
            for (mid, s, _ci) in ranked.iter().take(4) {
                let m = database::get_meeting(&conn, *mid).unwrap();
                println!("  {s:.3}  meeting {mid}: {}", m.label);
            }
            top_meetings.insert(ranked[0].0);

            // Optional: dump the LLM context ask_knowledge_base would build
            // for the FIRST query, so the answer step can be exercised
            // manually with llama-completion.
            if let Ok(dump) = std::env::var("NEEMO_TEST_DUMP_CONTEXT") {
                if q == &queries[0] {
                    let mut selected = Vec::new();
                    for (mid, _s, ci) in ranked.iter().take(crate::TOP_K) {
                        let m = database::get_meeting(&conn, *mid).unwrap();
                        let chunk = database::get_chunk_text(&conn, *mid, *ci).unwrap();
                        selected.push((m.label, m.created_at, chunk));
                    }
                    let system_prompt = crate::build_kb_prompt(q, &selected);
                    std::fs::write(&dump, system_prompt).unwrap();
                }
            }
        }
        assert!(
            queries.len() < 2 || top_meetings.len() >= 2,
            "degenerate search: every query ranked the same meeting first"
        );
    }
}

#[cfg(test)]
mod lexical_bonus_tests {
    use crate::{consonant_skeleton, lexical_bonus};

    #[test]
    fn skeleton_matches_name_spelling_variants() {
        assert_eq!(consonant_skeleton("brayden"), consonant_skeleton("braden"));
        assert_ne!(consonant_skeleton("brayden"), consonant_skeleton("brandon"));
    }

    #[test]
    fn bonus_for_exact_and_variant_name_matches() {
        let chunk = "Braden will send the updated spend plan to Lisa on Friday.";
        assert!(lexical_bonus("What were the followups for Brayden?", chunk) > 0.0);
        assert!(lexical_bonus("What did Braden commit to?", chunk) > 0.0);
    }

    #[test]
    fn no_bonus_from_common_words_or_unrelated_terms() {
        let chunk = "They were talking about what the meeting should cover.";
        assert_eq!(lexical_bonus("What were the followups for Brayden?", chunk), 0.0);
    }

    #[test]
    fn bonus_is_capped() {
        let chunk = "orbital guardian campaign catalog quarterly followups";
        let q = "orbital guardian campaign catalog quarterly followups status";
        assert!(lexical_bonus(q, chunk) <= 0.12 + f32::EPSILON);
    }

    #[test]
    fn highlight_marks_exact_and_variant_matches() {
        let out = crate::highlight_matches(
            "What were the followups for Brayden?",
            "And then, Braden, I was thinking we craft those notes.",
        );
        assert!(out.contains("**Braden**"), "got: {out}");
        assert!(!out.contains("**thinking**"));
    }

    #[test]
    fn highlight_preserves_text_and_handles_no_terms() {
        let text = "Nothing distinctive here.";
        assert_eq!(crate::highlight_matches("so it is?", text), text);
        let out = crate::highlight_matches("Brayden?", "Braden's update — done.");
        assert_eq!(out.replace("**", ""), "Braden's update — done.");
    }

    #[test]
    fn key_lines_extract_the_matching_sentence() {
        let text = "We opened with introductions. And then, Braden, I was thinking we \
                    craft those notes into an account plan type document. Next topic was budget.";
        let lines = crate::extract_key_lines("What were the followups for Brayden?", text);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("craft those notes"), "{lines:?}");
        assert!(!lines[0].contains("budget"));
    }

    #[test]
    fn key_lines_empty_without_matches_and_capped_on_many() {
        assert!(crate::extract_key_lines("Brayden?", "No names in this text at all.").is_empty());
        let many = "Braden did a thing. ".repeat(10);
        assert!(crate::extract_key_lines("Brayden?", &many).len() <= 3);
    }
}

#[cfg(test)]
mod export_tests {
    use crate::transcribe::TranscriptSegment;

    fn seg(text: &str, start_ms: i64, end_ms: i64) -> TranscriptSegment {
        TranscriptSegment { text: text.into(), start_ms, end_ms, tokens: Vec::new() }
    }

    #[test]
    fn srt_numbers_cues_and_uses_comma_millis() {
        let srt = crate::build_srt(&[
            seg(" Hello there.", 0, 1500),
            seg("", 1500, 1600), // empty segments are dropped, numbering stays dense
            seg(" Second line.", 61_020, 63_500),
        ]);
        let expected = "1\n00:00:00,000 --> 00:00:01,500\nHello there.\n\n\
                        2\n00:01:01,020 --> 00:01:03,500\nSecond line.\n";
        assert_eq!(srt, expected);
    }

    #[test]
    fn vtt_has_header_and_dot_millis() {
        let vtt = crate::build_vtt(&[seg(" Hi.", 500, 2000)]);
        assert!(vtt.starts_with("WEBVTT\n\n"), "{vtt}");
        assert!(vtt.contains("00:00:00.500 --> 00:00:02.000\nHi.\n"), "{vtt}");
    }

    #[test]
    fn degenerate_cue_times_are_repaired() {
        // end <= start (possible on coarse resumed segments) must still
        // produce a valid, non-zero-length cue.
        let srt = crate::build_srt(&[seg(" x", 1000, 1000)]);
        assert!(srt.contains("00:00:01,000 --> 00:00:01,001"), "{srt}");
    }

    #[test]
    fn markdown_includes_sections_only_when_present() {
        let mut meeting = crate::database::MeetingRecord {
            id: 1,
            label: "Standup".into(),
            created_at: "2026-07-19T10:00:00Z".into(),
            audio_path: None,
            raw_text: "raw".into(),
            cleaned_text: "The cleaned text.".into(),
            uncertain_count: 0,
            word_count: 3,
            confidence_pct: 98.0,
            summary: None,
            action_items: None,
        };
        let md = crate::build_markdown(&meeting, None);
        assert!(md.starts_with("# Standup\n"), "{md}");
        assert!(md.contains("## Transcript\n\nThe cleaned text."), "{md}");
        assert!(!md.contains("## Summary"), "{md}");
        assert!(!md.contains("## Timestamped"), "{md}");

        meeting.summary = Some("Short summary.".into());
        let md = crate::build_markdown(&meeting, Some(&[seg(" Hello.", 65_000, 66_000)]));
        assert!(md.contains("## Summary\n\nShort summary."), "{md}");
        assert!(md.contains("- **[1:05]** Hello."), "{md}");
    }
}
