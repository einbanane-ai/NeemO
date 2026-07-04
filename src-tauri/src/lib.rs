mod audio;
mod cleanup;
mod database;
mod diarize;
mod embeddings;
mod llm;
mod summarize;
mod sysinfo;
mod transcribe;

use database::GlossaryEntry;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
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
        let model = whisper_model_path(dir);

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

#[tauri::command]
fn get_audio_segment(
    audio_path: String,
    start_ms: i64,
    end_ms: i64,
    state: State<AppState>,
) -> Result<String, String> {
    let cache = state.audio_cache.lock().unwrap();
    let samples = if let Some((cached_path, cached_samples)) = cache.as_ref() {
        if *cached_path == audio_path {
            cached_samples.clone()
        } else {
            drop(cache);
            audio::decode_to_pcm(std::path::Path::new(&audio_path))
                .map_err(|e| e.to_string())?
        }
    } else {
        drop(cache);
        audio::decode_to_pcm(std::path::Path::new(&audio_path))
            .map_err(|e| e.to_string())?
    };

    audio::extract_segment_wav(&samples, start_ms, end_ms).map_err(|e| e.to_string())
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
        // save the meeting with embedding=NULL — it just won't be searchable.
        let embedding_blob = if embed_bin.exists() && embed_model.exists() {
            match embeddings::embed(&embed_bin, &embed_model, &req.cleaned_text, "search_document: ") {
                Ok(v) => Some(embeddings::serialize_embedding(&v)),
                Err(e) => {
                    eprintln!("save_meeting: embedding failed, saving without search support: {e}");
                    None
                }
            }
        } else {
            None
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
        let (summary, action_items) = if llama_bin.exists() && llama_model.exists() {
            app.emit("save-progress", ProgressEvent {
                stage: "summarizing".into(),
                percent: 50,
                message: "Generating summary…".into(),
            }).ok();
            match summarize::run(&req.cleaned_text, &llama_bin, &llama_model, state.llama_pid.clone()) {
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
            confidence_pct, embedding_blob.as_deref(),
            summary.as_deref(), action_items.as_deref(),
        ).map_err(|e| e.to_string())?;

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

#[tauri::command]
fn export_meeting_txt(id: i64, state: State<AppState>) -> Result<String, String> {
    let db = state.db.lock().unwrap();
    let meeting = database::get_meeting(&db, id).map_err(|e| e.to_string())?;
    drop(db);

    let home = std::env::var("HOME").map_err(|_| "HOME not set".to_string())?;
    let dir = PathBuf::from(home).join("Desktop").join("NeemO Transcripts");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;

    let safe_label = sanitize_filename(&meeting.label);
    let date_part = meeting.created_at.split('T').next().unwrap_or(&meeting.created_at);

    let mut path = dir.join(format!("{safe_label} - {date_part}.txt"));
    let mut n = 2;
    while path.exists() {
        path = dir.join(format!("{safe_label} - {date_part} ({n}).txt"));
        n += 1;
    }

    std::fs::write(&path, &meeting.cleaned_text).map_err(|e| e.to_string())?;
    Ok(path.display().to_string())
}

// ── Knowledge-base Q&A (semantic search + LLM answer) ─────────────────────────

#[derive(Deserialize)]
struct AskRequest {
    question: String,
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
const MAX_CONTEXT_CHARS_PER_MEETING: usize = 3000;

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

        let all: Vec<(i64, Vec<u8>)> = {
            let db = state.db.lock().unwrap();
            database::get_all_embeddings(&db).map_err(|e| e.to_string())?
        };

        if all.is_empty() {
            let resp = AskResponse {
                answer: "You don't have any saved meetings yet. Save a transcript, then ask again.".into(),
                citations: vec![],
            };
            save_history(&resp);
            return Ok(resp);
        }

        let query_vec = embeddings::embed(&embed_bin, &embed_model, &req.question, "search_query: ")
            .map_err(|e| e.to_string())?;

        let mut scored: Vec<(i64, f32)> = all
            .iter()
            .map(|(id, blob)| {
                let v = embeddings::deserialize_embedding(blob);
                (*id, embeddings::cosine_similarity(&query_vec, &v))
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(TOP_K);
        scored.retain(|(_, score)| *score >= MIN_SIMILARITY);

        if scored.is_empty() {
            let resp = AskResponse {
                answer: "None of your saved meetings seem related to that question.".into(),
                citations: vec![],
            };
            save_history(&resp);
            return Ok(resp);
        }

        let db = state.db.lock().unwrap();
        let mut context_parts = Vec::new();
        let mut citations = Vec::new();
        for (id, score) in &scored {
            let meeting = database::get_meeting(&db, *id).map_err(|e| e.to_string())?;
            let excerpt = truncate_chars(&meeting.cleaned_text, MAX_CONTEXT_CHARS_PER_MEETING);
            context_parts.push(format!(
                "[Meeting: \"{}\" — {}]\n{}",
                meeting.label, meeting.created_at, excerpt
            ));
            citations.push(MeetingCitation { id: *id, label: meeting.label, similarity: *score });
        }
        drop(db);

        let system_prompt = format!(
            "You are a helpful assistant answering questions about the user's saved meeting \
             transcripts. Only use the meeting excerpts below as context. If they don't contain \
             the answer, say so clearly — do not make anything up. When you reference a meeting, \
             refer to it by its exact label in quotes.\n\n{}",
            context_parts.join("\n\n---\n\n")
        );

        let llama_pid_store = state.llama_pid.clone();
        let app_for_tok = app.clone();
        let answer = llm::complete(
            &llama_bin, &llama_model, &system_prompt, &req.question,
            llama_pid_store,
            move |chunk| { app_for_tok.emit("kb-token", chunk).ok(); },
        ).map_err(|e| e.to_string())?;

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
            get_glossary,
            add_glossary_entry,
            update_glossary_entry,
            delete_glossary_entry,
            save_meeting,
            list_meetings,
            get_meeting,
            rename_meeting,
            delete_meeting,
            export_meeting_txt,
            ask_knowledge_base,
            list_ask_history,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
