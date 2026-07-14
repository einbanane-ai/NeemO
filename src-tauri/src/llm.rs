use anyhow::{anyhow, Result};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

// If llama.cpp's Metal backend can't allocate GPU memory (common on machines
// running a large whisper model alongside this), it fails each command buffer
// and llama.cpp just retries — spinning at 100% CPU forever instead of
// erroring out. Watch stderr for that signature and kill+retry on CPU once
// it's clearly stuck rather than a one-off blip.
const OOM_RETRY_THRESHOLD: usize = 5;

// Loading the ~4.5GB LLM model needs this much headroom regardless of which
// backend it lands on (unified memory) — checked up front so we skip the
// GPU attempt (which needs additional Metal compute-buffer memory on top of
// the model itself) when there isn't room for it to realistically succeed.
// Memory pressure from something else on the system can develop mid-run, not
// just at the start — a brief pause-and-retry on GPU recovers that common
// transient case without abandoning GPU for the whole call.
const GPU_RETRY_ATTEMPTS: usize = 2;
const GPU_RETRY_DELAY_MS: u64 = 2000;

#[derive(Clone, Copy)]
pub struct CompletionOptions {
    pub context_size: usize,
    pub max_tokens: usize,
}

impl Default for CompletionOptions {
    fn default() -> Self {
        Self { context_size: 8192, max_tokens: 4096 }
    }
}

enum RunOutcome {
    Completed(String),
    // Covers both the explicit Metal-OOM signature *and* any other silent
    // crash (wrong dylib path, generic allocation failure, etc.) — any
    // failure on the GPU attempt is worth one CPU retry rather than only
    // the narrow cases we can specifically recognize.
    Failed(String),
}

fn spawn_llama_completion(
    llama_bin: &Path,
    model_path: &Path,
    system_prompt: &str,
    user_prompt: &str,
    ngl: &str,
    options: CompletionOptions,
) -> Result<std::process::Child> {
    let max_tokens = options.max_tokens.to_string();
    let context_size = options.context_size.to_string();
    Command::new(llama_bin)
        .args([
            "-m",
            model_path.to_str().ok_or_else(|| anyhow!("Invalid model path"))?,
            "-sys",
            system_prompt,
            "-p",
            user_prompt,
            "-n",
            &max_tokens,
            "--temp",
            "0.1",
            "--top-p",
            "0.9",
            "--repeat-penalty",
            "1.1",
            // 8192 was tight enough that an ordinary multi-thousand-word
            // meeting transcript (plus the uncertain-word/glossary sections
            // added to the system prompt) could exceed it before generation
            // even started, aborting instantly with "prompt is too long".
            // Doubled for headroom; still one-shot, so pathologically long
            // recordings can still exceed this and should eventually be
            // chunked rather than sent in a single completion call.
            "-c",
            &context_size,
            "-ngl",
            ngl,
        ])
        // Keep stdin closed: llama-completion's conversation loop then hits a
        // clean "EOF by user" and exits after the one reply, instead of
        // blocking (or, in llama-cli's case, busy-looping) waiting for a
        // follow-up chat turn that will never come.
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| anyhow!("Failed to spawn llama-completion: {e}"))
}

fn run_once(
    llama_bin: &Path,
    model_path: &Path,
    system_prompt: &str,
    user_prompt: &str,
    ngl: &str,
    options: CompletionOptions,
    pid_store: &Arc<Mutex<Option<u32>>>,
    on_token: &impl Fn(&str),
    on_phase: &impl Fn(&str),
) -> Result<RunOutcome> {
    on_phase("loading");
    let mut child = spawn_llama_completion(llama_bin, model_path, system_prompt, user_prompt, ngl, options)?;
    let pid = child.id();
    *pid_store.lock().unwrap() = Some(pid);

    let stderr = child.stderr.take().unwrap();
    let oom_hit = Arc::new(AtomicBool::new(false));
    let oom_hit_watcher = oom_hit.clone();
    // Kept so a silent/empty-output failure can report *why* (e.g. llama.cpp's
    // own "prompt is too long (N tokens, max M)") instead of just the exit
    // status, which was all we used to surface.
    let last_stderr_line: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let last_stderr_line_writer = last_stderr_line.clone();
    let stderr_thread = std::thread::spawn(move || {
        let reader = BufReader::new(stderr);
        let mut oom_count = 0usize;
        for line in reader.lines().map_while(|l| l.ok()) {
            if !line.trim().is_empty() {
                *last_stderr_line_writer.lock().unwrap() = line.clone();
            }
            if line.contains("kIOGPUCommandBufferCallbackErrorOutOfMemory")
                || line.contains("Insufficient Memory")
            {
                oom_count += 1;
                if oom_count >= OOM_RETRY_THRESHOLD {
                    oom_hit_watcher.store(true, Ordering::Relaxed);
                    unsafe {
                        libc::kill(pid as i32, libc::SIGKILL);
                    }
                    break;
                }
            }
        }
    });

    // llama-completion echoes the full system/user prompt back before its
    // actual reply (see the strip_prefix below) — stream only the reply
    // portion to on_token, otherwise the live preview shows the raw prompt
    // text instead of LLM output while the echo is still being read.
    let echo_prefix = format!("system\n{system_prompt}\nuser\n{user_prompt}\nassistant\n");

    let mut stdout = child.stdout.take().unwrap();
    let mut full_output = String::new();
    let mut buf = [0u8; 64];
    let mut processing_reported = false;
    let mut generating_reported = false;

    loop {
        match stdout.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if !processing_reported {
                    on_phase("processing");
                    processing_reported = true;
                }
                let chunk = String::from_utf8_lossy(&buf[..n]).to_string();
                let prev_len = full_output.len();
                full_output.push_str(&chunk);
                if full_output.len() > echo_prefix.len() {
                    if !generating_reported {
                        on_phase("generating");
                        generating_reported = true;
                    }
                    let reply_start = prev_len.max(echo_prefix.len());
                    on_token(&full_output[reply_start..]);
                }
            }
        }
    }

    *pid_store.lock().unwrap() = None;
    let exit_status = child.wait().ok();
    stderr_thread.join().ok();

    if oom_hit.load(Ordering::Relaxed) {
        return Ok(RunOutcome::Failed("GPU out-of-memory signature detected".to_string()));
    }

    // If the subprocess died before writing anything (e.g. a dyld load
    // failure, a generic allocation failure, or any other crash at exec
    // time), don't silently succeed with an empty string — that's how a
    // real subprocess failure last masqueraded as an empty "cleaned
    // transcript" with no visible error. Treat it as retriable rather than
    // a hard failure: we can't enumerate every possible crash signature,
    // but any silent crash on the GPU attempt is worth one CPU retry.
    if full_output.is_empty() {
        let status_desc = match exit_status {
            Some(s) if s.success() => "exited successfully but produced no output".to_string(),
            Some(s) => format!("exited with {s}"),
            None => "could not be waited on".to_string(),
        };
        let reason = last_stderr_line.lock().unwrap().clone();
        let status_desc = if reason.is_empty() {
            status_desc
        } else {
            format!("{status_desc}: {reason}")
        };
        return Ok(RunOutcome::Failed(status_desc));
    }

    // llama-completion echoes the conversation transcript to stdout before
    // the generated reply, then prints an "EOF by user" marker once stdin
    // (which we keep closed) is exhausted. Strip both to get just the reply.
    let echo_prefix = format!("system\n{system_prompt}\nuser\n{user_prompt}\nassistant\n");
    let body = full_output
        .strip_prefix(&echo_prefix)
        .unwrap_or(&full_output);
    let cleaned = match body.find("\n> EOF by user") {
        Some(idx) => &body[..idx],
        None => body,
    };

    Ok(RunOutcome::Completed(cleaned.trim().to_string()))
}

/// Generic one-shot llama-completion call with GPU-OOM-fallback-to-CPU retry.
/// Any feature needing an LLM call (transcript cleanup, knowledge-base Q&A,
/// future features) goes through this — callers only supply prompts.
pub fn complete(
    llama_bin: &Path,
    model_path: &Path,
    system_prompt: &str,
    user_prompt: &str,
    pid_store: Arc<Mutex<Option<u32>>>,
    options: CompletionOptions,
    on_token: impl Fn(&str),
    on_phase: impl Fn(&str),
) -> Result<String> {
    // Qwen2.5-7B has 28 transformer layers. Offload as many as current
    // reclaimable memory comfortably permits instead of the old 99-or-0
    // switch, which unnecessarily made medium-memory runs entirely CPU-bound.
    let available_mb = crate::sysinfo::available_memory_mb().unwrap_or(0);
    let gpu_layers = match available_mb {
        mb if mb >= 8_000 => 99,
        mb if mb >= 6_500 => 22,
        mb if mb >= 5_000 => 14,
        mb if mb >= 3_500 => 6,
        _ => 0,
    };
    if gpu_layers == 0 {
        eprintln!("Low free memory detected, skipping GPU attempt for llama-completion, going straight to CPU…");
        return match run_once(llama_bin, model_path, system_prompt, user_prompt, "0", options, &pid_store, &on_token, &on_phase)? {
            RunOutcome::Completed(text) => Ok(text),
            RunOutcome::Failed(reason) => Err(anyhow!(
                "needs-restart: llama-completion failed on CPU ({reason}). This usually clears up after restarting NeemO."
            )),
        };
    }

    let mut last_gpu_reason = String::new();
    let gpu_layers = gpu_layers.to_string();
    for attempt in 1..=GPU_RETRY_ATTEMPTS {
        match run_once(llama_bin, model_path, system_prompt, user_prompt, &gpu_layers, options, &pid_store, &on_token, &on_phase)? {
            RunOutcome::Completed(text) => return Ok(text),
            RunOutcome::Failed(reason) => {
                eprintln!("llama-completion GPU attempt failed (attempt {attempt}/{GPU_RETRY_ATTEMPTS}): {reason}");
                last_gpu_reason = reason;
                if attempt < GPU_RETRY_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(GPU_RETRY_DELAY_MS));
                }
            }
        }
    }

    eprintln!("llama-completion GPU attempt failed after {GPU_RETRY_ATTEMPTS} attempts, falling back to CPU…");
    match run_once(llama_bin, model_path, system_prompt, user_prompt, "0", options, &pid_store, &on_token, &on_phase)? {
        RunOutcome::Completed(text) => Ok(text),
        RunOutcome::Failed(reason2) => Err(anyhow!(
            "needs-restart: llama-completion failed on both GPU ({last_gpu_reason}) and CPU ({reason2}). This usually clears up after restarting NeemO."
        )),
    }
}
