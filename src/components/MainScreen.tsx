import { useState, useEffect, useCallback, useRef } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import TranscriptView from "./TranscriptView";
import ProgressBar from "./ProgressBar";
import GlossaryPanel from "./GlossaryPanel";
import PastConversationsPanel from "./PastConversationsPanel";
import SpeakerNamingModal from "./SpeakerNamingModal";
import type { TranscriptionResult, DiarizationResponse, DiarizedSegment } from "../types";

type Stage = "idle" | "transcribing" | "reviewing" | "cleaning" | "done" | "error";
type CheckpointInfo = { stage: string; percent_done: number };
type UnfinishedItem = { audio_path: string; stage: string; percent_done: number };

const LAST_AUDIO_PATH_KEY = "neemo-last-audio-path";
const DISMISSED_AUDIO_PATH_KEY = "neemo-dismissed-audio-path";

export default function MainScreen() {
  const [stage, setStage] = useState<Stage>("idle");
  const [audioPath, setAudioPath] = useState<string | null>(null);
  const [result, setResult] = useState<TranscriptionResult | null>(null);
  const [cleaned, setCleaned] = useState<string>("");
  const [error, setError] = useState<string>("");
  // Independent toggles — conversations dock on the left, glossary on the
  // right, and both can be open at once.
  const [showConversations, setShowConversations] = useState(false);
  const [showGlossary, setShowGlossary] = useState(false);
  const [confirmingClear, setConfirmingClear] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [showSaveModal, setShowSaveModal] = useState(false);
  const [saveLabel, setSaveLabel] = useState("");
  const [saveError, setSaveError] = useState("");
  const [saving, setSaving] = useState(false);
  const [savingStage, setSavingStage] = useState("");
  const [recording, setRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [diarizationReady, setDiarizationReady] = useState(false);
  const [diarizing, setDiarizing] = useState(false);
  const [diarizeResult, setDiarizeResult] = useState<DiarizationResponse | null>(null);
  const [showNaming, setShowNaming] = useState(false);
  const [diarizeNotice, setDiarizeNotice] = useState("");
  const [checkpointInfo, setCheckpointInfo] = useState<CheckpointInfo | null>(null);
  const [liveText, setLiveText] = useState("");
  const [stopping, setStopping] = useState(false);
  // A ref, not state: the catch blocks below need to read this
  // synchronously the instant the abort lands, before any re-render.
  const stoppedRef = useRef(false);
  const leftPanelRef = useRef<HTMLDivElement>(null);
  const [showScrollHint, setShowScrollHint] = useState(false);
  const [unfinished, setUnfinished] = useState<UnfinishedItem[]>([]);
  const [autoSaving, setAutoSaving] = useState(false);
  // Batch queue: files waiting their turn. batchTotal > 0 means batch mode
  // — the pipeline runs unattended (raw transcripts auto-confirm into
  // cleanup, finished files are saved) until every file, including the
  // last (whose queue is already empty), is done. All three are state, not
  // refs: the state machine below re-evaluates on every change, and a ref
  // flipping wouldn't wake it (that exact stall happened with a ref guard).
  const [queue, setQueue] = useState<string[]>([]);
  const [batchTotal, setBatchTotal] = useState(0);
  const [advancing, setAdvancing] = useState(false);
  // Mirrors for the mount-once drop handler's closure.
  const batchTotalRef = useRef(0);
  useEffect(() => {
    batchTotalRef.current = batchTotal;
  }, [batchTotal]);

  // Live snapshot for prepareForNewWork, which runs inside drop/click
  // handlers whose closures may hold stale state.
  const workRef = useRef({ stage, result, cleaned, audioPath });
  useEffect(() => {
    workRef.current = { stage, result, cleaned, audioPath };
  });
  // The in-flight transcription/cleanup promise, so switching away can wait
  // for an aborted run to unwind — the backend abort flag is global, and
  // starting a new run immediately would reset it before the old run saw it.
  const inFlightRef = useRef<Promise<unknown> | null>(null);

  // The transcript panel can grow well past the viewport with no visible
  // cue that it scrolls (macOS hides the scrollbar until you touch it) — a
  // floating jump-to-bottom button makes that discoverable. Polled on an
  // interval rather than relying solely on ResizeObserver, since observing
  // `el` itself doesn't fire when only its *children* grow while `el`'s own
  // box size is held fixed by the layout.
  useEffect(() => {
    const el = leftPanelRef.current;
    if (!el) return;
    const check = () => {
      const atBottom = el.scrollHeight - el.clientHeight - el.scrollTop < 8;
      setShowScrollHint(el.scrollHeight > el.clientHeight && !atBottom);
    };
    check();
    el.addEventListener("scroll", check);
    const ro = new ResizeObserver(check);
    ro.observe(el);
    const iv = setInterval(check, 500);
    return () => {
      el.removeEventListener("scroll", check);
      ro.disconnect();
      clearInterval(iv);
    };
  }, []);

  const scrollToBottom = () => {
    leftPanelRef.current?.scrollTo({ top: leftPanelRef.current.scrollHeight, behavior: "smooth" });
  };

  useEffect(() => {
    if (!recording) return;
    const id = setInterval(() => setRecordSeconds((s) => s + 1), 1000);
    return () => clearInterval(id);
  }, [recording]);

  useEffect(() => {
    invoke<{
      sherpa_binary: boolean;
      diarization_segmentation_model: boolean;
      diarization_embedding_model: boolean;
    }>("check_setup").then((status) => {
      setDiarizationReady(
        status.sherpa_binary && status.diarization_segmentation_model && status.diarization_embedding_model
      );
    });
  }, []);

  // An interrupted transcription survives an app restart via a DB-backed
  // checkpoint, but nothing pointed the user back at it until now — check
  // the last in-flight file (remembered in localStorage) for one on mount.
  useEffect(() => {
    const restoreRecording = async () => {
      const rememberedPath = localStorage.getItem(LAST_AUDIO_PATH_KEY);
      const latestUnsavedPath = await invoke<string | null>("get_latest_unsaved_recording").catch(() => null);
      const savedPath = latestUnsavedPath ?? rememberedPath;
      if (!savedPath || savedPath === localStorage.getItem(DISMISSED_AUDIO_PATH_KEY)) return;
      // Dismissals persist in the DB, not just localStorage — the webview
      // origin (and so localStorage) differs between dev and packaged
      // builds, which made dismissed prompts come back from the dead.
      const dismissed = await invoke<boolean>("is_recording_dismissed", { audioPath: savedPath }).catch(() => false);
      if (dismissed) return;

      // Keep the recording recoverable even when the previous attempt failed
      // before Whisper created its first checkpoint. Disk discovery above is
      // the fallback when the webview's local storage did not survive.
      localStorage.setItem(LAST_AUDIO_PATH_KEY, savedPath);
      setAudioPath(savedPath);
      const info = await invoke<CheckpointInfo | null>("get_checkpoint_info", { audioPath: savedPath });
      if (info) setCheckpointInfo(info);
    };
    restoreRecording();
  }, []);

  useEffect(() => {
    if (!saving) return;
    let unlisten: (() => void) | undefined;
    listen<{ stage: string; percent: number; message: string }>("save-progress", (e) => {
      setSavingStage(e.payload.message);
    }).then((fn) => { unlisten = fn; });
    return () => unlisten?.();
  }, [saving]);

  // Whisper streams each segment as it's transcribed — show it landing live
  // instead of a blank screen until the whole file finishes.
  useEffect(() => {
    if (stage !== "transcribing") return;
    let unlisten: (() => void) | undefined;
    listen<{ text: string; start_ms: number; end_ms: number }>("transcript-live-segment", (e) => {
      setLiveText((prev) => (prev ? `${prev} ${e.payload.text}` : e.payload.text));
    }).then((fn) => { unlisten = fn; });
    return () => unlisten?.();
  }, [stage]);

  // Tauri native file-drop (gives us real file paths)
  useEffect(() => {
    let unlisten: (() => void) | undefined;
    getCurrentWebview()
      .onDragDropEvent((event) => {
        if (event.payload.type === "enter") {
          setDragOver(true);
        } else if (event.payload.type === "leave") {
          setDragOver(false);
        } else if (event.payload.type === "drop") {
          setDragOver(false);
          // Dropping mid-run is allowed: switchToFile stops the current run
          // (keeping its checkpoint) and auto-saves an unsaved transcript
          // before starting the new file — never two concurrent runs, whose
          // interleaved state updates used to bleed into each other.
          if (canDropRef.current) {
            const paths = (event.payload as { type: "drop"; paths: string[] }).paths;
            if (paths && paths.length > 0) enqueueFiles(paths);
          }
        }
      })
      .then((fn) => { unlisten = fn; });
    return () => unlisten?.();
  }, []);

  const handlePickFile = async () => {
    try {
      // Multi-select: picking several files starts a batch.
      const paths = await invoke<string[]>("pick_audio_files");
      enqueueFiles(paths);
    } catch (e) {
      setError(String(e));
      setStage("error");
    }
  };

  const processAudioInner = useCallback(async (path: string) => {
    setAudioPath(path);
    setError("");
    setCleaned("");
    setResult(null);
    setCheckpointInfo(null);
    setLiveText("");
    // Mark the run busy before the first await: the previous stage (e.g.
    // "done" while batch-switching files) must never be observable during
    // the checkpoint fetch, or the batch state machine mistakes the gap
    // for a finished file.
    setStage("transcribing");
    localStorage.setItem(LAST_AUDIO_PATH_KEY, path);
    localStorage.removeItem(DISMISSED_AUDIO_PATH_KEY);

    try {
      // If a previous attempt on this exact file got through Whisper but
      // then crashed during LLM cleanup, the raw transcript was checkpointed
      // server-side — pick up from there instead of re-running Whisper.
      const checkpoint = await invoke<TranscriptionResult | null>("get_checkpoint", {
        audioPath: path,
      });

      let transcriptResult: TranscriptionResult;
      if (checkpoint) {
        transcriptResult = checkpoint;
      } else {
        setStage("transcribing");
        const res = await invoke<{ result: TranscriptionResult }>("transcribe", {
          audioPath: path,
        });
        transcriptResult = res.result;
      }

      // Hand the raw transcript to the user for a look before spending time
      // on LLM cleanup — catches Whisper mistakes while they're still cheap
      // to fix (a word swap) instead of after cleanup has already run with
      // the bad word baked in.
      setResult(transcriptResult);
      setLiveText("");
      setStage("reviewing");
    } catch (e) {
      setStopping(false);
      if (stoppedRef.current) {
        // A deliberate Stop click, not a crash — whatever chunks finished
        // before it were still checkpointed, so there's nothing to show
        // right now, but a resume prompt should be waiting on next drop.
        stoppedRef.current = false;
        setStage("idle");
        invoke<CheckpointInfo | null>("get_checkpoint_info", { audioPath: path }).then(setCheckpointInfo);
        return;
      }
      setError(String(e));
      setStage("error");
      invoke<CheckpointInfo | null>("get_checkpoint_info", { audioPath: path }).then(setCheckpointInfo);
    }
  }, []);

  // Records the run in inFlightRef so a switch-away can await its unwinding.
  const processAudio = useCallback(
    (path: string) => {
      const run = processAudioInner(path);
      inFlightRef.current = run;
      return run;
    },
    [processAudioInner]
  );

  const runCleanupInner = useCallback(async () => {
    if (!result || !audioPath) return;
    setStage("cleaning");
    const uncertainWords = [
      ...new Set(
        result.segments
          .flatMap((s) => s.tokens)
          .filter((t) => t.uncertain)
          .map((t) => t.text.trim())
          .filter(Boolean)
      ),
    ];

    try {
      const cleanedText = await invoke<string>("cleanup_text", {
        req: {
          audio_path: audioPath,
          raw_text: result.raw_text,
          uncertain_words: uncertainWords,
          segments: result.segments,
          uncertain_count: result.uncertain_count,
          omitted_ranges: result.omitted_ranges,
        },
      });
      setCleaned(cleanedText);
      setStage("done");
      localStorage.removeItem(LAST_AUDIO_PATH_KEY);
    } catch (e) {
      setStopping(false);
      if (stoppedRef.current) {
        // Deliberate Stop, not a crash — the raw transcript is still good,
        // just go back to review instead of treating it as an error.
        stoppedRef.current = false;
        setStage("reviewing");
        return;
      }
      setError(String(e));
      setStage("error");
      invoke<CheckpointInfo | null>("get_checkpoint_info", { audioPath }).then(setCheckpointInfo);
    }
  }, [result, audioPath]);

  const runCleanup = useCallback(() => {
    const run = runCleanupInner();
    inFlightRef.current = run;
    return run;
  }, [runCleanupInner]);

  const stopTranscription = async () => {
    // Stop is user intervention — the batch shouldn't march on past it.
    setQueue([]);
    setBatchTotal(0);
    stoppedRef.current = true;
    setStopping(true);
    try {
      await invoke("abort_transcription");
    } catch {
      // best-effort — the in-flight command's own catch block handles the
      // actual stage transition once it unwinds
    }
  };

  const refreshUnfinished = useCallback(() => {
    invoke<UnfinishedItem[]>("list_unfinished_transcriptions")
      .then(setUnfinished)
      .catch(() => {});
  }, []);
  useEffect(() => {
    refreshUnfinished();
  }, [refreshUnfinished, stage, audioPath, checkpointInfo]);

  const notify = (title: string, body: string) =>
    invoke("notify_user", { title, body }).catch(() => {});

  // The user can start a new transcription at any stage without losing the
  // current one: a running whisper/cleanup pass is stopped (its chunk
  // checkpoint stays in the DB and shows under "Unfinished transcriptions"),
  // and a finished-but-unsaved transcript is auto-saved as a meeting first.
  // `fullSave` keeps the LLM summary in that save — used by the batch queue,
  // where nobody is waiting on the switch.
  const prepareForNewWork = async (opts?: { fullSave?: boolean }) => {
    const busy =
      workRef.current.stage === "transcribing" || workRef.current.stage === "cleaning";
    if (busy) {
      stoppedRef.current = true;
      setStopping(true);
      try {
        await invoke("abort_transcription");
      } catch {
        // best-effort
      }
      // Wait for the aborted run to unwind — it writes its final checkpoint
      // (or falls back to "reviewing") on the way out, and the backend abort
      // flag must not be reset by the next run before then.
      try {
        await inFlightRef.current;
      } catch {
        // the run's own catch block already handled the stage transition
      }
      setStopping(false);
    }
    // A stale true here would make the next run's real failure look like a
    // deliberate Stop and silently swallow its error.
    stoppedRef.current = false;

    const { result: cur, cleaned: curCleaned, audioPath: curPath, stage: curStage } =
      workRef.current;
    if (!cur) return;
    setAutoSaving(true);
    try {
      const totalWords = cur.segments.flatMap((s) => s.tokens).length;
      await invoke("save_meeting", {
        req: {
          label: `${new Date().toLocaleString([], { dateStyle: "medium", timeStyle: "short" })} (auto-saved)`,
          created_at: new Date().toISOString(),
          audio_path: curPath,
          raw_text: cur.raw_text,
          // Mid-cleanup output is a half-finished stream — only keep cleaned
          // text that actually completed.
          cleaned_text: (curStage === "done" && curCleaned) || cur.raw_text,
          uncertain_count: cur.uncertain_count,
          word_count: totalWords,
          skip_summary: !opts?.fullSave,
          segments: cur.segments,
        },
      });
      if (curPath) {
        // The transcript now lives as a meeting — drop the checkpoint so the
        // file doesn't also resurface as "unfinished".
        await invoke("dismiss_recording", { audioPath: curPath }).catch(() => {});
      }
    } finally {
      setAutoSaving(false);
    }
  };

  const switchToFile = async (path: string, opts?: { fullSave?: boolean }) => {
    try {
      await prepareForNewWork(opts);
    } catch (e) {
      // Auto-save failed — keep the current transcript on screen rather
      // than losing it to the switch.
      setError(`Couldn't auto-save the current transcript: ${e}`);
      setStage("error");
      return;
    }
    processAudio(path);
  };

  const dismissUnfinished = async (path: string) => {
    await invoke("dismiss_recording", { audioPath: path }).catch(() => {});
    refreshUnfinished();
  };

  // Entry point for dropped/picked files. One file behaves as before; more
  // than one starts (or extends) a batch.
  const enqueueFiles = (paths: string[]) => {
    if (paths.length === 0) return;
    if (batchTotalRef.current > 0) {
      // A batch is already running — extend it instead of interrupting the
      // file currently being processed.
      setBatchTotal((t) => t + paths.length);
      setQueue((q) => [...q, ...paths]);
      return;
    }
    if (paths.length > 1) {
      setBatchTotal(paths.length);
      setQueue(paths.slice(1));
    }
    switchToFile(paths[0]);
  };

  // Batch state machine. In batch mode every stage transition is handled
  // unattended: a raw transcript is confirmed straight into cleanup, a
  // finished (or failed) file is saved, and the next file starts — until
  // the last file (whose queue is already empty) is saved too.
  useEffect(() => {
    if (batchTotal === 0 || advancing) return;
    if (stage === "reviewing") {
      setAdvancing(true);
      runCleanup().finally(() => setAdvancing(false));
    } else if (stage === "done" || stage === "error") {
      setAdvancing(true);
      if (queue.length > 0) {
        const [next, ...rest] = queue;
        setQueue(rest);
        // Full save: nobody is waiting mid-batch, so keep the LLM summary.
        switchToFile(next, { fullSave: true }).finally(() => setAdvancing(false));
      } else {
        // Last file of the batch — save it like its siblings, then report.
        prepareForNewWork({ fullSave: true })
          .then(() =>
            notify(
              "NeemO",
              `Batch complete — ${batchTotal} file${batchTotal === 1 ? "" : "s"} transcribed and saved.`
            )
          )
          .catch(() =>
            notify(
              "NeemO",
              "Batch finished, but the last transcript couldn't be auto-saved — it's still on screen."
            )
          )
          .finally(() => {
            setBatchTotal(0);
            setAdvancing(false);
          });
      }
    }
  }, [stage, queue, batchTotal, advancing, runCleanup]);

  // A lone (non-batch) transcription finishing while the window is in the
  // background otherwise completes silently.
  useEffect(() => {
    if (stage === "reviewing" && batchTotalRef.current === 0 && !document.hasFocus()) {
      notify("NeemO", "Transcript ready for review.");
    }
  }, [stage]);

  const isProcessing = stage === "transcribing" || stage === "cleaning";
  // Drops are allowed even mid-run now — switchToFile stops the current run
  // safely first. Only an active mic recording still blocks them.
  const canDrop = !recording;
  // The native drop listener is registered once on mount, so it can't close
  // over the current `canDrop` value directly — a ref keeps it current.
  const canDropRef = useRef(canDrop);
  useEffect(() => {
    canDropRef.current = canDrop;
  }, [canDrop]);

  const startRecording = async () => {
    try {
      await prepareForNewWork();
    } catch (e) {
      setError(`Couldn't auto-save the current transcript: ${e}`);
      setStage("error");
      return;
    }
    // Whatever was on screen is stopped/saved now — start the recording UI
    // from a clean slate.
    setResult(null);
    setCleaned("");
    setCheckpointInfo(null);
    setStage("idle");
    try {
      await invoke("plugin:mic-recorder|start_recording");
      setError("");
      setRecording(true);
      setRecordSeconds(0);
    } catch (e) {
      setError(String(e));
      setStage("error");
    }
  };

  const stopRecording = async (keep: boolean) => {
    try {
      const tempPath = await invoke<string>("plugin:mic-recorder|stop_recording");
      setRecording(false);
      if (keep) {
        const path = await invoke<string>("import_recording", { tempPath });
        processAudio(path);
      } else {
        await invoke("discard_recording", { tempPath });
      }
    } catch (e) {
      setRecording(false);
      setError(String(e));
      setStage("error");
    }
  };

  const formatElapsed = (s: number) =>
    `${Math.floor(s / 60)}:${(s % 60).toString().padStart(2, "0")}`;

  const copyToClipboard = () => navigator.clipboard.writeText(cleaned);

  const doSave = async () => {
    if (!result || saving) return;
    const totalWords = result.segments.flatMap((s) => s.tokens).length;
    setSaving(true);
    setSavingStage("Saving…");
    try {
      await invoke("save_meeting", {
        req: {
          label: saveLabel.trim() || "Untitled meeting",
          created_at: new Date().toISOString(),
          audio_path: audioPath,
          raw_text: result.raw_text,
          // Cleanup may never have succeeded (e.g. the LLM step errored
          // out) — fall back to the raw transcript so a save is never just
          // an empty string.
          cleaned_text: cleaned || result.raw_text,
          uncertain_count: result.uncertain_count,
          word_count: totalWords,
          // Timestamps travel with the meeting so SRT/VTT export works.
          segments: result.segments,
        },
      });
      setShowSaveModal(false);
    } catch (e) {
      setSaveError(String(e));
    } finally {
      setSaving(false);
    }
  };

  const discardCheckpoint = async () => {
    if (!audioPath) return;
    try {
      // dismiss_recording also drops the checkpoint, and keeps this file
      // from resurfacing via disk discovery on the next launch.
      await invoke("dismiss_recording", { audioPath });
    } finally {
      setCheckpointInfo(null);
      setAudioPath(null);
      localStorage.removeItem(LAST_AUDIO_PATH_KEY);
    }
  };

  // "Clear" is a two-click affair (arm, then confirm) since it wipes an
  // unsaved transcript — a native confirm() dialog isn't reliable in the
  // webview, so the button itself becomes the confirmation.
  useEffect(() => {
    if (!confirmingClear) return;
    const t = setTimeout(() => setConfirmingClear(false), 3000);
    return () => clearTimeout(t);
  }, [confirmingClear]);

  // Resets the workspace after a finished transcript: clears the cleaned
  // output and raw transcript from the screen, drops the backend checkpoint,
  // and marks the recording dismissed so it doesn't resurface as an
  // "unfinished recording" banner on next launch.
  const clearScreen = async () => {
    setConfirmingClear(false);
    if (audioPath) {
      try {
        // Drops the checkpoint and persists the dismissal, so the cleared
        // transcript doesn't resurface as "unfinished" on next launch.
        await invoke("dismiss_recording", { audioPath });
      } catch {
        // best-effort — still reset the local view
      }
      localStorage.setItem(DISMISSED_AUDIO_PATH_KEY, audioPath);
    }
    localStorage.removeItem(LAST_AUDIO_PATH_KEY);
    setCleaned("");
    setResult(null);
    setAudioPath(null);
    setCheckpointInfo(null);
    setDiarizeNotice("");
    setError("");
    setStage("idle");
  };

  // The review step (Confirm) had no way back out — dropping a new file
  // was the only escape hatch. This also clears the backend checkpoint
  // saved when Whisper finished, so the discarded transcript doesn't come
  // back as a stale "resume" prompt on next launch.
  const discardReview = async () => {
    if (audioPath) {
      try {
        // Dismiss rather than just discarding the checkpoint — otherwise an
        // in-app recording whose transcript was discarded here comes back as
        // an "unfinished recording" banner on every launch.
        await invoke("dismiss_recording", { audioPath });
      } catch {
        // best-effort — falling through to reset local state regardless
      }
      localStorage.setItem(DISMISSED_AUDIO_PATH_KEY, audioPath);
    }
    localStorage.removeItem(LAST_AUDIO_PATH_KEY);
    setResult(null);
    setAudioPath(null);
    setCheckpointInfo(null);
    setStage("idle");
  };

  const identifySpeakers = async () => {
    if (!audioPath) return;
    setDiarizing(true);
    setDiarizeNotice("");
    try {
      const res = await invoke<DiarizationResponse>("diarize_audio", { audioPath });
      if (res.clips.length <= 1) {
        setDiarizeNotice("Only one speaker detected in this recording.");
      } else {
        setDiarizeResult(res);
        setShowNaming(true);
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setDiarizing(false);
    }
  };

  const applySpeakerNames = async (names: Record<string, string>, correctedSegments: DiarizedSegment[]) => {
    if (!diarizeResult || !result) return;
    setShowNaming(false);
    setStage("cleaning");
    try {
      const labeled = await invoke<string>("merge_speaker_labels", {
        req: {
          whisper_segments: result.segments,
          // Manually re-split turns (see SpeakerNamingModal) carry their own
          // synthetic per-segment speaker id here instead of the original
          // cluster id, so they resolve to the corrected name below.
          diarization_segments: correctedSegments,
          speaker_names: names,
        },
      });
      const uncertainWords = [
        ...new Set(
          result.segments
            .flatMap((s) => s.tokens)
            .filter((t) => t.uncertain)
            .map((t) => t.text.trim())
            .filter(Boolean)
        ),
      ];
      const recleaned = await invoke<string>("cleanup_text", {
        req: {
          audio_path: audioPath,
          raw_text: labeled,
          uncertain_words: uncertainWords,
          segments: result.segments,
          uncertain_count: result.uncertain_count,
          omitted_ranges: result.omitted_ranges,
          speaker_labeled: true,
        },
      });
      setCleaned(recleaned);
      setStage("done");
    } catch (e) {
      setError(String(e));
      setStage("error");
      if (audioPath) {
        invoke<CheckpointInfo | null>("get_checkpoint_info", { audioPath }).then(setCheckpointInfo);
      }
    }
  };

  return (
    <div className="main-screen">
      <header className="app-header">
        <button
          className="btn-ghost"
          onClick={() => setShowConversations((v) => !v)}
        >
          {showConversations ? "Hide Conversations" : "Past Conversations"}
        </button>
        <h1 className="app-title">Neemonik Orchestration</h1>
        <button
          className="btn-ghost"
          onClick={() => setShowGlossary((v) => !v)}
        >
          {showGlossary ? "Hide Glossary" : "Glossary"}
        </button>
      </header>

      <div className="content-area">
        {showConversations && (
          <div className="side-panel side-panel-left">
            <PastConversationsPanel />
          </div>
        )}
        <div className="left-panel" ref={leftPanelRef}>
        <div className="left-panel-inner">
          {checkpointInfo && stage === "idle" && !recording && (
            <div className="resume-banner">
              <div>
                <p>Interrupted transcription found</p>
                <p className="drop-sub">
                  {checkpointInfo.stage === "cleanup"
                    ? "Whisper finished — only text cleanup is left to redo."
                    : `About ${Math.round(checkpointInfo.percent_done)}% already transcribed.`}
                </p>
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button className="btn-primary small" onClick={() => processAudio(audioPath!)}>
                  Resume
                </button>
                <button className="btn-ghost small" onClick={discardCheckpoint}>
                  Discard
                </button>
              </div>
            </div>
          )}

          {audioPath && !checkpointInfo && stage === "idle" && !recording && (
            <div className="resume-banner">
              <div>
                <p>Unfinished recording found</p>
                <p className="drop-sub">
                  {audioPath.split(/[\\/]/).pop()} — the audio is saved and ready to retry.
                </p>
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button className="btn-primary small" onClick={() => processAudio(audioPath)}>
                  Retry Transcription
                </button>
                <button
                  className="btn-ghost small"
                  onClick={() => {
                    localStorage.setItem(DISMISSED_AUDIO_PATH_KEY, audioPath);
                    localStorage.removeItem(LAST_AUDIO_PATH_KEY);
                    // DB-backed so the dismissal outlives this webview's
                    // localStorage — otherwise the prompt returns on every
                    // launch after a rebuild.
                    invoke("dismiss_recording", { audioPath }).catch(() => {});
                    setAudioPath(null);
                  }}
                  title="Hide this prompt without deleting the recording"
                >
                  Dismiss
                </button>
              </div>
            </div>
          )}

          {/* Transcriptions switched away from mid-run — every live
              checkpoint except the file already covered by the banners
              above stays resumable from here. */}
          {unfinished.filter((u) => u.audio_path !== audioPath).length > 0 && !recording && (
            <div className="resume-banner unfinished-list">
              <div style={{ width: "100%" }}>
                <p>Unfinished transcriptions</p>
                {unfinished
                  .filter((u) => u.audio_path !== audioPath)
                  .map((u) => (
                    <div key={u.audio_path} className="unfinished-row">
                      <span className="drop-sub">
                        {u.audio_path.split(/[\\/]/).pop()} —{" "}
                        {u.stage === "cleanup"
                          ? "transcribed, ready to clean up"
                          : `about ${Math.round(u.percent_done)}% transcribed`}
                      </span>
                      <button className="btn-primary small" onClick={() => switchToFile(u.audio_path)}>
                        Resume
                      </button>
                      <button
                        className="btn-ghost small"
                        onClick={() => dismissUnfinished(u.audio_path)}
                        title="Hide this unfinished transcription (the audio stays on disk)"
                      >
                        Discard
                      </button>
                    </div>
                  ))}
              </div>
            </div>
          )}

          {autoSaving && (
            <div className="resume-banner">
              <p>Auto-saving current transcript…</p>
            </div>
          )}

          {queue.length > 0 && (
            <div className="resume-banner">
              <div>
                <p>
                  Batch queue — {queue.length} file{queue.length === 1 ? "" : "s"} waiting
                </p>
                <p className="drop-sub">
                  Each file is transcribed, cleaned up, and saved automatically. Next:{" "}
                  {queue[0].split(/[\\/]/).pop()}
                </p>
              </div>
              <button
                className="btn-ghost small"
                onClick={() => {
                  setQueue([]);
                  setBatchTotal(0);
                }}
                title="Stop after the current file; queued files are not transcribed"
              >
                Cancel queue
              </button>
            </div>
          )}

          {/* Drop zone */}
          <div
            className={`drop-zone ${isProcessing ? "processing" : ""} ${dragOver ? "drag-over" : ""} ${recording ? "recording" : ""}`}
            onClick={!isProcessing && !recording ? handlePickFile : undefined}
          >
            {recording && (
              <>
                <div className="record-dot" />
                <p>Recording… {formatElapsed(recordSeconds)}</p>
                <div className="record-actions" onClick={(e) => e.stopPropagation()}>
                  <button className="btn-primary small" onClick={() => stopRecording(true)}>
                    Stop &amp; Transcribe
                  </button>
                  <button className="btn-ghost small" onClick={() => stopRecording(false)}>
                    Discard
                  </button>
                </div>
              </>
            )}
            {!recording && stage === "idle" && (
              <>
                <div className="drop-icon">🎙</div>
                <p>Drop audio files here or click to browse</p>
                <p className="drop-sub">
                  Supports m4a, mp3, wav, ogg, flac — multiple files queue up as a batch
                </p>
                <button
                  className="btn-ghost small"
                  style={{ marginTop: 14 }}
                  onClick={(e) => { e.stopPropagation(); startRecording(); }}
                >
                  ● Record instead
                </button>
              </>
            )}
            {isProcessing && (
              <>
                <div className="spinner" />
                <ProgressBar
                  active={isProcessing}
                  onToken={(chunk) => setCleaned((prev) => prev + chunk)}
                  onDone={() => {}}
                />
                <p className="drop-sub pulse-text">This may take a minute for long recordings</p>
                <button
                  className="btn-ghost small"
                  style={{ marginTop: 10 }}
                  onClick={(e) => { e.stopPropagation(); stopTranscription(); }}
                  disabled={stopping}
                >
                  {stopping ? "Stopping…" : "Stop"}
                </button>
              </>
            )}
            {(stage === "done" || stage === "error" || stage === "reviewing") && (
              <>
                <div className="drop-icon">🔄</div>
                <p>Drop another file or click to browse</p>
              </>
            )}
          </div>

          {stage === "transcribing" && liveText && (
            <div className="transcript-view">
              <div className="transcript-header">
                <span>Raw Transcript (live)</span>
              </div>
              <div className="transcript-body">{liveText}</div>
            </div>
          )}

          {stage === "reviewing" && (
            <div className="review-banner">
              <div>
                <p>Please validate the transcript</p>
                <p className="drop-sub">Fix any words below, then confirm to clean it up.</p>
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button className="btn-ghost small" onClick={discardReview} title="Discard this transcript">
                  Discard
                </button>
                <button className="btn-confirm" onClick={runCleanup} title="Looks good — clean up transcript">
                  ✓ Confirm
                </button>
              </div>
            </div>
          )}

          {error && (
            <div className="error-box">
              <p>{error.replace(/.*needs-restart:\s*/, "")}</p>
              <div style={{ display: "flex", gap: 8, marginTop: 10 }}>
                {/* A failure can happen before Whisper has produced enough
                    work to create a checkpoint (for example while decoding
                    or starting the model). The imported recording is already
                    durable at that point, so always offer a retry against the
                    same file instead of making the user record again. */}
                {!error.includes("needs-restart:") && result && (
                  <button className="btn-primary small" onClick={runCleanup}>
                    Retry Cleanup
                  </button>
                )}
                {!error.includes("needs-restart:") && !result && checkpointInfo && (
                  <button className="btn-primary small" onClick={() => processAudio(audioPath!)}>
                    Resume Transcription
                  </button>
                )}
                {!error.includes("needs-restart:") && !result && !checkpointInfo && audioPath && (
                  <button className="btn-primary small" onClick={() => processAudio(audioPath)}>
                    Retry Transcription
                  </button>
                )}
                {error.includes("needs-restart:") && (
                  <button className="btn-ghost small" onClick={() => invoke("restart_app")}>
                    Restart NeemO
                  </button>
                )}
                {/* Cleanup can fail (e.g. the transcript was too long for the
                    LLM's context window) while Whisper's raw transcript is
                    still perfectly good — don't strand it with no way to
                    keep it just because cleanup never rendered its own Save
                    button. */}
                {result && (
                  <button
                    className="btn-ghost small"
                    onClick={() => {
                      setSaveLabel(new Date().toLocaleString([], { dateStyle: "medium", timeStyle: "short" }));
                      setSaveError("");
                      setShowSaveModal(true);
                    }}
                  >
                    Save Raw Transcript
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Cleaned output */}
          {cleaned && (
            <div className="cleaned-output">
              <div className="output-header">
                <span>Cleaned Transcript</span>
                <div style={{ display: "flex", gap: 6 }}>
                  <button className="btn-ghost small" onClick={copyToClipboard}>
                    Copy
                  </button>
                  {stage === "done" && (
                    <button
                      className="btn-ghost small"
                      onClick={identifySpeakers}
                      disabled={diarizing || !diarizationReady}
                      title={diarizationReady ? "Detect speakers and label the transcript" : "Set up speaker identification in Setup first"}
                    >
                      {diarizing ? "Identifying…" : "Identify Speakers"}
                    </button>
                  )}
                  {stage === "done" && (
                    <button
                      className="btn-primary small"
                      onClick={() => {
                        setSaveLabel(new Date().toLocaleString([], { dateStyle: "medium", timeStyle: "short" }));
                        setSaveError("");
                        setShowSaveModal(true);
                      }}
                    >
                      Save
                    </button>
                  )}
                  <button
                    className={`${confirmingClear ? "btn-danger" : "btn-ghost"} small`}
                    onClick={() => (confirmingClear ? clearScreen() : setConfirmingClear(true))}
                    title="Clear this transcript from the screen (make sure it's saved or copied first)"
                  >
                    {confirmingClear ? "Really clear?" : "Clear"}
                  </button>
                </div>
              </div>
              {diarizeNotice && <p className="drop-sub" style={{ padding: "0 4px" }}>{diarizeNotice}</p>}
              <div className="output-text">{cleaned}</div>
            </div>
          )}

          {/* Raw transcript with word-level confidence */}
          {result && (
            <TranscriptView
              result={result}
              audioPath={audioPath!}
              onTokenEdit={(segIdx, tokIdx, original, corrected) => {
                // Feed the learning loop: corrected vocabulary primes future
                // whisper prompts so the same word stops being misheard.
                if (original && corrected) {
                  invoke("record_correction", { original, corrected }).catch(() => {});
                }
                // Before cleanup this is the only copy of the transcript —
                // patch it directly so runCleanup() sends the fixed text.
                setResult((prev) => {
                  if (!prev) return prev;
                  const segments = prev.segments.map((seg, si) => {
                    if (si !== segIdx) return seg;
                    // tokIdx -1 = a resumed-checkpoint segment with no
                    // per-word tokens, edited as one block (see
                    // TranscriptView's segment-coarse handling) — replace
                    // its text directly rather than indexing into tokens.
                    if (tokIdx === -1) return { ...seg, text: corrected };
                    return {
                      ...seg,
                      tokens: seg.tokens.map((t, ti) =>
                        ti !== tokIdx
                          ? t
                          : // Tokens are joined with no separator, so a word's
                            // leading space lives in its text — losing it here
                            // would glue the correction to the previous word.
                            { ...t, text: corrected && /^\s/.test(t.text) ? ` ${corrected}` : corrected }
                      ),
                    };
                  });
                  // Token-less (resumed-prefix) segments carry their text in
                  // `text`, not `tokens` — fall back to it, otherwise that
                  // whole prefix silently vanishes from what gets cleaned up.
                  const raw_text = segments
                    .map((seg) =>
                      seg.tokens.length > 0
                        ? seg.tokens.map((t) => t.text).join("").trim()
                        : seg.text.trim()
                    )
                    .filter(Boolean)
                    .join(" ");
                  return { ...prev, segments, raw_text };
                });
                // If cleanup already ran, also patch its output so the fix
                // shows immediately without re-running the LLM.
                setCleaned((prev) =>
                  prev
                    ? prev
                        .replace(
                          // Merged words can carry punctuation ("Appfit,"),
                          // which would blow up an unescaped RegExp.
                          new RegExp(`\\b${original.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "gi"),
                          corrected
                        )
                        .replace(/[ \t]{2,}/g, " ")
                        .replace(/\s+([,.;:!?])/g, "$1")
                        .trim()
                    : prev
                );
              }}
            />
          )}

          {showScrollHint && (
            <button className="scroll-hint-btn" onClick={scrollToBottom} title="Scroll to see more">
              ▼
            </button>
          )}
        </div>
        </div>

        {showGlossary && (
          <div className="side-panel side-panel-right">
            <GlossaryPanel />
          </div>
        )}
      </div>

      {showSaveModal && result && (
        <div className="correction-overlay">
          <div className="correction-box">
            <p>Save this meeting</p>
            {(() => {
              const totalWords = result.segments.flatMap((s) => s.tokens).length;
              const pct = totalWords > 0 ? 100 * (1 - result.uncertain_count / totalWords) : 100;
              return (
                <p className="save-confidence">
                  {pct.toFixed(0)}% confident — {result.uncertain_count} word
                  {result.uncertain_count === 1 ? "" : "s"} flagged for review
                </p>
              );
            })()}
            <div className="correction-row">
              <input
                autoFocus
                disabled={saving}
                value={saveLabel}
                onChange={(e) => setSaveLabel(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && doSave()}
              />
            </div>
            {saving && <p className="save-confidence">{savingStage}</p>}
            {saveError && <p className="form-error">{saveError}</p>}
            <div className="correction-actions">
              <button className="btn-primary" onClick={doSave} disabled={saving}>
                {saving ? "Saving…" : "Save"}
              </button>
              <button className="btn-ghost" onClick={() => setShowSaveModal(false)} disabled={saving}>
                Cancel
              </button>
            </div>
          </div>
        </div>
      )}

      {showNaming && diarizeResult && audioPath && (
        <SpeakerNamingModal
          audioPath={audioPath}
          clips={diarizeResult.clips}
          segments={diarizeResult.segments}
          onConfirm={applySpeakerNames}
          onCancel={() => setShowNaming(false)}
        />
      )}
    </div>
  );
}
