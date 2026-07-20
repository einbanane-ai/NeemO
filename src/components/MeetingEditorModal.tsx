import { useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import TranscriptView from "./TranscriptView";
import { applyTokenEdit, patchCleanedText } from "../lib/transcriptEdit";
import type { MeetingRecord, TranscriptSegment, TranscriptionResult } from "../types";

interface Props {
  meeting: MeetingRecord;
  segments: TranscriptSegment[];
  onSaved: () => void;
  onClose: () => void;
}

/**
 * Word-level editing for a *saved* meeting — the same TranscriptView used
 * during review, backed by the segments persisted at save time. Batch-saved
 * meetings skip the review step entirely, so this is where their misheard
 * words get fixed. Saving updates the meeting text, its tokens, and its
 * search index.
 */
export default function MeetingEditorModal({ meeting, segments, onSaved, onClose }: Props) {
  const [result, setResult] = useState<TranscriptionResult>(() => ({
    segments,
    raw_text: meeting.raw_text,
    uncertain_count: meeting.uncertain_count,
    omitted_ranges: [],
  }));
  const [cleaned, setCleaned] = useState(meeting.cleaned_text);
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  // Ordered log of raw-transcript edits made since `cleaned` was last
  // produced (originally at transcription time, possibly stale by now) —
  // patchCleanedText below is a best-effort regex swap that can silently
  // miss a word cleanup reworded, so this drives an explicit re-clean.
  const [pendingCorrections, setPendingCorrections] = useState<{ original: string; corrected: string }[]>([]);
  const [recleaning, setRecleaning] = useState(false);
  const [recleanError, setRecleanError] = useState("");

  const updateCleanedTranscript = async () => {
    setRecleaning(true);
    setRecleanError("");
    try {
      const uncertainWords = [
        ...new Set(
          result.segments
            .flatMap((s) => s.tokens)
            .filter((t) => t.uncertain)
            .map((t) => t.text.trim())
            .filter(Boolean)
        ),
      ];
      const cleanedText = await invoke<string>("cleanup_text", {
        req: {
          // Only used as a checkpoint key if this fails partway — the audio
          // itself is never touched. Meetings without a stored audio_path
          // (or whose file is gone) still need a stable key.
          audio_path: meeting.audio_path ?? `meeting-${meeting.id}`,
          raw_text: result.raw_text,
          uncertain_words: uncertainWords,
          segments: result.segments,
          uncertain_count: result.uncertain_count,
          omitted_ranges: [],
        },
      });
      setCleaned(cleanedText);
      setPendingCorrections([]);
      setDirty(true);
    } catch (e) {
      setRecleanError(String(e));
    } finally {
      setRecleaning(false);
    }
  };

  const save = async () => {
    setSaving(true);
    setError("");
    try {
      const totalWords = result.segments.flatMap((s) => s.tokens).length;
      await invoke("update_meeting_text", {
        req: {
          id: meeting.id,
          raw_text: result.raw_text,
          cleaned_text: cleaned,
          segments: result.segments,
          word_count: totalWords,
          uncertain_count: result.uncertain_count,
        },
      });
      onSaved();
      onClose();
    } catch (e) {
      setError(String(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="correction-overlay">
      <div className="correction-box editor-box">
        <div className="editor-header">
          <p>
            Editing <strong>{meeting.label}</strong>
          </p>
          <p className="drop-sub">
            Click a word to hear or correct it. Fixes update the cleaned transcript and search too.
          </p>
        </div>
        {pendingCorrections.length > 0 && (
          <div className="cleanup-stale-banner">
            <div>
              <p>
                {pendingCorrections.length} correction{pendingCorrections.length === 1 ? "" : "s"} made since
                this was cleaned up
              </p>
              <ul className="cleanup-stale-list">
                {pendingCorrections.map((c, i) => (
                  <li key={i} className="cleanup-stale-item">
                    <strong>{c.original}</strong>{" "}
                    {c.corrected ? <>→ <strong>{c.corrected}</strong></> : <em>removed</em>}
                  </li>
                ))}
              </ul>
            </div>
            <button
              className="btn-primary small"
              onClick={updateCleanedTranscript}
              disabled={recleaning}
              title="Re-run cleanup with these corrections"
            >
              {recleaning ? "Updating…" : "Update Cleaned Transcript"}
            </button>
          </div>
        )}
        {recleanError && <p className="form-error">{recleanError}</p>}
        <div className="editor-body">
          <TranscriptView
            result={result}
            audioPath={meeting.audio_path}
            onTokenEdit={(segIdx, tokIdx, original, corrected) => {
              if (original && corrected) {
                invoke("record_correction", { original, corrected }).catch(() => {});
              }
              setResult((prev) => applyTokenEdit(prev, segIdx, tokIdx, corrected));
              setCleaned((prev) => patchCleanedText(prev, original, corrected));
              setPendingCorrections((prev) => [...prev, { original, corrected }]);
              setDirty(true);
            }}
          />
        </div>
        {error && <p className="form-error">{error}</p>}
        <div className="correction-actions">
          <button className="btn-primary" onClick={save} disabled={!dirty || saving}>
            {saving ? "Saving…" : "Save changes"}
          </button>
          <button className="btn-ghost" onClick={onClose} disabled={saving}>
            {dirty ? "Discard" : "Close"}
          </button>
        </div>
      </div>
    </div>
  );
}
