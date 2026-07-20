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
