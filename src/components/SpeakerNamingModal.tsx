import { useRef, useState } from "react";
import { playAudioSegment, type AudioPlayback } from "../lib/audio";
import type { DiarizedSegment } from "../types";

interface Props {
  audioPath: string;
  clips: DiarizedSegment[];
  segments: DiarizedSegment[];
  onConfirm: (names: Record<string, string>, correctedSegments: DiarizedSegment[]) => void;
  onCancel: () => void;
}

const segKey = (seg: DiarizedSegment) => `${seg.start_ms}-${seg.end_ms}`;

function formatTime(ms: number): string {
  const totalSeconds = Math.floor(ms / 1000);
  const m = Math.floor(totalSeconds / 60);
  const s = totalSeconds % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export default function SpeakerNamingModal({ audioPath, clips, segments, onConfirm, onCancel }: Props) {
  const [names, setNames] = useState<Record<string, string>>(
    Object.fromEntries(clips.map((c) => [c.speaker, c.speaker]))
  );
  const [playing, setPlaying] = useState<string | null>(null);
  const activePlaybackRef = useRef<AudioPlayback | null>(null);
  // Which cluster's individual turns are currently shown, for re-splitting a
  // cluster that turned out to actually contain two different people.
  const [expanded, setExpanded] = useState<string | null>(null);
  // segment key -> corrected name, for turns manually reassigned away from
  // their cluster's default name.
  const [overrides, setOverrides] = useState<Record<string, string>>({});
  const [customOverrideKey, setCustomOverrideKey] = useState<string | null>(null);

  const play = async (key: string, startMs: number, endMs: number) => {
    // Clicking the currently-playing clip's button again stops it — clips
    // can run long enough that being unable to cut playback off early was a
    // real annoyance.
    if (playing === key) {
      activePlaybackRef.current?.stop();
      activePlaybackRef.current = null;
      setPlaying(null);
      return;
    }
    activePlaybackRef.current?.stop();
    const playback = playAudioSegment(audioPath, startMs, endMs);
    activePlaybackRef.current = playback;
    setPlaying(key);
    try {
      await playback.done;
    } finally {
      if (activePlaybackRef.current === playback) {
        activePlaybackRef.current = null;
        setPlaying(null);
      }
    }
  };

  const setOverride = (key: string, name: string | null) => {
    setOverrides((prev) => {
      const next = { ...prev };
      if (name) {
        next[key] = name;
      } else {
        delete next[key];
      }
      return next;
    });
  };

  const handleConfirm = () => {
    // Manually reassigned turns get a synthetic per-segment speaker id so
    // they resolve to the corrected name instead of their cluster's,
    // without needing any backend changes to merge_speaker_labels.
    const correctedSegments = segments.map((seg) => {
      const key = segKey(seg);
      return key in overrides ? { ...seg, speaker: `override_${key}` } : seg;
    });
    const finalNames = { ...names };
    for (const [key, name] of Object.entries(overrides)) {
      finalNames[`override_${key}`] = name;
    }
    onConfirm(finalNames, correctedSegments);
  };

  return (
    <div className="correction-overlay">
      <div className="correction-box wide">
        <p>Who's speaking?</p>
        <p className="save-confidence">
          Play each clip and give the speaker a name — it'll be used to label the transcript. If a
          speaker's clip actually contains more than one person, expand it to reassign specific turns.
        </p>
        <div className="speaker-list">
          {clips.map((clip) => {
            const clipKey = segKey(clip);
            const ownSegments = segments
              .filter((s) => s.speaker === clip.speaker)
              .sort((a, b) => a.start_ms - b.start_ms);
            const isExpanded = expanded === clip.speaker;
            return (
              <div key={clip.speaker} className="speaker-group">
                <div className="speaker-row">
                  <button
                    className="tok-btn"
                    title={playing === clipKey ? "Pause" : "Play this speaker's clip"}
                    onClick={() => play(clipKey, clip.start_ms, clip.end_ms)}
                    disabled={playing !== null && playing !== clipKey}
                  >
                    {playing === clipKey ? "⏸" : "🔊"}
                  </button>
                  <input
                    value={names[clip.speaker] ?? ""}
                    onChange={(e) => setNames((prev) => ({ ...prev, [clip.speaker]: e.target.value }))}
                  />
                  {ownSegments.length > 1 && (
                    <button
                      className="btn-ghost small"
                      onClick={() => setExpanded(isExpanded ? null : clip.speaker)}
                      title="Show individual turns to fix a merged speaker"
                    >
                      {isExpanded ? "▾" : "▸"} {ownSegments.length} turns
                    </button>
                  )}
                </div>

                {isExpanded && (
                  <div className="speaker-segments">
                    {ownSegments.map((seg) => {
                      const key = segKey(seg);
                      const overrideName = overrides[key];
                      return (
                        <div key={key} className="speaker-segment-row">
                          <button
                            className="tok-btn"
                            title={playing === key ? "Pause" : "Play this turn"}
                            onClick={() => play(key, seg.start_ms, seg.end_ms)}
                            disabled={playing !== null && playing !== key}
                          >
                            {playing === key ? "⏸" : "🔊"}
                          </button>
                          <span className="segment-time">
                            {formatTime(seg.start_ms)}–{formatTime(seg.end_ms)}
                          </span>
                          <select
                            value={overrideName ?? ""}
                            onChange={(e) => {
                              const val = e.target.value;
                              if (val === "__other__") {
                                setCustomOverrideKey(key);
                              } else {
                                setCustomOverrideKey(null);
                                setOverride(key, val || null);
                              }
                            }}
                          >
                            <option value="">{names[clip.speaker] || clip.speaker} (default)</option>
                            {clips
                              .filter((c) => c.speaker !== clip.speaker)
                              .map((c) => (
                                <option key={c.speaker} value={names[c.speaker] || c.speaker}>
                                  Actually {names[c.speaker] || c.speaker}
                                </option>
                              ))}
                            <option value="__other__">Someone else…</option>
                          </select>
                          {customOverrideKey === key && (
                            <input
                              autoFocus
                              className="segment-override-input"
                              placeholder="Name"
                              onKeyDown={(e) => {
                                if (e.key === "Enter") {
                                  const val = (e.target as HTMLInputElement).value.trim();
                                  if (val) setOverride(key, val);
                                  setCustomOverrideKey(null);
                                }
                                if (e.key === "Escape") setCustomOverrideKey(null);
                              }}
                              onBlur={(e) => {
                                const val = e.target.value.trim();
                                if (val) setOverride(key, val);
                                setCustomOverrideKey(null);
                              }}
                            />
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            );
          })}
        </div>
        <div className="correction-actions">
          <button className="btn-primary" onClick={handleConfirm}>
            Apply Names
          </button>
          <button className="btn-ghost" onClick={onCancel}>
            Cancel
          </button>
        </div>
      </div>
    </div>
  );
}
