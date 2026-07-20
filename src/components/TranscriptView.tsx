import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { playAudioSegment, type AudioPlayback } from "../lib/audio";
import type { TranscriptionResult, TranscriptSegment, WordToken } from "../types";

interface Props {
  result: TranscriptionResult;
  // Null for saved meetings whose audio file is gone — the transcript is
  // still editable, playback controls just don't render.
  audioPath: string | null;
  onTokenEdit: (segIdx: number, tokIdx: number, original: string, corrected: string) => void;
}

interface EditingWord {
  token: WordToken;
  segIdx: number;
  tokIdx: number;
}

interface ActivePopover {
  key: string;
  token: WordToken;
  segIdx: number;
  tokIdx: number;
  // The clicked token's on-screen position at open time, used to place the
  // popover — it renders in a portal at the document root (position: fixed)
  // rather than nested inside the token, so a clipped or scrolling ancestor
  // (the transcript panel, the edit-meeting modal) can never cut it off.
  rect: DOMRect;
}

function formatTime(ms: number): string {
  const totalSeconds = Math.floor(ms / 1000);
  const m = Math.floor(totalSeconds / 60);
  const s = totalSeconds % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export default function TranscriptView({ result, audioPath, onTokenEdit }: Props) {
  const [playing, setPlaying] = useState<string | null>(null);
  const [editing, setEditing] = useState<EditingWord | null>(null);
  const [correction, setCorrection] = useState("");
  const [corrections, setCorrections] = useState<Record<string, string>>({});
  const [popover, setPopover] = useState<ActivePopover | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);

  // Click-away / Escape / scroll closes the popover — it's positioned from
  // a snapshot rect taken at click time, so if the transcript scrolls
  // underneath it, closing rather than following avoids it drifting away
  // from the word it's for. "scroll" doesn't bubble, so this needs the
  // capture phase to see scrolling on the panel/modal underneath.
  useEffect(() => {
    if (!popover) return;
    const close = () => setPopover(null);
    const onKeyDown = (e: KeyboardEvent) => e.key === "Escape" && close();
    window.addEventListener("click", close);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("scroll", close, true);
    window.addEventListener("resize", close);
    return () => {
      window.removeEventListener("click", close);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("resize", close);
    };
  }, [popover]);

  // Clamp the portal-rendered popover inside the viewport once its real
  // size is known (button count varies with audioPath), flipping above the
  // word if it would run off the bottom. Runs before paint, so there's no
  // visible jump from the naive below-word default to the corrected spot.
  useLayoutEffect(() => {
    if (!popover || !popoverRef.current) return;
    const el = popoverRef.current;
    const margin = 8;
    const width = el.offsetWidth;
    const height = el.offsetHeight;
    let left = popover.rect.left;
    left = Math.min(left, window.innerWidth - width - margin);
    left = Math.max(margin, left);
    let top = popover.rect.bottom + 4;
    if (top + height > window.innerHeight - margin) {
      top = popover.rect.top - height - 4;
    }
    el.style.left = `${left}px`;
    el.style.top = `${top}px`;
  }, [popover]);

  const activePlaybackRef = useRef<AudioPlayback | null>(null);
  // Synced playback: which segment is sounding, and the playhead position
  // in absolute recording time (drives the word highlight).
  const [playingSeg, setPlayingSeg] = useState<number | null>(null);
  const [tickMs, setTickMs] = useState<number | null>(null);
  // Bumping this cancels a play-from-here chain (each loop iteration checks
  // it still owns the chain).
  const segChainRef = useRef(0);

  const stopSegmentChain = () => {
    segChainRef.current++;
    setPlayingSeg(null);
    setTickMs(null);
  };

  const playSegment = async (token: WordToken) => {
    if (!audioPath) return;
    // A word click takes over from any running play-from-here chain.
    stopSegmentChain();
    const key = `${token.start_ms}-${token.end_ms}`;
    // Clicking the currently-playing clip's button again stops it —
    // previously there was no way to cut playback off early.
    if (playing === key) {
      activePlaybackRef.current?.stop();
      activePlaybackRef.current = null;
      setPlaying(null);
      return;
    }
    activePlaybackRef.current?.stop();
    const playback = playAudioSegment(audioPath, token.start_ms, token.end_ms);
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

  // Play from this segment onward, highlighting words as the playhead
  // passes them, continuing segment by segment until stopped or the
  // transcript ends.
  const startSegmentPlayback = async (startIdx: number) => {
    const wasPlayingThis = playingSeg === startIdx;
    activePlaybackRef.current?.stop();
    activePlaybackRef.current = null;
    setPlaying(null);
    stopSegmentChain();
    if (wasPlayingThis || !audioPath) return;

    const chain = segChainRef.current;
    for (let i = startIdx; i < result.segments.length; i++) {
      if (segChainRef.current !== chain) return;
      const seg = result.segments[i];
      setPlayingSeg(i);
      setTickMs(seg.start_ms);
      const playback = playAudioSegment(audioPath, seg.start_ms, seg.end_ms, (ms) => {
        if (segChainRef.current === chain) setTickMs(ms);
      });
      activePlaybackRef.current = playback;
      const reason = await playback.done;
      if (activePlaybackRef.current === playback) activePlaybackRef.current = null;
      if (reason === "stopped" || segChainRef.current !== chain) return;
    }
    if (segChainRef.current === chain) {
      setPlayingSeg(null);
      setTickMs(null);
    }
  };

  const startEdit = (token: WordToken, segIdx: number, tokIdx: number) => {
    setEditing({ token, segIdx, tokIdx });
    setCorrection(token.text.trim());
    setPopover(null);
  };

  // A resumed-from-checkpoint prefix has no per-word tokens (see the
  // segment-coarse render below), so there's nothing to click per-word —
  // let the whole section be edited as one block instead. tokIdx: -1
  // signals "whole segment" to onTokenEdit/applyCorrection.
  const startEditSegment = (seg: TranscriptSegment, segIdx: number) => {
    setEditing({
      token: { text: seg.text, start_ms: seg.start_ms, end_ms: seg.end_ms, confidence: 1, uncertain: false },
      segIdx,
      tokIdx: -1,
    });
    setCorrection(seg.text.trim());
    setPopover(null);
  };

  const applyCorrection = () => {
    if (!editing) return;
    const original = editing.token.text.trim();
    const key = `${editing.segIdx}-${editing.tokIdx}`;
    const trimmed = correction.trim();
    setCorrections((prev) => ({ ...prev, [key]: trimmed }));
    onTokenEdit(editing.segIdx, editing.tokIdx, original, trimmed);
    setEditing(null);
    setCorrection("");
  };

  const removeWord = (segIdx: number, tokIdx: number, token: WordToken) => {
    const key = `${segIdx}-${tokIdx}`;
    setCorrections((prev) => ({ ...prev, [key]: "" }));
    onTokenEdit(segIdx, tokIdx, token.text.trim(), "");
    setPopover(null);
  };

  return (
    <div className="transcript-view">
      <div className="transcript-header">
        <span>Raw Transcript</span>
        {result.uncertain_count > 0 && (
          <span className="badge-uncertain">
            {result.uncertain_count} uncertain {result.uncertain_count === 1 ? "word" : "words"}
          </span>
        )}
      </div>

      {result.omitted_ranges.length > 0 && (
        <div className="omitted-warning">
          <p>
            ⚠ {result.omitted_ranges.length === 1 ? "A stretch" : `${result.omitted_ranges.length} stretches`} of
            this recording came out as the same phrase repeated over and over, which is usually whisper
            mishearing silence, hold music, or background noise rather than real dropped speech — so it was
            collapsed out of the transcript instead of repeating for pages. If any of these actually contain
            real conversation, that content is missing below.
          </p>
          <ul>
            {result.omitted_ranges.map((r, i) => (
              <li key={i}>
                {formatTime(r.start_ms)}–{formatTime(r.end_ms)} ({r.dropped_segments} repeated segments dropped)
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="transcript-body">
        {result.segments.map((seg, si) =>
          seg.tokens.length === 0 ? (
            // A resumed-from-checkpoint prefix is stitched in as one coarse
            // segment with no per-token data (no word-level confidence to
            // show) — render its plain text rather than silently nothing,
            // and let the whole thing be edited as one block since there
            // are no individual words to click.
            <span
              key={si}
              className="segment segment-coarse"
              tabIndex={0}
              title="Click to edit this resumed section"
              onClick={() => startEditSegment(seg, si)}
            >
              {audioPath && (
                <button
                  className="seg-play"
                  title={playingSeg === si ? "Stop playback" : "Play from here"}
                  onClick={(e) => {
                    e.stopPropagation();
                    startSegmentPlayback(si);
                  }}
                >
                  {playingSeg === si ? "⏸" : "▶"}
                </button>
              )}
              {seg.text}{" "}
            </span>
          ) : (
          <span key={si} className="segment">
            {audioPath && (
              <button
                className="seg-play"
                title={playingSeg === si ? "Stop playback" : "Play from here"}
                onClick={(e) => {
                  e.stopPropagation();
                  startSegmentPlayback(si);
                }}
              >
                {playingSeg === si ? "⏸" : "▶"}
              </button>
            )}
            {seg.tokens.map((tok, ti) => {
              const key = `${si}-${ti}`;
              // A word's leading space lives in its token text (tokens are
              // joined with no separator) — corrections are stored trimmed,
              // so put the space back or the word glues to its neighbor.
              const display =
                key in corrections
                  ? corrections[key] && /^\s/.test(tok.text)
                    ? ` ${corrections[key]}`
                    : corrections[key]
                  : tok.text;
              const corrected = key in corrections;
              // Follow-along: light the word under the playhead. A word's
              // span starts at the previous word's end, so the highlight
              // leads into the word by its leading gap — close enough to
              // read along.
              const underPlayhead =
                playingSeg === si &&
                tickMs !== null &&
                tickMs >= tok.start_ms &&
                tickMs < tok.end_ms;
              return (
                <span
                  key={ti}
                  className={`token ${tok.uncertain ? "token-uncertain" : ""} ${corrected ? "token-corrected" : ""} ${underPlayhead ? "token-playing" : ""} ${popover?.key === key ? "token-active" : ""}`}
                  title={`Confidence: ${(tok.confidence * 100).toFixed(0)}%`}
                  tabIndex={0}
                  onClick={(e) => {
                    e.stopPropagation();
                    if (popover?.key === key) {
                      setPopover(null);
                    } else {
                      setPopover({ key, token: tok, segIdx: si, tokIdx: ti, rect: e.currentTarget.getBoundingClientRect() });
                    }
                  }}
                >
                  {display}
                </span>
              );
            })}
          </span>
          )
        )}
      </div>

      {/* Word popover — portaled to the document root and positioned with
          `position: fixed` from a rect snapshot, so it always floats above
          the transcript rather than being clipped or scroll-hidden by the
          panel/modal it was opened from (see .transcript-view/.editor-body
          overflow rules). */}
      {popover &&
        createPortal(
          <span
            ref={popoverRef}
            className="word-popover"
            style={{ position: "fixed", top: popover.rect.bottom + 4, left: popover.rect.left }}
            onClick={(e) => e.stopPropagation()}
          >
            {audioPath && (
              <button
                className="tok-btn"
                title={playing === `${popover.token.start_ms}-${popover.token.end_ms}` ? "Pause" : "Play this word"}
                onClick={() => playSegment(popover.token)}
                disabled={playing !== null && playing !== `${popover.token.start_ms}-${popover.token.end_ms}`}
              >
                {playing === `${popover.token.start_ms}-${popover.token.end_ms}` ? "⏸" : "🔊"}
              </button>
            )}
            <button
              className="tok-btn"
              title="Correct this word"
              onClick={() => startEdit(popover.token, popover.segIdx, popover.tokIdx)}
            >
              ✎
            </button>
            <button
              className="tok-btn tok-btn-remove"
              title="Remove this word"
              onClick={() => removeWord(popover.segIdx, popover.tokIdx, popover.token)}
            >
              ❌
            </button>
          </span>,
          document.body
        )}

      {/* Inline correction modal */}
      {editing && (
        <div className="correction-overlay">
          <div className={`correction-box ${editing.tokIdx === -1 ? "wide" : ""}`}>
            {editing.tokIdx === -1 ? (
              <p>Edit this resumed section</p>
            ) : (
              <p>
                Correct <strong>"{editing.token.text.trim()}"</strong>
                <span className="conf-badge">
                  {(editing.token.confidence * 100).toFixed(0)}% confidence
                </span>
              </p>
            )}
            <div className="correction-row">
              {audioPath && (
                <button
                  className="btn-ghost small"
                  onClick={() => playSegment(editing.token)}
                  disabled={
                    playing !== null && playing !== `${editing.token.start_ms}-${editing.token.end_ms}`
                  }
                >
                  {playing === `${editing.token.start_ms}-${editing.token.end_ms}` ? "⏸ Pause" : "🔊 Play"}
                </button>
              )}
              {editing.tokIdx === -1 ? (
                <textarea
                  autoFocus
                  rows={8}
                  className="correction-textarea"
                  value={correction}
                  onChange={(e) => setCorrection(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Escape") setEditing(null);
                  }}
                  placeholder="Edit this section's text…"
                />
              ) : (
                <input
                  autoFocus
                  // Pre-select the whole word so typing replaces it outright
                  // instead of forcing letter-by-letter deletion first.
                  onFocus={(e) => e.currentTarget.select()}
                  value={correction}
                  onChange={(e) => setCorrection(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") applyCorrection();
                    if (e.key === "Escape") setEditing(null);
                  }}
                  placeholder="Type the correct word, or clear it to remove the word…"
                />
              )}
            </div>
            <div className="correction-actions">
              <button className="btn-primary" onClick={applyCorrection}>
                {correction.trim() ? "Apply" : "Remove"}
              </button>
              <button className="btn-ghost" onClick={() => setEditing(null)}>
                Cancel
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
