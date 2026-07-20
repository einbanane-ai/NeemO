import { invoke } from "@tauri-apps/api/core";

export interface AudioPlayback {
  /** Stop playback early — safe to call even before the clip has finished loading. */
  stop: () => void;
  /**
   * Resolves when playback finishes: "ended" for natural completion,
   * "stopped" when stop() cut it off. Callers chaining clips (play-from-here
   * across segments) need the distinction to know whether to continue.
   */
  done: Promise<"ended" | "stopped">;
}

/**
 * Fetches a slice of an audio file from the backend and plays it.
 *
 * The backend reports where the clip actually begins in the recording
 * (padding and silence-trim shift it off the requested start_ms); `onTick`
 * receives the playback position mapped back to absolute recording time,
 * which drives follow-along word highlighting.
 */
export function playAudioSegment(
  audioPath: string,
  startMs: number,
  endMs: number,
  onTick?: (absoluteMs: number) => void
): AudioPlayback {
  let stopped = false;
  let audioEl: HTMLAudioElement | null = null;
  let objectUrl: string | null = null;
  let resolveDone: (reason: "ended" | "stopped") => void = () => {};

  const done = new Promise<"ended" | "stopped">((resolve) => {
    resolveDone = resolve;
  });

  invoke<{ b64: string; clip_start_ms: number }>("get_audio_segment", {
    audioPath,
    startMs,
    endMs,
  })
    .then(({ b64, clip_start_ms }) => {
      if (stopped) {
        resolveDone("stopped");
        return;
      }
      const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      const url = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
      objectUrl = url;
      const audio = new Audio(url);
      audioEl = audio;
      if (onTick) {
        audio.ontimeupdate = () => onTick(clip_start_ms + audio.currentTime * 1000);
      }
      audio.onended = () => {
        URL.revokeObjectURL(url);
        resolveDone("ended");
      };
      audio.play().catch(() => {
        URL.revokeObjectURL(url);
        // Autoplay refusal / decode failure — treat like a stop so callers
        // (and chained playback) unwind instead of hanging on `done`.
        resolveDone("stopped");
      });
    })
    .catch(() => {
      // Backend couldn't produce the clip (file moved/deleted?) — resolve
      // rather than reject so awaiting callers just reset their UI.
      resolveDone("stopped");
    });

  return {
    stop: () => {
      stopped = true;
      if (audioEl) {
        audioEl.pause();
      }
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
      }
      resolveDone("stopped");
    },
    done,
  };
}
