import { invoke } from "@tauri-apps/api/core";

export interface AudioPlayback {
  /** Stop playback early — safe to call even before the clip has finished loading. */
  stop: () => void;
  /** Resolves once playback finishes (naturally or via stop()). */
  done: Promise<void>;
}

/**
 * Fetches a slice of an audio file from the backend and plays it, returning
 * a handle that can stop it early — without this, once a clip started
 * playing there was no way to cut it off before it finished on its own.
 */
export function playAudioSegment(audioPath: string, startMs: number, endMs: number): AudioPlayback {
  let stopped = false;
  let audioEl: HTMLAudioElement | null = null;
  let objectUrl: string | null = null;

  const done = invoke<string>("get_audio_segment", { audioPath, startMs, endMs }).then(
    (b64) =>
      new Promise<void>((resolve, reject) => {
        if (stopped) {
          resolve();
          return;
        }
        const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
        const url = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
        objectUrl = url;
        const audio = new Audio(url);
        audioEl = audio;
        audio.onended = () => {
          URL.revokeObjectURL(url);
          resolve();
        };
        audio.play().catch((e) => {
          URL.revokeObjectURL(url);
          reject(e);
        });
      })
  );

  return {
    stop: () => {
      stopped = true;
      if (audioEl) {
        audioEl.pause();
      }
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
      }
    },
    done,
  };
}
