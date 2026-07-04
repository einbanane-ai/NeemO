import { useEffect, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";

interface ProgressEvent {
  stage: string;
  percent: number;
  message: string;
}

interface Props {
  active: boolean;
  onToken: (chunk: string) => void;
  onDone: () => void;
}

export default function ProgressBar({ active, onToken, onDone }: Props) {
  const [visible, setVisible] = useState(true); // toggle on/off
  const [event, setEvent] = useState<ProgressEvent | null>(null);
  const [eta, setEta] = useState<string | null>(null);
  const startRef = useRef<number | null>(null);
  const lastPctRef = useRef<number>(0);

  useEffect(() => {
    if (!active) {
      setEvent(null);
      setEta(null);
      startRef.current = null;
      lastPctRef.current = 0;
      return;
    }

    startRef.current = Date.now();

    const unlistenProgress = listen<ProgressEvent>("transcription-progress", (e) => {
      const pct = e.payload.percent;
      setEvent(e.payload);

      // Estimate remaining time from elapsed and percent done
      if (pct > 5 && pct < 100 && startRef.current) {
        const elapsed = (Date.now() - startRef.current) / 1000;
        const rate = pct / elapsed; // percent per second
        const remaining = (100 - pct) / rate;
        setEta(formatEta(remaining));
      }

      if (pct >= 100) {
        setEta(null);
        onDone();
      }

      lastPctRef.current = pct;
    });

    const unlistenToken = listen<string>("llm-token", (e) => {
      onToken(e.payload);
    });

    return () => {
      unlistenProgress.then((fn) => fn());
      unlistenToken.then((fn) => fn());
    };
  }, [active]);

  if (!active && !event) return null;

  return (
    <div className="progress-container">
      <div className="progress-header">
        <span className="progress-label">
          {event?.message ?? "Waiting…"}
        </span>
        <div className="progress-right">
          {eta && visible && <span className="progress-eta">~{eta} remaining</span>}
          <button
            className="progress-toggle"
            onClick={() => setVisible((v) => !v)}
            title={visible ? "Hide progress" : "Show progress"}
          >
            {visible ? "▾" : "▸"}
          </button>
        </div>
      </div>

      {visible && (
        <>
          <div className="progress-track">
            <div
              className="progress-fill"
              style={{ width: `${event?.percent ?? 0}%` }}
            />
          </div>
          <div className="progress-meta">
            <span className="progress-pct">{event?.percent ?? 0}%</span>
            <span className="progress-stage">{stageLabel(event?.stage)}</span>
          </div>
        </>
      )}
    </div>
  );
}

function stageLabel(stage?: string) {
  switch (stage) {
    case "decoding":    return "Decoding audio";
    case "transcribing": return "Whisper large-v3 (Metal)";
    case "cleaning":    return "LLM text cleanup";
    case "done":        return "Complete";
    default:            return "";
  }
}

function formatEta(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return `${m}m ${s}s`;
}
