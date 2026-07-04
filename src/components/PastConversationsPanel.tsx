import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import type { MeetingSummary, MeetingRecord, AskResponse, AskHistoryEntry } from "../types";

export default function PastConversationsPanel() {
  const [meetings, setMeetings] = useState<MeetingSummary[]>([]);
  const [expanded, setExpanded] = useState<Record<number, MeetingRecord>>({});
  const [renamingId, setRenamingId] = useState<number | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [askResult, setAskResult] = useState<AskResponse | null>(null);
  const [highlightId, setHighlightId] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [showHistory, setShowHistory] = useState(false);
  const [history, setHistory] = useState<AskHistoryEntry[]>([]);
  const itemRefs = useRef<Record<number, HTMLDivElement | null>>({});

  const load = async () => setMeetings(await invoke<MeetingSummary[]>("list_meetings"));
  useEffect(() => { load(); }, []);

  // Flips synchronously (no stale-closure race from an intervening await)
  // and fires the refetch as a side effect — previously this awaited the
  // fetch before updating state at all, so a click while a prior toggle's
  // fetch was still in flight could read a stale showHistory value and
  // desync the button label from the panel's actual open/closed state.
  const toggleHistory = () => {
    setShowHistory((prev) => {
      const next = !prev;
      if (next) {
        invoke<AskHistoryEntry[]>("list_ask_history").then(setHistory);
      }
      return next;
    });
  };

  const reviewHistoryEntry = (entry: AskHistoryEntry) => {
    setQuestion(entry.question);
    setAskResult({ answer: entry.answer, citations: entry.citations });
    setShowHistory(false);
  };

  const toggleExpand = async (id: number) => {
    if (expanded[id]) {
      setExpanded((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
      return;
    }
    const record = await invoke<MeetingRecord>("get_meeting", { id });
    setExpanded((prev) => ({ ...prev, [id]: record }));
  };

  const copyMeeting = (record: MeetingRecord) => navigator.clipboard.writeText(record.cleaned_text);

  const exportMeeting = async (id: number) => {
    try {
      await invoke<string>("export_meeting_txt", { id });
    } catch (e) {
      setError(String(e));
    }
  };

  const startRename = (m: MeetingSummary) => {
    setRenamingId(m.id);
    setRenameValue(m.label);
  };

  const commitRename = async (id: number) => {
    await invoke("rename_meeting", { id, label: renameValue.trim() || "Untitled" });
    setRenamingId(null);
    load();
  };

  const removeMeeting = async (id: number) => {
    await invoke("delete_meeting", { id });
    load();
  };

  const ask = async () => {
    if (!question.trim()) return;
    setAsking(true);
    setError("");
    try {
      const res = await invoke<AskResponse>("ask_knowledge_base", { req: { question } });
      setAskResult(res);
    } catch (e) {
      setError(String(e));
    } finally {
      setAsking(false);
    }
  };

  const jumpToCitation = (id: number) => {
    itemRefs.current[id]?.scrollIntoView({ behavior: "smooth", block: "center" });
    setHighlightId(id);
    setTimeout(() => setHighlightId(null), 1600);
  };

  const confidenceClass = (pct: number) =>
    pct >= 85 ? "confidence-high" : pct >= 65 ? "confidence-mid" : "confidence-low";

  return (
    <div className="meetings-panel">
      <h2 className="glossary-title">Past Conversations</h2>

      <div className="meeting-ask">
        <input
          placeholder="Ask a question about your saved meetings…"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && ask()}
        />
        <button className="btn-primary" onClick={ask} disabled={asking}>
          {asking ? "Thinking…" : "Ask"}
        </button>
        <button
          className="btn-ghost small"
          onClick={toggleHistory}
          title="Recently asked questions"
        >
          {showHistory ? "Hide History" : "History"}
        </button>
      </div>

      {showHistory && (
        <div className="ask-history">
          {history.length === 0 && <p className="glossary-empty">No questions asked yet.</p>}
          {history.map((entry) => (
            <button
              key={entry.id}
              className="ask-history-entry"
              onClick={() => reviewHistoryEntry(entry)}
            >
              <span className="ask-history-question">{entry.question}</span>
              <span className="ask-history-date">
                {new Date(parseInt(entry.created_at, 10) * 1000).toLocaleString()}
              </span>
            </button>
          ))}
        </div>
      )}

      {error && <p className="form-error">{error}</p>}

      {askResult && (
        <div className="ask-answer">
          <p>{askResult.answer}</p>
          {askResult.citations.length > 0 && (
            <div className="citation-chips">
              {askResult.citations.map((c) => (
                <button key={c.id} className="citation-chip" onClick={() => jumpToCitation(c.id)}>
                  {c.label} · {(c.similarity * 100).toFixed(0)}%
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      <div className="meeting-list">
        {meetings.length === 0 && (
          <p className="glossary-empty">No saved meetings yet. Save a transcript from the main screen.</p>
        )}
        {meetings.map((m) => (
          <div
            key={m.id}
            ref={(el) => { itemRefs.current[m.id] = el; }}
            className={`meeting-entry ${highlightId === m.id ? "highlighted" : ""}`}
          >
            <div className="meeting-entry-header">
              {renamingId === m.id ? (
                <input
                  autoFocus
                  value={renameValue}
                  onChange={(e) => setRenameValue(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && commitRename(m.id)}
                  onBlur={() => commitRename(m.id)}
                />
              ) : (
                <span className="meeting-label" onClick={() => toggleExpand(m.id)}>{m.label}</span>
              )}
              <span className={`confidence-badge ${confidenceClass(m.confidence_pct)}`}>
                {m.confidence_pct.toFixed(0)}% confident
              </span>
            </div>
            <div className="meeting-meta">
              {new Date(m.created_at).toLocaleString()} · {m.uncertain_count} words flagged
            </div>

            {expanded[m.id] && (
              <>
                {expanded[m.id].summary && (
                  <div className="meeting-summary">
                    <strong>Summary</strong>
                    <p>{expanded[m.id].summary}</p>
                  </div>
                )}
                {expanded[m.id].action_items && (
                  <div className="meeting-actions">
                    <strong>Action Items</strong>
                    <ul>
                      {expanded[m.id].action_items!
                        .split("\n")
                        .filter((l) => l.trim())
                        .map((l, i) => <li key={i}>{l.replace(/^-\s*/, "")}</li>)}
                    </ul>
                  </div>
                )}
                <div className="meeting-body">{expanded[m.id].cleaned_text}</div>
              </>
            )}

            <div className="entry-actions">
              <button className="btn-ghost small" onClick={() => toggleExpand(m.id)}>
                {expanded[m.id] ? "Collapse" : "View"}
              </button>
              {expanded[m.id] && (
                <button className="btn-ghost small" onClick={() => copyMeeting(expanded[m.id])}>Copy</button>
              )}
              <button className="btn-ghost small" onClick={() => exportMeeting(m.id)}>Export .txt</button>
              <button className="btn-ghost small" onClick={() => startRename(m)}>Rename</button>
              <button className="btn-danger small" onClick={() => removeMeeting(m.id)}>✕</button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
