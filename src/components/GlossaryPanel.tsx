import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import type { GlossaryEntry } from "../types";

// The exact spec the "Import from AI" flow asks an external cloud LLM to
// follow — kept as one literal string so the copy button and the backend
// parser (glossary_import::parse_markdown_table) agree on the same shape.
const IMPORT_PROMPT = `I need a glossary of specialized terms for a speech-to-text app, so it can recognize company-specific vocabulary that a generic model wouldn't know (acronyms, product/project names, client or partner names, jargon).

Based on the context I give you below (or that I paste/attach after this), output ONLY a Markdown table with exactly these three columns — no text before or after it:

| Term | Expansion | Notes |
|------|-----------|-------|

Rules for each row:
- Term: the short form as it's actually said out loud (an acronym, product name, or jargon word).
- Expansion: the full/correct written form. If the term isn't an abbreviation, repeat the term itself.
- Notes: optional — especially useful if the term is easy for speech-to-text to mishear (e.g. "sounds like 'tack fee'"), or brief context on what it means. Leave the cell empty if there's nothing worth adding.

Here is the context to build the list from:
[paste your docs, wiki pages, or describe your company/product here]`;

export default function GlossaryPanel() {
  const [entries, setEntries] = useState<GlossaryEntry[]>([]);
  const [expanded, setExpanded] = useState<Set<number>>(new Set());
  const [form, setForm] = useState({ term: "", expansion: "", notes: "" });
  const [editing, setEditing] = useState<number | null>(null);
  const [error, setError] = useState("");

  const [showImport, setShowImport] = useState(false);
  const [importText, setImportText] = useState("");
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState("");
  const [importResult, setImportResult] = useState<{ added: number; updated: number; skipped: number } | null>(null);
  const [copied, setCopied] = useState(false);

  const load = async () => {
    const data = await invoke<GlossaryEntry[]>("get_glossary");
    setEntries(data);
  };

  useEffect(() => { load(); }, []);

  const toggleExpanded = (id: number) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const save = async () => {
    if (!form.term.trim() || !form.expansion.trim()) {
      setError("Term and expansion are required.");
      return;
    }
    setError("");
    try {
      if (editing !== null) {
        await invoke("update_glossary_entry", {
          req: {
            id: editing,
            term: form.term.trim(),
            expansion: form.expansion.trim(),
            notes: form.notes.trim() || null,
          },
        });
      } else {
        await invoke("add_glossary_entry", {
          req: {
            term: form.term.trim(),
            expansion: form.expansion.trim(),
            notes: form.notes.trim() || null,
          },
        });
      }
      setForm({ term: "", expansion: "", notes: "" });
      setEditing(null);
      load();
    } catch (e) {
      setError(String(e));
    }
  };

  const startEdit = (entry: GlossaryEntry) => {
    setEditing(entry.id);
    setForm({
      term: entry.term,
      expansion: entry.expansion,
      notes: entry.notes ?? "",
    });
  };

  const remove = async (id: number) => {
    await invoke("delete_glossary_entry", { id });
    load();
  };

  const copyPrompt = () => {
    navigator.clipboard.writeText(IMPORT_PROMPT);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const uploadMarkdownFile = async () => {
    try {
      const text = await invoke<string | null>("pick_and_read_markdown");
      if (text) setImportText(text);
    } catch (e) {
      setImportError(String(e));
    }
  };

  const runImport = async () => {
    if (!importText.trim()) return;
    setImporting(true);
    setImportError("");
    setImportResult(null);
    try {
      const result = await invoke<{ added: number; updated: number; skipped: number }>(
        "import_glossary_markdown",
        { markdown: importText }
      );
      setImportResult(result);
      setImportText("");
      load();
    } catch (e) {
      setImportError(String(e));
    } finally {
      setImporting(false);
    }
  };

  return (
    <div className="glossary-panel">
      <h2 className="glossary-title">Knowledge Base</h2>
      <p className="glossary-desc">
        Add company acronyms, product names, and contract terms. Whisper and the
        LLM both use this list to improve accuracy.
      </p>

      <div className="glossary-form">
        <input
          placeholder="Term (e.g. SOW)"
          value={form.term}
          onChange={(e) => setForm({ ...form, term: e.target.value })}
        />
        <input
          placeholder="Full form (e.g. Statement of Work)"
          value={form.expansion}
          onChange={(e) => setForm({ ...form, expansion: e.target.value })}
        />
        <input
          placeholder="Notes (optional)"
          value={form.notes}
          onChange={(e) => setForm({ ...form, notes: e.target.value })}
        />
        {error && <p className="form-error">{error}</p>}
        <div className="form-actions">
          <button className="btn-primary" onClick={save}>
            {editing !== null ? "Update" : "Add"}
          </button>
          {editing !== null && (
            <button
              className="btn-ghost"
              onClick={() => {
                setEditing(null);
                setForm({ term: "", expansion: "", notes: "" });
              }}
            >
              Cancel
            </button>
          )}
          <button
            className="btn-ghost"
            onClick={() => {
              setShowImport(true);
              setImportResult(null);
              setImportError("");
            }}
            title="Have a cloud AI generate a batch of terms, then import them here"
          >
            Import from AI…
          </button>
        </div>
      </div>

      <div className="glossary-list">
        {entries.length === 0 && (
          <p className="glossary-empty">No entries yet. Add your first term above.</p>
        )}
        {entries.map((e) => (
          <div key={e.id} className="glossary-entry">
            <div className="entry-content" onClick={() => toggleExpanded(e.id)}>
              <span className="entry-chevron">{expanded.has(e.id) ? "▾" : "▸"}</span>
              <span className="entry-term">{e.term}</span>
              {expanded.has(e.id) && (
                <>
                  <span className="entry-arrow">→</span>
                  <span className="entry-expansion">{e.expansion}</span>
                  {e.notes && <span className="entry-notes">({e.notes})</span>}
                </>
              )}
            </div>
            <div className="entry-actions">
              <button className="btn-ghost small" onClick={() => startEdit(e)}>
                Edit
              </button>
              <button className="btn-danger small" onClick={() => remove(e.id)}>
                ✕
              </button>
            </div>
          </div>
        ))}
      </div>

      {showImport && (
        <div className="correction-overlay">
          <div className="correction-box editor-box">
            <div className="editor-header">
              <p>Import glossary terms from a cloud AI</p>
              <p className="drop-sub">
                Copy this prompt into ChatGPT, Claude, or any cloud AI along with your own docs — it'll come back
                with a Markdown table you can paste or upload below.
              </p>
            </div>

            <div className="import-prompt-box">
              <pre className="import-prompt-text">{IMPORT_PROMPT}</pre>
              <button className="btn-primary small" onClick={copyPrompt}>
                {copied ? "Copied!" : "Copy Prompt"}
              </button>
            </div>

            <div className="editor-body">
              <textarea
                className="import-textarea"
                rows={10}
                placeholder="Paste the AI's Markdown table here, or upload the .md file it gave you…"
                value={importText}
                onChange={(e) => setImportText(e.target.value)}
              />
              <div className="form-actions">
                <button className="btn-ghost small" onClick={uploadMarkdownFile}>
                  Upload .md file…
                </button>
              </div>
            </div>

            {importError && <p className="form-error">{importError}</p>}
            {importResult && (
              <p className="drop-sub">
                Added {importResult.added}, updated {importResult.updated}
                {importResult.skipped > 0 ? `, skipped ${importResult.skipped} row(s) missing a term or expansion` : ""}.
              </p>
            )}

            <div className="correction-actions">
              <button className="btn-primary" onClick={runImport} disabled={!importText.trim() || importing}>
                {importing ? "Importing…" : "Import"}
              </button>
              <button className="btn-ghost" onClick={() => setShowImport(false)}>
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
