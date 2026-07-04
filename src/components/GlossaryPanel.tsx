import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import type { GlossaryEntry } from "../types";

export default function GlossaryPanel() {
  const [entries, setEntries] = useState<GlossaryEntry[]>([]);
  const [form, setForm] = useState({ term: "", expansion: "", notes: "" });
  const [editing, setEditing] = useState<number | null>(null);
  const [error, setError] = useState("");

  const load = async () => {
    const data = await invoke<GlossaryEntry[]>("get_glossary");
    setEntries(data);
  };

  useEffect(() => { load(); }, []);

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
        </div>
      </div>

      <div className="glossary-list">
        {entries.length === 0 && (
          <p className="glossary-empty">No entries yet. Add your first term above.</p>
        )}
        {entries.map((e) => (
          <div key={e.id} className="glossary-entry">
            <div className="entry-content">
              <span className="entry-term">{e.term}</span>
              <span className="entry-arrow">→</span>
              <span className="entry-expansion">{e.expansion}</span>
              {e.notes && <span className="entry-notes">({e.notes})</span>}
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
    </div>
  );
}
