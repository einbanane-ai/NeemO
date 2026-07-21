use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct GlossaryEntry {
    pub id: i64,
    pub term: String,
    pub expansion: String,
    pub notes: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct MeetingSummary {
    pub id: i64,
    pub label: String,
    pub created_at: String,
    pub confidence_pct: f64,
    pub uncertain_count: i64,
    pub word_count: i64,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct MeetingRecord {
    pub id: i64,
    pub label: String,
    pub created_at: String,
    pub audio_path: Option<String>,
    pub raw_text: String,
    pub cleaned_text: String,
    pub uncertain_count: i64,
    pub word_count: i64,
    pub confidence_pct: f64,
    pub summary: Option<String>,
    pub action_items: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct AskHistoryEntry {
    pub id: i64,
    pub question: String,
    pub answer: String,
    pub citations_json: String,
    pub created_at: String,
}

pub fn open(db_path: &Path) -> Result<Connection> {
    let conn = Connection::open(db_path)?;
    conn.execute_batch("PRAGMA journal_mode=WAL;")?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS glossary (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            term      TEXT NOT NULL,
            expansion TEXT NOT NULL,
            notes     TEXT
        );
        CREATE TABLE IF NOT EXISTS meetings (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            label            TEXT NOT NULL,
            created_at       TEXT NOT NULL,
            audio_path       TEXT,
            raw_text         TEXT NOT NULL,
            cleaned_text     TEXT NOT NULL,
            uncertain_count  INTEGER NOT NULL,
            word_count       INTEGER NOT NULL,
            confidence_pct   REAL NOT NULL,
            embedding        BLOB,
            summary          TEXT,
            action_items     TEXT
        );
        CREATE TABLE IF NOT EXISTS checkpoints (
            audio_path       TEXT PRIMARY KEY,
            stage            TEXT NOT NULL DEFAULT 'cleanup',
            result_json      TEXT NOT NULL,
            resume_from_ms   INTEGER,
            total_duration_ms INTEGER,
            created_at       TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS ask_history (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            question       TEXT NOT NULL,
            answer         TEXT NOT NULL,
            citations_json TEXT NOT NULL,
            created_at     TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS meeting_chunks (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            meeting_id  INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            text        TEXT NOT NULL,
            embedding   BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_meeting_chunks_meeting
            ON meeting_chunks(meeting_id);
        CREATE TABLE IF NOT EXISTS dismissed_recordings (
            audio_path   TEXT PRIMARY KEY,
            dismissed_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS corrections (
            original   TEXT PRIMARY KEY,
            corrected  TEXT NOT NULL,
            times      INTEGER NOT NULL DEFAULT 1,
            last_used  TEXT NOT NULL
        );",
    )?;
    migrate(&conn)?;
    Ok(conn)
}

/// Idempotent migration for databases created before summary/action_items
/// (and later, checkpoint stage/resume) existed. SQLite has no `ADD COLUMN
/// IF NOT EXISTS`, so check first.
fn migrate(conn: &Connection) -> Result<()> {
    let cols: Vec<String> = conn
        .prepare("PRAGMA table_info(meetings)")?
        .query_map([], |r| r.get::<_, String>(1))?
        .filter_map(|r| r.ok())
        .collect();
    if !cols.iter().any(|c| c == "summary") {
        conn.execute("ALTER TABLE meetings ADD COLUMN summary TEXT", [])?;
    }
    if !cols.iter().any(|c| c == "action_items") {
        conn.execute("ALTER TABLE meetings ADD COLUMN action_items TEXT", [])?;
    }
    // Timestamped segments (JSON) — saved so SRT/VTT/timestamped exports
    // work on meetings, not just live transcripts. Meetings saved before
    // this column simply export without timestamps.
    if !cols.iter().any(|c| c == "segments_json") {
        conn.execute("ALTER TABLE meetings ADD COLUMN segments_json TEXT", [])?;
    }

    let checkpoint_cols: Vec<String> = conn
        .prepare("PRAGMA table_info(checkpoints)")?
        .query_map([], |r| r.get::<_, String>(1))?
        .filter_map(|r| r.ok())
        .collect();
    if !checkpoint_cols.iter().any(|c| c == "stage") {
        conn.execute("ALTER TABLE checkpoints ADD COLUMN stage TEXT NOT NULL DEFAULT 'cleanup'", [])?;
    }
    if !checkpoint_cols.iter().any(|c| c == "resume_from_ms") {
        conn.execute("ALTER TABLE checkpoints ADD COLUMN resume_from_ms INTEGER", [])?;
    }
    if !checkpoint_cols.iter().any(|c| c == "total_duration_ms") {
        conn.execute("ALTER TABLE checkpoints ADD COLUMN total_duration_ms INTEGER", [])?;
    }
    Ok(())
}

pub fn list_entries(conn: &Connection) -> Result<Vec<GlossaryEntry>> {
    let mut stmt = conn.prepare("SELECT id, term, expansion, notes FROM glossary ORDER BY term")?;
    let entries = stmt
        .query_map([], |row| {
            Ok(GlossaryEntry {
                id: row.get(0)?,
                term: row.get(1)?,
                expansion: row.get(2)?,
                notes: row.get(3)?,
            })
        })?
        .filter_map(|r| r.ok())
        .collect();
    Ok(entries)
}

pub fn add_entry(conn: &Connection, term: &str, expansion: &str, notes: Option<&str>) -> Result<GlossaryEntry> {
    conn.execute(
        "INSERT INTO glossary (term, expansion, notes) VALUES (?1, ?2, ?3)",
        params![term, expansion, notes],
    )?;
    let id = conn.last_insert_rowid();
    Ok(GlossaryEntry {
        id,
        term: term.to_string(),
        expansion: expansion.to_string(),
        notes: notes.map(|s| s.to_string()),
    })
}

pub fn update_entry(conn: &Connection, id: i64, term: &str, expansion: &str, notes: Option<&str>) -> Result<()> {
    conn.execute(
        "UPDATE glossary SET term=?1, expansion=?2, notes=?3 WHERE id=?4",
        params![term, expansion, notes, id],
    )?;
    Ok(())
}

pub fn delete_entry(conn: &Connection, id: i64) -> Result<()> {
    conn.execute("DELETE FROM glossary WHERE id=?1", params![id])?;
    Ok(())
}

/// Insert-or-update by term (case-insensitive) — bulk import re-runs should
/// refresh an existing term's expansion/notes rather than pile up
/// duplicates every time the user re-uploads a refined list. There's no
/// UNIQUE constraint on `term` to drive a SQL upsert (glossary predates
/// this need and entries are otherwise free-form), so this looks the row
/// up first. Returns true if an existing entry was updated, false if a new
/// one was inserted.
pub fn upsert_entry(conn: &Connection, term: &str, expansion: &str, notes: Option<&str>) -> Result<bool> {
    let existing_id: Option<i64> = conn
        .query_row(
            "SELECT id FROM glossary WHERE term = ?1 COLLATE NOCASE LIMIT 1",
            params![term],
            |row| row.get(0),
        )
        .optional()?;
    match existing_id {
        Some(id) => {
            update_entry(conn, id, term, expansion, notes)?;
            Ok(true)
        }
        None => {
            add_entry(conn, term, expansion, notes)?;
            Ok(false)
        }
    }
}

/// A word the user fixed in the transcript editor. Keyed on the misheard
/// form so repeat corrections bump a counter instead of piling up rows —
/// the counter decides which learned terms earn a slot in the whisper
/// prompt when there are more than fit.
pub fn record_correction(conn: &Connection, original: &str, corrected: &str) -> Result<()> {
    let original = original.trim().to_lowercase();
    let corrected = corrected.trim();
    // Skip only true no-ops. A pure-casing fix ("kubernetes" → "Kubernetes")
    // still teaches the prompt the proper spelling, so it counts.
    if original.is_empty()
        || corrected.is_empty()
        || !corrected.chars().any(|c| c.is_alphanumeric())
        || original == corrected
    {
        return Ok(());
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs().to_string())
        .unwrap_or_default();
    conn.execute(
        "INSERT INTO corrections (original, corrected, times, last_used) VALUES (?1, ?2, 1, ?3)
         ON CONFLICT(original) DO UPDATE SET
            corrected=excluded.corrected,
            times=times+1,
            last_used=excluded.last_used",
        params![original, corrected, now],
    )?;
    Ok(())
}

/// The most-corrected terms, most frequent first — the vocabulary whisper
/// keeps getting wrong and should be primed with.
pub fn list_correction_terms(conn: &Connection, limit: i64) -> Result<Vec<String>> {
    let mut stmt = conn.prepare(
        "SELECT corrected FROM corrections ORDER BY times DESC, last_used DESC LIMIT ?1",
    )?;
    let rows = stmt
        .query_map(params![limit], |r| r.get::<_, String>(0))?
        .filter_map(|r| r.ok())
        .collect();
    Ok(rows)
}

/// Whisper's initial prompt is capped around 224 tokens — keep the primed
/// vocabulary well under that so nothing gets silently truncated.
const MAX_PROMPT_TERMS: usize = 40;

pub fn build_whisper_prompt(conn: &Connection) -> Result<String> {
    // Glossary terms first (explicitly curated), then learned corrections —
    // words the user has actually had to fix — until the cap.
    let mut terms: Vec<String> = list_entries(conn)?.iter().map(|e| e.term.clone()).collect();
    for learned in list_correction_terms(conn, MAX_PROMPT_TERMS as i64)? {
        if terms.len() >= MAX_PROMPT_TERMS {
            break;
        }
        if !terms.iter().any(|t| t.eq_ignore_ascii_case(&learned)) {
            terms.push(learned);
        }
    }
    terms.truncate(MAX_PROMPT_TERMS);
    if terms.is_empty() {
        return Ok(String::new());
    }
    Ok(format!(
        "Business transcription. Known terms and names: {}.",
        terms.join(", ")
    ))
}

pub fn save_meeting(
    conn: &Connection,
    label: &str,
    created_at: &str,
    audio_path: Option<&str>,
    raw_text: &str,
    cleaned_text: &str,
    uncertain_count: i64,
    word_count: i64,
    confidence_pct: f64,
    summary: Option<&str>,
    action_items: Option<&str>,
) -> Result<MeetingRecord> {
    conn.execute(
        "INSERT INTO meetings
            (label, created_at, audio_path, raw_text, cleaned_text, uncertain_count, word_count, confidence_pct, summary, action_items)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
        params![
            label, created_at, audio_path, raw_text, cleaned_text,
            uncertain_count, word_count, confidence_pct, summary, action_items
        ],
    )?;
    let id = conn.last_insert_rowid();
    Ok(MeetingRecord {
        id,
        label: label.to_string(),
        created_at: created_at.to_string(),
        audio_path: audio_path.map(|s| s.to_string()),
        raw_text: raw_text.to_string(),
        cleaned_text: cleaned_text.to_string(),
        uncertain_count,
        word_count,
        confidence_pct,
        summary: summary.map(|s| s.to_string()),
        action_items: action_items.map(|s| s.to_string()),
    })
}

pub fn list_meetings(conn: &Connection) -> Result<Vec<MeetingSummary>> {
    let mut stmt = conn.prepare(
        "SELECT id, label, created_at, confidence_pct, uncertain_count, word_count
         FROM meetings ORDER BY created_at DESC",
    )?;
    let entries = stmt
        .query_map([], |row| {
            Ok(MeetingSummary {
                id: row.get(0)?,
                label: row.get(1)?,
                created_at: row.get(2)?,
                confidence_pct: row.get(3)?,
                uncertain_count: row.get(4)?,
                word_count: row.get(5)?,
            })
        })?
        .filter_map(|r| r.ok())
        .collect();
    Ok(entries)
}

pub fn get_meeting(conn: &Connection, id: i64) -> Result<MeetingRecord> {
    conn.query_row(
        "SELECT id, label, created_at, audio_path, raw_text, cleaned_text, uncertain_count, word_count, confidence_pct, summary, action_items
         FROM meetings WHERE id=?1",
        params![id],
        |row| {
            Ok(MeetingRecord {
                id: row.get(0)?,
                label: row.get(1)?,
                created_at: row.get(2)?,
                audio_path: row.get(3)?,
                raw_text: row.get(4)?,
                cleaned_text: row.get(5)?,
                uncertain_count: row.get(6)?,
                word_count: row.get(7)?,
                confidence_pct: row.get(8)?,
                summary: row.get(9)?,
                action_items: row.get(10)?,
            })
        },
    )
    .map_err(Into::into)
}

pub fn rename_meeting(conn: &Connection, id: i64, label: &str) -> Result<()> {
    conn.execute("UPDATE meetings SET label=?1 WHERE id=?2", params![label, id])?;
    Ok(())
}

/// Timestamped segments are stored separately from the MeetingRecord the UI
/// lists (they can be hundreds of KB) — written once at save, read only by
/// the timestamped exports.
pub fn set_meeting_segments(conn: &Connection, id: i64, segments_json: &str) -> Result<()> {
    conn.execute(
        "UPDATE meetings SET segments_json=?1 WHERE id=?2",
        params![segments_json, id],
    )?;
    Ok(())
}

pub fn get_meeting_segments_json(conn: &Connection, id: i64) -> Result<Option<String>> {
    conn.query_row(
        "SELECT segments_json FROM meetings WHERE id=?1",
        params![id],
        |row| row.get::<_, Option<String>>(0),
    )
    .map_err(Into::into)
}

/// Apply a post-save transcript edit: text, tokens, and the counts that
/// derive from them all change together. Summary/action items are left as
/// they were — a word fix rarely invalidates them, and regenerating would
/// cost an LLM run on every edit.
#[allow(clippy::too_many_arguments)]
pub fn update_meeting_text(
    conn: &Connection,
    id: i64,
    raw_text: &str,
    cleaned_text: &str,
    segments_json: &str,
    word_count: i64,
    uncertain_count: i64,
    confidence_pct: f64,
) -> Result<()> {
    conn.execute(
        "UPDATE meetings SET raw_text=?1, cleaned_text=?2, segments_json=?3,
            word_count=?4, uncertain_count=?5, confidence_pct=?6
         WHERE id=?7",
        params![raw_text, cleaned_text, segments_json, word_count, uncertain_count, confidence_pct, id],
    )?;
    Ok(())
}

pub fn delete_meeting(conn: &Connection, id: i64) -> Result<()> {
    conn.execute("DELETE FROM meeting_chunks WHERE meeting_id=?1", params![id])?;
    conn.execute("DELETE FROM meetings WHERE id=?1", params![id])?;
    Ok(())
}

/// Replaces a meeting's chunk index with `chunks` (in document order).
/// Idempotent: re-indexing a meeting first drops its old chunks, so a
/// backfill retry never duplicates rows.
pub fn replace_meeting_chunks(
    conn: &Connection,
    meeting_id: i64,
    chunks: &[(String, Vec<u8>)],
) -> Result<()> {
    conn.execute("DELETE FROM meeting_chunks WHERE meeting_id=?1", params![meeting_id])?;
    let mut stmt = conn.prepare(
        "INSERT INTO meeting_chunks (meeting_id, chunk_index, text, embedding)
         VALUES (?1, ?2, ?3, ?4)",
    )?;
    for (i, (text, embedding)) in chunks.iter().enumerate() {
        stmt.execute(params![meeting_id, i as i64, text, embedding])?;
    }
    Ok(())
}

/// Fetch for the brute-force similarity scan — (meeting_id, chunk_index,
/// text, embedding) for every indexed chunk. Text rides along because the
/// ranking is hybrid: cosine similarity plus a lexical term-match boost.
pub fn get_all_chunks(conn: &Connection) -> Result<Vec<(i64, i64, String, Vec<u8>)>> {
    let mut stmt =
        conn.prepare("SELECT meeting_id, chunk_index, text, embedding FROM meeting_chunks")?;
    let rows = stmt
        .query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Vec<u8>>(3)?,
            ))
        })?
        .filter_map(|r| r.ok())
        .collect();
    Ok(rows)
}

pub fn get_chunk_text(conn: &Connection, meeting_id: i64, chunk_index: i64) -> Result<String> {
    conn.query_row(
        "SELECT text FROM meeting_chunks WHERE meeting_id=?1 AND chunk_index=?2",
        params![meeting_id, chunk_index],
        |row| row.get(0),
    )
    .map_err(Into::into)
}

/// Meetings with no rows in meeting_chunks — i.e. not searchable. Covers
/// both meetings whose embedding failed at save time and meetings saved
/// before chunked indexing existed (including ones with a legacy whole-doc
/// `embedding` blob, which the chunk search no longer reads).
pub fn meeting_ids_without_chunks(conn: &Connection) -> Result<Vec<i64>> {
    let mut stmt = conn.prepare(
        "SELECT m.id FROM meetings m
         WHERE NOT EXISTS (SELECT 1 FROM meeting_chunks c WHERE c.meeting_id = m.id)
         ORDER BY m.id",
    )?;
    let rows = stmt
        .query_map([], |row| row.get::<_, i64>(0))?
        .filter_map(|r| r.ok())
        .collect();
    Ok(rows)
}

/// A saved checkpoint, either mid-Whisper (`stage: "transcribing"`, partial
/// segments + where to resume decoding from) or post-Whisper/pre-cleanup
/// (`stage: "cleanup"`, a complete raw transcript ready to skip straight to
/// LLM cleanup). Keyed on audio_path so re-dropping the same file — or an
/// explicit Resume action — picks the checkpoint back up instead of
/// restarting from scratch.
pub struct Checkpoint {
    pub stage: String,
    pub result_json: String,
    pub resume_from_ms: Option<i64>,
    pub total_duration_ms: Option<i64>,
}

pub fn save_checkpoint(
    conn: &Connection,
    audio_path: &str,
    stage: &str,
    result_json: &str,
    resume_from_ms: Option<i64>,
    total_duration_ms: Option<i64>,
) -> Result<()> {
    let created_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs().to_string())
        .unwrap_or_default();
    conn.execute(
        "INSERT INTO checkpoints (audio_path, stage, result_json, resume_from_ms, total_duration_ms, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT(audio_path) DO UPDATE SET
            stage=excluded.stage,
            result_json=excluded.result_json,
            resume_from_ms=excluded.resume_from_ms,
            total_duration_ms=excluded.total_duration_ms,
            created_at=excluded.created_at",
        params![audio_path, stage, result_json, resume_from_ms, total_duration_ms, created_at],
    )?;
    Ok(())
}

pub fn get_checkpoint(conn: &Connection, audio_path: &str) -> Result<Option<Checkpoint>> {
    conn.query_row(
        "SELECT stage, result_json, resume_from_ms, total_duration_ms FROM checkpoints WHERE audio_path=?1",
        params![audio_path],
        |row| {
            Ok(Checkpoint {
                stage: row.get(0)?,
                result_json: row.get(1)?,
                resume_from_ms: row.get(2)?,
                total_duration_ms: row.get(3)?,
            })
        },
    )
    .map(Some)
    .or_else(|e| match e {
        rusqlite::Error::QueryReturnedNoRows => Ok(None),
        e => Err(e.into()),
    })
}

pub fn delete_checkpoint(conn: &Connection, audio_path: &str) -> Result<()> {
    conn.execute("DELETE FROM checkpoints WHERE audio_path=?1", params![audio_path])?;
    Ok(())
}

/// Every live (non-dismissed) checkpoint — the user can switch to a new
/// transcription at any point, so unfinished ones need to stay discoverable
/// beyond the single "last file" slot the frontend remembers.
pub struct CheckpointSummary {
    pub audio_path: String,
    pub stage: String,
    pub resume_from_ms: Option<i64>,
    pub total_duration_ms: Option<i64>,
}

pub fn list_checkpoints(conn: &Connection) -> Result<Vec<CheckpointSummary>> {
    let mut stmt = conn.prepare(
        "SELECT audio_path, stage, resume_from_ms, total_duration_ms FROM checkpoints
         WHERE audio_path NOT IN (SELECT audio_path FROM dismissed_recordings)
         ORDER BY created_at DESC",
    )?;
    let rows = stmt
        .query_map([], |row| {
            Ok(CheckpointSummary {
                audio_path: row.get(0)?,
                stage: row.get(1)?,
                resume_from_ms: row.get(2)?,
                total_duration_ms: row.get(3)?,
            })
        })?
        .filter_map(|r| r.ok())
        .collect();
    Ok(rows)
}

/// Marks a recording as "stop prompting me about this" — the resume/retry
/// banner heuristics treat any unsaved recording (or live checkpoint) as
/// unfinished work, and a user who deliberately walked away from one needs
/// that dismissal to survive restarts and rebuilds. localStorage can't do
/// that (dev and packaged builds run on different webview origins), so it
/// lives here in the DB.
pub fn dismiss_recording(conn: &Connection, audio_path: &str) -> Result<()> {
    let dismissed_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs().to_string())
        .unwrap_or_default();
    conn.execute(
        "INSERT OR REPLACE INTO dismissed_recordings (audio_path, dismissed_at) VALUES (?1, ?2)",
        params![audio_path, dismissed_at],
    )?;
    Ok(())
}

pub fn is_recording_dismissed(conn: &Connection, audio_path: &str) -> Result<bool> {
    let count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM dismissed_recordings WHERE audio_path=?1",
        params![audio_path],
        |row| row.get(0),
    )?;
    Ok(count > 0)
}

const ASK_HISTORY_LIMIT: i64 = 50;

pub fn save_ask_history(conn: &Connection, question: &str, answer: &str, citations_json: &str) -> Result<()> {
    let created_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs().to_string())
        .unwrap_or_default();
    conn.execute(
        "INSERT INTO ask_history (question, answer, citations_json, created_at) VALUES (?1, ?2, ?3, ?4)",
        params![question, answer, citations_json, created_at],
    )?;
    // Keep the table from growing unbounded — only the most recent
    // ASK_HISTORY_LIMIT entries are ever shown anyway.
    conn.execute(
        "DELETE FROM ask_history WHERE id NOT IN (
            SELECT id FROM ask_history ORDER BY id DESC LIMIT ?1
        )",
        params![ASK_HISTORY_LIMIT],
    )?;
    Ok(())
}

pub fn list_ask_history(conn: &Connection) -> Result<Vec<AskHistoryEntry>> {
    let mut stmt = conn.prepare(
        "SELECT id, question, answer, citations_json, created_at
         FROM ask_history ORDER BY id DESC LIMIT ?1",
    )?;
    let rows = stmt
        .query_map(params![ASK_HISTORY_LIMIT], |row| {
            Ok(AskHistoryEntry {
                id: row.get(0)?,
                question: row.get(1)?,
                answer: row.get(2)?,
                citations_json: row.get(3)?,
                created_at: row.get(4)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn build_llm_glossary(conn: &Connection) -> Result<String> {
    let entries = list_entries(conn)?;
    if entries.is_empty() {
        return Ok(String::new());
    }
    let lines: Vec<String> = entries
        .iter()
        .map(|e| {
            if let Some(notes) = &e.notes {
                format!("- {} = {} ({})", e.term, e.expansion, notes)
            } else {
                format!("- {} = {}", e.term, e.expansion)
            }
        })
        .collect();
    Ok(lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_db(name: &str) -> Connection {
        let dir = std::env::temp_dir().join(format!("neemo_db_test_{}_{}", name, std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.db");
        std::fs::remove_file(&path).ok();
        open(&path).unwrap()
    }

    #[test]
    fn upsert_entry_inserts_new_and_updates_existing_case_insensitively() {
        let db = test_db("glossary_upsert");
        let updated_first = upsert_entry(&db, "TacFi", "TacFi", Some("fintech product")).unwrap();
        assert!(!updated_first, "first upsert of a new term should insert");

        // Re-importing the same term with different casing and a refined
        // note should update the existing row, not create a second one.
        let updated_second = upsert_entry(&db, "tacfi", "TacFi", Some("core product, often misheard")).unwrap();
        assert!(updated_second, "re-import of an existing term (any case) should update");

        let entries = list_entries(&db).unwrap();
        assert_eq!(entries.len(), 1, "should still be exactly one row, not a duplicate");
        assert_eq!(entries[0].notes.as_deref(), Some("core product, often misheard"));
    }

    #[test]
    fn corrections_upsert_and_rank_by_frequency() {
        let db = test_db("corr");
        record_correction(&db, " Appfit", "APFIT").unwrap();
        record_correction(&db, "appfit,", "APFIT").unwrap(); // same word, other casing/punct? original differs → separate row
        record_correction(&db, " Appfit", "APFIT").unwrap(); // bump the first
        record_correction(&db, "kubernetes", "Kubernetes").unwrap(); // real casing fix keeps
        record_correction(&db, "same", "same").unwrap(); // no-op: nothing learned
        record_correction(&db, "junk", "???").unwrap(); // no alphanumeric → ignored

        let terms = list_correction_terms(&db, 10).unwrap();
        assert!(terms.contains(&"APFIT".to_string()));
        assert!(terms.contains(&"Kubernetes".to_string()));
        assert!(!terms.contains(&"same".to_string()));
        assert!(!terms.contains(&"???".to_string()));
        // Most-corrected first.
        assert_eq!(terms[0], "APFIT");
    }

    #[test]
    fn whisper_prompt_merges_glossary_and_learned_terms() {
        let db = test_db("prompt");
        assert_eq!(build_whisper_prompt(&db).unwrap(), "");

        add_entry(&db, "NeemO", "the app", None).unwrap();
        record_correction(&db, "appfit", "APFIT").unwrap();
        record_correction(&db, "neemo", "NeemO").unwrap(); // dup of glossary term → not repeated

        let prompt = build_whisper_prompt(&db).unwrap();
        assert!(prompt.contains("NeemO"), "{prompt}");
        assert!(prompt.contains("APFIT"), "{prompt}");
        assert_eq!(prompt.matches("NeemO").count(), 1, "{prompt}");
    }

    #[test]
    fn meeting_segments_roundtrip() {
        let db = test_db("segs");
        let rec = save_meeting(&db, "m", "2026-07-19T00:00:00Z", None, "raw", "clean", 0, 1, 100.0, None, None).unwrap();
        assert_eq!(get_meeting_segments_json(&db, rec.id).unwrap(), None);
        set_meeting_segments(&db, rec.id, "[{\"start_ms\":0}]").unwrap();
        assert_eq!(
            get_meeting_segments_json(&db, rec.id).unwrap().as_deref(),
            Some("[{\"start_ms\":0}]")
        );
    }
}
