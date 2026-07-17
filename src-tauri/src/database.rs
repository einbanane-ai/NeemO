use anyhow::Result;
use rusqlite::{Connection, params};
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

pub fn build_whisper_prompt(conn: &Connection) -> Result<String> {
    let entries = list_entries(conn)?;
    if entries.is_empty() {
        return Ok(String::new());
    }
    let terms: Vec<String> = entries.iter().map(|e| e.term.clone()).collect();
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
