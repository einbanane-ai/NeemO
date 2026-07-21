/// Bulk glossary import: parses a Markdown table (the format an external
/// cloud AI is asked to produce via the "Import from AI" prompt template)
/// into glossary rows. Deliberately tolerant of stray prose around the
/// table — a pasted LLM response often has a sentence before or after it
/// despite being asked not to include one.
pub struct ParsedGlossaryEntry {
    pub term: String,
    pub expansion: String,
    pub notes: Option<String>,
}

/// Returns the parsed entries plus a count of table rows that were present
/// but unusable (missing a term or expansion), so the caller can report a
/// non-zero skip count instead of silently dropping rows.
pub fn parse_markdown_table(markdown: &str) -> (Vec<ParsedGlossaryEntry>, usize) {
    let mut entries = Vec::new();
    let mut skipped = 0;
    // A "table" is a contiguous run of "|"-prefixed lines — a model that
    // splits output into several batches (e.g. one table per category)
    // shouldn't have its later headers parsed as data, so this resets
    // per-run rather than only skipping the very first line seen.
    let mut in_table = false;
    let mut row_in_table = 0usize;

    for line in markdown.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('|') {
            in_table = false;
            continue;
        }
        if !in_table {
            in_table = true;
            row_in_table = 0;
        }
        row_in_table += 1;

        let cells: Vec<String> = trimmed
            .trim_start_matches('|')
            .trim_end_matches('|')
            .split('|')
            .map(|c| c.trim().to_string())
            .collect();
        if cells.len() < 2 {
            continue;
        }
        // The header row's own cells ("Term", "Expansion", ...) look like
        // valid data otherwise, so skip the first row of each table.
        if row_in_table == 1 {
            continue;
        }
        // The markdown separator row ("---|---|---" or ":--|--:" etc.) —
        // every cell is made up of only dashes, colons, and spaces.
        let is_separator = cells
            .iter()
            .all(|c| !c.is_empty() && c.chars().all(|ch| ch == '-' || ch == ':' || ch.is_whitespace()));
        if is_separator {
            continue;
        }

        let term = cells.first().cloned().unwrap_or_default();
        let expansion = cells.get(1).cloned().unwrap_or_default();
        let notes = cells.get(2).map(|s| s.trim()).filter(|s| !s.is_empty() && *s != "-");

        if term.is_empty() || expansion.is_empty() {
            skipped += 1;
            continue;
        }
        entries.push(ParsedGlossaryEntry {
            term,
            expansion,
            notes: notes.map(str::to_string),
        });
    }

    (entries, skipped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_well_formed_table() {
        let md = "\
| Term | Expansion | Notes |
|------|-----------|-------|
| SOW | Statement of Work | Used in every contract |
| TacFi | TacFi | Sounds like \"tack fee\" |
";
        let (entries, skipped) = parse_markdown_table(md);
        assert_eq!(skipped, 0);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].term, "SOW");
        assert_eq!(entries[0].expansion, "Statement of Work");
        assert_eq!(entries[0].notes.as_deref(), Some("Used in every contract"));
        assert_eq!(entries[1].term, "TacFi");
        assert_eq!(entries[1].notes.as_deref(), Some("Sounds like \"tack fee\""));
    }

    #[test]
    fn tolerates_surrounding_prose_and_missing_notes_column() {
        let md = "\
Here is your glossary:

| Term | Expansion |
| --- | --- |
| API | Application Programming Interface |

Let me know if you need more!
";
        let (entries, skipped) = parse_markdown_table(md);
        assert_eq!(skipped, 0);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].term, "API");
        assert_eq!(entries[0].notes, None);
    }

    #[test]
    fn empty_or_dash_notes_cell_becomes_none() {
        let md = "\
| Term | Expansion | Notes |
|---|---|---|
| ACK | Acknowledgement | - |
| SLA | Service Level Agreement |  |
";
        let (entries, _) = parse_markdown_table(md);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].notes, None);
        assert_eq!(entries[1].notes, None);
    }

    #[test]
    fn rows_missing_term_or_expansion_are_counted_as_skipped() {
        let md = "\
| Term | Expansion | Notes |
|---|---|---|
| | Missing term | oops |
| Orphan |  | oops |
| Good | Fine | ok |
";
        let (entries, skipped) = parse_markdown_table(md);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].term, "Good");
        assert_eq!(skipped, 2);
    }

    #[test]
    fn no_table_at_all_yields_nothing() {
        let (entries, skipped) = parse_markdown_table("Sorry, I don't have enough context to build a list.");
        assert!(entries.is_empty());
        assert_eq!(skipped, 0);
    }

    #[test]
    fn multiple_separate_tables_are_all_parsed() {
        // A model that ignores "one table" and splits output into sections
        // shouldn't lose the second batch of terms.
        let md = "\
| Term | Expansion |
|---|---|
| A | Alpha |

Some other text here.

| Term | Expansion |
|---|---|
| B | Beta |
";
        let (entries, _) = parse_markdown_table(md);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].term, "A");
        assert_eq!(entries[1].term, "B");
    }
}
