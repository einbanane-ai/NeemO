import type { TranscriptionResult } from "../types";

/**
 * Apply a word correction (or removal, corrected === "") to a transcript.
 *
 * Tokens are joined with no separator, so a word's leading space lives in
 * its text — the correction must inherit it or the word glues to its
 * neighbor. tokIdx -1 means a token-less (coarse resumed) segment edited as
 * one block. raw_text is rebuilt from the patched tokens.
 */
export function applyTokenEdit(
  result: TranscriptionResult,
  segIdx: number,
  tokIdx: number,
  corrected: string
): TranscriptionResult {
  const segments = result.segments.map((seg, si) => {
    if (si !== segIdx) return seg;
    if (tokIdx === -1) return { ...seg, text: corrected };
    return {
      ...seg,
      tokens: seg.tokens.map((t, ti) =>
        ti !== tokIdx
          ? t
          : { ...t, text: corrected && /^\s/.test(t.text) ? ` ${corrected}` : corrected }
      ),
    };
  });
  const raw_text = segments
    .map((seg) =>
      seg.tokens.length > 0 ? seg.tokens.map((t) => t.text).join("").trim() : seg.text.trim()
    )
    .filter(Boolean)
    .join(" ");
  return { ...result, segments, raw_text };
}

/**
 * Best-effort patch of the LLM-cleaned text after a word edit, so the fix
 * shows without re-running cleanup. Regex-escaped: merged words can carry
 * punctuation ("Appfit,").
 */
export function patchCleanedText(cleaned: string, original: string, corrected: string): string {
  if (!cleaned) return cleaned;
  return cleaned
    .replace(
      new RegExp(`\\b${original.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "gi"),
      corrected
    )
    .replace(/[ \t]{2,}/g, " ")
    .replace(/\s+([,.;:!?])/g, "$1")
    .trim();
}
