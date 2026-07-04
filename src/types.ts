export interface WordToken {
  text: string;
  start_ms: number;
  end_ms: number;
  confidence: number;
  uncertain: boolean;
}

export interface TranscriptSegment {
  text: string;
  start_ms: number;
  end_ms: number;
  tokens: WordToken[];
}

export interface OmittedRange {
  start_ms: number;
  end_ms: number;
  dropped_segments: number;
}

export interface TranscriptionResult {
  segments: TranscriptSegment[];
  raw_text: string;
  uncertain_count: number;
  omitted_ranges: OmittedRange[];
}

export interface GlossaryEntry {
  id: number;
  term: string;
  expansion: string;
  notes: string | null;
}

export interface MeetingSummary {
  id: number;
  label: string;
  created_at: string;
  confidence_pct: number;
  uncertain_count: number;
  word_count: number;
}

export interface MeetingRecord extends MeetingSummary {
  audio_path: string | null;
  raw_text: string;
  cleaned_text: string;
  summary: string | null;
  action_items: string | null;
}

export interface MeetingCitation {
  id: number;
  label: string;
  similarity: number;
}

export interface AskResponse {
  answer: string;
  citations: MeetingCitation[];
}

export interface AskHistoryEntry {
  id: number;
  question: string;
  answer: string;
  citations: MeetingCitation[];
  created_at: string;
}

export interface DiarizedSegment {
  start_ms: number;
  end_ms: number;
  speaker: string;
}

export interface DiarizationResponse {
  segments: DiarizedSegment[];
  clips: DiarizedSegment[];
}
