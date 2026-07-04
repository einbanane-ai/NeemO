use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiarizedSegment {
    pub start_ms: i64,
    pub end_ms: i64,
    pub speaker: String, // e.g. "speaker_00"
}

/// Writes `samples_16k` to a temp WAV (sherpa-onnx's diarization CLI requires
/// a real file — it calls ReadWave internally) and runs the offline
/// diarization binary against it. CPU embedding provider — confirmed fast
/// enough (RTF ~0.05 in testing) and avoids a third concurrent Metal GPU
/// consumer alongside whisper and llama, both of which have hit real OOM
/// this session.
pub fn run(
    samples_16k: &[f32],
    sherpa_bin: &Path,
    segmentation_model: &Path,
    embedding_model: &Path,
) -> Result<Vec<DiarizedSegment>> {
    let tmp = tempfile::Builder::new().suffix(".wav").tempfile()?;
    write_wav(samples_16k, tmp.path())?;

    let output = Command::new(sherpa_bin)
        .args([
            "--clustering.cluster-threshold=0.90".to_string(),
            format!("--segmentation.pyannote-model={}", segmentation_model.display()),
            format!("--embedding.model={}", embedding_model.display()),
            tmp.path().display().to_string(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| anyhow!("Failed to run sherpa-onnx diarization: {e}"))?;

    if !output.status.success() {
        return Err(anyhow!(
            "Diarization failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    parse_diarization_output(&String::from_utf8_lossy(&output.stdout))
}

// Format confirmed against real sherpa-onnx C++ source and a real test run:
// snprintf(..., "%.3f -- %.3f speaker_%02d", start_, end_, speaker_);
// e.g. "0.031 -- 5.819 speaker_01". The config dump and "Started" line that
// precede the results on stdout don't match this 4-token shape, so they're
// naturally skipped rather than assumed to be at a fixed offset.
fn parse_diarization_output(stdout: &str) -> Result<Vec<DiarizedSegment>> {
    let mut segments = Vec::new();
    for line in stdout.lines() {
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() != 4 || toks[1] != "--" || !toks[3].starts_with("speaker_") {
            continue;
        }
        let (Ok(start_s), Ok(end_s)) = (toks[0].parse::<f64>(), toks[2].parse::<f64>()) else {
            continue;
        };
        segments.push(DiarizedSegment {
            start_ms: (start_s * 1000.0).round() as i64,
            end_ms: (end_s * 1000.0).round() as i64,
            speaker: toks[3].to_string(),
        });
    }
    if segments.is_empty() {
        return Err(anyhow!("Diarization produced no speaker segments"));
    }
    Ok(segments)
}

fn write_wav(samples_16k: &[f32], path: &Path) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in samples_16k {
        writer.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

/// One representative (longest) segment per unique speaker cluster — for
/// the clearest audio sample when asking the user to name each speaker.
pub fn representative_clips(segments: &[DiarizedSegment]) -> Vec<DiarizedSegment> {
    let mut best: HashMap<&str, &DiarizedSegment> = HashMap::new();
    for seg in segments {
        best.entry(seg.speaker.as_str())
            .and_modify(|cur| {
                if (seg.end_ms - seg.start_ms) > (cur.end_ms - cur.start_ms) {
                    *cur = seg;
                }
            })
            .or_insert(seg);
    }
    let mut clips: Vec<DiarizedSegment> = best.into_values().cloned().collect();
    clips.sort_by(|a, b| a.speaker.cmp(&b.speaker));
    clips
}

/// Assigns each whisper segment to whichever diarization segment it overlaps
/// most with (the two come from independent models, so boundaries won't
/// match exactly), then merges consecutive same-speaker whisper segments
/// into "turns". Segments with no diarization overlap (coverage gap) inherit
/// the previous turn's speaker rather than starting a spurious new one.
pub fn merge_speaker_labels(
    whisper_segments: &[crate::transcribe::TranscriptSegment],
    diarization_segments: &[DiarizedSegment],
    speaker_names: &HashMap<String, String>,
) -> String {
    let resolve = |cluster: &str| {
        speaker_names
            .get(cluster)
            .cloned()
            .unwrap_or_else(|| cluster.to_string())
    };

    let mut turns: Vec<(String, Vec<String>)> = Vec::new();
    let mut last_speaker: Option<String> = None;

    for ws in whisper_segments {
        let best = diarization_segments.iter().max_by_key(|d| {
            (d.end_ms.min(ws.end_ms) - d.start_ms.max(ws.start_ms)).max(0)
        });
        let speaker = match best {
            Some(d) if d.end_ms.min(ws.end_ms) > d.start_ms.max(ws.start_ms) => resolve(&d.speaker),
            _ => last_speaker.clone().unwrap_or_else(|| "Unknown".to_string()),
        };
        last_speaker = Some(speaker.clone());

        let text = ws.text.trim().to_string();
        if text.is_empty() {
            continue;
        }
        match turns.last_mut() {
            Some((s, texts)) if *s == speaker => texts.push(text),
            _ => turns.push((speaker, vec![text])),
        }
    }

    turns
        .into_iter()
        .map(|(speaker, texts)| format!("{speaker}: {}", texts.join(" ")))
        .collect::<Vec<_>>()
        .join("\n\n")
}
