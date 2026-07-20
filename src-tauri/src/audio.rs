use anyhow::{anyhow, Result};
use rubato::{FftFixedIn, Resampler};
use std::path::Path;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

const TARGET_SAMPLE_RATE: usize = 16000;

pub fn decode_to_pcm(path: &Path) -> Result<Vec<f32>> {
    let file = std::fs::File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| anyhow!("Unsupported audio format: {e}"))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL)
        .ok_or_else(|| anyhow!("No audio track found"))?;

    let track_id = track.id;
    let codec_params = track.codec_params.clone();
    let input_sample_rate = codec_params.sample_rate.unwrap_or(44100) as usize;
    let channels = codec_params.channels.map(|c| c.count()).unwrap_or(2);

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|e| anyhow!("Failed to create decoder: {e}"))?;

    let mut interleaved: Vec<f32> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(_) => break,
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(_) => continue,
        };
        let mut sample_buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, *decoded.spec());
        sample_buf.copy_interleaved_ref(decoded);
        interleaved.extend_from_slice(sample_buf.samples());
    }

    // Downmix to mono
    let mono: Vec<f32> = if channels > 1 {
        interleaved
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    } else {
        interleaved
    };

    // Resample to 16kHz if needed
    if input_sample_rate == TARGET_SAMPLE_RATE {
        return Ok(mono);
    }

    resample(mono, input_sample_rate, TARGET_SAMPLE_RATE)
}

fn resample(input: Vec<f32>, from_rate: usize, to_rate: usize) -> Result<Vec<f32>> {
    let chunk = 1024;
    let mut resampler = FftFixedIn::<f32>::new(from_rate, to_rate, chunk, 2, 1)
        .map_err(|e| anyhow!("Resampler init failed: {e}"))?;

    let mut output: Vec<f32> = Vec::with_capacity(input.len() * to_rate / from_rate + 1024);

    // Pad input to an exact multiple of chunk so every call to process() is full-sized
    let mut padded_input = input;
    let pad_to = ((padded_input.len() + chunk - 1) / chunk) * chunk;
    padded_input.resize(pad_to, 0.0);

    for chunk_slice in padded_input.chunks(chunk) {
        let waves_in: Vec<Vec<f32>> = vec![chunk_slice.to_vec()];
        let waves_out = resampler
            .process(&waves_in, None)
            .map_err(|e| anyhow!("Resampler error: {e}"))?;
        output.extend_from_slice(&waves_out[0]);
    }

    Ok(output)
}

/// How much leading audio to keep before the detected speech onset — enough
/// for a natural attack, not enough to register as dead air.
const ONSET_LEAD_MS: usize = 80;

/// A silence run this long between speech is a real inter-word gap, not a
/// stop consonant's brief closure inside a word.
const GAP_WINDOWS: usize = 10; // 10 × 10ms

/// After cutting to a post-gap onset, at least this much clip must remain —
/// otherwise the "gap" was the trailing silence after the target word (the
/// clip started on the word itself) and cutting would skip the word.
const MIN_TARGET_WINDOWS: usize = 30; // 300ms

/// Offset (in samples) of the target word's onset in `samples`, minus a
/// short lead.
///
/// Word spans lean early on purpose: a word's start is where the previous
/// word ended (DTW alignment), plus playback pads 150ms — so a clip opens
/// with either dead air or the tail end of the previous word. Detect speech
/// by RMS energy over 10ms windows (silence = quieter than 3× the clip's
/// noise floor, or 5% of its peak):
/// - clip opens silent → trim to the first onset;
/// - clip opens mid-speech with a real silence gap after it → that opening
///   is the previous word's tail: trim to the onset after the gap;
/// - clip opens mid-speech with no gap (fluent speech) → there is no
///   acoustic boundary to cut at; keep everything.
fn speech_onset_offset(samples: &[f32], sample_rate: usize) -> usize {
    let win = sample_rate / 100;
    if win == 0 || samples.len() < win {
        return 0;
    }
    let rms: Vec<f32> = samples
        .chunks(win)
        .map(|w| (w.iter().map(|s| s * s).sum::<f32>() / w.len() as f32).sqrt())
        .collect();
    let peak = rms.iter().cloned().fold(0.0f32, f32::max);
    if peak < 1e-4 {
        return 0;
    }
    // Noise floor = the quietest fifth of windows; robust against clips that
    // are mostly speech, where a mean would overshoot.
    let mut sorted = rms.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let floor = sorted[sorted.len() / 5];
    let threshold = (floor * 3.0).max(peak * 0.05);
    let lead = ONSET_LEAD_MS * sample_rate / 1000;

    let Some(first_speech) = rms.iter().position(|&r| r >= threshold) else {
        // All windows below threshold (uniform level, e.g. wall-to-wall
        // speech pushed the floor up to the peak) — don't trim anything.
        return 0;
    };
    if first_speech > 0 {
        return (first_speech * win).saturating_sub(lead);
    }

    // Opens mid-speech: skip the previous word's tail if (and only if) a
    // genuine gap separates it from enough remaining audio to be the word.
    let mut i = 0;
    while i < rms.len() && rms[i] >= threshold {
        i += 1;
    }
    loop {
        let gap_start = i;
        while i < rms.len() && rms[i] < threshold {
            i += 1;
        }
        if i >= rms.len() {
            // Silence to the end — the opening speech was the word itself.
            return 0;
        }
        if i - gap_start >= GAP_WINDOWS {
            if rms.len() - i < MIN_TARGET_WINDOWS {
                return 0;
            }
            return (i * win).saturating_sub(lead);
        }
        // Brief dip (a stop consonant, not a word gap) — skip the following
        // speech run and keep scanning.
        while i < rms.len() && rms[i] >= threshold {
            i += 1;
        }
        if i >= rms.len() {
            return 0;
        }
    }
}

/// The sample range playback actually uses for a word span: padded 150ms on
/// each side, with leading silence trimmed off. Split out from
/// extract_segment_wav so tests can measure where a clip effectively begins.
pub fn playback_slice_bounds(samples_16k: &[f32], start_ms: i64, end_ms: i64) -> (usize, usize) {
    let pad_ms = 150i64;
    let start = ((start_ms - pad_ms).max(0) as usize * TARGET_SAMPLE_RATE / 1000)
        .min(samples_16k.len());
    let end = (((end_ms + pad_ms) as usize * TARGET_SAMPLE_RATE / 1000) + 1).min(samples_16k.len());
    let start = start + speech_onset_offset(&samples_16k[start..end], TARGET_SAMPLE_RATE);
    (start, end)
}

/// Extract a slice of the original 16kHz PCM as a base64-encoded WAV for
/// playback, plus where that clip actually begins in the recording (after
/// padding/onset-trim) — the frontend needs the real offset to map the
/// clip's playback position back to transcript time for follow-along
/// highlighting.
pub fn extract_segment_wav(samples_16k: &[f32], start_ms: i64, end_ms: i64) -> Result<(String, i64)> {
    let (start, end) = playback_slice_bounds(samples_16k, start_ms, end_ms);
    let clip_start_ms = (start * 1000 / TARGET_SAMPLE_RATE) as i64;
    let slice = &samples_16k[start..end];

    let mut cursor = std::io::Cursor::new(Vec::new());
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: TARGET_SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(&mut cursor, spec)?;
    for &s in slice {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        writer.write_sample(v)?;
    }
    writer.finalize()?;

    use base64::{Engine as _, engine::general_purpose::STANDARD};
    Ok((STANDARD.encode(cursor.into_inner()), clip_start_ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: usize = 16_000;

    fn tone(ms: usize, amp: f32) -> Vec<f32> {
        (0..ms * SR / 1000)
            .map(|i| amp * (i as f32 * 2.0 * std::f32::consts::PI * 220.0 / SR as f32).sin())
            .collect()
    }

    fn noise(ms: usize, amp: f32) -> Vec<f32> {
        // Deterministic pseudo-noise; rand isn't a dependency.
        (0..ms * SR / 1000)
            .map(|i| amp * ((i * 2654435761) % 2000) as f32 / 1000.0 - amp)
            .collect()
    }

    #[test]
    fn onset_zero_for_pure_silence() {
        assert_eq!(speech_onset_offset(&vec![0.0; SR], SR), 0);
        assert_eq!(speech_onset_offset(&noise(1000, 0.00005), SR), 0);
    }

    #[test]
    fn onset_zero_when_speech_starts_immediately() {
        assert_eq!(speech_onset_offset(&tone(800, 0.3), SR), 0);
    }

    #[test]
    fn onset_trims_leading_silence_but_keeps_short_lead() {
        let mut clip = noise(500, 0.001);
        clip.extend(tone(600, 0.3));
        let offset = speech_onset_offset(&clip, SR);
        let expected = (500 - ONSET_LEAD_MS) * SR / 1000;
        let tolerance = 30 * SR / 1000;
        assert!(
            (offset as i64 - expected as i64).unsigned_abs() as usize <= tolerance,
            "offset {offset} not within {tolerance} of {expected}"
        );
    }

    #[test]
    fn onset_never_exceeds_clip_length() {
        let clip = noise(200, 0.001);
        assert!(speech_onset_offset(&clip, SR) <= clip.len());
        let short = tone(5, 0.3);
        assert_eq!(speech_onset_offset(&short, SR), 0);
    }

    #[test]
    fn onset_skips_previous_words_tail_across_a_gap() {
        // DTW word spans start at the previous word's end, so a padded clip
        // opens with that word's tail — the onset must jump the gap to the
        // target word instead of keeping the neighbor's audio.
        let mut clip = tone(200, 0.3); // previous word's tail
        clip.extend(noise(300, 0.0005)); // inter-word gap
        clip.extend(tone(500, 0.3)); // target word
        clip.extend(vec![0.0; 150 * SR / 1000]); // trailing pad
        let offset = speech_onset_offset(&clip, SR);
        let expected = (500 - ONSET_LEAD_MS) * SR / 1000;
        let tolerance = 30 * SR / 1000;
        assert!(
            (offset as i64 - expected as i64).unsigned_abs() as usize <= tolerance,
            "offset {offset} not within {tolerance} of {expected}"
        );
    }

    #[test]
    fn onset_keeps_clip_that_already_starts_on_the_target_word() {
        // A span that overshot *into* the word: the first gap found is the
        // trailing silence, and what follows (a sliver of the next word) is
        // too short to be the target — cutting would skip the word entirely.
        let mut clip = tone(400, 0.3); // target word, clip starts inside it
        clip.extend(noise(300, 0.0005)); // trailing gap
        clip.extend(tone(120, 0.3)); // sliver of the next word from padding
        assert_eq!(speech_onset_offset(&clip, SR), 0);
    }
}
