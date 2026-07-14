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

/// Offset (in samples) of the first speech in `samples`, minus a short lead.
///
/// Whisper's word timestamps routinely place start_ms 200ms–1s before the
/// word is actually spoken (the silent gap before a word gets attributed to
/// the word itself), so playing the raw [start_ms, end_ms] slice opens with
/// dead air. Detect the onset by RMS energy over 10ms windows: anything
/// quieter than 3× the clip's noise floor (or 5% of its peak) is silence.
/// Returns 0 — no trim — when the clip starts with speech already, or is
/// silent throughout (nothing to anchor to).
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
    let Some(onset_win) = rms.iter().position(|&r| r >= threshold) else {
        // All windows below threshold (uniform level, e.g. wall-to-wall
        // speech pushed the floor up to the peak) — don't trim anything.
        return 0;
    };
    (onset_win * win).saturating_sub(ONSET_LEAD_MS * sample_rate / 1000)
}

/// Extract a slice of the original 16kHz PCM as a base64-encoded WAV for playback.
pub fn extract_segment_wav(samples_16k: &[f32], start_ms: i64, end_ms: i64) -> Result<String> {
    let pad_ms = 150i64;
    let start = ((start_ms - pad_ms).max(0) as usize * TARGET_SAMPLE_RATE / 1000)
        .min(samples_16k.len());
    let end = (((end_ms + pad_ms) as usize * TARGET_SAMPLE_RATE / 1000) + 1).min(samples_16k.len());

    let slice = &samples_16k[start..end];
    let slice = &slice[speech_onset_offset(slice, TARGET_SAMPLE_RATE)..];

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
    Ok(STANDARD.encode(cursor.into_inner()))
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
}
