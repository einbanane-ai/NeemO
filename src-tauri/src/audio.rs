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

/// Extract a slice of the original 16kHz PCM as a base64-encoded WAV for playback.
pub fn extract_segment_wav(samples_16k: &[f32], start_ms: i64, end_ms: i64) -> Result<String> {
    let pad_ms = 150i64;
    let start = ((start_ms - pad_ms).max(0) as usize * TARGET_SAMPLE_RATE / 1000)
        .min(samples_16k.len());
    let end = (((end_ms + pad_ms) as usize * TARGET_SAMPLE_RATE / 1000) + 1).min(samples_16k.len());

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
    Ok(STANDARD.encode(cursor.into_inner()))
}
