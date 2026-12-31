pub const SAMPLE_RATE: u32 = 16_000;
pub const MAX_SECONDS: usize = 7200;
const MAX_SAMPLES: usize = SAMPLE_RATE as usize * MAX_SECONDS;

/// Decodes WAV (PCM 8/16/24/32, float 32/64; mono or stereo; any rate) to 16 kHz mono f32.
/// Other containers/codecs fall back to an external `ffmpeg` executable when it is on PATH.
pub fn decode(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return decode_wav(bytes);
    }
    decode_with_ffmpeg(bytes)
}

fn decode_wav(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let mut position = 12usize;
    let mut format: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<&[u8]> = None;
    while position + 8 <= bytes.len() {
        let id = &bytes[position..position + 4];
        let size = u32::from_le_bytes(bytes[position + 4..position + 8].try_into().unwrap()) as usize;
        let body_start = position + 8;
        let body_end = body_start.saturating_add(size).min(bytes.len());
        if id == b"fmt " && body_end - body_start >= 16 {
            let body = &bytes[body_start..body_end];
            let mut tag = u16::from_le_bytes([body[0], body[1]]);
            let channels = u16::from_le_bytes([body[2], body[3]]);
            let rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            let bits = u16::from_le_bytes([body[14], body[15]]);
            if tag == 0xFFFE && body.len() >= 26 {
                tag = u16::from_le_bytes([body[24], body[25]]);
            }
            format = Some((tag, channels, rate, bits));
        } else if id == b"data" && data.is_none() {
            data = Some(&bytes[body_start..body_end]);
        }
        position = body_start.saturating_add(size).saturating_add(size & 1);
    }
    let (tag, channels, rate, bits) = format.ok_or("WAV: missing format chunk")?;
    let data = data.ok_or("WAV: missing data chunk")?;
    if channels == 0 || channels > 2 || rate == 0 {
        return Err("WAV: unsupported channel count or sample rate".into());
    }
    let bytes_per_sample = (bits as usize) / 8;
    let frame_bytes = bytes_per_sample * channels as usize;
    if frame_bytes == 0 || data.len() < frame_bytes {
        return Err("WAV: empty or invalid audio data".into());
    }
    let frames = data.len() / frame_bytes;
    if exceeds_max_seconds(frames, rate) {
        return Err(format!("audio is longer than {MAX_SECONDS} seconds"));
    }
    let mut mono = Vec::with_capacity(frames);
    for frame in 0..frames {
        let mut sum = 0f32;
        for channel in 0..channels as usize {
            let offset = frame * frame_bytes + channel * bytes_per_sample;
            let sample = match (tag, bits) {
                (1, 8) => (data[offset] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([data[offset], data[offset + 1]]) as f32 / 32_768.0,
                (1, 24) => {
                    let sign = if data[offset + 2] & 0x80 != 0 { 0xFF } else { 0x00 };
                    let raw = i32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], sign]);
                    (raw >> 8) as f32 / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([
                        data[offset],
                        data[offset + 1],
                        data[offset + 2],
                        data[offset + 3],
                    ]) as f32
                        / 2_147_483_648.0
                }
                (3, 32) => f32::from_le_bytes([
                    data[offset],
                    data[offset + 1],
                    data[offset + 2],
                    data[offset + 3],
                ]),
                (3, 64) => f64::from_le_bytes([
                    data[offset],
                    data[offset + 1],
                    data[offset + 2],
                    data[offset + 3],
                    data[offset + 4],
                    data[offset + 5],
                    data[offset + 6],
                    data[offset + 7],
                ]) as f32,
                _ => return Err(format!("WAV: unsupported format (tag {tag}, {bits}-bit)")),
            };
            sum += sample;
        }
        mono.push(sum / channels as f32);
    }
    resample(mono, rate, SAMPLE_RATE)
}

/// True when `frames` at `rate` Hz last longer than [`MAX_SECONDS`]. Pure, checked before
/// allocating the decoded buffer so an over-long WAV is refused with a 400 instead of an OOM.
fn exceeds_max_seconds(frames: usize, rate: u32) -> bool {
    rate == 0 || frames as f64 / rate as f64 > MAX_SECONDS as f64
}

/// Removes ffmpeg input files left in the temp directory by a killed process.
pub fn cleanup_stale_temp_files() {
    if let Ok(entries) = std::fs::read_dir(std::env::temp_dir()) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("tinyasr-") && name.ends_with(".input") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
}

fn resample(mono: Vec<f32>, rate: u32, target: u32) -> Result<Vec<f32>, String> {
    if rate == target {
        if mono.len() > MAX_SAMPLES {
            return Err(format!("audio is longer than {MAX_SECONDS} seconds"));
        }
        return Ok(mono);
    }
    let ratio = rate as f64 / target as f64;
    let out_len = (mono.len() as f64 / ratio).round() as usize;
    if out_len > MAX_SAMPLES {
        return Err(format!("audio is longer than {MAX_SECONDS} seconds"));
    }
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let source = i as f64 * ratio;
        let index = source.floor() as usize;
        let fraction = (source - index as f64) as f32;
        let a = mono.get(index).copied().unwrap_or(0.0);
        let b = mono.get(index + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * fraction);
    }
    Ok(out)
}

fn decode_with_ffmpeg(bytes: &[u8]) -> Result<Vec<f32>, String> {
    use std::io::Read;
    use std::process::Stdio;

    let unique = format!(
        "tinyasr-{}-{}.input",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let path = std::env::temp_dir().join(unique);
    std::fs::write(&path, bytes).map_err(|e| format!("temp file: {e}"))?;
    let mut child = match std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args(["-ac", "1", "-ar", "16000", "-f", "s16le", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(error) => {
            let _ = std::fs::remove_file(&path);
            if error.kind() == std::io::ErrorKind::NotFound {
                return Err("unsupported audio format: upload a WAV file or install ffmpeg".into());
            }
            return Err(format!("ffmpeg failed to start: {error}"));
        }
    };
    // Read stderr on its own thread so a chatty decoder cannot block the stdout loop.
    let stderr_reader = child
        .stderr
        .take()
        .map(|mut stderr| std::thread::spawn(move || {
            let mut detail = Vec::new();
            let _ = stderr.read_to_end(&mut detail);
            detail
        }));

    // Convert stdout to f32 as it arrives and stop at MAX_SAMPLES: a small compressed upload
    // must not expand an arbitrarily long PCM stream into RAM before the length check.
    let mut samples: Vec<f32> = Vec::new();
    let mut carry: Option<u8> = None;
    let mut too_long = false;
    if let Some(mut stdout) = child.stdout.take() {
        let mut buffer = [0u8; 65536];
        'read: loop {
            match stdout.read(&mut buffer) {
                Ok(0) => break,
                Ok(n) => {
                    let mut start = 0;
                    if let Some(low) = carry.take() {
                        if samples.len() >= MAX_SAMPLES {
                            too_long = true;
                            break 'read;
                        }
                        samples.push(i16::from_le_bytes([low, buffer[0]]) as f32 / 32_768.0);
                        start = 1;
                    }
                    let rest = &buffer[start..n];
                    let even = rest.len() & !1;
                    if samples.len() + even / 2 > MAX_SAMPLES {
                        too_long = true;
                        break 'read;
                    }
                    for pair in rest[..even].chunks_exact(2) {
                        samples.push(i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32_768.0);
                    }
                    if even < rest.len() {
                        carry = Some(rest[even]);
                    }
                }
                Err(_) => break,
            }
        }
    }
    if too_long {
        let _ = child.kill();
    }
    let status = child.wait();
    let _ = std::fs::remove_file(&path);
    let detail = stderr_reader
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    if too_long {
        return Err(format!("audio is longer than {MAX_SECONDS} seconds"));
    }
    let status = status.map_err(|e| format!("ffmpeg wait failed: {e}"))?;
    if !status.success() {
        let detail = String::from_utf8_lossy(&detail);
        return Err(format!("ffmpeg could not decode the audio: {}", detail.trim()));
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(samples: &[i16], rate: u32, channels: u16) -> Vec<u8> {
        let data_len = samples.len() * 2;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * channels as u32 * 2).to_le_bytes());
        out.extend_from_slice(&(channels * 2).to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data_len as u32).to_le_bytes());
        for s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn decodes_stereo_pcm16_to_mono() {
        let bytes = wav(&[1000, 3000, -1000, -3000], 16_000, 2);
        let samples = decode(&bytes).unwrap();
        assert_eq!(samples.len(), 2);
        assert!((samples[0] - 2000.0 / 32768.0).abs() < 1e-6);
        assert!((samples[1] + 2000.0 / 32768.0).abs() < 1e-6);
    }

    #[test]
    fn resamples_8k_to_16k() {
        let bytes = wav(&[0, 16384, 0, -16384], 8_000, 1);
        let samples = decode(&bytes).unwrap();
        assert!(samples.len() >= 6 && samples.len() <= 9);
        assert!(samples.iter().any(|s| *s > 0.4));
    }

    #[test]
    fn rejects_non_wav_without_ffmpeg_friendly_message() {
        let err = decode(b"not audio at all").unwrap_err();
        assert!(err.contains("WAV") || err.contains("ffmpeg"));
    }

    #[test]
    fn exceeds_max_seconds_checks_before_allocation() {
        assert!(!exceeds_max_seconds(SAMPLE_RATE as usize * MAX_SECONDS, SAMPLE_RATE));
        assert!(exceeds_max_seconds(SAMPLE_RATE as usize * MAX_SECONDS + 1, SAMPLE_RATE));
        assert!(exceeds_max_seconds(48_000 * (MAX_SECONDS + 1), 48_000));
        assert!(exceeds_max_seconds(1, 0));
    }
}
