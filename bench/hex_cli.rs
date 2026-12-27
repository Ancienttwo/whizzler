//! Benchmark-only Rust front end to the macOS Blood Hex ASR shim and FTS5.
//! This is not the full Hex desktop app. See hex_cli.sh for pinned inputs.
use std::{env, path::Path, ptr};

use color_eyre::eyre::{Result, ensure, eyre};

mod indexed;

// ABI from anomalyco/hex libs/hex_host/asr_shim.c at 45a1083032b7.
unsafe extern "C" {
    fn hex_asr_shim_load(
        path: *const u8,
        len: usize,
        gpu: u64,
        threads: u64,
        caps: *mut u64,
        n_caps: usize,
        err: *mut u8,
        err_len: usize,
    ) -> u64;
    fn hex_asr_shim_transcribe(
        handle: u64,
        pcm: *const f32,
        n: usize,
        language: *const u8,
        language_len: usize,
        timed: u32,
        mode: u32,
        vocab: *const u8,
        vocab_len: usize,
        terms: *const i32,
        n_terms: usize,
        sounds: *const i32,
        n_sounds: usize,
        indices: *const i32,
        n_indices: usize,
        context: *const i32,
        n_context: usize,
        meta: *mut u64,
        n_meta: usize,
        out: *mut u8,
        cap: usize,
    ) -> i64;
    fn hex_asr_shim_free(handle: u64);
}

struct Session(u64);

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: Session uniquely owns one successfully opened shim handle.
        unsafe { hex_asr_shim_free(self.0) };
    }
}

fn transcribe(path: &Path) -> Result<()> {
    let mut wav = hound::WavReader::open(path)?;
    let spec = wav.spec();
    ensure!(
        spec.sample_rate == 16_000
            && spec.channels == 1
            && spec.bits_per_sample == 16
            && spec.sample_format == hound::SampleFormat::Int,
        "expected mono PCM16 at 16 kHz"
    );
    let samples = wav
        .samples::<i16>()
        .map(|s| s.map(|v| f32::from(v) / 32768.0))
        .collect::<hound::Result<Vec<_>>>()?;
    ensure!(!samples.is_empty(), "empty clip");
    let model = env::var("BLOOD_HEX_MODEL")?;
    let mut caps = [0; 7];
    let mut out = vec![0u8; 16_384];
    // SAFETY: The path is length-delimited. All output buffers and capacities
    // match the C ABI, and the shim copies the model path before returning.
    let handle = unsafe {
        hex_asr_shim_load(
            model.as_ptr(),
            model.len(),
            1,
            0,
            caps.as_mut_ptr(),
            caps.len(),
            out.as_mut_ptr(),
            out.len(),
        )
    };
    let error = |buf: &[u8], n: u64| {
        String::from_utf8_lossy(&buf[..buf.len().min(n as usize)]).into_owned()
    };
    ensure!(handle != 0, "model load failed: {}", error(&out, caps[0]));
    let session = Session(handle);
    ensure!(caps[6] == 1, "expected the Metal backend");
    let mut meta = [0u64];
    // SAFETY: This synchronous call borrows samples and output buffers for the
    // call only. No language override, vocabulary, timestamps or context.
    let n = unsafe {
        hex_asr_shim_transcribe(
            session.0,
            samples.as_ptr(),
            samples.len(),
            ptr::null(),
            0,
            0,
            0,
            ptr::null(),
            0,
            ptr::null(),
            0,
            ptr::null(),
            0,
            ptr::null(),
            0,
            ptr::null(),
            0,
            meta.as_mut_ptr(),
            meta.len(),
            out.as_mut_ptr(),
            out.len(),
        )
    };
    ensure!(n >= 0, "transcription failed: {}", error(&out, meta[0]));
    let text = out
        .get(..n as usize)
        .ok_or_else(|| eyre!("transcript exceeds benchmark buffer"))?;
    println!("{}", std::str::from_utf8(text)?.trim());
    Ok(())
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [flag] if flag == "--version" => {
            println!(
                "Hex benchmark CLI (SQLite {}, transcribe 7547c1c)",
                rusqlite::version()
            );
            Ok(())
        }
        [mode, flag, query, db, path]
            if mode == "history" && flag == "--search" && db == "--indexed-db" =>
        {
            indexed::history(Path::new(path), query)
        }
        [mode, path] if mode == "transcribe" => transcribe(Path::new(path)),
        _ => Err(eyre!(
            "expected an indexed history query or transcribe FILE"
        )),
    }
}
