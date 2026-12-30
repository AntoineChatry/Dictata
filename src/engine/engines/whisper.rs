//! whisper.cpp backend (ggml `.bin` models) via `whisper-rs`.
//!
//! The model and its inference `state` are created once ([`WhisperEngine::load`])
//! and reused across calls. `set_no_context` keeps each clip independent: reuse
//! only avoids reallocating the KV cache and compute buffers per chunk, without
//! changing the result. Expected audio is mono 16 kHz `f32`.

use std::borrow::Cow;
use std::ops::Range;
use std::path::{Path, PathBuf};

use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
    WhisperVadContext, WhisperVadContextParams, WhisperVadParams,
};

use super::AsrEngine;
use crate::engine::error::AsrError;
use crate::engine::types::{
    DevicePreference, EngineCapabilities, EngineConfig, LanguageSupport, Segment,
    SAMPLE_RATE, TranscribeControl, TranscribeOptions, TranscriptionResult,
};

/// Context kept around each speech span, so word edges are not clipped (100 ms).
const VAD_PAD: usize = SAMPLE_RATE as usize / 10;
/// Pauses shorter than this (after padding) are kept: only longer silences are
/// dropped (3 s). Generous on purpose: a short word the VAD misses between two
/// pauses is then still decoded, and whisper copes with such pauses.
const VAD_MAX_GAP: usize = 3 * SAMPLE_RATE as usize;
/// Silence inserted between two kept regions, as whisper.cpp does (100 ms).
const VAD_JOIN: usize = SAMPLE_RATE as usize / 10;

/// whisper.cpp backend. See [`AsrEngine`].
pub struct WhisperEngine {
    state: WhisperState,
    n_threads: i32,
    /// Config default language, applied as a fallback when a call does not force
    /// one (honours [`EngineConfig::default_language`]).
    default_language: Option<String>,
    /// Silero VAD (ggml) and the path it came from, loaded on first use and
    /// reused while the caller keeps passing the same model.
    vad: Option<(PathBuf, WhisperVadContext)>,
    caps: EngineCapabilities,
}

impl WhisperEngine {
    /// Loads a ggml model from `config`.
    ///
    /// [`EngineConfig::device`] drives the GPU backend: `Auto`/`Gpu` enable it
    /// when compiled (feature `vulkan`), `Cpu` disables it. `Gpu` does not fail
    /// on a CPU-only build — whisper.cpp simply falls back to CPU.
    pub fn load(config: &EngineConfig) -> Result<Self, AsrError> {
        let model_path = config.model_path.as_path();
        if !model_path.exists() {
            return Err(AsrError::ModelNotFound(model_path.display().to_string()));
        }
        let path = model_path
            .to_str()
            .ok_or_else(|| AsrError::Load("model path is not valid UTF-8".into()))?;
        // Windows MAX_PATH: past ~260 chars ggml fails to open the file with an
        // opaque error; fail early with a clear message.
        if cfg!(windows) && path.len() > 230 {
            return Err(AsrError::Load(format!(
                "model path too long ({} chars, Windows limit ~260): {}",
                path.len(),
                model_path.display()
            )));
        }
        // whisper.cpp `abort()`s on a malformed ggml instead of returning an
        // error: write a marker naming the model being loaded. A startup that
        // finds it knows the previous run died here. Written for all callers by
        // living in `load`. See [`EngineConfig::crash_marker`].
        if let Some(marker) = config.crash_marker.as_deref() {
            let loading = model_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let _ = std::fs::write(marker, &loading);
        }

        let gpu = matches!(config.device, DevicePreference::Auto | DevicePreference::Gpu);
        let mut params = WhisperContextParameters::default();
        params.use_gpu(gpu);
        // Flash attention shrinks the attention buffers (and speeds up). Gated on
        // `gpu`: it only helps VRAM, so a CPU-only build skips it. DTW timestamps
        // are not used here, so the trade-off is free.
        params.flash_attn(gpu);
        let ctx_result = WhisperContext::new_with_params(path, params);
        // Surviving this call proves there was no abort(): clear the marker
        // whatever the outcome (an abort() would have killed the process here,
        // before this line). A graceful Err means the process lived, so leaving
        // the marker would wrongly flag this model as a process-killer next boot.
        if let Some(marker) = config.crash_marker.as_deref() {
            let _ = std::fs::remove_file(marker);
        }
        let ctx = ctx_result.map_err(|e| AsrError::Load(format!("model load: {e}")))?;
        // Inference state created once and reused. The state holds an Arc to the
        // context, keeping the model alive on its own — no need to keep `ctx`.
        let state = ctx
            .create_state()
            .map_err(|e| AsrError::Load(format!("whisper state: {e}")))?;
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(4)
            .clamp(1, 8);
        Ok(WhisperEngine {
            state,
            n_threads,
            default_language: config.default_language.clone(),
            vad: None,
            caps: WhisperEngine::capabilities_static(),
        })
    }

    fn capabilities_static() -> EngineCapabilities {
        EngineCapabilities {
            name: "whisper.cpp",
            supports_prompt: true,
            supports_beam: true,
            supports_translate: true,
            supports_internal_vad: true,
            languages: LanguageSupport::Any,
        }
    }

    /// Speech regions of `audio` according to the ggml Silero model at `path`.
    ///
    /// Run here rather than through `FullParams::enable_vad`: whisper-rs decodes
    /// with `whisper_full_with_state`, and whisper.cpp only honours that flag in
    /// `whisper_full`, so it would be silently ignored.
    fn speech_regions(&mut self, path: &Path, audio: &[f32]) -> Result<Vec<Range<usize>>, AsrError> {
        if self.vad.as_ref().is_none_or(|(loaded, _)| loaded != path) {
            let p = path
                .to_str()
                .ok_or_else(|| AsrError::Load("VAD model path is not valid UTF-8".into()))?;
            let ctx = WhisperVadContext::new(p, WhisperVadContextParams::default())
                .map_err(|e| AsrError::Load(format!("VAD model {p}: {e}")))?;
            self.vad = Some((path.to_path_buf(), ctx));
        }
        let (_, ctx) = self.vad.as_mut().unwrap();
        let leveled = level_for_vad(audio);
        let spans = ctx
            .segments_from_samples(WhisperVadParams::default(), &leveled)
            .map_err(|e| AsrError::Transcribe(format!("VAD: {e}")))?;
        Ok(merge_spans(spans.map(|s| (s.start, s.end)), audio.len()))
    }
}

impl AsrEngine for WhisperEngine {
    fn transcribe(
        &mut self,
        audio: &[f32],
        opts: &TranscribeOptions,
        control: &TranscribeControl,
    ) -> Result<TranscriptionResult, AsrError> {
        if audio.is_empty() {
            return Ok(TranscriptionResult::default());
        }
        // Enforce the audio contract: a NaN/Inf sample can make whisper.cpp
        // abort() the process. Borrows through untouched when already clean.
        let audio = super::sanitize_audio(audio);
        let audio = audio.as_ref();

        // Optional VAD: drop the long silences before decoding. The kept regions
        // are decoded together, in one call, so whisper keeps its context.
        let regions = match opts.vad_model.as_deref() {
            Some(vad) if vad.exists() => {
                let regions = self.speech_regions(vad, audio)?;
                if control.is_cancelled() {
                    return Err(AsrError::Cancelled);
                }
                if regions.is_empty() {
                    control.report_progress(100);
                    return Ok(TranscriptionResult::default());
                }
                Some(regions)
            }
            _ => None,
        };
        let speech = regions.as_deref().map(|r| join_regions(audio, r));
        let audio = speech.as_deref().unwrap_or(audio);

        let strategy = if opts.beam_size > 1 {
            SamplingStrategy::BeamSearch {
                beam_size: opts.beam_size,
                patience: -1.0,
            }
        } else {
            SamplingStrategy::Greedy { best_of: 1 }
        };
        let mut params = FullParams::new(strategy);
        params.set_n_threads(self.n_threads);
        params.set_translate(opts.translate);
        // The call's language wins; fall back to the config default; else None
        // (whisper auto-detect). Honours EngineConfig::default_language.
        let language = resolve_language(opts.language.as_deref(), self.default_language.as_deref());
        params.set_language(language);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_special(false);
        params.set_print_timestamps(false);
        // Reused state: cut the carry-over of the previous clip's tokens to keep
        // each transcription independent (continuity goes explicitly through
        // `initial_prompt`). Mandatory with a reused state, otherwise the prior
        // context leaks in -> repetition/drift.
        params.set_no_context(true);
        if let Some(p) = opts.initial_prompt.as_deref()
            && !p.is_empty()
        {
            params.set_initial_prompt(p);
        }

        // Fit the encoder context to the clip length and force a single segment
        // for clips that fit in one window: less transient VRAM, no hallucinated
        // repetition at the end of a short chunk. A clip >= 30 s keeps the full
        // context (long one-shot unchanged).
        params.set_audio_ctx(fitted_audio_ctx(audio.len()));
        if audio.len() as f32 / 16_000.0 <= 28.0 {
            params.set_single_segment(true);
        }

        // Cooperative cancellation + progress through whisper.cpp's own callbacks.
        // Both are wired ONLY when the caller actually supplies a channel:
        // whisper-rs 0.16's `set_*_callback_safe` `Box::into_raw`s the closure and
        // never reclaims it (no `Drop` on `FullParams`), so each wired call leaks
        // a small box and pins the captured `Arc`. Gating on `Some` keeps the
        // common uncancelled/no-progress path (streaming chunks) allocation-clean,
        // and limits the leak to opted-in long-file calls where it is one tiny box
        // per file. The closures must be `'static`; cloning the `Arc`s satisfies
        // that (the trait objects are `'static`).
        if let Some(cancel) = control.cancel.clone() {
            use std::sync::atomic::Ordering;
            params.set_abort_callback_safe(move || cancel.load(Ordering::Relaxed));
        }
        if let Some(on_progress) = control.on_progress.clone() {
            params.set_progress_callback_safe(move |p: i32| {
                on_progress(p.clamp(0, 100) as u8);
            });
        }

        let full_result = self.state.full(params, audio);
        // whisper.cpp aborts decoding when the abort callback returns true, which
        // surfaces here as an error. Disambiguate: if the caller cancelled, report
        // it as `Cancelled` (a normal interruption) rather than a transcription
        // failure — whatever `full` returned.
        if control.is_cancelled() {
            return Err(AsrError::Cancelled);
        }
        full_result.map_err(|e| AsrError::Transcribe(format!("{e}")))?;

        let n = self.state.full_n_segments();
        let mut text = String::new();
        let mut segments = Vec::new();
        // In single-segment mode whisper.cpp reports the end of its 30 s window
        // (always 30.00 s), not the end of the speech: clamp to the clip length
        // so no segment claims time past the audio it was given.
        let clip_secs = audio.len() as f32 / SAMPLE_RATE as f32;
        for i in 0..n {
            if let Some(seg) = self.state.get_segment(i)
                && let Ok(s) = seg.to_str_lossy()
            {
                text.push_str(&s);
                // whisper timestamps are in centiseconds (100 = 1 s), already
                // absolute (whisper.cpp windows internally and reports on the
                // full input's timeline). With VAD that input is the joined
                // speech: map back onto the original clip.
                let end = (seg.end_timestamp() as f32 / 100.0).min(clip_secs);
                let start = (seg.start_timestamp() as f32 / 100.0).min(end);
                let original = |t: f32| match regions.as_deref() {
                    Some(r) => original_time(t, r),
                    None => t,
                };
                segments.push(Segment {
                    text: s.trim().to_string(),
                    start: original(start),
                    end: original(end),
                });
            }
        }

        // Language detected by whisper itself, so the caller knows the language
        // even when `language` was "auto".
        let detected_language = {
            let id = self.state.full_lang_id_from_state();
            if id < 0 {
                None
            } else {
                whisper_rs::get_lang_str_full(id).map(str::to_string)
            }
        };

        Ok(TranscriptionResult {
            text: text.trim().to_string(),
            detected_language,
            segments,
        })
    }

    fn capabilities(&self) -> &EngineCapabilities {
        &self.caps
    }
}

/// Encoder audio-context size (frames, 50/s) fitted to the clip length.
///
/// whisper.cpp pads every clip to 30 s (1500 frames) and runs the encoder at
/// full size whatever the real length. For a short dictation chunk that is mostly
/// wasted compute and transient VRAM. We size the context to the 5 s step above
/// the clip (+0.5 s margin so the last word is never clipped), floored at 5 s
/// (very short windows hallucinate) and capped at the model max (1500). A clip
/// >= 30 s returns 1500 — identical to the default, long one-shot unchanged.
fn fitted_audio_ctx(n_samples: usize) -> i32 {
    const RATE: f32 = 16_000.0;
    const FRAMES_PER_SEC: f32 = 50.0;
    const FULL: f32 = 1500.0;
    let secs = n_samples as f32 / RATE + 0.5; // safety margin
    let step_s = (secs / 5.0).ceil() * 5.0; // 5 / 10 / 15 / 20 … s
    (step_s * FRAMES_PER_SEC).min(FULL) as i32
}

/// `audio` raised to a normal speech level, for the VAD only: on a quiet voice
/// Silero misses words, which would then be dropped from the transcript.
///
/// The gain is local (each 100 ms block looks at the 1.5 s on either side), so a
/// loud passage does not hide a quieter speaker elsewhere in the clip. The local
/// level is the 5th loudest block (RMS), so a click does not pass for loud
/// speech. Never attenuates, and the gain is capped.
fn level_for_vad(audio: &[f32]) -> Cow<'_, [f32]> {
    const BLOCK: usize = SAMPLE_RATE as usize / 10;
    const REACH: usize = 15;
    const TARGET_RMS: f32 = 0.2;
    const MAX_GAIN: f32 = 50.0;
    let rms: Vec<f32> = audio
        .chunks(BLOCK)
        .map(|b| (b.iter().map(|s| s * s).sum::<f32>() / b.len() as f32).sqrt())
        .collect();
    let gains: Vec<f32> = (0..rms.len())
        .map(|i| {
            let mut near = rms[i.saturating_sub(REACH)..(i + REACH + 1).min(rms.len())].to_vec();
            near.sort_by(|a, b| b.total_cmp(a));
            // Fewer blocks to look at (clip edges, short clip): a lower rank.
            let level = near[(near.len() / 6).min(4)];
            (TARGET_RMS / level.max(f32::MIN_POSITIVE)).clamp(1.0, MAX_GAIN)
        })
        .collect();
    if gains.iter().all(|&g| g == 1.0) {
        return Cow::Borrowed(audio);
    }
    // Interpolate between block starts: a stepped gain would sound like clicks.
    let leveled = audio.iter().enumerate().map(|(i, s)| {
        let (b, frac) = (i / BLOCK, (i % BLOCK) as f32 / BLOCK as f32);
        let next = gains.get(b + 1).copied().unwrap_or(gains[b]);
        (s * (gains[b] + (next - gains[b]) * frac)).clamp(-1.0, 1.0)
    });
    Cow::Owned(leveled.collect())
}

/// Turn VAD spans (centiseconds, in order) into padded sample ranges within
/// `0..total`, merging the ones separated by less than [`VAD_MAX_GAP`].
fn merge_spans(spans: impl Iterator<Item = (f32, f32)>, total: usize) -> Vec<Range<usize>> {
    let samples = |cs: f32| (cs.max(0.0) * SAMPLE_RATE as f32 / 100.0) as usize;
    let mut regions: Vec<Range<usize>> = Vec::new();
    for (start, end) in spans {
        let start = samples(start).saturating_sub(VAD_PAD);
        let end = (samples(end) + VAD_PAD).min(total);
        if start >= end {
            continue;
        }
        match regions.last_mut() {
            Some(last) if start <= last.end + VAD_MAX_GAP => last.end = last.end.max(end),
            _ => regions.push(start..end),
        }
    }
    regions
}

/// The kept regions back to back, separated by [`VAD_JOIN`] of silence.
fn join_regions(audio: &[f32], regions: &[Range<usize>]) -> Vec<f32> {
    let mut out = Vec::new();
    for r in regions {
        if !out.is_empty() {
            out.resize(out.len() + VAD_JOIN, 0.0);
        }
        out.extend_from_slice(&audio[r.clone()]);
    }
    out
}

/// Map a time (seconds) in the output of [`join_regions`] back onto the original
/// clip. A time inside an inserted silence maps to the start of the next region.
fn original_time(t: f32, regions: &[Range<usize>]) -> f32 {
    let mut pos = (t * SAMPLE_RATE as f32) as usize;
    let mut mapped = 0;
    for r in regions {
        mapped = r.start + pos.min(r.len());
        if pos <= r.len() {
            break;
        }
        pos = pos.saturating_sub(r.len() + VAD_JOIN);
    }
    mapped as f32 / SAMPLE_RATE as f32
}

/// Effective language for a call: the call's own choice wins, otherwise the
/// engine's config default, otherwise `None` (whisper auto-detect). Kept pure so
/// the fallback precedence is unit-testable without a model.
fn resolve_language<'a>(call: Option<&'a str>, default: Option<&'a str>) -> Option<&'a str> {
    call.or(default)
}

#[cfg(test)]
mod tests {
    use super::{
        VAD_JOIN, fitted_audio_ctx, join_regions, level_for_vad, merge_spans, original_time,
        resolve_language,
    };

    const RATE: usize = 16_000;

    #[test]
    fn resolve_language_prefers_call_then_default_then_none() {
        // A forced call language wins over the config default.
        assert_eq!(resolve_language(Some("french"), Some("german")), Some("french"));
        // No call language: fall back to the config default (raw-forced default).
        assert_eq!(resolve_language(None, Some("german")), Some("german"));
        // Neither: None, i.e. whisper auto-detect.
        assert_eq!(resolve_language(None, None), None);
    }

    #[test]
    fn vad_level_lifts_a_quiet_voice_despite_a_click() {
        let voice = |amp: f32| -> Vec<f32> {
            (0..2 * RATE).map(|i| if i % 2 == 0 { amp } else { -amp }).collect()
        };
        // Normal level: untouched, no copy.
        assert!(matches!(level_for_vad(&voice(0.3)), std::borrow::Cow::Borrowed(_)));
        // Quiet voice with a full-scale click: still lifted to the target.
        let mut quiet = voice(0.02);
        quiet[..80].fill(1.0);
        let out = level_for_vad(&quiet);
        assert!((out[RATE].abs() - 0.2).abs() < 0.001, "got {}", out[RATE]);
        assert!(out.iter().all(|s| s.abs() <= 1.0));
        // A quiet voice after a loud one is lifted, the loud one left alone.
        let two = [voice(0.5), voice(0.5), voice(0.02), voice(0.02)].concat();
        let out = level_for_vad(&two);
        assert_eq!(out[RATE], 0.5);
        assert!((out[7 * RATE].abs() - 0.2).abs() < 0.001, "got {}", out[7 * RATE]);
        // Digital silence and an empty clip stay as they are.
        assert!(level_for_vad(&[0.0; 3200]).iter().all(|&s| s == 0.0));
        assert!(level_for_vad(&[]).is_empty());
    }

    #[test]
    fn vad_spans_are_padded_merged_and_clamped() {
        // Centiseconds: two spans 0.4 s apart merge, a 5 s silence splits, and the
        // padding stays within the clip.
        let spans = [(5.0, 100.0), (140.0, 200.0), (700.0, 795.0)];
        let regions = merge_spans(spans.into_iter(), 8 * RATE);
        assert_eq!(regions, vec![0..RATE * 21 / 10, RATE * 69 / 10..8 * RATE]);
        assert!(merge_spans(std::iter::empty(), RATE).is_empty());
    }

    #[test]
    fn joined_speech_maps_back_to_the_original_timeline() {
        let audio = vec![0.5; 10 * RATE];
        let regions = [RATE..2 * RATE, 6 * RATE..8 * RATE];
        let joined = join_regions(&audio, &regions);
        assert_eq!(joined.len(), 3 * RATE + VAD_JOIN);
        assert!(joined[RATE..RATE + VAD_JOIN].iter().all(|&s| s == 0.0));

        let near = |t: f32, want: f32| {
            let got = original_time(t, &regions);
            assert!((got - want).abs() < 0.001, "{t} s -> {got} s, expected {want} s");
        };
        near(0.0, 1.0);
        near(1.0, 2.0);
        near(1.05, 6.0); // inside the inserted silence
        near(1.6, 6.5);
        near(3.1, 8.0);
        near(9.0, 8.0); // past the end: clamped
    }

    #[test]
    fn audio_ctx_floors_at_5s() {
        assert_eq!(fitted_audio_ctx(RATE), 250);
        assert_eq!(fitted_audio_ctx(RATE / 2), 250);
    }

    #[test]
    fn audio_ctx_always_covers_the_clip_with_margin() {
        for secs in 1..=29 {
            let ctx = fitted_audio_ctx(secs * RATE);
            assert!(
                ctx as f32 / 50.0 >= secs as f32 + 0.5,
                "{secs}s clip -> {ctx} frames does not cover the audio"
            );
        }
    }

    #[test]
    fn audio_ctx_caps_at_full_for_long_clips() {
        assert_eq!(fitted_audio_ctx(30 * RATE), 1500);
        assert_eq!(fitted_audio_ctx(120 * RATE), 1500);
    }
}
