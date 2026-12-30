//! Speaker diarization (feature `diarize`).
//!
//! "Who spoke when", as a standalone pass — deliberately **outside** the
//! [`crate::engine::AsrEngine`] trait. Diarization produces speaker-labelled time spans,
//! not text, so it does not fit `transcribe`; like the shared [`crate::engine::vad`] it
//! lives beside the trait, and the caller composes the two — diarize to get the
//! spans, then transcribe each span with any backend — when it wants
//! speaker-attributed text.
//!
//! Backed by NVIDIA's **Nemotron-3 Diarization** (up to 8 speakers) through
//! `parakeet-rs`, so enabling `diarize` also enables the `parakeet` feature. The
//! model is a Streaming Sortformer v3, but this pass runs it **offline** over a
//! whole buffer; there is no incremental API. Bring the ONNX conversion made for
//! `parakeet-rs`: the single file `nemotron3_diar_v3.onnx` from the
//! `nemotron-3-diarization/` folder of the
//! [altunenes/parakeet-rs](https://huggingface.co/altunenes/parakeet-rs) model
//! repo (OpenMDW-1.1 license); it is not bundled. NVIDIA's own `.nemo` /
//! `.safetensors` / `.gguf` files are not ONNX and do not load.
//!
//! Sortformer v2 (`diar_streaming_sortformer_4spk-v2`) exports are **not**
//! accepted: `parakeet-rs` 0.4 dropped them, and [`Diarizer::load`] reports
//! them as an [`AsrError::Load`].
//!
//! # Turn-taking, not overlap
//!
//! The model supports several concurrent speakers, but this offline pass is
//! tuned for **turn-taking** speech (meetings, interviews, multi-speaker
//! dictation). Heavy cross-talk is not its target.

use crate::engine::error::AsrError;
use crate::engine::types::SAMPLE_RATE;
use parakeet_rs::sortformer::{DiarizationConfig, Sortformer};
use std::path::Path;

/// A speaker identifier, 0–7 (`0..8`) for the 8-speaker Nemotron-3 Diarization
/// model. Ids are local to one [`Diarizer::diarize`] call: the same person may
/// get a different id in another call.
///
/// A shared alias so a future speaker-attributed transcription API can label its
/// output with the same type, without either side depending on the other.
pub type SpeakerId = usize;

/// Post-processing knobs for turning raw per-frame speaker probabilities into
/// segments. The defaults are NVIDIA's CallHome preset (thresholds tuned on the
/// CallHome telephone-conversation benchmark), **inherited from Sortformer v2** and not re-tuned for Nemotron-3 (`parakeet-rs` ships no
/// tuned preset for it); spot checks on 2- and 3-speaker clips matched or beat
/// v2 with them. The remaining internal knobs (padding, median smoothing) keep
/// that preset's values.
#[derive(Debug, Clone, Copy)]
pub struct DiarizeConfig {
    /// A speaker turn starts when its probability reaches this value (`0.0..=1.0`).
    pub onset: f32,
    /// A speaker turn ends when its probability falls below this value.
    pub offset: f32,
    /// A turn shorter than this is discarded (milliseconds).
    pub min_speech_ms: u32,
    /// Two turns of the same speaker closer than this are merged (milliseconds).
    pub min_gap_ms: u32,
}

impl Default for DiarizeConfig {
    fn default() -> Self {
        // NVIDIA's CallHome preset, tuned for diar_streaming_sortformer_4spk-v2
        // and kept unchanged for Nemotron-3.
        DiarizeConfig {
            onset: 0.641,
            offset: 0.561,
            min_speech_ms: 511,
            min_gap_ms: 296,
        }
    }
}

impl From<DiarizeConfig> for DiarizationConfig {
    /// Start from the tuned CallHome preset and override only the exposed knobs,
    /// so the padding and median-smoothing defaults are preserved.
    fn from(c: DiarizeConfig) -> Self {
        // parakeet-rs 0.4 dropped its `callhome()` preset, so the unexposed
        // CallHome v2 knobs (padding, median smoothing) are pinned here with the
        // exact values parakeet-rs 0.3.7 shipped, keeping the output unchanged.
        DiarizationConfig {
            onset: c.onset,
            offset: c.offset,
            pad_onset: 0.229,
            pad_offset: 0.079,
            min_duration_on: c.min_speech_ms as f32 / 1000.0,
            min_duration_off: c.min_gap_ms as f32 / 1000.0,
            median_window: 11,
        }
    }
}

/// A single-speaker time span, as **sample indices** at [`crate::engine::SAMPLE_RATE`]
/// into the buffer passed to [`Diarizer::diarize`]. Convert to seconds by
/// dividing by [`crate::engine::SAMPLE_RATE`]. `end` is exclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeakerSegment {
    /// First sample of the turn (inclusive).
    pub start: usize,
    /// One past the last sample of the turn (exclusive).
    pub end: usize,
    /// Which speaker is talking.
    pub speaker: SpeakerId,
}

impl SpeakerSegment {
    /// Length of the segment in samples.
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    /// True when the segment carries no samples.
    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }
}

/// Offline speaker diarizer over NVIDIA Nemotron-3 Diarization.
///
/// Load once, then call [`diarize`](Diarizer::diarize) per clip. It holds the
/// ONNX session; the model resets its streaming state at the start of each
/// `diarize`, so successive calls are independent.
pub struct Diarizer {
    inner: Sortformer,
}

impl Diarizer {
    /// Load a Nemotron-3 Diarization ONNX model and configure post-processing.
    ///
    /// Returns [`AsrError::ModelNotFound`] when `model_path` does not exist, and
    /// [`AsrError::Load`] when the model exists but cannot be loaded (including
    /// a Sortformer v2 export, which `parakeet-rs` no longer accepts). Runs on
    /// CPU (the `parakeet-rs` default execution provider).
    pub fn load(model_path: impl AsRef<Path>, config: DiarizeConfig) -> Result<Self, AsrError> {
        let path = model_path.as_ref();
        if !path.exists() {
            return Err(AsrError::ModelNotFound(path.display().to_string()));
        }
        let exec = parakeet_rs::ExecutionConfig::new()
            .with_environment(crate::engine::ort_env::environment()?.clone());
        let inner = Sortformer::with_config(path, Some(exec), config.into())
            .map_err(|e| AsrError::Load(format!("{e}")))?;
        Ok(Diarizer { inner })
    }

    /// Diarize a full **mono 16 kHz `f32`** buffer, returning the speaker turns
    /// in start-time order.
    ///
    /// An empty buffer yields an empty vector without error. Inference failure
    /// surfaces as [`AsrError::Transcribe`].
    pub fn diarize(&mut self, audio: &[f32]) -> Result<Vec<SpeakerSegment>, AsrError> {
        if audio.is_empty() {
            return Ok(Vec::new());
        }
        let raw = self
            .inner
            .diarize(audio.to_vec(), SAMPLE_RATE, 1)
            .map_err(|e| AsrError::Transcribe(format!("{e}")))?;
        Ok(raw
            .into_iter()
            .map(|s| SpeakerSegment {
                start: s.start as usize,
                end: s.end as usize,
                speaker: s.speaker_id,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loading_a_missing_model_reports_model_not_found() {
        let result = Diarizer::load("does/not/exist_sortformer.onnx", DiarizeConfig::default());
        assert!(matches!(result, Err(AsrError::ModelNotFound(_))));
    }

    #[test]
    fn default_config_matches_the_callhome_preset() {
        let c = DiarizeConfig::default();
        assert!((c.onset - 0.641).abs() < 1e-6);
        assert!((c.offset - 0.561).abs() < 1e-6);
        assert_eq!(c.min_speech_ms, 511);
        assert_eq!(c.min_gap_ms, 296);
    }

    #[test]
    fn config_maps_onto_the_parakeet_preset_fields() {
        let mapped: DiarizationConfig = DiarizeConfig {
            onset: 0.6,
            offset: 0.4,
            min_speech_ms: 300,
            min_gap_ms: 150,
        }
        .into();
        assert!((mapped.onset - 0.6).abs() < 1e-6);
        assert!((mapped.offset - 0.4).abs() < 1e-6);
        assert!((mapped.min_duration_on - 0.3).abs() < 1e-6);
        assert!((mapped.min_duration_off - 0.15).abs() < 1e-6);
        // An untouched knob keeps the tuned CallHome default.
        assert_eq!(mapped.median_window, 11);
    }

    #[test]
    fn segment_len_and_is_empty_are_consistent() {
        let s = SpeakerSegment {
            start: 100,
            end: 900,
            speaker: 2,
        };
        assert_eq!(s.len(), 800);
        assert!(!s.is_empty());

        let empty = SpeakerSegment {
            start: 500,
            end: 500,
            speaker: 0,
        };
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
    }
}
