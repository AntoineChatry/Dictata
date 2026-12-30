//! NVIDIA Nemotron streaming backend (feature `streaming`) via `parakeet-rs`.
//!
//! A cache-aware FastConformer RNNT model that decodes audio in 560 ms chunks
//! while it is being captured. Implements [`StreamingEngine`], not the batch
//! [`super::AsrEngine`].
//!
//! The model is a **directory** holding `encoder.onnx` (+ `encoder.onnx.data`),
//! `decoder_joint.onnx` and `tokenizer.model`, as exported for parakeet-rs
//! (`altunenes/parakeet-rs` on Hugging Face). Two variants load the same way:
//! `nemotron-3.5-asr-streaming-0.6b` (40 languages, punctuation and casing) and
//! `nemotron-speech-streaming-en-0.6b` (English only, verbatim).

use parakeet_rs::{ExecutionConfig, Nemotron, NemotronHandle, NemotronMode};

use crate::engine::error::AsrError;
use crate::engine::streaming::StreamingEngine;
use crate::engine::types::{EngineCapabilities, EngineConfig, LanguageSupport};

/// Chunks of silence fed by [`StreamingEngine::finish`] to push the last
/// buffered audio through the encoder's look-ahead.
const FLUSH_CHUNKS: usize = 2;

/// Model files read ahead by [`warm_file_cache`] before ONNX Runtime opens them.
const WARM_FILES: [&str; 2] = ["encoder.onnx.data", "decoder_joint.onnx"];

/// Reads `path` once, sequentially, and discards the bytes, so that the OS file
/// cache holds it when ONNX Runtime loads it.
///
/// ONNX Runtime pages the 2.4 GB `encoder.onnx.data` in through scattered small
/// reads. On a hard disk that runs at a few MB/s (measured: 309 s to load from
/// a SATA HDD) while one sequential pass reads the same file at full speed
/// (~30 s there); on an SSD or a cached file it costs little. Best effort: a
/// missing or unreadable file is left for the loader to report.
fn warm_file_cache(path: &std::path::Path) {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else { return };
    let mut buf = vec![0u8; 8 << 20];
    while matches!(file.read(&mut buf), Ok(n) if n > 0) {}
}

/// Nemotron streaming backend. See [`StreamingEngine`].
pub struct NemotronEngine {
    model: Nemotron,
    multilingual: bool,
    caps: EngineCapabilities,
}

impl NemotronEngine {
    /// Loads a Nemotron streaming model from the **directory**
    /// [`EngineConfig::model_path`].
    ///
    /// [`EngineConfig::device`] picks the execution provider exactly as for the
    /// Parakeet backend (DirectML only with `parakeet-directml`, CPU otherwise).
    /// [`EngineConfig::default_language`] is applied with
    /// [`StreamingEngine::set_language`]; `None` means automatic detection.
    /// [`EngineConfig::crash_marker`] is ignored.
    pub fn load(config: &EngineConfig) -> Result<Self, AsrError> {
        let dir = config.model_path.as_path();
        if !dir.is_dir() {
            return Err(AsrError::ModelNotFound(format!(
                "nemotron model directory not found: {}",
                dir.display()
            )));
        }
        // Windows MAX_PATH (~260): same guard as the Parakeet backend; the
        // longest leaf opened here is `encoder.onnx.data`.
        if cfg!(windows)
            && let Some(p) = dir.to_str()
            && p.len() > 230
        {
            return Err(AsrError::Load(format!(
                "nemotron model directory path too long ({} chars, Windows limit ~260): {}",
                p.len(),
                dir.display()
            )));
        }

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8);
        let exec = ExecutionConfig::new()
            .with_environment(crate::engine::ort_env::environment()?.clone())
            .with_execution_provider(super::parakeet::select_provider(config.device))
            .with_intra_threads(n_threads);

        for file in WARM_FILES {
            warm_file_cache(&dir.join(file));
        }
        let handle = NemotronHandle::from_pretrained(dir, Some(exec))
            .map_err(|e| AsrError::Load(format!("nemotron load: {e}")))?;
        let multilingual = handle.mode() == NemotronMode::Multilingual;
        let languages = if multilingual {
            handle.available_languages().into_iter().map(String::from).collect()
        } else {
            vec!["en".to_string()]
        };

        let mut engine = NemotronEngine {
            model: Nemotron::from_shared(&handle),
            multilingual,
            caps: EngineCapabilities {
                name: "nemotron-streaming",
                supports_prompt: false,
                supports_beam: false,
                supports_translate: false,
                supports_internal_vad: false,
                languages: LanguageSupport::Set(languages),
            },
        };
        engine.set_language(config.default_language.as_deref())?;
        Ok(engine)
    }

    /// Samples per model chunk (8 960, i.e. 560 ms, for the published exports).
    /// Text comes out at most once per chunk; feeding blocks of this size
    /// minimises latency, but any size works.
    pub fn chunk_samples(&self) -> usize {
        self.model.chunk_samples()
    }
}

impl StreamingEngine for NemotronEngine {
    fn push(&mut self, audio: &[f32]) -> Result<String, AsrError> {
        if audio.is_empty() {
            return Ok(String::new());
        }
        let audio = super::sanitize_audio(audio);
        self.model
            .transcribe_chunk(&audio)
            .map_err(|e| AsrError::Transcribe(format!("nemotron: {e}")))
    }

    fn finish(&mut self) -> Result<String, AsrError> {
        let silence = vec![0.0f32; self.model.chunk_samples() * FLUSH_CHUNKS];
        let tail = self
            .model
            .transcribe_chunk(&silence)
            .map_err(|e| AsrError::Transcribe(format!("nemotron: {e}")));
        self.model.reset();
        tail
    }

    fn reset(&mut self) {
        self.model.reset();
    }

    fn set_language(&mut self, language: Option<&str>) -> Result<(), AsrError> {
        if !self.multilingual {
            return match language {
                None => Ok(()),
                Some(l) if l == "en" || l.starts_with("en-") => Ok(()),
                Some(l) => Err(AsrError::Unsupported(format!(
                    "language {l:?}: this Nemotron model is English-only"
                ))),
            };
        }
        self.model
            .set_target_lang(language.unwrap_or("auto"))
            .map_err(|e| AsrError::Unsupported(format!("language: {e}")))
    }

    fn capabilities(&self) -> &EngineCapabilities {
        &self.caps
    }
}
