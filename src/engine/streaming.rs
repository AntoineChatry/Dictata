//! Live (incremental) transcription (feature `streaming`).
//!
//! [`crate::engine::AsrEngine`] transcribes a whole clip per call and keeps no state
//! between calls. A [`StreamingEngine`] is the opposite: it is fed audio as it
//! is captured and returns text as soon as the model has decoded it, carrying
//! its decoder state from one call to the next. It is a separate trait on
//! purpose, so the batch contract stays unchanged.
//!
//! # Usage
//!
//! Feed mono 16 kHz `f32` audio of any length with [`StreamingEngine::push`];
//! each call returns the text decoded since the previous one (often empty).
//! Call [`StreamingEngine::finish`] when the speaker stops: it decodes the
//! audio still buffered and readies the engine for the next utterance.
//! Concatenating every returned piece gives the utterance text; pieces carry
//! their own leading spaces, so join them as-is and trim the result.
//!
//! ```no_run
//! # #[cfg(feature = "streaming")] {
//! use dictata::engine::streaming::StreamingEngine;
//! use dictata::engine::engines::NemotronEngine;
//! use dictata::engine::{DevicePreference, EngineConfig};
//!
//! let config = EngineConfig {
//!     model_path: "models/nemotron35-stream".into(),
//!     device: DevicePreference::Cpu,
//!     default_language: Some("fr".into()),
//!     crash_marker: None,
//! };
//! let mut engine = NemotronEngine::load(&config).unwrap();
//! let mut text = String::new();
//! # let captured_blocks: Vec<Vec<f32>> = Vec::new();
//! for block in captured_blocks {
//!     text.push_str(&engine.push(&block).unwrap());
//! }
//! text.push_str(&engine.finish().unwrap());
//! println!("{}", text.trim());
//! # }
//! ```

use crate::engine::error::AsrError;
use crate::engine::types::EngineCapabilities;

/// An ASR backend that transcribes audio incrementally, as it arrives.
///
/// **Stateful**: one instance follows one audio stream. Use one instance per
/// concurrent stream. `Send` lets it live on a capture or worker thread.
pub trait StreamingEngine: Send {
    /// Feeds `audio` (mono 16 kHz `f32`, any length) and returns the text
    /// decoded since the previous call, possibly empty.
    ///
    /// The backend buffers internally until it has a full model chunk, so the
    /// block size only changes how often text comes out, not the result.
    fn push(&mut self, audio: &[f32]) -> Result<String, AsrError>;

    /// Ends the current utterance: decodes the audio still buffered, returns
    /// that last piece of text, then resets the stream state (the language
    /// setting is kept). The engine is ready for a new utterance afterwards.
    fn finish(&mut self) -> Result<String, AsrError>;

    /// Drops the buffered audio and decoder state without decoding it. The
    /// language setting is kept.
    fn reset(&mut self);

    /// Sets the language for what follows. `None` lets the model detect it.
    /// Accepts the codes listed in [`EngineCapabilities::languages`]. Call it
    /// between utterances: changing it mid-stream applies from the next chunk.
    fn set_language(&mut self, language: Option<&str>) -> Result<(), AsrError>;

    /// This backend's capabilities. Stable for the lifetime of the instance.
    fn capabilities(&self) -> &EngineCapabilities;
}
