//! The process-wide ONNX Runtime environment shared by every `ort`-based part of
//! the crate (VAD, SenseVoice, Moonshine, Zipformer, and Parakeet/diarization
//! through `parakeet-rs`).
//!
//! Since `ort 2.0.0-rc.15` a session must be created under an explicit
//! [`Environment`], and only **one** environment may ever be built per process
//! (`ort::init().build()` fails on any later call, even after the first one is
//! dropped). So the crate builds it lazily once and keeps it alive for the
//! process lifetime; every session borrows this same handle.

use std::sync::OnceLock;

use ort::environment::Environment;

use crate::engine::error::AsrError;

/// The build outcome is cached as well: `OnceLock::get_or_init` runs the build
/// exactly once even under concurrent first calls, and a failed build could not
/// be retried anyway (`ort` refuses a second `build()`).
static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

/// The shared ONNX Runtime environment, built on first use.
///
/// Fails with [`AsrError::Load`] only if the environment cannot be built — in
/// practice when the host process already built its own `ort` environment, which
/// `ort` allows only once per process.
pub(crate) fn environment() -> Result<&'static Environment, AsrError> {
    ENV.get_or_init(|| {
        ort::init()
            .with_name("dictata-engine")
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(|e| AsrError::Load(format!("onnx runtime environment: {e}")))
}
