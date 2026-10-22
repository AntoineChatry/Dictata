# Changelog

All notable changes to Dictata are documented here.
Format loosely based on [Keep a Changelog](https://keepachangelog.com/).

## [0.2.0] — 2026-10-22

Still **Windows 10/11 only**.

### Features

- **Multi-backend speech recognition**: besides Whisper (ggml), Dictata can now
  run **Parakeet**, **SenseVoice**, **Moonshine** and **Zipformer** models
  (ONNX). The backend is picked automatically from the installed model: a
  `.bin` file is a Whisper model, an ONNX model folder is recognised by its
  files. ONNX Runtime is linked statically, but the executable now needs
  `DirectML.dll`, shipped next to it in both packages: keep both files
  together.
- **Curated ONNX model catalog** in Settings, with download progress. A
  downloaded model is checked before being reported as installed, so a
  repository with the wrong layout is rejected instead of failing at load time.
- Parakeet can use the GPU through **DirectML**, falling back to CPU.
- **Silence skipping (VAD) now works with every backend** and also applies to
  **Transcribe a file**, still controlled by the single existing VAD setting
  (off by default).

### Fixes

- The Silero VAD returned near-zero speech probability on clear speech (missing
  audio context between windows), so it skipped real speech.
- ONNX model downloads: external weight files (`.onnx.data`) were left out of
  the bundle, and the progress bar stayed at 0 %.
- ONNX backends transcribe long audio in windows of at most 32 s to keep memory
  use bounded.

### Known limitations

- Requires the **Microsoft Visual C++ Redistributable (x64)**, already present
  on most PCs. If Windows reports `VCRUNTIME140.dll` or `MSVCP140.dll` missing,
  install it from https://aka.ms/vs/17/release/vc_redist.x64.exe
- The GPU package needs a Vulkan-capable graphics driver; otherwise use the
  `-cpu` package.
- The executable is larger (ONNX Runtime is embedded) and still **not**
  code-signed — Windows SmartScreen warns on first run.
- Downloaded models are not checksum-verified.

## [0.1.0] — 2026-07-25

First public release. **Windows 10/11 only** — see [LINUX.md](LINUX.md) for the
state of Linux support.

### Features

- **Hotkey dictation** (toggle or push-to-talk), automatic paste into the
  active application, floating dock with waveform (size, opacity and position
  configurable).
- **Continuous mode (streaming)**: text inserted as you speak, at every
  detected pause.
- **Silence skipping (VAD)** on standard dictation, via a small (~2 MB)
  whisper.cpp model downloaded on first use.
- **Vulkan GPU transcription** (AMD/Intel/NVIDIA) or CPU.
- **Audio sources**: microphone, system audio (WASAPI loopback), or both mixed.
- **Output modes**: raw, or post-processing through a local OpenAI-compatible
  LLM, with customisable prompts.
- **Automatic mode per application**: rules matching the foreground executable
  or window title.
- **Transcribe a file** (audio/video, via ffmpeg).
- Custom **vocabulary and replacements** injected as the initial prompt.
- Built-in **ggml model library** with hardware-aware recommendations, plus
  **HuggingFace search** for any ggml `.bin` model.
- **fr / en / es interface**, dark theme, system tray, transcription history.
- Executable metadata: the binary carries its own icon, version, product name
  and copyright, so Explorer, the taskbar and Task Manager show Dictata rather
  than a nameless generic application. The binary is **not** code-signed —
  Windows SmartScreen will still warn on first run.

### Behaviour worth knowing

- **Escape must be held (~400 ms) to cancel a take.** Escape is read globally,
  so a plain tap — the one meant for the focused application, closing a popup
  or a dialog — used to abort the dictation. A deliberate hold is now required.
- **History is enabled by default**, capped at 500 entries; both are
  configurable in Settings. Entries are stored in clear text in
  `history.jsonl` next to the executable.
- **Local by default**: nothing is sent anywhere. The LLM endpoint is a free
  text field, so Settings now warns when it points somewhere other than this
  machine — pointing it at a remote host sends the full text of every
  dictation there.
- **Crash recovery**: a malformed model file makes whisper.cpp `abort()`, which
  no error handling can intercept. A marker file survives the abort so the next
  launch falls back to the default model instead of crashing again, and says so.
- **Configuration is forward-compatible**: missing keys fall back to defaults,
  so a `config.json` from an earlier build keeps every setting it had.

### Known limitations

- Windows only (Linux: see [LINUX.md](LINUX.md)).
- `<think>` blocks from reasoning LLMs are not stripped — use a non-reasoning
  model for post-processing.
- Downloaded models are not checksum-verified.
- The history file is not encrypted.
- "Transcribe a file" requires ffmpeg in `PATH`.
