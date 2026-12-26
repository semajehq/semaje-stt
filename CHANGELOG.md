# Changelog

All notable changes to semaje-stt. Versions follow [Semantic Versioning](https://semver.org);
the HTTP contract is [contract.md](contract.md). Release flow: move the Unreleased
entries under a new `## [X.Y.Z] - YYYY-MM-DD` heading, set `__version__` in
`semaje_stt/__init__.py` and `version` in `pyproject.toml` to `X.Y.Z`, merge, then
push tag `vX.Y.Z`. CI refuses a tag that does not match the code version.

## [Unreleased]

## [2.3.0] - 2026-12-27

### Added
- 25 more models to download from Hugging Face: Whisper `large-v2`; English, Swedish, Hebrew,
  Japanese and Kinyarwanda models; compressed and English whisper.cpp files; four speaker models.
- Single-language models work next to the general model and only get their own language.
  `POST /models/activate` takes `use: false` to stop; `/health` has `languageModels`.
- Background downloads: `POST /models/download` with `wait: false`; `GET /models` shows progress and failures.

### Changed
- whisper.cpp files come from a fixed commit and are checked by SHA-256. An interrupted download no
  longer counts as installed.
- With `HF_HUB_OFFLINE` set, a download explains that downloads are switched off.
- whisper.cpp models are listed as unavailable when its program is missing. They used to be offered for
  download although nothing could run them.
- `STT_WHISPER_MODEL` must name a general model.

## [2.2.0] - 2026-12-27

### Added
- Speaker diarization with a choice of five downloadable models (`GET /models`, backend
  `diarization`), run by sherpa-onnx (Apache-2.0): CPU, no PyTorch, no account. Files are pinned and
  checked by SHA-256. `POST /transcribe` takes `speakers`, and answers with `diarization`.
- Segments are split where the speaker changes: by word times on Whisper, by cutting the audio at
  speaker changes on Omnilingual, so 1,600+ languages get labels.
- `STT_DIARIZATION_MODEL`, `STT_DIARIZATION_THRESHOLD`, `STT_DIARIZATION_THREADS`;
  `make eval-diarization`.

### Changed
- Without a speaker model, `diarize=true` returns no `speaker` and says why. It used to label
  everyone `SPEAKER_00` (`diarizationBackend: "single-speaker-fallback"`), which was a guess.
- Speakers are named `Speaker 1`, `Speaker 2`. pyannote's `diarizationBackend` is `pyannote`, as
  the contract said (was `pyannote-local`).
- Detection runs in its own process, so health checks answer during long recordings, and a
  detection failure no longer fails the transcription.

## [2.1.0] - 2026-12-22

### Added
- Opt-in Meta MMS-1b-all engine (CC-BY-NC-4.0) for `STT_MMS_LANGUAGES`, only with
  `STT_ALLOW_NONCOMMERCIAL=true`; Kikuyu/Dholuo WAXAL eval (`make eval-waxal`).
- `/health` and `/health/ready` report `warmup`, `unavailable` (why an engine is
  missing, e.g. Linux arm64 images are Whisper-only) and `arch`.
- `STT_TRANSCRIBE_TIMEOUT_SEC` (504 `timeout`), `STT_SHUTDOWN_GRACE_SEC`.
- Contract error codes `invalid_request`, `invalid_channel`, `not_found`,
  `method_not_allowed`, `timeout`; model-route codes documented.
- One `transcribe.done` JSON log line per request with requestId, engine, model,
  language, routing reason, audio seconds, latency and real-time factor.
- CUDA image published as `ghcr.io/semajehq/semaje-stt:<version>-cuda`.
- CI image smoke test: boots the image with a token set, waits for the Docker
  healthcheck, transcribes a committed fixture on both engines, checks the
  response shape, non-root user and graceful shutdown.
- FLEURS eval fails on a >10% relative CER regression against the dated baseline.
- Apache-2.0 `LICENSE`; images carry `org.opencontainers.image.licenses=Apache-2.0`.

### Changed
- `/health/ready` no longer requires the bearer token (compose and Docker
  healthchecks call it without one; with a token set the stack never became healthy).
- Readiness waits for every engine while warmup runs; `STT_WARMUP=false` is ready
  once engines are installed.
- Invalid `channel` is 400 `invalid_channel` (was 422 `audio_invalid`), checked
  before the upload is stored. Request validation errors are 400 in the contract
  shape (were FastAPI 422 `{detail}`).
- 500 `internal` messages no longer include engine internals; details are logged.
- Docs state counted coverage (1,693 listed, 1,674 routed, 7 measured) instead of
  "1,600+ languages".

### Fixed
- Upload size limit is enforced while the body streams in, before Starlette spools
  it to disk.
- Duration limit also applies after decoding, so containers that under-report
  their length cannot bypass `STT_MAX_DURATION_SEC`.
- `DELETE /models/{backend}/{model}` and `/models/download` accept registry ids
  only (`DELETE /models/faster-whisper/.` removed every Whisper model).
- A cancelled or timed-out request keeps its concurrency slot until the engine
  thread finishes, so `STT_MAX_CONCURRENCY` is a real bound.
- Upload extension allowlist and `-protocol_whitelist file` stop playlist
  uploads from making ffmpeg open other files or URLs.
- Bearer token compared in constant time; caller `x-request-id` bounded to
  128 safe characters.
- All Omnilingual/fairseq2 calls run on one thread (model switching from the API).
- A language no recognition engine lists (19 TTS-only registry entries) is refused
  with 400 `unknown_language` instead of being sent to an engine that cannot know it.

## [2.0.0] - 2026-10-12

### Added
- Standalone service split from the semaje monorepo: Whisper (faster-whisper or
  whisper.cpp) plus Meta Omnilingual ASR (1,600+ languages) behind one HTTP
  contract, per-language routing, any ffmpeg-decodable input, multi-arch CPU image.
