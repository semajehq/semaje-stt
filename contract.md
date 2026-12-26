# STT Service Contract (v2)

Open-source speech-to-text for any audio format. The registry lists 1,693
languages; 1,674 are routed to an installed engine by default (1,642 Omnilingual,
32 Whisper) and accuracy is measured for 7. The only component that runs a
speech-recognition model. The semaje platform calls this contract
through its STT client (`services/speech/stt-client.ts` in semajehq/semaje).

Base URL: `STT_URL` (default `http://localhost:8011`). Optional auth: when
`STT_API_TOKEN` is set, every route except the probes `/health`, `/health/live`
and `/health/ready` requires `Authorization: Bearer <token>` (compared in
constant time). Every response carries `x-request-id`: the caller's value when it
is 1-128 characters of `[A-Za-z0-9._:-]`, else a generated one.

## Engines

| Family | Runtime | License | Languages | Notes |
|---|---|---|---|---|
| `whisper` | faster-whisper (default) or whisper.cpp | MIT | 99 | word timestamps, confidence, translate→English |
| `omnilingual` | Meta Omnilingual ASR (fairseq2) | Apache-2.0 | 1,672 | low-resource coverage; segment-level timestamps |
| `mms` (opt-in) | Meta MMS-1b-all + language adapters | **CC-BY-NC-4.0** | `STT_MMS_LANGUAGES` (default kik, luo) | only with `STT_ALLOW_NONCOMMERCIAL=true`; replaces Omnilingual for those languages where it measured better |

**Routing** (`router.route`, pure): with `engine=auto` a language Whisper handles
well (`STT_WHISPER_STRONG`, default ≤15% FLEURS WER list) goes to Whisper;
everything else goes to Omnilingual. With no language, Whisper's language ID
decides (detections below p=0.6 go to Omnilingual). `translate` always runs on
Whisper. A missing engine degrades to the other where it can; otherwise 400.
A language no recognition engine lists (19 registry entries that exist only for
text-to-speech voices, e.g. `ara_Arab`, `sqi_Latn`) is refused with 400
`unknown_language` under every `engine` value, never guessed.

## `POST /transcribe` (multipart)

| field | required | notes |
|---|---|---|
| `audio` | yes | any ffmpeg-decodable audio/video: MP3, AAC/M4A, Opus/WebM, Ogg, FLAC, ALAC, WAV (8–96 kHz, 16/24/32-bit, µ-law), AIFF, AMR, WMA, MP4/MOV/MKV/AVI |
| `language` | no | any registry form: `sw`, `swa`, `swh`, `swh_Latn`, `sw-KE`, `Swahili`. Omit/`auto` to detect |
| `task` | no | `transcribe` (default) or `translate` |
| `engine` | no | `auto` (default `STT_ROUTING`) · `whisper` · `omnilingual` |
| `diarize` | no | label who speaks, with the speaker model in use (see `diarization` below) |
| `speakers` | no | how many people speak, 1-20; 0 (default) works it out |
| `channel` | no | `mix` (default; dialogue-weighted for 5.1/7.1) · `left` · `right` · channel index |
| `enhance` | no | high-pass + FFT denoise + dynamic loudness for noisy/quiet recordings |

Request bodies are limited while they stream in: `/transcribe` to
`STT_MAX_UPLOAD_MB` plus 1 MB of multipart overhead, every other route to 1 MB.
A larger declared `Content-Length` is refused before any byte is read; a chunked
upload is cut off as soon as it crosses the limit. The upload's file extension is
kept only for known audio/video containers (anything else is stored as `.bin`
and detected from its bytes), and ffmpeg/ffprobe may only open local files
(`-protocol_whitelist file`), so playlists (`.m3u8`, `.ffconcat`) can never
reach other files or URLs.

Response `200`:

```json
{
  "text": "habari ya asubuhi",
  "language": "sw",
  "languageCode": "swh_Latn",
  "languageName": "Swahili",
  "engineLanguage": "swh_Latn",
  "duration": 9.12,
  "segments": [{ "start": 0.0, "end": 9.12, "text": "habari ya asubuhi" }],
  "engine": "omnilingual",
  "backend": "omnilingual",
  "model": "omniASR_CTC_300M_v2",
  "routing": { "engine": "omnilingual", "language": "swh_Latn", "canonical": "swh_Latn", "reason": "Swahili is better served by Omnilingual" },
  "audio": { "container": "mp3", "codec": "mp3", "sampleRate": 44100, "channels": 2, "duration": 9.12, "bitRate": 128000, "hasVideo": false, "channelLayout": "stereo" },
  "timings": { "decodeMs": 41.0, "transcribeMs": 812.3 },
  "requestId": "…"
}
```

`language` keeps v1 semantics (Whisper code when one exists, else the canonical
code). Whisper segments additionally carry `confidence` (0..1) and `words`
`[{start,end,word,probability}]`. Silent or zero-length audio returns
`text: ""`, `segments: []` with 200. With `diarize=true` the
response also carries `diarization`: `{backend, model, speakers, reason?}`.
`backend` is `sherpa-onnx` (a model from `GET /models`), `pyannote` (operator
install) or `none`, in which case segments carry no `speaker` and `reason` says
why (no speaker model, or detection failed; the transcript is still returned).
`diarizationBackend` repeats `backend`. Otherwise every segment carries
`speaker` (`"Speaker 1"`, `"Speaker 2"`... in order of first voice), and a
segment is split where the speaker changes.

Errors, on every route: `{ "error", "code", "requestId" }` (never FastAPI's
`{ "detail" }`).

| status | code | meaning |
|---|---|---|
| 400 | `invalid_request` | missing `audio`, malformed field (e.g. `diarize=maybe`), malformed JSON body |
| 400 | `invalid_task` · `invalid_engine` · `invalid_channel` · `unknown_language` | fix the request. `unknown_language` also covers a language only Omnilingual serves on a Whisper-only host; the message says why (e.g. Linux arm64) |
| 401 | `unauthorized` | bad/missing bearer token |
| 404 · 405 | `not_found` · `method_not_allowed` | no such route / method |
| 413 | `upload_too_large` (`STT_MAX_UPLOAD_MB`) · `audio_too_long` (`STT_MAX_DURATION_SEC`) | duration is checked from the header and again after decoding (decode stops 1 s past the limit), so a container that hides its length cannot bypass it |
| 415 | `no_audio_stream` · `undecodable_audio` | not audio, empty, corrupt, or DRM |
| 503 | `busy` + `Retry-After` | `STT_MAX_CONCURRENCY` slots full for `STT_QUEUE_TIMEOUT_SEC` |
| 504 | `timeout` | ran longer than `STT_TRANSCRIBE_TIMEOUT_SEC` (default 0 = no limit). The engine finishes in the background and keeps its slot until then |
| 500 | `internal` | engine failure. The message only points at the requestId; details are in the STT log |

Concurrency: a slot is held until the engine thread finishes, even if the caller
disconnects or times out, so at most `STT_MAX_CONCURRENCY` transcriptions ever run.

## Other routes

- `GET /languages?q=&engine=`: registry rows with `engines` (installed engines that cover it), `whisperStrong`, `translate`.
- `GET /models`: Whisper + Omnilingual model registry with license, size, install state, hardware recommendation; `activeByFamily`.
  A Whisper row with `language` (ISO 639-3) and `languageName` knows only that language.
- `POST /models/download` · `POST /models/activate` `{backend, model}` · `DELETE /models/{backend}/{model}`.
  Only registry ids are accepted (`backend` one of `faster-whisper`, `whisper.cpp`,
  `omnilingual`, `diarization`), so no request can name a filesystem path. Errors (400):
  `unknown_model`, `engine_unavailable`, `model_activate_failed` (activate),
  `model_download_failed` (download), `model_delete_failed` (delete, including
  unknown ids and the active model). Protect these with `STT_API_TOKEN` on any
  shared network. Speaker models (`diarization`): the first one downloaded is put in
  use; the one in use may be deleted, and another downloaded one takes over.
  `POST /models/download` answers when the files are in place; with `"wait": false` it answers 202
  at once. Either way `GET /models` rows carry `download`: null, or `{state, error, doneBytes,
  totalBytes}` with `state` `downloading` or `failed` for downloads started with `wait: false`.
  Single-language models: activating one adds it for its language and leaves the general model
  in place; `activeByFamily.languages` lists them. `{"use": false}` on activate stops using it
  (`active` is null), and so does deleting it. `routing.reason` names it when it was used.
  With `HF_HUB_OFFLINE=1`, download answers `model_download_failed` and says so.
- `GET /health` (always 200, informational): `ok`, `ready`, `warmup`
  (`idle` · `running` · `done` · `off`), `engines` (per family `{backend, model, ready}`
  or `null`), `unavailable` (family to the reason it is missing, e.g. Linux arm64
  images are Whisper-only because fairseq2 has no arm64 wheels), `notLoaded`
  (installed engines that failed to load during warmup, e.g. no network; requests
  retry the load, and only a missing native library or module disables an engine), `arch`, `diarization` (`{model}` in use, or null), `languageModels`
  (ISO 639-3 to `{backend, model, ready}` for single-language models in use),
  `inflight`, `maxConcurrency`, `version`, plus v1 `backend`/`model`/`device`/`computeType`.
- `GET /health/ready`: same body; 200 when ready, else 503. While warmup runs,
  every installed engine must be loaded; after warmup, any loaded engine is
  enough (a failed engine degrades instead of blocking the stack); with
  `STT_WARMUP=false`, installed is enough (models load on first request).
- `GET /health/live`: `{ "ok": true }` while the process serves.
- `GET /metrics`: Prometheus: requests, latency, audio seconds, real-time factor, failures by code, capacity rejections.

## Guarantees

- Uploads stream to disk (never fully in RAM) and are deleted after the request.
- Transcription runs off the event loop; health checks stay responsive under load.
- `STT_WARMUP=true` (default) loads every engine at startup so no request waits on a model download.
- On SIGTERM the service stops accepting and waits up to `STT_SHUTDOWN_GRACE_SEC`
  (default 30) for in-flight requests.
- One JSON log line per transcription (`transcribe.done`) with `requestId`,
  `engine`, `backend`, `model`, `language`, routing `reason`, `audioSec`, `ms`,
  `rtf`, `timings`; `transcribe.rejected` / `transcribe.failed` / `transcribe.timeout`
  / `transcribe.busy` for the other outcomes, and an `http` line per request.
