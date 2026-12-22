# semaje-stt launch readiness (self-host v1)

Audit of `main` at `eef7280` (release tag `v2.0.0` = `172eaec`), 2026-12-04.
Each row: what was checked, PASS or GAP, and the evidence (file:line at the
audited commit). The "Fix" column is filled in as each GAP is closed on
`feat/launch-readiness`.

Quality bar that no change may regress (FLEURS test, M4 CPU, smallest models):
Swahili CER 4.9% Omnilingual vs 24.3% Whisper; Amharic 11.6% vs 148%.

## 1. Contract (contract.md vs code vs platform `stt-client.ts`)

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 1.1 | `POST /transcribe` fields `audio, language, task, engine, diarize, channel, enhance` match client | PASS | `semaje_stt/app.py:399-409`; client `stt-client.ts:88-96` | |
| 1.2 | Response fields match platform `SttResult` zod schema (`language` string, `backend`/`model` strings, `audio`, `routing`, `requestId`) | PASS | `app.py:384-393,437`; `semaje/packages/schemas/src/index.ts:43-63`; test `tests/test_api.py:83-98` | |
| 1.3 | Every error uses `{error, code, requestId}` | GAP | FastAPI validation errors (missing `audio`) return 422 `{"detail": ...}`; unknown routes return 404 `{"detail"}`; no handler in `app.py` | |
| 1.4 | Invalid `channel` is a documented 400 code | GAP | `audio.py:143` raises `AudioError` (422 `audio_invalid`), not in contract table; checked only after the full upload is saved (`app.py:421`) | |
| 1.5 | Model-management error codes documented | GAP | `app.py:281,290,296,298,305` emit `model_download_failed`, `model_delete_failed`, `unknown_model`, `engine_unavailable`, `model_activate_failed`; contract.md lists none | |
| 1.6 | `/health/ready` reachable by the compose healthcheck when `STT_API_TOKEN` is set | GAP | `PUBLIC_PATHS` (`app.py:159`) omits `/health/ready`; compose healthcheck (`semaje/docker-compose.yml:90`) and image `HEALTHCHECK` (`Dockerfile:58-59`) send no token, so setting a token leaves `stt` unhealthy forever and `api`/`worker` never start | |
| 1.7 | Busy retry: `503 busy` + `Retry-After` honoured by client | PASS | `app.py:424-428`; client `stt-client.ts:38-42`; test `test_api.py:181-187` | |
| 1.8 | Contract tests cover every error code in the table | GAP | no test for missing `audio`, 0-byte upload, truncated file, unknown route shape, model-route codes | |

## 2. Release

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 2.1 | Tag push publishes multi-arch CPU image to `ghcr.io/semajehq/semaje-stt` | PASS | `.github/workflows/ci.yml:46-66`; registry has `2.0.0` index with `linux/amd64` + `linux/arm64` | |
| 2.2 | CUDA variant built and published | GAP | `Dockerfile.cuda` exists but no CI job builds it; registry tags contain no `cuda` | |
| 2.3 | OCI `source` label | PASS | published `2.0.0` config: `org.opencontainers.image.source=https://github.com/semajehq/semaje-stt` (from `docker/metadata-action`, `ci.yml:46-55`) | |
| 2.4 | OCI `licenses` label / LICENSE file | GAP | published label `org.opencontainers.image.licenses=""`; repo has no LICENSE file (`gh repo view` licenseInfo null) | |
| 2.5 | Labels present on locally built images | GAP | no `LABEL` in `Dockerfile` / `Dockerfile.cuda` | |
| 2.6 | Version single source + CHANGELOG | GAP | version duplicated in `app.py:34` and `pyproject.toml:4`; no CHANGELOG; no check that a `v*` tag matches the code version | |
| 2.7 | `v2.0.0` image matches what compose configures | GAP | compose pins `2.0.0` (`docker-compose.yml:72`) and sets `STT_ALLOW_NONCOMMERCIAL`/`STT_MMS_LANGUAGES` (`:83-84`), but MMS landed after the tag (`c3cec5a`); 2.0.0 ignores them. Needs a new release | |
| 2.8 | GHCR package visibility public | PASS (operator to confirm) | anonymous pull token + `tags/list` succeed for `semajehq/semaje-stt`; visibility is changed only in the GitHub UI | |

## 3. Image smoke in CI

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 3.1 | CI runs the built image, waits for health, transcribes a fixture, checks the response shape | GAP | `ci.yml:31-34` only imports modules inside the image | |
| 3.2 | Committed audio fixture, no model weights in git | GAP (fixture) / PASS (weights) | no fixture; `.gitignore` excludes `data/`, `vendor/`; models download at runtime (`app.py:128-145`) | |

## 4. Security

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 4.1 | `STT_API_TOKEN` enforced on every non-health route | PASS | `app.py:167-170`; test `test_api.py:172-178` | |
| 4.2 | Constant-time token compare | GAP | plain `!=` at `app.py:168` | |
| 4.3 | Upload size limit enforced before the body is fully read | GAP | `_save_upload` (`app.py:309-318`) runs after Starlette's multipart parser has already spooled the whole body to a temp file; a 50 GB POST fills the disk before the 413 | |
| 4.4 | Duration limit enforced | GAP (partial) | header duration checked in `audio.py:99-105`; containers without a duration (streamed WebM, raw ADTS) report 0 and bypass it; decode has no `-t` cap (`audio.py:146-155`) | |
| 4.5 | Format validation via ffprobe | PASS | `audio.py:158-169`, 415 on failure; test `test_api.py:140-143` | |
| 4.6 | Client filename cannot steer ffmpeg demuxers / protocols | GAP | upload keeps the caller's extension (`app.py:419-420`), e.g. `.m3u8`/`.ffconcat` selects playlist demuxers that open other files or URLs; no `-protocol_whitelist` on ffprobe/ffmpeg (`audio.py:150,159`) | |
| 4.7 | No path traversal via model params | GAP | `DELETE /models/{backend}/{model}` (`app.py:284-290`) calls `delete_model` (`models.py:241-254`) with no registry check: `DELETE /models/faster-whisper/.` resolves to `MODEL_ROOT/faster-whisper` and `rmtree`s every Whisper model; unknown backends fall through to a whisper.cpp path | |
| 4.8 | No path traversal via `language` | PASS | `language` only resolves through the registry (`router.py`, `semaje_languages`); unknown values raise `UnknownLanguage` | |
| 4.9 | Non-root container user | PASS | `Dockerfile:46-47`, `Dockerfile.cuda:33-34` (uid 10001); published config `User: semaje` | |
| 4.10 | No secrets in logs | PASS | request log fields `app.py:176-177` carry no headers; token never logged | |
| 4.11 | Untrusted `x-request-id` bounded | GAP | echoed verbatim into logs and response headers (`app.py:164`), any length | |
| 4.12 | 500 responses do not leak internals | GAP | `app.py:448` returns `str(exc)` (paths, library messages) to the caller | |

## 5. Robustness

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 5.1 | `STT_MAX_CONCURRENCY` bounds running work | GAP | slot released in the awaiting coroutine's `finally` (`app.py:434-436`); if the request task is cancelled (client disconnect, shutdown) the slot frees while the worker thread keeps transcribing, so more than N jobs run | |
| 5.2 | Request timeouts | GAP (partial) | queue wait (`config.py:81`) and ffmpeg (`config.py:75`) are bounded; engine time is not, and no knob exists | |
| 5.3 | Corrupt / empty / silent / huge audio return contract errors, not 500 | PASS (tests thin) | `test_api.py:140-169`; 0-byte and truncated uploads untested | |
| 5.4 | Graceful shutdown | GAP (partial) | uvicorn handles SIGTERM, but `uvicorn.run` (`app.py:453-455`) sets no `timeout_graceful_shutdown`, no shutdown log | |
| 5.5 | Healthcheck reflects model readiness | GAP (partial) | `/health/ready` is 200 as soon as any one engine loads (`app.py:207`), so the stack starts while Omnilingual is still downloading; with `STT_WARMUP=false` nothing loads until a request, so readiness never turns 200 | |

## 6. Observability

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 6.1 | JSON logs carry the forwarded `x-request-id` | PASS | `app.py:38-62,164,176` | |
| 6.2 | Per-transcription log with engine, model, language, timings | GAP | only the generic `http` line (`app.py:176`); engine/model/routing only in metrics labels (`app.py:394`) | |
| 6.3 | Prometheus metrics | PASS | `metrics.py`; test `test_api.py:249-253` | |

## 7. Platform fit

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 7.1 | Every env var compose sets is honoured | PASS (in code) / GAP (2.0.0 image, see 2.7) | `config.py:30-84`; `EVAL_REPORT_PATH` read by the evals (`evals/eval_fleurs.py:119`) | |
| 7.2 | arm64 Whisper-only detected and reported in `/health` and docs | GAP | `/health` shows `omnilingual: null` with no reason (`app.py:110-120`); README mentions it (`README.md` Gotchas) but `/health` and the 400 message do not | |
| 7.3 | Drift test between compose env and code | GAP | none | |

## 8. Licenses

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 8.1 | OSI-only defaults (Whisper MIT, Omnilingual Apache-2.0) | PASS | `models.py:24-25`; test `test_api.py:236-241` | |
| 8.2 | MMS-1b-all (CC-BY-NC-4.0) opt-in behind `STT_ALLOW_NONCOMMERCIAL` | PASS | `config.py:59`, `app.py:82-83`, `router.py:41-46`; test `test_api.py:266-276` | |
| 8.3 | Documented | PASS | `contract.md` engines table, `README.md` Kikuyu/Dholuo section | |
| 8.4 | Project LICENSE | GAP | see 2.4 | |

## 9. Evals

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 9.1 | `make eval` / `make eval-fleurs` documented | PASS | `Makefile:12-15`, `README.md` | |
| 9.2 | Absolute CER thresholds per language | PASS | `evals/fleurs_thresholds.json`, `eval_fleurs.py:149-153` | |
| 9.3 | Baseline-relative gate (fail on >10% relative CER regression) | GAP | thresholds have 40-65% headroom over the baseline (sw 0.08 vs 0.0487); the dated baseline file is never read | |

## 10. Docs

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 10.1 | Operator section: hardware sizing, complete env table, model choices, troubleshooting | GAP | README has a quick start and gotchas only; no env var table | |
