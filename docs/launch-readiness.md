# semaje-stt launch readiness (self-host v1)

Audit of `main` at `eef7280` (release tag `v2.0.0` = `172eaec`), 2026-12-04.
Each row: what was checked, PASS or GAP, and the evidence (file:line at the
audited commit). The "Fix" column names the change and the gate test that
proves it, or the exact blocker for a row that stays open. Status after
`feat/launch-readiness` (2026-12-22): every row is PASS or DONE except 2.7 and
the image half of 7.1, which need a published release, and 2.2 / 3.1, whose CI
jobs are written and unit-checked but first run on GitHub. `tests/test_docs.py`
fails if a GAP row has no blocker.

Quality bar that no change may regress (FLEURS test, M4 CPU, smallest models):
Swahili CER 4.9% Omnilingual vs 24.3% Whisper; Amharic 11.6% vs 148%.

## 1. Contract (contract.md vs code vs platform `stt-client.ts`)

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 1.1 | `POST /transcribe` fields `audio, language, task, engine, diarize, channel, enhance` match client | PASS | `semaje_stt/app.py:399-409`; client `stt-client.ts:88-96` | |
| 1.2 | Response fields match platform `SttResult` zod schema (`language` string, `backend`/`model` strings, `audio`, `routing`, `requestId`) | PASS | `app.py:384-393,437`; `semaje/packages/schemas/src/index.ts:43-63`; test `tests/test_api.py:83-98` | |
| 1.3 | Every error uses `{error, code, requestId}` | DONE (was GAP) | FastAPI validation errors (missing `audio`) return 422 `{"detail": ...}`; unknown routes return 404 `{"detail"}`; no handler in `app.py` | handlers for `RequestValidationError` (400 `invalid_request`) and Starlette HTTP errors (`not_found`, `method_not_allowed`) in `app.py`; `test_contract.py::test_errors_have_contract_shape`, `::test_framework_errors_have_contract_shape` |
| 1.4 | Invalid `channel` is a documented 400 code | DONE (was GAP) | `audio.py:143` raises `AudioError` (422 `audio_invalid`), not in contract table; checked only after the full upload is saved (`app.py:421`) | `InvalidChannel` 400 `invalid_channel`, checked before the upload is saved; `test_contract.py::test_errors_have_contract_shape[bad channel]`, `test_api.py::test_bad_parameters_are_400_class` |
| 1.5 | Model-management error codes documented | DONE (was GAP) | `app.py:281,290,296,298,305` emit `model_download_failed`, `model_delete_failed`, `unknown_model`, `engine_unavailable`, `model_activate_failed`; contract.md lists none | codes listed in contract.md Other routes; `test_contract.py::test_every_emitted_error_code_is_in_contract_md`, `::test_model_route_errors_have_contract_shape` |
| 1.6 | `/health/ready` reachable by the compose healthcheck when `STT_API_TOKEN` is set | DONE (was GAP) | `PUBLIC_PATHS` (`app.py:159`) omits `/health/ready`; compose healthcheck (`semaje/docker-compose.yml:90`) and image `HEALTHCHECK` (`Dockerfile:58-59`) send no token, so setting a token leaves `stt` unhealthy forever and `api`/`worker` never start | `/health/ready` in `PUBLIC_PATHS`; `test_security.py::test_health_probes_work_without_the_token`, `test_contract.py::test_public_paths_match_contract` |
| 1.7 | Busy retry: `503 busy` + `Retry-After` honoured by client | PASS | `app.py:424-428`; client `stt-client.ts:38-42`; test `test_api.py:181-187` | |
| 1.8 | Contract tests cover every error code in the table | DONE (was GAP) | no test for missing `audio`, 0-byte upload, truncated file, unknown route shape, model-route codes | `tests/test_contract.py`: missing audio, 0-byte, random bytes, text, truncated WAV, bad bool, 404/405, model-route codes |

## 2. Release

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 2.1 | Tag push publishes multi-arch CPU image to `ghcr.io/semajehq/semaje-stt` | PASS | `.github/workflows/ci.yml:46-66`; registry has `2.0.0` index with `linux/amd64` + `linux/arm64` | |
| 2.2 | CUDA variant built and published | DONE (proof on next CI run) (was GAP) | `Dockerfile.cuda` exists but no CI job builds it; registry tags contain no `cuda` | `image-cuda` job in `ci.yml` builds `Dockerfile.cuda`, smokes it on CPU and pushes `<version>-cuda`; `test_release.py::test_ci_builds_smokes_and_publishes_both_variants`. Not run locally (needs the CUDA base image and wheels download); first real proof is the next CI run on GitHub |
| 2.3 | OCI `source` label | PASS | published `2.0.0` config: `org.opencontainers.image.source=https://github.com/semajehq/semaje-stt` (from `docker/metadata-action`, `ci.yml:46-55`) | |
| 2.4 | OCI `licenses` label / LICENSE file | DONE (was GAP) | published label `org.opencontainers.image.licenses=""`; repo has no LICENSE file (`gh repo view` licenseInfo null) | `LICENSE` (Apache-2.0, as the platform README states for semaje-stt), `license` in pyproject, `org.opencontainers.image.licenses` in both Dockerfiles and CI metadata; `test_release.py::test_project_is_apache_2_licensed_everywhere` |
| 2.5 | Labels present on locally built images | DONE (was GAP) | no `LABEL` in `Dockerfile` / `Dockerfile.cuda` | `LABEL` block with `VERSION`/`REVISION` build args in both Dockerfiles; `test_release.py::test_images_run_as_non_root_with_oci_labels_and_healthcheck` |
| 2.6 | Version single source + CHANGELOG | DONE (was GAP) | version duplicated in `app.py:34` and `pyproject.toml:4`; no CHANGELOG; no check that a `v*` tag matches the code version | `semaje_stt.__version__` is the one source, `CHANGELOG.md` added, CI refuses a `v*` tag that differs; `test_release.py::test_version_has_one_source`, `::test_changelog_lists_the_code_version_or_unreleased_work` |
| 2.7 | `v2.0.0` image matches what compose configures | GAP (release step) (was GAP) | compose pins `2.0.0` (`docker-compose.yml:72`) and sets `STT_ALLOW_NONCOMMERCIAL`/`STT_MMS_LANGUAGES` (`:83-84`), but MMS landed after the tag (`c3cec5a`); 2.0.0 ignores them. Needs a new release | Blocked on publishing, which this branch does not do: merge to `main`, set `__version__`/pyproject/CHANGELOG to the new version (2.1.0), push tag `v2.1.0` so CI publishes the image, then bump `SEMAJE_STT_VERSION` default in `semaje/docker-compose.yml:88` from `2.0.0` |
| 2.8 | GHCR package visibility public | PASS (operator to confirm) | anonymous pull token + `tags/list` succeed for `semajehq/semaje-stt`; visibility is changed only in the GitHub UI | |

## 3. Image smoke in CI

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 3.1 | CI runs the built image, waits for health, transcribes a fixture, checks the response shape | DONE (proof on next CI run) (was GAP) | `ci.yml:31-34` only imports modules inside the image | `scripts/smoke_image.sh` + `scripts/smoke_check.py` run in both image jobs (token set, Docker healthcheck, fixture on both engines, response shape, non-root, SIGTERM); pure helpers covered by `test_release.py::test_smoke_shape_check_accepts_a_contract_payload`, `::test_smoke_speech_word_count`, `::test_multipart_body_is_well_formed`. Not run locally (image build downloads base images and wheels) |
| 3.2 | Committed audio fixture, no model weights in git | DONE (was GAP (fixture) / PASS (weights)) | no fixture; `.gitignore` excludes `data/`, `vendor/`; models download at runtime (`app.py:128-145`) | `tests/fixtures/tone-1s.wav` (generated 1 s tone, 32 KB); `test_release.py::test_smoke_fixture_is_the_synthesized_tone`, `::test_no_model_weights_or_large_binaries_are_tracked` |

## 4. Security

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 4.1 | `STT_API_TOKEN` enforced on every non-health route | PASS | `app.py:167-170`; test `test_api.py:172-178` | |
| 4.2 | Constant-time token compare | DONE (was GAP) | plain `!=` at `app.py:168` | `token_ok` uses `hmac.compare_digest`; `test_security.py::test_token_compare_is_constant_time` |
| 4.3 | Upload size limit enforced before the body is fully read | DONE (was GAP) | `_save_upload` (`app.py:309-318`) runs after Starlette's multipart parser has already spooled the whole body to a temp file; a 50 GB POST fills the disk before the 413 | `BodyLimitMiddleware` refuses a large declared `Content-Length` and counts streamed bytes; `test_security.py::test_body_limit_stops_reading_at_the_limit`, `::test_declared_oversize_body_is_refused_without_reading_a_byte`, `::test_declared_oversize_upload_is_rejected_before_reading`, `::test_json_routes_have_a_small_body_limit` |
| 4.4 | Duration limit enforced | DONE (was GAP (partial)) | header duration checked in `audio.py:99-105`; containers without a duration (streamed WebM, raw ADTS) report 0 and bypass it; decode has no `-t` cap (`audio.py:146-155`) | ffmpeg `-t` cap at limit + 1 s and `check_decoded_duration` after decode; `test_security.py::test_header_that_underreports_duration_is_still_413`, `::test_check_decoded_duration` |
| 4.5 | Format validation via ffprobe | PASS | `audio.py:158-169`, 415 on failure; test `test_api.py:140-143` | |
| 4.6 | Client filename cannot steer ffmpeg demuxers / protocols | DONE (was GAP) | upload keeps the caller's extension (`app.py:419-420`), e.g. `.m3u8`/`.ffconcat` selects playlist demuxers that open other files or URLs; no `-protocol_whitelist` on ffprobe/ffmpeg (`audio.py:150,159`) | `safe_suffix` allowlist (else `.bin`) and `-protocol_whitelist file` on ffprobe and ffmpeg; `test_security.py::test_safe_suffix`, `::test_ffmpeg_calls_only_allow_the_file_protocol`, `::test_playlist_uploads_never_reach_other_files_or_urls`, `::test_probe_refuses_network_protocols_even_for_a_playlist` |
| 4.7 | No path traversal via model params | DONE (was GAP) | `DELETE /models/{backend}/{model}` (`app.py:284-290`) calls `delete_model` (`models.py:241-254`) with no registry check: `DELETE /models/faster-whisper/.` resolves to `MODEL_ROOT/faster-whisper` and `rmtree`s every Whisper model; unknown backends fall through to a whisper.cpp path | `models.require_known` gates download and delete on registry ids; `test_security.py::test_model_files_are_touched_only_for_registry_ids`, `::test_delete_route_rejects_unknown_models` |
| 4.8 | No path traversal via `language` | PASS | `language` only resolves through the registry (`router.py`, `semaje_languages`); unknown values raise `UnknownLanguage` | |
| 4.9 | Non-root container user | PASS | `Dockerfile:46-47`, `Dockerfile.cuda:33-34` (uid 10001); published config `User: semaje` | |
| 4.10 | No secrets in logs | PASS | request log fields `app.py:176-177` carry no headers; token never logged | |
| 4.11 | Untrusted `x-request-id` bounded | DONE (was GAP) | echoed verbatim into logs and response headers (`app.py:164`), any length | `request_id_from` keeps 1-128 chars of `[A-Za-z0-9._:-]`, else generates one; `test_security.py::test_request_id_is_echoed_only_when_sane`, `::test_bad_request_id_is_replaced_in_response` |
| 4.12 | 500 responses do not leak internals | DONE (was GAP) | `app.py:448` returns `str(exc)` (paths, library messages) to the caller | 500 message points at the requestId; detail goes to `transcribe.failed`; `test_security.py::test_internal_error_message_is_generic`, `test_api.py::test_engine_error_is_500_with_request_id` |

## 5. Robustness

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 5.1 | `STT_MAX_CONCURRENCY` bounds running work | DONE (was GAP) | slot released in the awaiting coroutine's `finally` (`app.py:434-436`); if the request task is cancelled (client disconnect, shutdown) the slot frees while the worker thread keeps transcribing, so more than N jobs run | `run_bounded` releases the slot from the worker future's done callback; `test_robustness.py::test_slot_is_held_until_the_worker_thread_finishes`, `::test_run_bounded_propagates_engine_errors_and_releases` |
| 5.2 | Request timeouts | DONE (was GAP (partial)) | queue wait (`config.py:81`) and ffmpeg (`config.py:75`) are bounded; engine time is not, and no knob exists | `STT_TRANSCRIBE_TIMEOUT_SEC` (default 0 = off), 504 `timeout`, slot kept until the thread ends; `test_robustness.py::test_transcribe_timeout_is_504_and_keeps_the_slot_until_done` |
| 5.3 | Corrupt / empty / silent / huge audio return contract errors, not 500 | PASS (was PASS (tests thin)) | `test_api.py:140-169`; 0-byte and truncated uploads untested | 0-byte and truncated uploads now tested: `test_contract.py::test_errors_have_contract_shape[zero bytes]`, `::test_truncated_file_is_never_a_500` |
| 5.4 | Graceful shutdown | DONE (was GAP (partial)) | uvicorn handles SIGTERM, but `uvicorn.run` (`app.py:453-455`) sets no `timeout_graceful_shutdown`, no shutdown log | `timeout_graceful_shutdown=STT_SHUTDOWN_GRACE_SEC` and `stt.stop` log; `test_robustness.py::test_main_configures_graceful_shutdown`, `::test_lifespan_logs_start_and_stop` |
| 5.5 | Healthcheck reflects model readiness | DONE (was GAP (partial)) | `/health/ready` is 200 as soon as any one engine loads (`app.py:207`), so the stack starts while Omnilingual is still downloading; with `STT_WARMUP=false` nothing loads until a request, so readiness never turns 200 | `is_ready`: every engine during warmup, any after, installed with `STT_WARMUP=false`; `test_robustness.py::test_readiness_rule`, `::test_ready_endpoint_waits_for_every_engine_during_warmup`, `::test_warmup_false_is_ready_without_loading` |

## 6. Observability

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 6.1 | JSON logs carry the forwarded `x-request-id` | PASS | `app.py:38-62,164,176` | |
| 6.2 | Per-transcription log with engine, model, language, timings | DONE (was GAP) | only the generic `http` line (`app.py:176`); engine/model/routing only in metrics labels (`app.py:394`) | `transcribe.done` / `.rejected` / `.failed` / `.timeout` / `.busy` log lines; `test_robustness.py::test_transcription_log_carries_request_id_engine_model_and_timing`, `::test_rejections_are_logged_with_their_code` |
| 6.3 | Prometheus metrics | PASS | `metrics.py`; test `test_api.py:249-253` | |

## 7. Platform fit

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 7.1 | Every env var compose sets is honoured | PASS (code) / GAP (2.0.0 image, see 2.7) (was PASS (in code) / GAP (2.0.0 image, see 2.7)) | `config.py:30-84`; `EVAL_REPORT_PATH` read by the evals (`evals/eval_fleurs.py:119`) | `test_docs.py::test_every_compose_env_var_is_honoured`, `::test_platform_compose_matches_what_this_service_reads`; the published image catches up with the next release (2.7) |
| 7.2 | arm64 Whisper-only detected and reported in `/health` and docs | DONE (was GAP) | `/health` shows `omnilingual: null` with no reason (`app.py:110-120`); README mentions it (`README.md` Gotchas) but `/health` and the 400 message do not | `/health` `unavailable` + `arch`, and the 400 message carries the reason; `test_robustness.py::test_arm64_reason`, `::test_whisper_only_host_reports_why_in_health_and_errors`, `::test_swapping_an_engine_back_clears_its_reason` |
| 7.3 | Drift test between compose env and code | DONE (was GAP) | none | `test_docs.py::test_platform_compose_matches_what_this_service_reads` parses `../semaje/docker-compose.yml` (or `SEMAJE_COMPOSE`; skips when absent, e.g. CI), plus `::test_every_compose_env_var_is_honoured` and `::test_compose_parser` |

## 8. Licenses

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 8.1 | OSI-only defaults (Whisper MIT, Omnilingual Apache-2.0) | PASS | `models.py:24-25`; test `test_api.py:236-241` | |
| 8.2 | MMS-1b-all (CC-BY-NC-4.0) opt-in behind `STT_ALLOW_NONCOMMERCIAL` | PASS | `config.py:59`, `app.py:82-83`, `router.py:41-46`; test `test_api.py:266-276` | |
| 8.3 | Documented | PASS | `contract.md` engines table, `README.md` Kikuyu/Dholuo section | |
| 8.4 | Project LICENSE | DONE (was GAP) | see 2.4 | see 2.4 |

## 9. Evals

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 9.1 | `make eval` / `make eval-fleurs` documented | PASS | `Makefile:12-15`, `README.md` | |
| 9.2 | Absolute CER thresholds per language | PASS | `evals/fleurs_thresholds.json`, `eval_fleurs.py:149-153` | |
| 9.3 | Baseline-relative gate (fail on >10% relative CER regression) | DONE (was GAP) | thresholds have 40-65% headroom over the baseline (sw 0.08 vs 0.0487); the dated baseline file is never read | `compare_to_baseline` in `eval_fleurs.py`, default +10% relative, `--require-baseline`; `tests/test_eval_gate.py` (e.g. `::test_amharic_regression_is_caught`, `::test_eval_fails_on_relative_regression_within_absolute_threshold`) |

## 10. Docs

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 10.1 | Operator section: hardware sizing, complete env table, model choices, troubleshooting | DONE (was GAP) | README has a quick start and gotchas only; no env var table | README Operator guide; `test_docs.py::test_readme_documents_operator_topics`, `::test_every_env_var_the_service_reads_is_documented` |

## 11. Routing

| # | Item | Status | Evidence | Fix |
|---|---|---|---|---|
| 11.1 | `auto` never routes a language to an engine that does not list it | DONE (was GAP, found 2026-12-22) | 19 registry entries exist only for TTS voices (e.g. `ara_Arab`, `sqi_Latn`); `auto` sent them to Whisper auto-detect and `engine=whisper` to language-agnostic Omnilingual CTC | `router.route` raises `UnknownLanguage` (400) under every policy (branch `fix/router-refuse-unrouted-languages`, merged); `test_router.py::test_language_without_any_recognition_engine_is_refused`, `::test_every_registry_language_routes_to_an_engine_that_lists_it_or_is_refused`, `test_docs.py::test_coverage_numbers_in_docs_match_the_registry` |
