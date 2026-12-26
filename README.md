# semaje-stt

Open-source speech-to-text for any audio: Whisper + Meta Omnilingual ASR behind
one HTTP contract ([contract.md](contract.md)). Part of
[semaje](https://github.com/semajehq/semaje); runs standalone too.

Language coverage, counted from the pinned registry: the registry lists **1,693
languages**; **1,674** are routed to an installed engine by default (1,642 to
Omnilingual, 32 to Whisper) and the other 19 get a clear 400 `unknown_language`.
Accuracy is measured for **7 languages** (tables below and in semaje's
`docs/languages.md`). Routed means an engine lists the language, not that its
accuracy is known.

```bash
docker run -p 8011:8011 -v semaje-models:/models ghcr.io/semajehq/semaje-stt:2.3.0
curl -F audio=@meeting.m4a -F language=sw http://localhost:8011/transcribe
```

Native (needed on Apple Silicon for the Omnilingual engine):

```bash
make setup            # venv + models in ~/.local/share/semaje (outside cloud-synced folders)
make run              # :8011
make test             # gate tests (~5 s, no models; needs ffmpeg)
make eval-fleurs      # real-speech WER/CER per language on FLEURS (service running)
make eval             # English smoke eval (macOS `say`)
```

| file | role |
|---|---|
| `semaje_stt/app.py` | FastAPI surface, auth, request ids, concurrency limits, readiness |
| `semaje_stt/audio.py` | ffprobe/ffmpeg intake, dialogue-aware downmix, enhancement, silence chunking |
| `semaje_stt/router.py` | pure engine routing per language |
| `semaje_stt/engines/` | `faster_whisper_engine`, `whisper_cpp_engine`, `omnilingual_engine` |
| `semaje_stt/models.py` | model registry (licenses, sizes), downloads, active model |
| `semaje_stt/metrics.py` | Prometheus metrics |
| `semaje_stt/evals/` | FLEURS multilingual eval + thresholds + dated baselines |

Languages come from [semaje-languages](https://github.com/semajehq/semaje-languages)
(pinned in `requirements.txt`).

## Operator guide (self-host)

### Images

Published to `ghcr.io/semajehq/semaje-stt` (public) on every `v*` tag and on `main`:

| tag | what |
|---|---|
| `X.Y.Z`, `X.Y`, `latest` | CPU, multi-arch. `linux/amd64` has Whisper + Omnilingual; `linux/arm64` is Whisper-only (see below) |
| `X.Y.Z-cuda`, `X.Y-cuda`, `latest-cuda` | NVIDIA CUDA 12, `linux/amd64`, both engines on the GPU |
| `main`, `main-cuda`, `sha-<commit>`, `sha-<commit>-cuda` | unreleased builds of `main` |

Every image runs as uid 10001 (`semaje`), keeps models in the `/models` volume
(downloaded on first start, never baked in), and has a Docker `HEALTHCHECK` on
`/health/ready`. CI boots each image, waits for that healthcheck with a token set,
and transcribes a committed fixture on both engines before publishing
(`scripts/smoke_image.sh`; run it against any local build the same way).

**Linux arm64 (Graviton, Ampere, Raspberry Pi, Docker on Apple Silicon)**: fairseq2,
Omnilingual's runtime, ships no Linux arm64 wheels, so the arm64 image is
Whisper-only. It starts normally; `/health` reports
`"unavailable": {"omnilingual": "not available on Linux arm64: ..."}` and a request
for a language only Omnilingual serves gets 400 `unknown_language` with the same
reason. For low-resource languages on ARM hardware run the `linux/amd64` image
(emulated, slow) or run natively on macOS with `make setup`.

### Hardware sizing

RAM figures are resident model size plus headroom; add about 0.1 GB per minute of
audio per concurrent request (decoded 16 kHz float32 samples are held in memory).

| profile | image | models | CPU / RAM / disk | notes |
|---|---|---|---|---|
| Minimal | CPU, arm64 or amd64 | Whisper `base` only | 2 vCPU / 4 GB / 8 GB | no low-resource languages on arm64 |
| Default (compose) | CPU, amd64 | Whisper `base` + `omniASR_CTC_300M_v2` | 4 vCPU / 8 GB / 12 GB | measured quality bar below; RTF 0.1-0.25 on a laptop CPU |
| Better CPU | CPU, amd64 | Whisper `small` + `omniASR_CTC_1B_v2` | 8 vCPU / 16 GB / 16 GB | |
| GPU | `-cuda` | Whisper `large-v3-turbo` + `omniASR_LLM_1B_v2` (image defaults) | 16 GB VRAM (T4, L4, A10) / 16 GB RAM / 25 GB | `STT_MAX_CONCURRENCY=2` by default |

`GET /models` lists every model with its license, disk, RAM and VRAM needs and a
recommendation for the host it runs on. Model sizes: Whisper tiny 75 MB to
large-v3 3.1 GB; Omnilingual CTC-300M 1.3 GB, CTC-1B 3.9 GB, LLM-300M 6.5 GB,
LLM-1B 9.1 GB (see `semaje_stt/models.py` and `semaje_stt/catalog.py`).

### Model choices

- **Whisper** (MIT): strong on ~30 high-resource languages (`STT_WHISPER_STRONG`),
  word timestamps, translation to English. `base` is the CPU default; `large-v3-turbo`
  on a GPU. `large-v2` is there for recordings where v3 invents words in silences.
- **Omnilingual ASR** (Apache-2.0): Meta lists 1,600+ languages for the model;
  1,642 registry entries route here by default. `auto` routing sends every
  language Whisper is not strong at here. CTC cards are fast and language-agnostic;
  LLM cards take a language hint and are more accurate but need much more memory
  (LLM-300M on CPU: ~4x slower than real time).
- **MMS-1b-all** (CC-BY-NC-4.0, opt-in only): see [Kikuyu and Dholuo](#kikuyu-and-dholuo).
- Switch at runtime with `POST /models/activate`; the choice persists in
  `/models/.semaje-active.json` and **wins over the env vars** on later starts.
  Delete that file (or activate again) to go back to the env defaults.

#### Models that know one language

These run next to the general Whisper model and get only recordings in their own language: the
language in the request, or one detected with at least 60% confidence. Everything else, and
translation, stays where it was. Several can be in use, one per language.

| language | models | download |
|---|---|---|
| English | `tiny.en`, `base.en`, `small.en`, `medium.en` | 78 MB to 1.5 GB |
| English, faster | `distil-small.en`, `distil-medium.en`, `distil-large-v3.5` | 336 MB to 1.5 GB |
| Swedish | `kb-whisper-small`, `kb-whisper-large` | 488 MB, 3.1 GB |
| Hebrew | `ivrit-large-v3-turbo` | 1.6 GB |
| Japanese | `kotoba-whisper-v2` | 1.5 GB |
| Kinyarwanda | `kinyarwanda-large-v3-turbo` | 1.6 GB |

```bash
curl -X POST localhost:8011/models/download -H 'Content-Type: application/json' \
  -d '{"backend":"faster-whisper","model":"base.en"}'
curl -X POST localhost:8011/models/activate -H 'Content-Type: application/json' \
  -d '{"backend":"faster-whisper","model":"base.en"}'          # "use": false stops using it
```

Semaje has not measured the accuracy of any of them. Each one in use also takes its own memory.
Kinyarwanda needs its language chosen: Whisper cannot detect it.

whisper.cpp needs its own program (`WHISPER_CPP_BIN`), which the images do not include; without it
its models are listed as unavailable. It also has compressed copies (`base-q5_1` to `large-v3-q5_0`): about a third of the size,
slightly less exact.

To be listed, a model must allow commercial use, need no account, and come in a format the engine
reads as is. That leaves out, for example, `Sunbird/faster-whisper-51-african-languages`
(Apache-2.0, but its author asks for a signed-in Hugging Face account).

### Environment variables

| variable | default | what |
|---|---|---|
| `STT_ROUTING` | `auto` | `auto` (per-language), `whisper`, or `omnilingual` |
| `STT_WHISPER_BACKEND` | `faster-whisper` | or `whisper.cpp` (legacy alias `WHISPER_BACKEND`) |
| `STT_WHISPER_MODEL` | `base` (CUDA: `large-v3-turbo`) | `tiny` `base` `small` `medium` `large-v3-turbo` `large-v3` (alias `WHISPER_MODEL`) |
| `STT_DEVICE` | `cpu` (CUDA: `cuda`) | Whisper device: `cpu`, `cuda`, `auto` (alias `WHISPER_DEVICE`) |
| `STT_COMPUTE_TYPE` | `int8` (CUDA: `float16`) | Whisper precision (alias `WHISPER_COMPUTE_TYPE`) |
| `STT_WHISPER_STRONG` | built-in list | comma list of Whisper codes routed to Whisper under `auto` |
| `WHISPER_CPP_BIN` · `WHISPER_CPP_MODEL` · `WHISPER_CPP_THREADS` | `vendor/whisper.cpp/...` | whisper.cpp backend only |
| `STT_OMNILINGUAL_ENABLED` | `true` | `false` runs Whisper only |
| `STT_OMNILINGUAL_MODEL` | `omniASR_CTC_300M_v2` (CUDA: `omniASR_LLM_1B_v2`) | Omnilingual model card |
| `STT_OMNILINGUAL_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `mps` |
| `STT_OMNILINGUAL_DTYPE` | `auto` | `float32` on CPU, `bfloat16` on GPU; `bfloat16` on CPU halves RAM, slower |
| `STT_OMNILINGUAL_BATCH` | `4` | chunks per Omnilingual batch |
| `STT_OMNILINGUAL_MAX_CHUNK_SEC` | `30` | silence-cut chunk length (cards reject >= 40 s) |
| `STT_ALLOW_NONCOMMERCIAL` | `false` | allow MMS-1b-all (CC-BY-NC-4.0) |
| `STT_MMS_LANGUAGES` | `kik,luo` | ISO 639-3 codes MMS serves when allowed |
| `STT_MMS_MODEL` · `STT_MMS_CACHE` | `facebook/mms-1b-all` · HF default | MMS weights and cache dir |
| `STT_MODEL_DIR` | `/models` in images | model cache (aliases `WHISPER_MODEL_DIR`, `HF_HOME`) |
| `HF_HUB_OFFLINE` | empty | `1` switches off downloads from Hugging Face; models already on disk keep working |
| `STT_WARMUP` | `true` | load every engine at startup; readiness waits for them |
| `STT_API_TOKEN` | empty | when set, every route except `/health*` needs `Authorization: Bearer` |
| `STT_MAX_UPLOAD_MB` | `2048` | request body limit, enforced while it streams |
| `STT_MAX_DURATION_SEC` | `21600` | audio length limit (header and decoded) |
| `STT_MAX_CONCURRENCY` | `1` (CUDA: `2`) | transcriptions running at once; size to RAM |
| `STT_QUEUE_TIMEOUT_SEC` | `300` | wait for a slot before 503 `busy` |
| `STT_TRANSCRIBE_TIMEOUT_SEC` | `0` (off) | 504 `timeout` after this many seconds |
| `STT_FFMPEG_TIMEOUT_SEC` | `1800` | decode timeout |
| `FFMPEG_BIN` · `FFPROBE_BIN` | `ffmpeg` · `ffprobe` | decoder binaries |
| `STT_SHUTDOWN_GRACE_SEC` | `30` | on SIGTERM, wait this long for in-flight requests |
| `STT_LOG_LEVEL` | `INFO` | JSON logs on stderr |
| `STT_HOST` · `STT_PORT` | `0.0.0.0` · `8011` | listen address (aliases `WHISPER_HOST`, `WHISPER_PORT`) |
| `STT_DIARIZATION_MODEL` | empty | speaker model to download and use at startup, e.g. `wespeaker-campplus`; empty: none until one is downloaded |
| `STT_DIARIZATION_THRESHOLD` | `0` (per model) | 0-1; lower finds more speakers. Ignored when the request gives `speakers` |
| `STT_DIARIZATION_THREADS` | up to `4` | CPU threads for speaker detection |
| `PYANNOTE_MODEL` · `HF_TOKEN` | `pyannote/speaker-diarization-3.1` | used only when `pyannote.audio` is installed (`requirements-diarization.txt`) and no speaker model above is |
| `NVIDIA_VISIBLE_DEVICES` | set by the NVIDIA runtime | GPU hint for `GET /models` recommendations |

Eval-only: `STT_URL` (legacy `WHISPER_URL`), `EVAL_REPORT_PATH`, `EVAL_WER_THRESHOLD`, `FLEURS_N`,
`FLEURS_CACHE`, `FLEURS_BASELINE`, `FLEURS_MAX_REL_REGRESSION`,
`FLEURS_REQUIRE_BASELINE`, `WAXAL_N`, `WAXAL_CACHE`.

Security notes: set `STT_API_TOKEN` whenever the port is reachable by anything
but the platform (model download/activate/delete are on the same API). Bodies are
capped while streaming; slow-upload (slowloris) protection belongs to the reverse
proxy in front. Give the container a `stop_grace_period` at least
`STT_SHUTDOWN_GRACE_SEC` so in-flight requests finish on restart.

### Evals (quality gate)

| command | what | gate |
|---|---|---|
| `make test` | gate tests, no models, ~5 s | every commit (CI) |
| `make eval-fleurs` | real speech, 6 languages x 5 FLEURS clips, against a running service | absolute CER per language (`evals/fleurs_thresholds.json`), **and** no more than +10% relative CER vs the newest `evals/fleurs-baseline-*.json` where comparable (same N, same engine:model), and `auto` never worse than forced Whisper |
| `make eval-fleurs ARGS="--engines auto,whisper --require-baseline"` | periodic run | as above; also fails if a row cannot be compared to the baseline |
| `make eval-waxal` | Kikuyu/Dholuo on WAXAL | `evals/waxal_thresholds.json` |
| `make eval-diarization` | speech credited to the wrong person, on stitched conversations with known speakers | error <= 0.15 with the speaker count given |
| `make eval` | English smoke with macOS `say` | worst WER <= `EVAL_WER_THRESHOLD` (0.20) |

Exit code 1 on any failure; the JSON report (`EVAL_REPORT_PATH`) lists every check.
After an intentional model upgrade, run the eval, review it, and commit the report
as a new dated `fleurs-baseline-YYYY-MM-DD.json`.

### Who said what (diarization)

Speaker labels need a speaker model. None ships in the image; pick one from `GET /models`
(`backend: "diarization"`) and download it. No account or token is needed, and files are checked
against a pinned SHA-256.

```bash
curl -X POST localhost:8011/models/download -H 'Content-Type: application/json' \
  -d '{"backend":"diarization","model":"wespeaker-campplus"}'
curl -F audio=@meeting.mp3 -F diarize=true -F speakers=2 localhost:8011/transcribe
```

| model | download | license | tested here |
|---|---|---|---|
| `wespeaker-campplus` (recommended) | 35 MB | CC-BY-4.0 | yes |
| `wespeaker-resnet34` | 33 MB | CC-BY-4.0 | yes |
| `3dspeaker-campplus-zh-en` | 34 MB | Apache-2.0 | no |
| `nemo-titanet-large` | 107 MB | CC-BY-4.0 | no |
| `wespeaker-resnet152` | 85 MB | CC-BY-4.0 | no |
| `wespeaker-resnet221` | 101 MB | CC-BY-4.0 | no |
| `wespeaker-resnet293` | 120 MB | CC-BY-4.0 | no |
| `3dspeaker-eres2net-en` | 33 MB | Apache-2.0 | no |
| `3dspeaker-eres2netv2-zh` | 78 MB | Apache-2.0 | no |

The first model downloaded is used; `POST /models/activate` switches. Send `speakers` when you know
how many people talk: guessing the count is the most common mistake. Without a speaker model the
transcript has no speakers and `diarization.reason` says why.

Measured 2026-12-27 on an Apple M4 CPU, 6 stitched conversations of 2 to 4 synthetic macOS voices
(207 s in all, no overlapping speech, so a best case): CAM++ gave 6-13% of speech to the wrong
person or to nobody and counted the speakers right in 6 of 6; ResNet34 4-13% and 6 of 6. On one real
34 s two-person recording CAM++ found 2 speakers and ResNet34 found 3. Kikuyu, Dholuo and Swahili
conversations are not measured yet: `make eval-diarization` runs them on WAXAL.

### Troubleshooting

| symptom | cause / fix |
|---|---|
| `stt` never healthy, compose waits forever, token set | 2.0.0 required the token on `/health/ready`; fixed after 2.0.0 (probes are public). Upgrade, or leave `STT_API_TOKEN` empty on 2.0.0 |
| `/health/ready` 503 for minutes on first start | models downloading into the volume; logs show `warmup.done` per engine. `"warmup": "running"` in `/health` |
| 400 `unknown_language` "...needs the Omnilingual engine..." | Whisper-only host: arm64 image, `STT_OMNILINGUAL_ENABLED=false`, or a broken install; `/health` `unavailable` says which |
| `warmup.engine_disabled` with `libsndfile` | Omnilingual runtime cannot load; install `libsndfile1` (native) or use the image |
| 503 `busy` | all `STT_MAX_CONCURRENCY` slots busy for `STT_QUEUE_TIMEOUT_SEC`; the platform retries 3 times. Raise concurrency only with RAM to match |
| 413 `upload_too_large` / `audio_too_long` | raise `STT_MAX_UPLOAD_MB` / `STT_MAX_DURATION_SEC` |
| `STT_WHISPER_MODEL` change has no effect | an earlier `POST /models/activate` persisted a choice in `/models/.semaje-active.json`, which wins |
| Omnilingual LLM card very slow on CPU | expected (~4x slower than real time); use a CTC card on CPU or the `-cuda` image |
| one failed request | every log line carries `requestId` (the platform forwards `x-request-id`): `docker logs stt 2>&1 \| grep <id>`; `transcribe.failed` has the engine error |

## Measured (2026-10-12, Apple M4 CPU, smallest models, FLEURS test, 5 clips)

| language | auto → engine | CER | Whisper-only CER |
|---|---|---|---|
| English | Whisper base | 2.8% | 2.8% |
| Swahili | Omnilingual CTC-300M | 4.9% | 24.3% |
| Amharic | Omnilingual | 11.6% | 148% |
| Yoruba | Omnilingual | 26.1% | 51.5% |
| Luo | Omnilingual | 6.9% | n/a |
| Luganda | Omnilingual | 4.9% | n/a |

All runs faster than real time (RTF 0.09–0.25). Larger models (`omniASR_LLM_1B_v2`,
`large-v3-turbo`) cut error further on GPU.

## Kikuyu and Dholuo

Measured on Google WAXAL test recordings (8 speakers per language; rows whose
audio does not match the script excluded, including one Kikuyu speaker who
paraphrases instead of reading), identical 40 clips per engine:

| Language | Omnilingual CTC-300M (default) | Omnilingual LLM-300M | MMS-1b-all + adapter (opt-in, non-commercial) |
|---|---|---|---|
| Kikuyu | CER 21.4%, WER 86.1% | CER 23.8%, WER 84.0% | **CER 19.1%, WER 57.1%** |
| Dholuo | CER 10.7%, WER 47.6% | **CER 8.0%, WER 31.9%** | CER 10.0%, WER 37.3% |

Which to run:

- **Dholuo**: the open-licensed LLM card is best. Set
  `STT_OMNILINGUAL_MODEL=omniASR_LLM_300M_v2` (6.5 GB; ~40 s per 10 s clip on a
  laptop CPU in bfloat16, real time on a GPU) and keep `luo` out of
  `STT_MMS_LANGUAGES`.
- **Kikuyu**: the LLM card does not help; MMS-1b-all is clearly better on words
  but is non-commercial (`STT_ALLOW_NONCOMMERCIAL=true`, `STT_MMS_LANGUAGES=kik`).
- Default (CPU, CTC-300M): if you accept the non-commercial license,
  `STT_MMS_LANGUAGES=kik,luo` is best for both.

On a larger 100-clip Dholuo sample the two are even on characters (Omnilingual
10.4%, MMS 11.4% CER) while MMS stays ahead on words (WER 41.0% vs 48.1%).

MMS-1b-all (the ASR C-elo Labs uses for Kikuyu) wins on words because its
language adapter keeps output inside the language's orthography; Omnilingual's
language-agnostic CTC model sometimes writes `ä`/`å` for Kikuyu `ĩ`/`ũ`. Its
weights are CC-BY-NC-4.0, so it is off by default:

```bash
pip install -r requirements-mms.txt
STT_ALLOW_NONCOMMERCIAL=true STT_MMS_LANGUAGES=kik,luo make run
make eval-waxal ARGS="--langs kik,luo --n 40"
```

With the opt-in, requests for `STT_MMS_LANGUAGES` route to MMS (response
`engine: "mms"`, reason in `routing`); everything else is unchanged. MMS is a
1B-parameter model: about 6 s per 10 s clip on a laptop CPU, real time on a GPU.

## Gotchas

- `omnilingual-asr==0.2.0` pins `torch==2.8.0` but not `torchaudio`/`pyarrow`; the
  pins in `requirements-omnilingual.txt` are required or imports fail.
- Omnilingual needs `libsndfile` on the host.
- fairseq2 (Omnilingual's runtime) ships prebuilt wheels for **Linux x86-64** (Meta's
  index `fair.pkg.atmeta.com/fairseq2/whl/pt2.8.0/{cpu,cu126,cu128}`) and **macOS
  arm64** (PyPI). Linux arm64 has none: Docker images built on Apple Silicon or ARM
  servers are Whisper-only (the build prints a warning; low-resource languages get a
  clear 400). Use `--platform linux/amd64` or run `setup.sh` natively on a Mac.
- Omnilingual CTC/LLM cards reject inputs ≥40 s; the engine chunks at silences to ≤30 s.

## License

semaje-stt is licensed under the **Apache License 2.0** (see `LICENSE`), the same as
the semaje platform. Models keep their own licenses: Whisper is MIT, Omnilingual ASR
is Apache-2.0, and the opt-in MMS-1b-all weights are CC-BY-NC-4.0 (non-commercial,
off unless `STT_ALLOW_NONCOMMERCIAL=true`). `GET /models` lists the license of every
model.
