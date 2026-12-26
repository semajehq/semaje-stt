"""semaje STT service — open-source speech-to-text for any audio, any language.

See contract.md for the API. Engines: Whisper (faster-whisper | whisper.cpp)
and Meta Omnilingual ASR, chosen per request by router.route().
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__, config, metrics
from .audio import (
    TARGET_SR, AudioError, UploadTooLarge, channel_filter, check_decoded_duration, normalize, probe,
    read_wav, safe_suffix,
)
from .diarization import assign_speakers, find_turns, speaker_changes
from .engines import AudioInput, Engine, get_engine
from .models import (
    WHISPER_BACKENDS, ENGINES, active_config, active_diarization, delete_model, download_model, hardware_info,
    is_installed, list_models, model_exists, model_language, model_spec, omnilingual_available,
    omnilingual_unavailable_reason, save_active, start_download,
    stop_using, whisper_cpp_available,
)
from .router import DETECT_MIN_PROB, Decision, UnknownLanguage, prefer_mms, registry, route, whisper_strong

VERSION = __version__


# ── Logging ──────────────────────────────────────────────────────
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": round(record.created, 3),
            "level": record.levelname.lower(),
            "service": "stt",
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}) or {})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


log = logging.getLogger("semaje.stt")
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(JsonFormatter())
    log.addHandler(_handler)
    log.setLevel(config.LOG_LEVEL.upper())
    log.propagate = False


def _log(level: int, msg: str, **fields) -> None:
    log.log(level, msg, extra={"fields": fields})


# ── Engine hub ───────────────────────────────────────────────────
def mms_runtime_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None


class EngineHub:
    """Holds one engine per family; swaps are atomic under a lock."""

    def __init__(self):
        self.lock = threading.Lock()
        active = active_config()
        self.whisper: Engine | None = get_engine(active["whisper"]["backend"], active["whisper"]["model"])
        # ISO 639-3 -> engine that takes over that one language from the general model
        self.languages: dict[str, Engine] = {
            language: get_engine(pick["backend"], pick["model"]) for language, pick in active["languages"].items()
            if is_installed(pick["backend"], pick["model"])
        }
        self.omnilingual: Engine | None = None
        # family -> operator-facing reason it is missing (surfaced in /health and 400s)
        self.unavailable: dict[str, str] = {}
        if config.OMNILINGUAL_ENABLED and omnilingual_available():
            self.omnilingual = get_engine("omnilingual", active["omnilingual"]["model"])
        else:
            self.unavailable["omnilingual"] = omnilingual_unavailable_reason() or "not installed"
        self.mms: Engine | None = None
        if config.ALLOW_NONCOMMERCIAL and mms_runtime_available():
            self.mms = get_engine("mms")

    def available(self) -> set[str]:
        with self.lock:
            return {name for name, eng in (("whisper", self.whisper), ("omnilingual", self.omnilingual)) if eng}

    def get(self, family: str) -> Engine:
        with self.lock:
            engine = {"whisper": self.whisper, "omnilingual": self.omnilingual, "mms": self.mms}.get(family)
        if engine is None:
            raise RuntimeError(f"The {family} engine is not available on this host.")
        return engine

    def disable(self, family: str, reason: str = "failed to load") -> None:
        with self.lock:
            if family == "omnilingual":
                self.omnilingual = None
            else:
                self.whisper = None
            self.unavailable[family] = reason

    def swap(self, engine: Engine) -> None:
        with self.lock:
            language = model_language(engine.name, engine.model)
            if language:
                self.languages[language] = engine
                return
            if engine.family == "omnilingual":
                self.omnilingual = engine
            else:
                self.whisper = engine
            self.unavailable.pop(engine.family, None)

    def for_language(self, iso3: str) -> Engine | None:
        with self.lock:
            return self.languages.get(iso3)

    def forget(self, backend: str, model: str) -> None:
        """Stop sending a language to this single-language model."""
        with self.lock:
            self.languages = {k: e for k, e in self.languages.items() if (e.name, e.model) != (backend, model)}

    def describe_languages(self) -> dict:
        with self.lock:
            return {k: {"backend": e.name, "model": e.model, "ready": e.ready} for k, e in self.languages.items()}

    def describe(self) -> dict:
        with self.lock:
            engines = {"whisper": self.whisper, "omnilingual": self.omnilingual}
            if config.ALLOW_NONCOMMERCIAL:
                engines["mms"] = self.mms
        return {
            family: (
                {"backend": eng.name, "model": eng.model, "ready": eng.ready} if eng else None
            )
            for family, eng in engines.items()
        }


hub = EngineHub()
_slots = asyncio.Semaphore(config.MAX_CONCURRENCY)
_inflight = 0
# idle (lifespan not run) | running | done | off (STT_WARMUP=false: engines load lazily)
_warmup_state = "idle"


_BROKEN_RUNTIME_HINTS = ("shared object", "library", "sndfile", "dlopen", "undefined symbol")


def is_broken_runtime(exc: BaseException) -> bool:
    """A load error that will never succeed on retry (missing module or native library),
    as opposed to a transient download/network/disk error. Pure.

    Network errors are OSError subclasses too; disabling Omnilingual on one would
    silently send Swahili to Whisper (CER 4.9% -> 24.3%) until the next restart."""
    if isinstance(exc, ImportError):
        return True
    if isinstance(exc, (ConnectionError, TimeoutError)) or type(exc).__module__.startswith(("urllib", "requests")):
        return False
    return isinstance(exc, OSError) and any(h in str(exc).lower() for h in _BROKEN_RUNTIME_HINTS)


def _warmup() -> None:
    """Load (and if needed download) every engine before traffic arrives, so no
    request ever blocks on a multi-GB model download. /health/ready stays false
    until at least one engine is loaded."""
    global _warmup_state
    _warmup_state = "running"
    try:
        for family in sorted(hub.available()) + (["mms"] if hub.mms is not None else []):
            started = time.perf_counter()
            try:
                hub.get(family).load()
                _log(logging.INFO, "warmup.done", engine=family, seconds=round(time.perf_counter() - started, 1))
            except Exception as exc:  # noqa: BLE001
                if not is_broken_runtime(exc):
                    # Transient (network, disk): keep the engine; the request path retries the load.
                    _log(logging.WARNING, "warmup.failed", engine=family, error=str(exc))
                    continue
                # A broken runtime install (e.g. missing libsndfile) will never load: take the
                # engine out of routing so requests degrade to the other engine instead of 500ing.
                if family == "omnilingual":
                    hub.disable("omnilingual", f"runtime failed to load: {exc}")
                _log(logging.ERROR, "warmup.engine_disabled" if family == "omnilingual" else "warmup.failed",
                     engine=family, error=str(exc))
        for language, engine in list(hub.languages.items()):
            try:
                engine.load()
                _log(logging.INFO, "warmup.done", engine=engine.name, model=engine.model, language=language)
            except Exception as exc:  # noqa: BLE001 - the general model still serves this language
                hub.forget(engine.name, engine.model)
                _log(logging.WARNING, "warmup.failed", engine=engine.name, model=engine.model, error=str(exc))
        if config.DIARIZATION_MODEL and not active_diarization():
            try:
                download_model("diarization", config.DIARIZATION_MODEL)
                _log(logging.INFO, "warmup.done", engine="diarization")
            except Exception as exc:  # noqa: BLE001 - speaker labels are optional; transcription goes on
                _log(logging.WARNING, "warmup.failed", engine="diarization", error=str(exc))
    finally:
        _warmup_state = "done"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _warmup_state
    if config.WARMUP:
        _warmup_state = "running"
        threading.Thread(target=_warmup, daemon=True).start()
    else:
        _warmup_state = "off"
    _log(logging.INFO, "stt.start", version=VERSION, engines=sorted(hub.available()),
         unavailable=dict(hub.unavailable), routing=config.ROUTING, maxConcurrency=config.MAX_CONCURRENCY,
         auth="bearer" if config.API_TOKEN else "none", warmup=_warmup_state)
    yield
    _log(logging.INFO, "stt.stop", inflight=_inflight)


app = FastAPI(title="semaje STT", version=VERSION, lifespan=lifespan)

# Orchestrator probes stay open so a compose/k8s healthcheck works without the token.
# They expose engine names and readiness only, never transcripts or config secrets.
PUBLIC_PATHS = {"/health/live", "/health", "/health/ready"}

# Caller-supplied request ids are echoed into logs and headers: keep them short and plain.
_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._:-]{1,128}")


def request_id_from(header: str | None) -> str:
    """The caller's x-request-id when it is sane, else a fresh one. Pure."""
    if header and _REQUEST_ID_RE.fullmatch(header):
        return header
    return uuid.uuid4().hex


def token_ok(authorization: str, token: str) -> bool:
    """Constant-time bearer check so response timing leaks nothing about the token."""
    return hmac.compare_digest(authorization.encode("utf-8"), f"Bearer {token}".encode("utf-8"))


# ── Request body limits (enforced while the body streams in) ─────
MULTIPART_SLACK = 1024 * 1024   # multipart boundaries + form fields around the audio
JSON_BODY_LIMIT = 1024 * 1024   # every other route takes a tiny JSON body


def body_limit(path: str) -> int:
    if path == "/transcribe":
        return config.MAX_UPLOAD_MB * 1024 * 1024 + MULTIPART_SLACK
    return JSON_BODY_LIMIT


class BodyTooLarge(HTTPException):
    """An HTTPException so FastAPI's form parser re-raises it instead of turning it into a 400."""

    def __init__(self):
        super().__init__(status_code=413, detail=f"Upload exceeds {config.MAX_UPLOAD_MB} MB (STT_MAX_UPLOAD_MB).")


class BodyLimitMiddleware:
    """Rejects oversized bodies before they are buffered or spooled to disk.

    Starlette's multipart parser writes the whole upload to a temp file before the
    endpoint runs, so a size check in the endpoint is too late. This checks the
    declared Content-Length up front and counts streamed bytes for chunked uploads."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        state = scope.setdefault("state", {})
        request_id = state.get("request_id") or request_id_from(headers.get("x-request-id"))
        state["request_id"] = request_id
        limit = body_limit(scope.get("path", ""))
        declared = headers.get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            metrics.FAILURES.labels(code="upload_too_large").inc()
            response = JSONResponse(
                {"error": BodyTooLarge().detail, "code": "upload_too_large", "requestId": request_id},
                status_code=413, headers={"x-request-id": request_id, "connection": "close"},
            )
            return await response(scope, receive, send)
        seen = 0

        async def limited_receive():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise BodyTooLarge()
            return message

        await self.app(scope, limited_receive, send)


@app.exception_handler(BodyTooLarge)
async def _body_too_large(request: Request, exc: BodyTooLarge):
    metrics.FAILURES.labels(code="upload_too_large").inc()
    return _error(request, 413, exc.detail, "upload_too_large", headers={"connection": "close"})


@app.exception_handler(RequestValidationError)
async def _invalid_request(request: Request, exc: RequestValidationError):
    """Missing/malformed fields: contract error shape, 400, not FastAPI's 422 {detail}."""
    problems = "; ".join(
        f"{'.'.join(str(p) for p in err.get('loc', ()) if p != 'body') or 'body'}: {err.get('msg', 'invalid')}"
        for err in exc.errors()
    )
    return _error(request, 400, f"Invalid request: {problems}", "invalid_request")


HTTP_CODES = {404: "not_found", 405: "method_not_allowed"}


@app.exception_handler(StarletteHTTPException)
async def _http_error(request: Request, exc: StarletteHTTPException):
    code = HTTP_CODES.get(exc.status_code, "invalid_request" if exc.status_code == 400 else f"http_{exc.status_code}")
    return _error(request, exc.status_code, str(exc.detail), code, headers=dict(exc.headers or {}))


# Registered before request_context, so it runs INSIDE it (after auth). It must: an
# exception raised from a receive() that passes through BaseHTTPMiddleware arrives
# wrapped in an ExceptionGroup, which FastAPI turns into a generic 400.
app.add_middleware(BodyLimitMiddleware)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = getattr(request.state, "request_id", None) or request_id_from(request.headers.get("x-request-id"))
    request.state.request_id = request_id
    started = time.perf_counter()
    if config.API_TOKEN and request.url.path not in PUBLIC_PATHS:
        if not token_ok(request.headers.get("authorization", ""), config.API_TOKEN):
            return JSONResponse({"error": "unauthorized", "code": "unauthorized", "requestId": request_id},
                                status_code=401, headers={"x-request-id": request_id})
    response = await call_next(request)
    elapsed = time.perf_counter() - started
    response.headers["x-request-id"] = request_id
    metrics.observe_http(request.url.path, request.method, response.status_code, elapsed)
    if request.url.path not in ("/health/live", "/metrics"):
        _log(logging.INFO, "http", requestId=request_id, method=request.method,
             path=request.url.path, status=response.status_code, ms=round(elapsed * 1000, 1))
    return response


def _error(request: Request, status: int, message: str, code: str, **extra) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None) or request_id_from(request.headers.get("x-request-id"))
    headers = {"x-request-id": request_id, **extra.pop("headers", {})}
    return JSONResponse({"error": message, "code": code, "requestId": request_id, **extra},
                        status_code=status, headers=headers)


# ── Health + metrics ─────────────────────────────────────────────
@app.get("/health/live")
def live():
    return {"ok": True}


def is_ready(engines: dict, warmup: str, available: bool) -> bool:
    """Readiness rule. Pure.

    * warmup running: every engine must be loaded, so the stack does not start
      while Omnilingual is still downloading and low-resource requests stall;
    * warmup done (some engine may have failed, e.g. no network): any loaded engine;
    * warmup off: engines load on first request, so installed is enough;
    * idle (no lifespan, e.g. embedded): any loaded engine.
    """
    loaded = [e for e in engines.values() if e]
    if warmup == "off":
        return available
    if warmup == "running":
        return bool(loaded) and all(e["ready"] for e in loaded)
    return any(e["ready"] for e in loaded)


@app.get("/health/ready")
def ready():
    """Orchestrator readiness: 503 until the engines are loaded (see is_ready)."""
    body = health()
    return body if body["ready"] else JSONResponse(body, status_code=503)


@app.get("/health")
def health():
    engines = hub.describe()
    whisper = engines.get("whisper") or {}
    return {
        "ok": bool(hub.available()),
        "version": VERSION,
        "ready": is_ready(engines, _warmup_state, bool(hub.available())),
        "warmup": _warmup_state,
        "engines": engines,
        # single-language models in use, by ISO 639-3 code
        "languageModels": hub.describe_languages(),
        # installed but not loaded after warmup: requests retry the load; until then
        # `auto` may serve a language on a weaker engine
        "notLoaded": sorted(f for f, e in engines.items() if e and not e["ready"]) if _warmup_state == "done" else [],
        # family -> why it is missing (e.g. Linux arm64 images are Whisper-only)
        "unavailable": dict(hub.unavailable),
        # speaker model in use, or null when transcripts carry no speakers
        "diarization": {"model": active_diarization()} if active_diarization() else None,
        "arch": hardware_info()["arch"],
        "routing": config.ROUTING,
        "inflight": _inflight,
        "maxConcurrency": config.MAX_CONCURRENCY,
        # v1 fields, kept so older callers keep working
        "backend": whisper.get("backend"),
        "model": whisper.get("model"),
        "device": config.DEVICE,
        "computeType": config.COMPUTE_TYPE,
    }


@app.get("/metrics")
def prometheus():
    return PlainTextResponse(metrics.render(), media_type=metrics.CONTENT_TYPE)


# ── Languages ────────────────────────────────────────────────────
@app.get("/languages")
def languages(q: str = "", engine: str = ""):
    available = hub.available()
    strong = whisper_strong()
    needle = q.strip().lower()
    rows = []
    for lang in registry().languages:
        if engine == "whisper" and not lang.whisper:
            continue
        if engine == "omnilingual" and not lang.omnilingual:
            continue
        if needle and needle not in lang.name.lower() and needle not in lang.code.lower() \
                and needle != (lang.iso1 or "") and needle != (lang.whisper or ""):
            continue
        engines = []
        if lang.whisper and "whisper" in available:
            engines.append("whisper")
        if lang.omnilingual and "omnilingual" in available:
            engines.append("omnilingual")
        rows.append({
            **lang.to_dict(),
            "engines": engines,
            "whisperStrong": bool(lang.whisper and lang.whisper in strong),
            "translate": bool(lang.whisper and "whisper" in available),
        })
    return {
        "count": len(rows),
        "total": len(registry().languages),
        "available": sorted(available),
        "languages": rows,
    }


# ── Model management ─────────────────────────────────────────────
class ModelRequest(BaseModel):
    backend: str
    model: str


class DownloadRequest(ModelRequest):
    wait: bool = True  # false: answer 202 at once and report progress in GET /models


class ActivateRequest(ModelRequest):
    use: bool = True  # false: stop using a single-language model


@app.get("/models")
def models():
    whisper = hub.describe()["whisper"] or {}
    return {
        "models": list_models(),
        "active": {"backend": whisper.get("backend"), "model": whisper.get("model")},
        "activeByFamily": active_config(),
        "hardware": hardware_info(),
    }


@app.post("/models/download")
def download(req: DownloadRequest, request: Request):
    try:
        if not req.wait:
            start_download(req.backend, req.model)
            return JSONResponse({"ok": True, "started": True, "backend": req.backend, "model": req.model}, status_code=202)
        return {"ok": True, **download_model(req.backend, req.model)}
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        return _error(request, 400, str(exc), "model_download_failed")


@app.delete("/models/{backend}/{model}")
def remove(backend: str, model: str, request: Request):
    try:
        delete_model(backend, model)
        hub.forget(backend, model)
        return {"ok": True}
    except (ValueError, OSError) as exc:
        return _error(request, 400, str(exc), "model_delete_failed")


@app.post("/models/activate")
def activate(req: ActivateRequest, request: Request):
    if req.backend not in ENGINES or not model_exists(req.model, req.backend):
        return _error(request, 400, "unknown backend or model", "unknown_model")
    if not req.use:
        try:
            stop_using(req.backend, req.model)
        except (ValueError, OSError) as exc:
            return _error(request, 400, str(exc), "model_activate_failed")
        hub.forget(req.backend, req.model)
        return {"ok": True, "active": None}
    if req.backend == "omnilingual" and not omnilingual_available():
        return _error(request, 400, "omnilingual-asr is not installed on this host", "engine_unavailable")
    if req.backend == "whisper.cpp" and not whisper_cpp_available():
        return _error(request, 400, "the whisper.cpp program is not installed on this host", "engine_unavailable")
    if (req.backend == "diarization" or model_language(req.backend, req.model)) \
            and not is_installed(req.backend, req.model):
        return _error(request, 400, "download this model before using it", "model_activate_failed")
    if req.backend == "diarization":
        save_active(req.backend, req.model)
        return {"ok": True, "active": {"backend": req.backend, "model": req.model}}
    try:
        replacement = get_engine(req.backend, req.model)
        save_active(req.backend, req.model)
        hub.swap(replacement)
        return {"ok": True, "active": {"backend": replacement.name, "model": replacement.model}}
    except (ValueError, OSError) as exc:
        return _error(request, 400, str(exc), "model_activate_failed")


# ── Transcription ────────────────────────────────────────────────
async def _save_upload(upload: UploadFile, dest: str) -> int:
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    with open(dest, "wb") as out:
        while chunk := await upload.read(1024 * 1024):
            written += len(chunk)
            if written > limit:
                raise UploadTooLarge(f"Upload exceeds {config.MAX_UPLOAD_MB} MB (STT_MAX_UPLOAD_MB).")
            out.write(chunk)
    return written


def _canonical(requested, engine_language: str, family: str):
    """Registry entry for the transcript language: the request, else what the engine reported."""
    if requested is not None:
        return requested
    if not engine_language:
        return None
    if family == "whisper":
        found = registry().from_whisper(engine_language)
        if found:
            return found
    try:
        return registry().resolve(engine_language)
    except UnknownLanguage:
        return None


def _find_turns(wav: str, speakers: int, duration: float, request_id: str) -> tuple[list, dict]:
    """Speaker turns, or none with the reason: a diarization failure must not lose the transcript."""
    if duration == 0:
        return [], {"backend": "none", "model": None, "speakers": 0, "reason": "The recording is empty."}
    try:
        return find_turns(wav, speakers)
    except Exception as exc:  # noqa: BLE001
        metrics.FAILURES.labels(code="diarization").inc()
        _log(logging.ERROR, "diarize.failed", requestId=request_id, error=str(exc), errorType=type(exc).__name__)
        return [], {"backend": "none", "model": None, "speakers": 0,
                    "reason": f"Speaker detection failed; see STT logs for requestId {request_id}."}


def _transcribe_blocking(src: str, workdir: str, language: str, task: str, diarize: bool,
                         policy: str, channel: str, enhance: bool, speakers: int = 0,
                         request_id: str = "") -> dict:
    timings = {}
    t0 = time.perf_counter()
    info = probe(src)
    wav = os.path.join(workdir, "canonical.wav")
    # Decode at most one second past the limit: enough to detect an over-long file
    # whose container under-reports its duration, without decoding all of it.
    cap = config.MAX_DURATION_SEC + 1 if config.MAX_DURATION_SEC else None
    normalize(src, wav, channel=channel, enhance=enhance, layout=info.channel_layout, max_seconds=cap)
    samples = read_wav(wav)
    check_decoded_duration(len(samples) / TARGET_SR)
    audio = AudioInput(wav_path=wav, samples=samples)
    timings["decodeMs"] = round((time.perf_counter() - t0) * 1000, 1)

    lang = registry().resolve(language)
    available = hub.available()
    detected = None
    # Knowing the language matters when it decides the engine: two families, or a single-language model.
    chooses = (policy == "auto" and available == {"whisper", "omnilingual"}) \
        or (policy != "omnilingual" and "whisper" in available and hub.describe_languages())
    if lang is None and chooses and task == "transcribe" and audio.duration > 0:
        t1 = time.perf_counter()
        detected = hub.get("whisper").detect_language(audio)
        timings["detectMs"] = round((time.perf_counter() - t1) * 1000, 1)

    decision = route(lang, policy, available, detected=detected, task=task, strong=whisper_strong())
    target = lang or (registry().get(decision.canonical) if decision.canonical else None)
    if target is None and detected and detected[1] >= DETECT_MIN_PROB:
        target = registry().from_whisper(detected[0])
    # A single-language model writes everything in its language, so a weak guess must not reach it.
    sure = lang is not None or bool(detected and detected[1] >= DETECT_MIN_PROB)
    only = hub.for_language(target.iso3) if target and sure and task == "transcribe" and policy != "omnilingual" else None
    if only:
        engine = only
        code = model_spec(only.name, only.model).get("whisperLanguage") or target.whisper
        decision = Decision("whisper", code, target.code, f"{target.name} has its own model, {only.model}")
    elif prefer_mms(decision, target, config.ALLOW_NONCOMMERCIAL, config.MMS_LANGUAGES, hub.mms is not None):
        engine = hub.get("mms")
        decision = Decision("mms", target.iso3, target.code,
                                  f"{target.name}: MMS-1b-all measured better (non-commercial opt-in)")
    else:
        engine = hub.get(decision.engine)

    turns, speaker_info = [], None
    if diarize:
        t3 = time.perf_counter()
        turns, speaker_info = _find_turns(wav, speakers, audio.duration, request_id)
        audio.cuts = speaker_changes(turns)
        timings["diarizeMs"] = round((time.perf_counter() - t3) * 1000, 1)

    t2 = time.perf_counter()
    if audio.duration == 0:
        from .engines import TranscriptResult
        result = TranscriptResult(text="", language=decision.language or "", duration=0.0,
                                  backend=engine.name, model=engine.model)
    else:
        result = engine.transcribe(audio, decision.language, task)
    timings["transcribeMs"] = round((time.perf_counter() - t2) * 1000, 1)

    resolved = _canonical(target if only else lang, result.language, engine.family)
    if turns:
        # Word times of a translation do not follow the original speech closely enough to split on.
        result.segments = assign_speakers(result.segments, turns, use_words=task == "transcribe")
    payload = result.to_dict()
    if speaker_info:
        payload["diarizationBackend"] = speaker_info["backend"]
        payload["diarization"] = speaker_info
    payload.update({
        "engine": engine.family,
        "engineLanguage": result.language or decision.language,
        "language": (resolved.whisper or resolved.code) if resolved else (result.language or ""),
        "languageCode": resolved.code if resolved else None,
        "languageName": resolved.name if resolved else None,
        "routing": decision.to_dict(),
        "audio": info.to_dict(),
        "timings": timings,
    })
    metrics.observe_transcription(engine.family, engine.model, info.duration,
                                  sum(v for v in timings.values()) / 1000)
    return payload


@app.post("/transcribe")
async def transcribe(
    request: Request,
    audio: UploadFile = File(...),
    language: str = Form(""),
    task: str = Form("transcribe"),
    diarize: bool = Form(False),
    engine: str = Form(""),
    channel: str = Form("mix"),
    enhance: bool = Form(False),
    speakers: int = Form(0, ge=0, le=20),
):
    if task not in ("transcribe", "translate"):
        return _error(request, 400, f"invalid task: {task}", "invalid_task")
    policy = (engine or config.ROUTING).strip().lower()
    if policy not in ("auto", "whisper", "omnilingual"):
        return _error(request, 400, f"invalid engine: {engine}", "invalid_engine")
    request_id = request.state.request_id
    started = time.perf_counter()

    workdir = tempfile.mkdtemp(prefix="semaje-stt-")
    job_owns_workdir = False
    try:
        channel_filter(channel)  # reject a bad channel before saving the upload
        src = os.path.join(workdir, f"upload{safe_suffix(audio.filename)}")
        upload_bytes = await _save_upload(audio, src)

        try:
            await asyncio.wait_for(_slots.acquire(), timeout=config.QUEUE_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            metrics.REJECTED.inc()
            _log(logging.WARNING, "transcribe.busy", requestId=request_id, inflight=_inflight)
            return _error(request, 503, "STT is at capacity; retry shortly.", "busy",
                          headers={"Retry-After": "30"})
        job_owns_workdir = True
        try:
            payload = await run_bounded(
                _transcribe_blocking, src, workdir, language, task, diarize, policy, channel, enhance,
                speakers, request_id,
                cleanup=lambda: shutil.rmtree(workdir, ignore_errors=True), request_id=request_id,
                timeout=config.TRANSCRIBE_TIMEOUT_SEC or None,
            )
        except asyncio.TimeoutError:
            metrics.FAILURES.labels(code="timeout").inc()
            _log(logging.WARNING, "transcribe.timeout", requestId=request_id,
                 limitSec=config.TRANSCRIBE_TIMEOUT_SEC)
            return _error(request, 504, f"Transcription exceeded {config.TRANSCRIBE_TIMEOUT_SEC:g} s "
                          "(STT_TRANSCRIBE_TIMEOUT_SEC).", "timeout")
        payload["requestId"] = request_id
        audio_sec = float((payload.get("audio") or {}).get("duration") or payload.get("duration") or 0)
        total = time.perf_counter() - started
        _log(logging.INFO, "transcribe.done", requestId=request_id, engine=payload.get("engine"),
             backend=payload.get("backend"), model=payload.get("model"),
             language=payload.get("languageCode") or payload.get("language"),
             requestedLanguage=language or None, task=task, policy=policy,
             reason=(payload.get("routing") or {}).get("reason"),
             container=(payload.get("audio") or {}).get("container"), uploadBytes=upload_bytes,
             audioSec=round(audio_sec, 3), ms=round(total * 1000, 1),
             rtf=round(total / audio_sec, 3) if audio_sec > 0 else None,
             timings=payload.get("timings"), segments=len(payload.get("segments") or []))
        return payload
    except AudioError as exc:
        metrics.FAILURES.labels(code=exc.code).inc()
        _log(logging.INFO, "transcribe.rejected", requestId=request_id, code=exc.code, error=exc.message)
        return _error(request, exc.status, exc.message, exc.code)
    except UnknownLanguage as exc:
        metrics.FAILURES.labels(code=exc.code).inc()
        message = str(exc)
        reason = hub.unavailable.get("omnilingual")
        if reason and "Omnilingual" in message:
            message = f"{message} Omnilingual is {reason}" if reason.startswith("not ") else f"{message} ({reason})"
        _log(logging.INFO, "transcribe.rejected", requestId=request_id, code=exc.code, error=message)
        return _error(request, 400, message, exc.code)
    except Exception as exc:  # noqa: BLE001 — surface a clean error to the caller
        metrics.FAILURES.labels(code="internal").inc()
        _log(logging.ERROR, "transcribe.failed", requestId=request_id,
             error=str(exc), errorType=type(exc).__name__)
        # Engine internals (paths, library messages) stay in the log, keyed by requestId.
        return _error(request, 500, f"Transcription failed; see STT logs for requestId {request_id}.",
                      "internal")
    finally:
        if not job_owns_workdir:
            shutil.rmtree(workdir, ignore_errors=True)


async def run_bounded(fn, *args, cleanup=None, request_id: str = "", timeout: float | None = None):
    """Run `fn(*args)` on a worker thread. The caller already holds one `_slots` slot;
    it is released when the THREAD finishes, not when this coroutine ends.

    A cancelled request (client gone, shutdown) or a timeout stops the wait, but the
    engine thread cannot be killed: releasing the slot at that point would let more
    than STT_MAX_CONCURRENCY transcriptions run at once and exhaust RAM."""
    global _inflight
    _inflight += 1
    job = asyncio.get_running_loop().run_in_executor(None, fn, *args)
    waited = {"abandoned": False}

    def finished(fut: asyncio.Future) -> None:
        global _inflight
        _inflight -= 1
        _slots.release()
        if cleanup:
            cleanup()
        if waited["abandoned"] and not fut.cancelled():
            exc = fut.exception()  # also marks it retrieved, so asyncio does not warn
            _log(logging.INFO, "transcribe.abandoned_job_finished", requestId=request_id,
                 error=str(exc) if exc else None)

    job.add_done_callback(finished)
    try:
        return await asyncio.wait_for(asyncio.shield(job), timeout)
    except (asyncio.CancelledError, asyncio.TimeoutError):
        waited["abandoned"] = True
        raise


def main():
    import uvicorn
    # SIGTERM: uvicorn stops accepting, waits up to STT_SHUTDOWN_GRACE_SEC for in-flight
    # requests, then exits. Give the container a matching stop_grace_period.
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="warning",
                timeout_graceful_shutdown=config.SHUTDOWN_GRACE_SEC)


if __name__ == "__main__":
    main()
