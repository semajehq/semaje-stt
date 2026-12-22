"""Gate tests: concurrency bound, timeouts, readiness, shutdown, arm64 reporting, logs.

Fake engines only; deterministic (events, not sleeps, decide ordering).
"""
import asyncio
import io
import threading
import time

import pytest
from fastapi.testclient import TestClient

import semaje_stt.app as stt_app
from semaje_stt import config, models
from .conftest import make_wav, needs_ffmpeg
from .test_api import FakeOmni, FakeWhisper


@pytest.fixture
def fakes(monkeypatch):
    stt_app.hub.whisper = FakeWhisper()
    stt_app.hub.omnilingual = FakeOmni()
    stt_app.hub.unavailable.clear()
    monkeypatch.setattr(config, "API_TOKEN", "")
    monkeypatch.setattr(config, "WARMUP", False)
    monkeypatch.setattr(stt_app, "_warmup_state", "idle")
    yield
    stt_app.hub.unavailable.clear()


def _audio():
    return {"audio": ("clip.wav", io.BytesIO(make_wav(1.0)), "audio/wav")}


def _wait_for(predicate, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


# ── concurrency bound survives cancellation ──────────────────────
def test_slot_is_held_until_the_worker_thread_finishes(monkeypatch):
    """Regression: the slot used to be released when the request coroutine was
    cancelled (client disconnect), while the engine thread kept running, so more than
    STT_MAX_CONCURRENCY transcriptions could run at once."""
    release = threading.Event()
    cleaned = threading.Event()

    def blocking():
        release.wait(5)
        return {"ok": True}

    async def scenario():
        slots = asyncio.Semaphore(1)
        monkeypatch.setattr(stt_app, "_slots", slots)
        monkeypatch.setattr(stt_app, "_inflight", 0)
        await slots.acquire()
        task = asyncio.create_task(stt_app.run_bounded(blocking, cleanup=cleaned.set, request_id="r1"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Request is gone, thread still running: the slot must still be taken.
        assert slots.locked()
        assert stt_app._inflight == 1
        assert not cleaned.is_set()
        release.set()
        for _ in range(200):
            if not slots.locked():
                break
            await asyncio.sleep(0.01)
        assert not slots.locked()
        assert stt_app._inflight == 0
        assert cleaned.is_set()

    asyncio.run(scenario())


def test_run_bounded_propagates_engine_errors_and_releases(monkeypatch):
    def boom():
        raise RuntimeError("engine failed")

    async def scenario():
        slots = asyncio.Semaphore(1)
        monkeypatch.setattr(stt_app, "_slots", slots)
        await slots.acquire()
        with pytest.raises(RuntimeError):
            await stt_app.run_bounded(boom)
        await asyncio.sleep(0)
        assert not slots.locked()

    asyncio.run(scenario())


@needs_ffmpeg
def test_transcribe_timeout_is_504_and_keeps_the_slot_until_done(fakes, monkeypatch):
    gate = threading.Event()

    class Slow(FakeWhisper):
        def transcribe(self, audio, language, task):
            gate.wait(5)
            return super().transcribe(audio, language, task)

    stt_app.hub.whisper = Slow()
    monkeypatch.setattr(config, "TRANSCRIBE_TIMEOUT_SEC", 0.2)
    monkeypatch.setattr(config, "QUEUE_TIMEOUT_SEC", 0.05)
    with TestClient(stt_app.app) as client:
        monkeypatch.setattr(stt_app, "_slots", asyncio.Semaphore(1))
        r = client.post("/transcribe", files=_audio(), data={"language": "en"}, headers={"x-request-id": "slow-1"})
        assert r.status_code == 504
        assert r.json() == {"error": "Transcription exceeded 0.2 s (STT_TRANSCRIBE_TIMEOUT_SEC).",
                            "code": "timeout", "requestId": "slow-1"}
        # The engine is still busy, so the next request is refused rather than run in parallel.
        busy = client.post("/transcribe", files=_audio(), data={"language": "en"})
        assert busy.status_code == 503 and busy.json()["code"] == "busy"
        gate.set()
        assert _wait_for(lambda: client.get("/health").json()["inflight"] == 0)
        monkeypatch.setattr(config, "TRANSCRIBE_TIMEOUT_SEC", 0)
        assert client.post("/transcribe", files=_audio(), data={"language": "en"}).status_code == 200


# ── readiness ────────────────────────────────────────────────────
W_READY = {"whisper": {"ready": True}, "omnilingual": {"ready": False}}
ALL_READY = {"whisper": {"ready": True}, "omnilingual": {"ready": True}}
NONE_READY = {"whisper": {"ready": False}, "omnilingual": {"ready": False}}
WHISPER_ONLY = {"whisper": {"ready": True}, "omnilingual": None}


@pytest.mark.parametrize("engines,warmup,available,expected", [
    (W_READY, "running", True, False),       # Omnilingual still downloading: not ready yet
    (ALL_READY, "running", True, True),
    (WHISPER_ONLY, "running", True, True),   # arm64 image: Whisper is everything there is
    (W_READY, "done", True, True),           # Omnilingual failed to warm: degrade, don't block
    (NONE_READY, "done", True, False),
    (NONE_READY, "off", True, True),         # STT_WARMUP=false: loads on first request
    (NONE_READY, "off", False, False),
    (W_READY, "idle", True, True),
])
def test_readiness_rule(engines, warmup, available, expected):
    assert stt_app.is_ready(engines, warmup, available) is expected


def test_ready_endpoint_waits_for_every_engine_during_warmup(fakes, monkeypatch):
    client = TestClient(stt_app.app)
    stt_app.hub.omnilingual.ready = False
    monkeypatch.setattr(stt_app, "_warmup_state", "running")
    r = client.get("/health/ready")
    assert r.status_code == 503
    assert r.json()["warmup"] == "running"
    stt_app.hub.omnilingual.ready = True
    assert client.get("/health/ready").status_code == 200


def test_warmup_false_is_ready_without_loading(fakes, monkeypatch):
    stt_app.hub.whisper.ready = False
    stt_app.hub.omnilingual.ready = False
    with TestClient(stt_app.app) as client:  # runs lifespan with STT_WARMUP=false
        body = client.get("/health/ready").json()
        assert body["warmup"] == "off" and body["ready"] is True


def test_warmup_marks_done_even_when_an_engine_fails(fakes):
    class Flaky(FakeOmni):
        def load(self):
            raise RuntimeError("network down")

    stt_app.hub.omnilingual = Flaky()
    stt_app._warmup()
    assert stt_app._warmup_state == "done"
    assert stt_app.hub.omnilingual is not None  # transient: kept, request path retries


# ── shutdown ─────────────────────────────────────────────────────
def test_main_configures_graceful_shutdown(monkeypatch):
    import uvicorn
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw))
    monkeypatch.setattr(config, "SHUTDOWN_GRACE_SEC", 12.0)
    stt_app.main()
    assert seen["timeout_graceful_shutdown"] == 12.0
    assert seen["port"] == config.PORT


def test_lifespan_logs_start_and_stop(fakes, monkeypatch):
    events = []
    monkeypatch.setattr(stt_app, "_log", lambda level, msg, **f: events.append((msg, f)))
    monkeypatch.setattr(config, "API_TOKEN", "s3cret")
    with TestClient(stt_app.app):
        pass
    names = [m for m, _ in events]
    assert names[0] == "stt.start" and names[-1] == "stt.stop"
    start = events[0][1]
    assert start["auth"] == "bearer" and "s3cret" not in repr(events)


# ── arm64 / missing Omnilingual is reported, not a crash ─────────
def test_arm64_reason(monkeypatch):
    monkeypatch.setattr(models, "omnilingual_available", lambda: False)
    monkeypatch.setattr(config, "OMNILINGUAL_ENABLED", True)
    monkeypatch.setattr(models.platform, "system", lambda: "Linux")
    monkeypatch.setattr(models.platform, "machine", lambda: "aarch64")
    reason = models.omnilingual_unavailable_reason()
    assert "arm64" in reason and "Whisper-only" in reason and "linux/amd64" in reason
    monkeypatch.setattr(models.platform, "machine", lambda: "x86_64")
    assert "requirements-omnilingual.txt" in models.omnilingual_unavailable_reason()
    monkeypatch.setattr(config, "OMNILINGUAL_ENABLED", False)
    assert "STT_OMNILINGUAL_ENABLED" in models.omnilingual_unavailable_reason()
    monkeypatch.setattr(config, "OMNILINGUAL_ENABLED", True)
    monkeypatch.setattr(models, "omnilingual_available", lambda: True)
    assert models.omnilingual_unavailable_reason() is None


ARM_REASON = ("not available on Linux arm64: fairseq2 (Omnilingual's runtime) ships no Linux arm64 wheels, "
              "so this image is Whisper-only.")


@needs_ffmpeg
def test_whisper_only_host_reports_why_in_health_and_errors(fakes):
    stt_app.hub.omnilingual = None
    stt_app.hub.unavailable["omnilingual"] = ARM_REASON
    client = TestClient(stt_app.app)
    body = client.get("/health").json()
    assert body["ok"] is True and body["engines"]["omnilingual"] is None
    assert body["unavailable"]["omnilingual"] == ARM_REASON
    assert body["arch"]
    r = client.post("/transcribe", files=_audio(), data={"language": "kik"})
    assert r.status_code == 400 and r.json()["code"] == "unknown_language"
    assert "arm64" in r.json()["error"]
    # Whisper languages still work on that host.
    assert client.post("/transcribe", files=_audio(), data={"language": "en"}).status_code == 200


def test_swapping_an_engine_back_clears_its_reason(fakes):
    stt_app.hub.disable("omnilingual", "runtime failed to load: libsndfile")
    assert stt_app.hub.unavailable["omnilingual"].startswith("runtime failed")
    stt_app.hub.swap(FakeOmni())
    assert "omnilingual" not in stt_app.hub.unavailable


# ── per-transcription log line ───────────────────────────────────
@needs_ffmpeg
def test_transcription_log_carries_request_id_engine_model_and_timing(fakes, monkeypatch):
    events = []
    monkeypatch.setattr(stt_app, "_log", lambda level, msg, **f: events.append((msg, f)))
    client = TestClient(stt_app.app)
    r = client.post("/transcribe", files=_audio(), data={"language": "sw"}, headers={"x-request-id": "plat-42"})
    assert r.status_code == 200
    done = [f for m, f in events if m == "transcribe.done"]
    assert len(done) == 1
    line = done[0]
    assert line["requestId"] == "plat-42"
    assert (line["engine"], line["model"], line["language"]) == ("omnilingual", "fake-ctc", "swh_Latn")
    assert line["audioSec"] == 1.0 and line["ms"] > 0 and line["rtf"] > 0
    assert "Omnilingual" in line["reason"]
    assert set(line["timings"]) >= {"decodeMs", "transcribeMs"}
    http = [f for m, f in events if m == "http"]
    assert http and http[0]["requestId"] == "plat-42"


@needs_ffmpeg
def test_rejections_are_logged_with_their_code(fakes, monkeypatch):
    events = []
    monkeypatch.setattr(stt_app, "_log", lambda level, msg, **f: events.append((msg, f)))
    client = TestClient(stt_app.app)
    client.post("/transcribe", files={"audio": ("x.txt", io.BytesIO(b"not audio" * 100), "text/plain")})
    rejected = [f for m, f in events if m == "transcribe.rejected"]
    assert rejected and rejected[0]["code"] in ("undecodable_audio", "no_audio_stream")


# ── transient warmup errors must not disable Omnilingual ─────────
@pytest.mark.parametrize("exc,broken", [
    (ImportError("No module named 'fairseq2'"), True),
    (OSError("fairseq2 requires libsndfile"), True),
    (OSError("libfoo.so: cannot open shared object file"), True),
    (ConnectionError("Connection reset by peer"), False),
    (TimeoutError("read timed out"), False),
    (OSError(28, "No space left on device"), False),
    (RuntimeError("checkpoint hash mismatch"), False),
])
def test_is_broken_runtime(exc, broken):
    assert stt_app.is_broken_runtime(exc) is broken


def test_network_error_during_warmup_keeps_omnilingual_routable(fakes):
    """Regression: any OSError (network errors are OSErrors) disabled Omnilingual for good,
    so after one failed download Swahili silently went to Whisper (CER 4.9% -> 24.3%)."""
    import urllib.error

    class Offline(FakeOmni):
        ready = False

        def load(self):
            raise urllib.error.URLError("temporary failure in name resolution")

    stt_app.hub.omnilingual = Offline()
    stt_app._warmup()
    assert stt_app.hub.omnilingual is not None
    body = TestClient(stt_app.app).get("/health").json()
    assert body["notLoaded"] == ["omnilingual"] and "omnilingual" not in body["unavailable"]
