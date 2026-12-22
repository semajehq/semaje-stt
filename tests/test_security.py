"""Gate tests: auth, body limits, request ids, demuxer/protocol guards, model path safety.

No models, no network. Upload tests go through real ffmpeg.
"""
import io
import subprocess

import pytest
from fastapi.testclient import TestClient

import semaje_stt.app as stt_app
from semaje_stt import audio, config, models
from semaje_stt.audio import AudioInfo, AudioTooLong, build_normalize_args, check_decoded_duration, safe_suffix
from .conftest import make_wav, needs_ffmpeg
from .test_api import FakeOmni, FakeWhisper


@pytest.fixture
def client(monkeypatch):
    stt_app.hub.whisper = FakeWhisper()
    stt_app.hub.omnilingual = FakeOmni()
    monkeypatch.setattr(config, "API_TOKEN", "")
    return TestClient(stt_app.app)


def _audio(data=None, name="clip.wav", mime="audio/wav"):
    return {"audio": (name, io.BytesIO(data if data is not None else make_wav(1.0)), mime)}


# ── auth ─────────────────────────────────────────────────────────
def test_token_compare_is_constant_time(monkeypatch):
    calls = []
    real = stt_app.hmac.compare_digest
    monkeypatch.setattr(stt_app.hmac, "compare_digest", lambda a, b: calls.append((a, b)) or real(a, b))
    assert stt_app.token_ok("Bearer s3cret", "s3cret") is True
    assert stt_app.token_ok("Bearer s3cre", "s3cret") is False
    assert stt_app.token_ok("", "s3cret") is False
    assert stt_app.token_ok("Bearer s3cret\u00e9", "s3cret") is False  # non-ASCII must not crash
    assert len(calls) == 4


@needs_ffmpeg
def test_every_non_health_route_needs_the_token(client, monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "s3cret")
    for method, path in [("get", "/languages"), ("get", "/models"), ("get", "/metrics"),
                         ("post", "/models/activate"), ("post", "/models/download"),
                         ("delete", "/models/faster-whisper/base")]:
        r = getattr(client, method)(path)
        assert r.status_code == 401, path
        assert r.json()["code"] == "unauthorized"
    assert client.post("/transcribe", files=_audio(), headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_health_probes_work_without_the_token(client, monkeypatch):
    """Regression: compose/Docker healthchecks call /health/ready with no token; with
    STT_API_TOKEN set it returned 401 and the stack never became healthy."""
    monkeypatch.setattr(config, "API_TOKEN", "s3cret")
    for path in ("/health", "/health/live", "/health/ready"):
        assert client.get(path).status_code in (200, 503), path
        assert client.get(path).status_code != 401


# ── request ids ──────────────────────────────────────────────────
@pytest.mark.parametrize("header,kept", [
    ("req-123", True), ("a1b2c3d4.e5:f6_g7", True), ("x" * 128, True),
    ("x" * 129, False), ("has space", False), ("line\nbreak", False), ("", False), (None, False),
])
def test_request_id_is_echoed_only_when_sane(header, kept):
    rid = stt_app.request_id_from(header)
    assert (rid == header) is kept
    assert 1 <= len(rid) <= 128


def test_bad_request_id_is_replaced_in_response(client):
    r = client.get("/health/live", headers={"x-request-id": "x" * 500})
    assert len(r.headers["x-request-id"]) == 32


# ── body limits ──────────────────────────────────────────────────
def test_declared_oversize_upload_is_rejected_before_reading(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 1)

    async def never(*_a, **_k):
        raise AssertionError("endpoint must not run for an oversized body")

    monkeypatch.setattr(stt_app, "_save_upload", never)
    r = client.post("/transcribe", files=_audio(b"\0" * (3 * 1024 * 1024)), headers={"x-request-id": "big-1"})
    assert r.status_code == 413
    assert r.json() == {"error": "Upload exceeds 1 MB (STT_MAX_UPLOAD_MB).", "code": "upload_too_large",
                        "requestId": "big-1"}


def test_chunked_oversize_upload_is_cut_off_while_streaming(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 1)
    sent = []

    def body():
        yield b'--b\r\nContent-Disposition: form-data; name="audio"; filename="a.wav"\r\n\r\n'
        for _ in range(64):  # 4 MB in 64 KB chunks, no Content-Length
            sent.append(1)
            yield b"\0" * 65536
        yield b"\r\n--b--\r\n"

    r = client.post("/transcribe", content=body(), headers={"content-type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413
    assert r.json()["code"] == "upload_too_large"
    assert r.headers["x-request-id"] == r.json()["requestId"]


def _asgi_upload(chunks: int, chunk: int, content_length: int | None = None):
    """Drive BodyLimitMiddleware directly, the way uvicorn does: one receive() per chunk.
    (TestClient buffers the whole request body first, so it cannot show when reading stops.)"""
    import asyncio

    pulled = []
    sent = []
    headers = [(b"content-type", b"multipart/form-data; boundary=b")]
    if content_length is not None:
        headers.append((b"content-length", str(content_length).encode()))
    scope = {"type": "http", "path": "/transcribe", "headers": headers}

    async def receive():
        pulled.append(1)
        return {"type": "http.request", "body": b"\0" * chunk, "more_body": len(pulled) < chunks}

    async def send(message):
        sent.append(message)

    async def inner(_scope, recv, _send):
        while (await recv()).get("more_body"):
            pass

    async def run():
        try:
            await stt_app.BodyLimitMiddleware(inner)(scope, receive, send)
            return None
        except stt_app.BodyTooLarge as exc:
            return exc

    return asyncio.run(run()), pulled, sent


def test_body_limit_stops_reading_at_the_limit(monkeypatch):
    """Launch item 4.3: a chunked 64 MB body against a 1 MB limit is cut off after about
    2 MB (limit + multipart slack), not read to the end."""
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 1)
    chunk = 64 * 1024
    exc, pulled, _ = _asgi_upload(chunks=1024, chunk=chunk)
    assert isinstance(exc, stt_app.BodyTooLarge)
    limit_chunks = stt_app.body_limit("/transcribe") // chunk
    assert len(pulled) == limit_chunks + 1  # the first chunk past the limit raises


def test_declared_oversize_body_is_refused_without_reading_a_byte(monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 1)
    exc, pulled, sent = _asgi_upload(chunks=1, chunk=1, content_length=50 * 1024 ** 3)
    assert exc is None and pulled == []
    assert sent[0]["status"] == 413


def test_body_within_the_limit_is_passed_through(monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 1)
    exc, pulled, _ = _asgi_upload(chunks=8, chunk=64 * 1024)
    assert exc is None and len(pulled) == 8


def test_json_routes_have_a_small_body_limit(client):
    r = client.post("/models/activate", content=b"{" + b" " * (2 * 1024 * 1024) + b"}",
                    headers={"content-type": "application/json"})
    assert r.status_code == 413


# ── demuxer + protocol guards ────────────────────────────────────
@pytest.mark.parametrize("name,suffix", [
    ("clip.wav", ".wav"), ("Voice Note.M4A", ".m4a"), ("a.b.flac", ".flac"), ("C:\\rec\\call.amr", ".amr"),
    ("list.m3u8", ".bin"), ("x.ffconcat", ".bin"), ("stream.sdp", ".bin"), ("../../etc/passwd", ".bin"),
    ("notes.txt", ".bin"), (".wav", ".bin"), ("noext", ".bin"), ("", ".bin"), (None, ".bin"),
])
def test_safe_suffix(name, suffix):
    assert safe_suffix(name) == suffix


def test_ffmpeg_calls_only_allow_the_file_protocol():
    args = build_normalize_args("in.bin", "out.wav", max_seconds=61)
    assert args[args.index("-protocol_whitelist") + 1] == "file"
    assert args.index("-protocol_whitelist") < args.index("-i")
    assert args[args.index("-t") + 1] == "61"
    assert "-t" not in build_normalize_args("in.bin", "out.wav")


@needs_ffmpeg
@pytest.mark.parametrize("name,body", [
    ("evil.m3u8", "#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:10,\nhttp://127.0.0.1:9/x.ts\n#EXT-X-ENDLIST\n"),
    ("evil.ffconcat", "ffconcat version 1.0\nfile /etc/hosts\n"),
])
def test_playlist_uploads_never_reach_other_files_or_urls(client, name, body):
    r = client.post("/transcribe", files=_audio(body.encode() * 4, name, "application/octet-stream"))
    assert r.status_code == 415
    assert r.json()["code"] in ("undecodable_audio", "no_audio_stream")


@needs_ffmpeg
def test_probe_refuses_network_protocols_even_for_a_playlist(tmp_path):
    playlist = tmp_path / "direct.m3u8"
    playlist.write_text("#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:10,\nhttp://127.0.0.1:9/x.ts\n#EXT-X-ENDLIST\n")
    with pytest.raises(audio.AudioError):
        audio.probe(str(playlist))


# ── duration limit cannot be dodged by a lying header ────────────
def test_check_decoded_duration():
    check_decoded_duration(10.0, limit=10)
    check_decoded_duration(10_000.0, limit=0)  # 0 disables the limit
    with pytest.raises(AudioTooLong):
        check_decoded_duration(10.5, limit=10)


@needs_ffmpeg
def test_header_that_underreports_duration_is_still_413(client, monkeypatch):
    real_probe = stt_app.probe

    def lying_probe(path):
        info = real_probe(path)
        return AudioInfo(**{**info.__dict__, "duration": 0.1})

    monkeypatch.setattr(stt_app, "probe", lying_probe)
    monkeypatch.setattr(config, "MAX_DURATION_SEC", 1)
    r = client.post("/transcribe", files=_audio(make_wav(3.0)))
    assert r.status_code == 413
    assert r.json()["code"] == "audio_too_long"


# ── model paths ──────────────────────────────────────────────────
@pytest.mark.parametrize("backend,model", [
    ("faster-whisper", "."), ("faster-whisper", ".."), ("faster-whisper", "../.."), ("whisper.cpp", "../x"),
    ("evil", "base"), ("omnilingual", "base"), ("faster-whisper", "omniASR_CTC_300M_v2"),
])
def test_model_files_are_touched_only_for_registry_ids(tmp_path, monkeypatch, backend, model):
    monkeypatch.setattr(models, "MODEL_ROOT", tmp_path)
    monkeypatch.setattr(models, "ACTIVE_FILE", tmp_path / ".semaje-active.json")
    keep = tmp_path / "faster-whisper" / "base" / "model.bin"
    keep.parent.mkdir(parents=True)
    keep.write_bytes(b"weights")
    with pytest.raises(ValueError):
        models.delete_model(backend, model)
    with pytest.raises(ValueError):
        models.download_model(backend, model)
    assert keep.exists()


def test_delete_route_rejects_unknown_models(client):
    r = client.delete("/models/faster-whisper/not-a-model")
    assert r.status_code == 400
    assert r.json()["code"] == "model_delete_failed"


# ── errors do not leak internals ─────────────────────────────────
@needs_ffmpeg
def test_internal_error_message_is_generic(client):
    class Boom(FakeWhisper):
        def transcribe(self, *a, **k):
            raise RuntimeError("/models/secret/path exploded")

    stt_app.hub.whisper = Boom()
    r = client.post("/transcribe", files=_audio(), data={"language": "en"}, headers={"x-request-id": "req-9"})
    assert r.status_code == 500
    body = r.json()
    assert body["code"] == "internal" and body["requestId"] == "req-9"
    assert "/models/secret" not in body["error"] and "req-9" in body["error"]


def test_ffprobe_available_for_guards():
    # The guard flag must be accepted by the installed ffprobe (older builds reject unknown options).
    if subprocess.run(["which", "ffprobe"], capture_output=True).returncode != 0:
        pytest.skip("no ffprobe")
    out = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-version"],
                         capture_output=True, text=True)
    assert out.returncode == 0
