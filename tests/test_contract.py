"""Gate tests: contract.md <-> code <-> platform client (semaje services/speech/stt-client.ts).

The platform parses every non-2xx body as {error, code, requestId} and validates
2xx transcripts with the zod `SttResult` schema (semaje packages/schemas). These
tests hold the service to both, and keep contract.md's error table in sync with
every code the source can emit.
"""
import io
import re
import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import semaje_stt.app as stt_app
from semaje_stt import config
from .conftest import make_wav, needs_ffmpeg
from .test_api import FakeOmni, FakeWhisper

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = (ROOT / "contract.md").read_text(encoding="utf-8")


@pytest.fixture
def client(monkeypatch):
    stt_app.hub.whisper = FakeWhisper()
    stt_app.hub.omnilingual = FakeOmni()
    monkeypatch.setattr(config, "API_TOKEN", "")
    return TestClient(stt_app.app)


def _audio(data=None, name="clip.wav", mime="audio/wav"):
    return {"audio": (name, io.BytesIO(data if data is not None else make_wav(1.0)), mime)}


# ── platform SttResult (zod) mirrored in Python ──────────────────
def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _opt(d, key, check):
    return key not in d or check(d[key])


def _nullable(check):
    return lambda v: v is None or check(v)


def check_segment(s) -> list[str]:
    errs = []
    for key in ("start", "end"):
        if not _num(s.get(key)):
            errs.append(f"segment.{key}")
    if not isinstance(s.get("text"), str):
        errs.append("segment.text")
    if not _opt(s, "speaker", _nullable(lambda v: isinstance(v, str))):
        errs.append("segment.speaker")
    if not _opt(s, "confidence", _nullable(lambda v: _num(v) and 0 <= v <= 1)):
        errs.append("segment.confidence")
    for w in s.get("words", []) or []:
        if not (_num(w.get("start")) and _num(w.get("end")) and isinstance(w.get("word"), str)
                and _opt(w, "probability", lambda v: _num(v) and 0 <= v <= 1)):
            errs.append("segment.words")
    return errs


def check_stt_result(body: dict) -> list[str]:
    """Mirror of `SttResult` in semaje packages/schemas/src/index.ts."""
    errs = []
    if not isinstance(body.get("text"), str):
        errs.append("text")
    if not isinstance(body.get("language"), str):
        errs.append("language")
    if not _num(body.get("duration")):
        errs.append("duration")
    if not isinstance(body.get("segments"), list):
        errs.append("segments")
    else:
        for seg in body["segments"]:
            errs += check_segment(seg)
    for key in ("backend", "model"):
        if not isinstance(body.get(key), str):
            errs.append(key)
    if not _opt(body, "engine", lambda v: v in ("whisper", "omnilingual", "mms")):
        errs.append("engine")
    for key in ("engineLanguage", "languageCode", "languageName"):
        if not _opt(body, key, _nullable(lambda v: isinstance(v, str))):
            errs.append(key)
    r = body.get("routing")
    if r is not None and not (isinstance(r.get("engine"), str) and isinstance(r.get("reason"), str)
                              and _nullable(lambda v: isinstance(v, str))(r.get("language"))
                              and _nullable(lambda v: isinstance(v, str))(r.get("canonical"))):
        errs.append("routing")
    a = body.get("audio")
    if a is not None and not (isinstance(a.get("container"), str) and isinstance(a.get("codec"), str)
                              and _num(a.get("sampleRate")) and _num(a.get("channels")) and _num(a.get("duration"))
                              and _nullable(_num)(a.get("bitRate")) and isinstance(a.get("hasVideo"), bool)
                              and _opt(a, "channelLayout", lambda v: isinstance(v, str))):
        errs.append("audio")
    if not _opt(body, "requestId", lambda v: isinstance(v, str)):
        errs.append("requestId")
    return errs


@needs_ffmpeg
@pytest.mark.parametrize("data", [
    {"language": "en"}, {"language": "sw"}, {}, {"task": "translate", "language": "sw"},
    {"language": "sw", "engine": "whisper"}, {"diarize": "true", "language": "en"},
    {"channel": "left", "enhance": "true", "language": "en"},
])
def test_success_payload_matches_platform_schema(client, data):
    r = client.post("/transcribe", files=_audio(), data=data)
    assert r.status_code == 200, r.text
    assert check_stt_result(r.json()) == []


@needs_ffmpeg
def test_empty_audio_payload_matches_platform_schema(client):
    r = client.post("/transcribe", files=_audio(make_wav(0.0)))
    assert r.status_code == 200
    assert check_stt_result(r.json()) == []


def test_schema_mirror_rejects_bad_payloads():
    ok = {"text": "", "language": "", "duration": 0, "segments": [], "backend": "b", "model": "m"}
    assert check_stt_result(ok) == []
    assert "language" in check_stt_result({**ok, "language": None})
    assert "engine" in check_stt_result({**ok, "engine": "gpt"})
    assert "segment.confidence" in check_stt_result({**ok, "segments": [{"start": 0, "end": 1, "text": "x",
                                                                         "confidence": 1.5}]})


# ── every error has the contract shape ───────────────────────────
def _truncated_wav() -> bytes:
    data = bytearray(make_wav(2.0))
    struct.pack_into("<I", data, 40, 10 * 16000 * 2)  # data chunk claims 10 s; 2 s present
    return bytes(data[: len(data) // 3])


ERROR_CASES = [
    ("missing audio", dict(data={"language": "en"}), 400, "invalid_request"),
    ("bad task", dict(files="wav", data={"task": "summarize"}), 400, "invalid_task"),
    ("bad engine", dict(files="wav", data={"engine": "gpt"}), 400, "invalid_engine"),
    ("bad language", dict(files="wav", data={"language": "klingon"}), 400, "unknown_language"),
    ("bad channel", dict(files="wav", data={"channel": "center"}), 400, "invalid_channel"),
    ("bad bool", dict(files="wav", data={"diarize": "maybe"}), 400, "invalid_request"),
    ("zero bytes", dict(files=b""), 415, None),
    ("random bytes", dict(files=bytes(range(256)) * 40), 415, None),
    ("text", dict(files=b"plain text, not audio\n" * 50), 415, None),
]


@needs_ffmpeg
@pytest.mark.parametrize("name,kwargs,status,code", ERROR_CASES, ids=[c[0] for c in ERROR_CASES])
def test_errors_have_contract_shape(client, name, kwargs, status, code):
    files = kwargs.get("files")
    if files == "wav":
        files = _audio()
    elif isinstance(files, bytes):
        files = _audio(files, "upload.mp3", "audio/mpeg")
    r = client.post("/transcribe", files=files, data=kwargs.get("data"), headers={"x-request-id": "c-1"})
    assert r.status_code == status, r.text
    body = r.json()
    assert set(body) == {"error", "code", "requestId"}
    assert body["requestId"] == "c-1" == r.headers["x-request-id"]
    assert isinstance(body["error"], str) and body["error"]
    if code:
        assert body["code"] == code
    else:
        assert body["code"] in ("undecodable_audio", "no_audio_stream")


@needs_ffmpeg
def test_truncated_file_is_never_a_500(client):
    r = client.post("/transcribe", files=_audio(_truncated_wav()))
    assert r.status_code in (200, 415), r.text
    if r.status_code == 200:
        assert check_stt_result(r.json()) == []


@pytest.mark.parametrize("method,path,status,code", [
    ("get", "/nope", 404, "not_found"),
    ("get", "/transcribe", 405, "method_not_allowed"),
    ("post", "/models/activate", 400, "invalid_request"),
])
def test_framework_errors_have_contract_shape(client, method, path, status, code):
    r = getattr(client, method)(path)
    assert r.status_code == status
    assert r.json()["code"] == code and set(r.json()) == {"error", "code", "requestId"}


@pytest.mark.parametrize("call,code", [
    (lambda c: c.post("/models/activate", json={"backend": "omnilingual", "model": "gpt-4"}), "unknown_model"),
    (lambda c: c.post("/models/download", json={"backend": "faster-whisper", "model": "nope"}),
     "model_download_failed"),
    (lambda c: c.delete("/models/faster-whisper/nope"), "model_delete_failed"),
])
def test_model_route_errors_have_contract_shape(client, call, code):
    r = call(client)
    assert r.status_code == 400
    assert r.json()["code"] == code and set(r.json()) == {"error", "code", "requestId"}


# ── contract.md stays in sync with the source ────────────────────
def emitted_codes() -> set[str]:
    codes = set()
    for path in (ROOT / "semaje_stt").glob("*.py"):
        src = path.read_text(encoding="utf-8")
        codes |= set(re.findall(r'^\s+code = "([a-z_]+)"', src, re.M))           # AudioError subclasses
        codes |= set(re.findall(r'_error\(\s*request,\s*[\w.]+,(?:(?!\)\n).)*?,\s*"([a-z_]+)"\s*[,)]', src, re.S))
        mapping = re.search(r"HTTP_CODES = \{([^}]*)\}", src)
        if mapping:
            codes |= set(re.findall(r'"([a-z_]+)"', mapping.group(1)))
    codes.discard("audio_invalid")  # base class only; every raise uses a subclass
    # Emitted outside those patterns: router (UnknownLanguage.code), auth middleware, handlers.
    codes |= {"unknown_language", "unauthorized", "invalid_request", "internal"}
    return codes


def test_every_emitted_error_code_is_in_contract_md():
    codes = emitted_codes()
    assert {"invalid_task", "busy", "timeout", "upload_too_large", "invalid_channel"} <= codes
    missing = sorted(c for c in codes if f"`{c}`" not in CONTRACT)
    assert missing == [], f"document these codes in contract.md: {missing}"


def test_audio_error_base_code_is_never_raised_directly():
    src = (ROOT / "semaje_stt" / "audio.py").read_text(encoding="utf-8")
    assert len(re.findall(r"raise AudioError\(", src)) == 1  # only the internal post-normalize guard


@pytest.mark.parametrize("field", ["audio", "language", "task", "engine", "diarize", "channel", "enhance"])
def test_every_client_field_is_documented(field):
    assert f"| `{field}` |" in CONTRACT


def test_public_paths_match_contract():
    for path in stt_app.PUBLIC_PATHS:
        assert f"`{path}`" in CONTRACT.split("## Engines")[0]
