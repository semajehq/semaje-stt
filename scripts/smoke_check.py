#!/usr/bin/env python3
"""Black-box smoke check against a RUNNING semaje-stt (an image in CI, or any host).

Stdlib only, so it runs on a bare CI runner without the service's dependencies.

    python3 scripts/smoke_check.py --url http://127.0.0.1:18011 --token T \\
        --fixture tests/fixtures/tone-1s.wav [--speech fox.wav] [--expect-omnilingual]

Checks, in order (exit 1 on the first failure, with the reason):
  1. /health/ready answers without the token (compose healthcheck path) and is 200.
  2. /transcribe without the token is 401 in the contract error shape.
  3. The committed fixture transcribes with language=en on Whisper: 200, response
     shape matches the platform SttResult schema, requestId echoed.
  4. With --expect-omnilingual: language=sw is served by Omnilingual (both engines
     really load and run in this image). Otherwise /health must explain why
     Omnilingual is unavailable.
  5. With --speech: a synthesized English sentence comes back with at least 3 of its
     5 content words (the model really decodes speech, not just returns 200).
  6. /metrics (with the token) counts the transcribed audio.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid

SPEECH_WORDS = ("quick", "brown", "fox", "lazy", "dog")


class SmokeFailure(Exception):
    pass


def request(url: str, method: str = "GET", body: bytes | None = None, headers: dict | None = None,
            timeout: float = 600) -> tuple[int, dict, bytes]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return res.status, dict(res.headers), res.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def multipart(fields: dict, audio_name: str, audio: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = bytearray()
    for key, value in fields.items():
        out += f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
    out += (f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="{audio_name}"\r\n'
            f"Content-Type: audio/wav\r\n\r\n").encode()
    out += audio + f"\r\n--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def shape_errors(body: dict) -> list[str]:
    """Minimal mirror of the platform's zod SttResult (semaje packages/schemas)."""
    errs = []
    num = (int, float)
    for key, kind in (("text", str), ("language", str), ("duration", num), ("segments", list),
                      ("backend", str), ("model", str), ("requestId", str)):
        if not isinstance(body.get(key), kind) or isinstance(body.get(key), bool):
            errs.append(f"{key} should be {kind}")
    if body.get("engine") not in ("whisper", "omnilingual", "mms"):
        errs.append("engine")
    for seg in body.get("segments") or []:
        if not (isinstance(seg.get("start"), num) and isinstance(seg.get("end"), num)
                and isinstance(seg.get("text"), str)):
            errs.append(f"segment {seg}")
    audio = body.get("audio") or {}
    for key in ("container", "codec", "sampleRate", "channels", "duration", "hasVideo"):
        if key not in audio:
            errs.append(f"audio.{key}")
    routing = body.get("routing") or {}
    for key in ("engine", "language", "canonical", "reason"):
        if key not in routing:
            errs.append(f"routing.{key}")
    if not {"decodeMs", "transcribeMs"} <= set(body.get("timings") or {}):
        errs.append("timings")
    return errs


def content_words_found(text: str) -> int:
    lowered = text.lower()
    return sum(1 for word in SPEECH_WORDS if word in lowered)


def transcribe(base: str, token: str, wav: bytes, name: str, **fields) -> tuple[int, dict, dict]:
    body, ctype = multipart(fields, name, wav)
    rid = f"smoke-{uuid.uuid4().hex[:8]}"
    status, headers, raw = request(f"{base}/transcribe", "POST", body,
                                   {"Content-Type": ctype, "Authorization": f"Bearer {token}", "x-request-id": rid})
    data = json.loads(raw or b"{}")
    if status == 200 and data.get("requestId") != rid:
        raise SmokeFailure(f"requestId not echoed: sent {rid}, got {data.get('requestId')}")
    return status, headers, data


def wait_ready(base: str, seconds: float) -> dict:
    deadline = time.monotonic() + seconds
    last = None
    while time.monotonic() < deadline:
        try:
            status, _, raw = request(f"{base}/health/ready", timeout=5)
            last = (status, raw[:300])
            if status == 200:
                return json.loads(raw)
            if status == 401:
                raise SmokeFailure("/health/ready demands the token; container healthchecks would fail")
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            last = repr(exc)
        time.sleep(5)
    raise SmokeFailure(f"not ready after {seconds:.0f}s; last: {last}")


def run(args) -> None:
    base = args.url.rstrip("/")
    health = wait_ready(base, args.ready_timeout)
    print(f"ok  ready: engines={json.dumps(health.get('engines'))} unavailable={health.get('unavailable')}")

    status, _, raw = request(f"{base}/transcribe", "POST", b"", {"Content-Type": "multipart/form-data; boundary=x"})
    err = json.loads(raw or b"{}")
    if status != 401 or set(err) != {"error", "code", "requestId"} or err["code"] != "unauthorized":
        raise SmokeFailure(f"unauthenticated /transcribe: expected 401 contract error, got {status} {err}")
    print("ok  401 without token")

    fixture = open(args.fixture, "rb").read()
    status, _, body = transcribe(base, args.token, fixture, "tone.wav", language="en")
    if status != 200:
        raise SmokeFailure(f"fixture transcription: {status} {body}")
    problems = shape_errors(body)
    if problems or body["engine"] != "whisper":
        raise SmokeFailure(f"fixture response shape: {problems} engine={body.get('engine')}")
    print(f"ok  fixture on whisper: model={body['model']} timings={body['timings']}")

    if args.expect_omnilingual:
        status, _, body = transcribe(base, args.token, fixture, "tone.wav", language="sw")
        if status != 200 or body.get("engine") != "omnilingual" or shape_errors(body):
            raise SmokeFailure(f"Swahili on Omnilingual: {status} engine={body.get('engine')} {shape_errors(body)}")
        print(f"ok  fixture on omnilingual: model={body['model']}")
    elif not (health.get("unavailable") or {}).get("omnilingual"):
        raise SmokeFailure("Omnilingual missing but /health gives no reason")
    else:
        print(f"ok  omnilingual unavailable, reported: {health['unavailable']['omnilingual']}")

    if args.speech:
        status, _, body = transcribe(base, args.token, open(args.speech, "rb").read(), "speech.wav", language="en")
        found = content_words_found(body.get("text", ""))
        if status != 200 or found < 3:
            raise SmokeFailure(f"speech check: {status} found {found}/5 words in {body.get('text')!r}")
        print(f"ok  speech decoded: {body['text']!r}")

    status, _, raw = request(f"{base}/metrics", headers={"Authorization": f"Bearer {args.token}"})
    if status != 200 or b"semaje_stt_audio_seconds_total{" not in raw:
        raise SmokeFailure(f"/metrics: {status}, audio seconds not counted")
    print("ok  metrics")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--speech")
    ap.add_argument("--expect-omnilingual", action="store_true")
    ap.add_argument("--ready-timeout", type=float, default=1200)
    args = ap.parse_args(argv)
    try:
        run(args)
    except SmokeFailure as exc:
        print(f"SMOKE FAIL: {exc}", file=sys.stderr)
        return 1
    print("SMOKE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
