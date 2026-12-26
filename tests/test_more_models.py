"""Models from Hugging Face: what is listed, how it downloads, and that a single-language model
only ever gets its own language. No models and no network."""
import hashlib
import io
import re

import pytest
from fastapi.testclient import TestClient

from .conftest import make_wav, needs_ffmpeg
from semaje_languages import registry
from semaje_stt import app as app_module
from semaje_stt import config, models
from semaje_stt.engines import Engine, Segment, TranscriptResult

EXTRA = models.FASTER_WHISPER_EXTRA


@pytest.fixture
def store(tmp_path, monkeypatch):
    """An empty model store and a fake Hugging Face whose files contain their own URL."""
    monkeypatch.setattr(models, "MODEL_ROOT", tmp_path)
    monkeypatch.setattr(models, "ACTIVE_FILE", tmp_path / ".semaje-active.json")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        return io.BytesIO(url.encode())

    monkeypatch.setattr(models, "urlopen", urlopen)
    digest = lambda url: hashlib.sha256(url.encode()).hexdigest()  # noqa: E731
    for spec in EXTRA:
        monkeypatch.setitem(spec, "sha256", digest(f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/model.bin"))
    for name in list(models.WHISPER_CPP_SHA256):
        monkeypatch.setitem(models.WHISPER_CPP_SHA256, name, digest(
            f"https://huggingface.co/ggerganov/whisper.cpp/resolve/{models.WHISPER_CPP_REVISION}/ggml-{name}.bin"))
    return asked


class FakeWhisper(Engine):
    family = "whisper"

    def __init__(self, name, model, detects=None):
        self.name, self.model, self.detects, self.ready, self.calls = name, model, detects, True, []

    def load(self):
        pass

    def detect_language(self, audio):
        return self.detects

    def transcribe(self, audio, language, task):
        self.calls.append((language, task))
        return TranscriptResult(text="hi", language=language or "en", duration=1.0, backend=self.name,
                                model=self.model, segments=[Segment(0, 1, "hi")])


@pytest.fixture
def hub(store, monkeypatch):
    monkeypatch.setattr(app_module.config, "WARMUP", False)
    fake = app_module.EngineHub()
    fake.whisper = FakeWhisper("faster-whisper", "base")
    fake.omnilingual = FakeWhisper("omnilingual", "omniASR_CTC_300M_v2")
    fake.omnilingual.family = "omnilingual"
    monkeypatch.setattr(app_module, "hub", fake)
    monkeypatch.setattr(app_module, "get_engine", lambda name, model=None: FakeWhisper(name, model))
    return fake


@pytest.fixture
def client(hub):
    with TestClient(app_module.app) as c:
        yield c


def use(client, model, on=True, backend="faster-whisper"):
    return client.post("/models/activate", json={"backend": backend, "model": model, "use": on})


def send(client, **form):
    r = client.post("/transcribe", files={"audio": ("a.wav", make_wav(1.0), "audio/wav")}, data=form)
    assert r.status_code == 200, r.text
    return r.json()


def test_the_list_is_pinned_licensed_and_unique():
    for engine, rows in models.REGISTRY.items():
        ids = [m["id"] for m in rows]
        assert len(ids) == len(set(ids)), engine
        assert all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", i) for i in ids), "ids are used as file names"
    for spec in EXTRA:
        assert re.fullmatch(r"[0-9a-f]{40}", spec["revision"]) and re.fullmatch(r"[0-9a-f]{64}", spec["sha256"])
        assert spec["license"]["spdx"] in ("MIT", "Apache-2.0")
        assert not spec["language"] or registry().resolve(spec["language"]).iso3 == spec["language"]
        assert not spec["language"] or spec["whisperLanguage"] or registry().resolve(spec["language"]).whisper
    assert set(models.WHISPER_CPP_SHA256) == {m["id"] for m in models.REGISTRY["whisper.cpp"]}
    rows = [m for m in models.list_models() if m["id"] == "base.en"]
    assert {m["languageName"] for m in rows} == {"English"} and "sha256" not in rows[0]


def test_every_listed_extra_downloads_from_its_fixed_commit(store):
    for spec in EXTRA:
        models.download_model("faster-whisper", spec["id"])
        assert models.is_installed("faster-whisper", spec["id"])
        assert (models.model_path("faster-whisper", spec["id"]) / "tokenizer.json").exists()
    for item in models.REGISTRY["whisper.cpp"]:
        models.download_model("whisper.cpp", item["id"])
        assert models.is_installed("whisper.cpp", item["id"])
    assert not [u for u in store if "/resolve/main/" in u]


def test_a_damaged_or_interrupted_download_is_not_installed(store, monkeypatch):
    monkeypatch.setitem(EXTRA[0], "sha256", "0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        models.download_model("faster-whisper", EXTRA[0]["id"])
    assert not models.is_installed("faster-whisper", EXTRA[0]["id"])
    monkeypatch.setitem(models.WHISPER_CPP_SHA256, "base", "0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        models.download_model("whisper.cpp", "base")
    assert not models.is_installed("whisper.cpp", "base")

    def drops(url, timeout):
        if url.endswith("tokenizer.json"):
            raise OSError("connection reset")
        return io.BytesIO(url.encode())
    monkeypatch.setattr(models, "urlopen", drops)
    with pytest.raises(OSError):
        models.download_model("faster-whisper", "base.en")
    assert not models.is_installed("faster-whisper", "base.en"), "weights alone are not a working model"


@pytest.mark.parametrize("engine,model", [("faster-whisper", "base"), ("faster-whisper", "base.en"),
                                          ("whisper.cpp", "base"), ("diarization", "wespeaker-campplus")])
def test_downloads_switched_off_say_how_to_switch_them_on(store, monkeypatch, engine, model):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ValueError, match="switched off.*HF_HUB_OFFLINE"):
        models.download_model(engine, model)
    assert store == []


def test_a_single_language_model_does_not_replace_the_general_one(store):
    models.save_active("faster-whisper", "small")
    models.save_active("faster-whisper", "base.en")
    models.save_active("faster-whisper", "kb-whisper-small")
    active = models.active_config()
    assert active["whisper"]["model"] == "small"
    assert {k: v["model"] for k, v in active["languages"].items()} == {"eng": "base.en", "swe": "kb-whisper-small"}
    models.save_active("faster-whisper", "small.en")
    assert models.active_config()["languages"]["eng"]["model"] == "small.en"
    assert {m["id"] for m in models.list_models() if m["active"] and m["family"] == "whisper"} \
        == {"small", "small.en", "kb-whisper-small"}
    models.stop_using("faster-whisper", "small.en")
    assert set(models.active_config()["languages"]) == {"swe"}
    with pytest.raises(ValueError, match="only a single-language model"):
        models.stop_using("faster-whisper", "small")


def test_a_single_language_model_as_the_general_model_is_refused(store, monkeypatch):
    monkeypatch.setattr(config, "MODEL", "base.en")
    with pytest.raises(ValueError, match="only knows one language"):
        models.active_config()


@needs_ffmpeg
def test_only_its_own_language_reaches_it(client, hub):
    assert use(client, "base.en").status_code == 400, "not downloaded yet"
    models.download_model("faster-whisper", "base.en")
    assert use(client, "base.en").status_code == 200
    assert hub.whisper.model == "base"
    assert send(client, language="en")["model"] == "base.en"
    assert send(client, language="fr")["model"] == "base"
    assert send(client, language="sw")["engine"] == "omnilingual"
    assert send(client, language="en", task="translate")["model"] == "base", "translation stays on the general model"
    assert send(client, language="en", engine="omnilingual")["engine"] == "omnilingual"
    assert client.get("/health").json()["languageModels"]["eng"]["model"] == "base.en"

    assert use(client, "base.en", on=False).status_code == 200
    assert send(client, language="en")["model"] == "base"
    use(client, "base.en")
    assert client.delete("/models/faster-whisper/base.en").status_code == 200
    assert send(client, language="en")["model"] == "base" and models.active_config()["languages"] == {}


@needs_ffmpeg
@pytest.mark.parametrize("both", [True, False])
def test_detection_must_be_sure_before_using_it(client, hub, both):
    if not both:
        hub.omnilingual = None
    models.download_model("faster-whisper", "base.en")
    use(client, "base.en")
    hub.whisper.detects = ("en", 0.95)
    body = send(client)
    assert body["model"] == "base.en" and body["languageCode"] == "eng_Latn"
    hub.whisper.detects = ("en", 0.4)
    assert send(client)["model"] != "base.en"
    hub.whisper.detects = ("fr", 0.95)
    assert send(client)["model"] == "base"


@needs_ffmpeg
def test_kinyarwanda_runs_in_the_slot_it_was_trained_in_and_never_gets_swahili(client, hub):
    models.download_model("faster-whisper", "kinyarwanda-large-v3-turbo")
    use(client, "kinyarwanda-large-v3-turbo")
    body = send(client, language="rw")
    assert body["model"] == "kinyarwanda-large-v3-turbo" and body["languageName"] == "Kinyarwanda"
    assert hub.for_language("kin").calls == [("sw", "transcribe")]
    assert send(client, language="sw")["model"] != "kinyarwanda-large-v3-turbo"


def test_a_background_download_reports_progress_failure_and_success(client, store, monkeypatch):
    import threading
    import time
    halfway, go_on = threading.Event(), threading.Event()
    real = models.urlopen

    def slow(url, timeout):
        if url.endswith("tokenizer.json"):
            halfway.set()
            go_on.wait(5)
        return real(url, timeout)
    monkeypatch.setattr(models, "urlopen", slow)
    pick = {"backend": "faster-whisper", "model": "base.en", "wait": False}

    def row():
        return next(m for m in client.get("/models").json()["models"]
                    if (m["backend"], m["id"]) == ("faster-whisper", "base.en"))

    def settle():
        for _ in range(200):
            if (row()["download"] or {}).get("state") != "downloading":
                return row()
            time.sleep(0.01)
        raise AssertionError("still downloading")

    assert client.post("/models/download", json=pick).status_code == 202
    assert halfway.wait(5)
    now = row()["download"]
    assert now["state"] == "downloading" and 0 < now["doneBytes"] < now["totalBytes"] == 148_000_000
    asked = len(store)
    assert client.post("/models/download", json=pick).status_code == 202 and len(store) == asked, "asking twice starts one"
    assert client.delete("/models/faster-whisper/base.en").status_code == 400
    go_on.set()
    assert settle()["installed"] and row()["download"] is None

    client.delete("/models/faster-whisper/base.en")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    client.post("/models/download", json=pick)
    failed = settle()
    assert failed["download"]["state"] == "failed" and "switched off" in failed["download"]["error"]
    assert client.post("/models/download", json={**pick, "model": "nope"}).status_code == 400


def test_whisper_cpp_is_only_offered_where_its_program_exists(client, tmp_path, monkeypatch):
    def offered():
        return {m["available"] for m in client.get("/models").json()["models"] if m["backend"] == "whisper.cpp"}
    monkeypatch.setattr(config, "WHISPER_CPP_BIN", str(tmp_path / "whisper-cli"))
    assert offered() == {False}
    assert use(client, "base", backend="whisper.cpp").json()["code"] == "engine_unavailable"
    (tmp_path / "whisper-cli").touch()
    assert offered() == {True}
