"""Speaker diarization: turning voices into labelled segments, and choosing, downloading and removing models.

Gate tests: no model, no network. The real engine is covered by `make eval-diarization`.
"""
import hashlib
import io
import json

import pytest

from semaje_stt import config, diarization, models
from semaje_stt.audio import split_at_cuts
from semaje_stt.diarization import assign_speakers, name_speakers, speaker_changes
from semaje_stt.engines.base import Segment
from .conftest import make_wav, needs_ffmpeg
from .test_api import _audio, client  # noqa: F401 - fixture

A, B = "Speaker 1", "Speaker 2"
TURNS = [(0.0, 2.0, A), (2.2, 5.0, B)]


def words(*items):
    return [{"start": s, "end": e, "word": w, "probability": 0.9} for s, e, w in items]


def test_speakers_are_named_in_the_order_they_first_speak():
    assert name_speakers([(4, 5, 0), (0, 1, 7), (2, 3, 0)]) == [(0, 1, A), (2, 3, B), (4, 5, B)]


def test_a_segment_is_split_where_the_speaker_changes_and_no_word_is_lost():
    seg = Segment(0.1, 4.0, "How are you? Fine, thanks.", confidence=0.8, words=words(
        (0.1, 0.5, " How"), (0.5, 0.9, " are"), (0.9, 1.4, " you?"), (2.3, 3.0, " Fine,"), (3.0, 4.0, " thanks.")))
    out = assign_speakers([seg], TURNS)
    assert [(s.speaker, s.text, s.start, s.end) for s in out] == [(A, "How are you?", 0.1, 1.4), (B, "Fine, thanks.", 2.3, 4.0)]
    assert " ".join(s.text for s in out) == seg.text
    assert all(s.confidence == 0.8 for s in out)


def test_a_segment_without_word_times_goes_to_whoever_speaks_most():
    assert [s.speaker for s in assign_speakers([Segment(1.5, 4.0, "x"), Segment(0, 2.5, "y")], TURNS)] == [B, A]


def test_translations_are_not_split_on_word_times():
    seg = Segment(0, 5, "a b", words=words((0, 1, " a"), (3, 4, " b")))
    assert len(assign_speakers([seg], TURNS, use_words=False)) == 1


def test_words_in_a_gap_take_the_nearest_turn_and_overlap_keeps_the_current_speaker():
    assert assign_speakers([Segment(9, 9.5, "late")], TURNS)[0].speaker == B
    both = [(0.0, 3.0, A), (1.0, 3.0, B)]
    seg = Segment(0, 3, "a b", words=words((0, 0.9, " a"), (1.5, 2.0, " b")))
    assert [s.speaker for s in assign_speakers([seg], both)] == [A]


def test_a_sentence_keeps_its_first_word_when_voices_overlap():
    turns = [(0.0, 2.6, A), (2.4, 5.0, B)]
    seg = Segment(0, 5, "That's right. You could", words=words(
        (0.0, 1.0, " That's"), (1.0, 1.6, " right."), (2.3, 2.7, " You"), (2.7, 3.0, " could")))
    # With only the word in the segment (nothing before it) the same holds.
    for s in (seg, Segment(2.3, 3, "You could", words=seg.words[2:])):
        assert [x.text for x in assign_speakers([Segment(s.start, s.end, s.text, words=list(s.words))], turns)][-1] == "You could"
    # A one-word answer by someone else stays theirs.
    answer = Segment(0, 5, "x", words=words((0, 1, " Ready?"), (1.2, 1.5, " Yes."), (1.7, 2.5, " Good.")))
    assert [x.speaker for x in assign_speakers([answer], [(0, 1.1, A), (1.15, 1.6, B), (1.65, 3, A)])] == [A, B, A]


def test_cuts_fall_between_speakers_and_ignore_very_short_turns():
    assert speaker_changes(TURNS) == [2.1]
    assert speaker_changes([(0, 2, A), (2, 2.4, B), (2.4, 6, A)]) == []
    assert speaker_changes([]) == []


def test_no_chunk_crosses_a_speaker_change():
    import numpy as np
    samples = np.sin(np.arange(16000 * 10) / 5).astype("float32")
    chunks = split_at_cuts(samples, [4.0, 99.0], 16000, max_chunk_sec=30)
    assert chunks == [(0, 64000), (64000, 160000)]
    assert len(split_at_cuts(samples, [], 16000, max_chunk_sec=30)) == 1


# ── Models ───────────────────────────────────────────────────────
@pytest.fixture
def store(tmp_path, monkeypatch):
    """An empty model folder and a pretend download site whose files match their checksums."""
    monkeypatch.setattr(models, "MODEL_ROOT", tmp_path)
    monkeypatch.setattr(models, "ACTIVE_FILE", tmp_path / ".semaje-active.json")
    monkeypatch.setattr(models, "diarization_unavailable_reason", lambda: None)
    monkeypatch.setattr(models, "pyannote_available", lambda: False)
    monkeypatch.setattr(config, "DIARIZATION_MODEL", "")
    served = []

    def urlopen(url, timeout):
        served.append(url)
        return io.BytesIO(url.encode())
    monkeypatch.setattr(models, "urlopen", urlopen)
    monkeypatch.setitem(models.SEGMENTATION, "sha256", hashlib.sha256(models.SEGMENTATION["url"].encode()).hexdigest())
    for spec in models.DIARIZATION_MODELS:
        url = f"{models._VOICE_REPO}/{models.quote(spec['file'])}"
        monkeypatch.setitem(spec, "sha256", hashlib.sha256(url.encode()).hexdigest())
    return served


FIRST, SECOND = (m["id"] for m in models.DIARIZATION_MODELS[:2])


def rows():
    return {m["id"]: m for m in models.list_models() if m["family"] == "diarization"}


def test_every_choice_is_pinned_licensed_and_free_to_use_commercially():
    assert len(models.DIARIZATION_MODELS) >= 3
    for spec in models.DIARIZATION_MODELS:
        assert len(spec["sha256"]) == 64 and 0 < spec["threshold"] <= 1
        assert spec["license"][0] in ("MIT", "Apache-2.0", "CC-BY-4.0")
    assert "/resolve/main/" not in models._VOICE_REPO + models.SEGMENTATION["url"]


def test_the_first_download_is_used_and_shared_files_come_once(store):
    models.download_model("diarization", FIRST)
    assert models.active_diarization() == FIRST
    models.download_model("diarization", SECOND)
    assert models.active_diarization() == FIRST, "a second download does not change the choice"
    assert len(store) == 3 and any("CAM%2B%2B" in url for url in store)
    assert rows()[FIRST]["active"] and rows()[SECOND]["installed"] and not rows()[SECOND]["active"]


def test_a_damaged_download_is_refused_and_leaves_nothing_behind(store, monkeypatch, tmp_path):
    monkeypatch.setitem(models.DIARIZATION_MODELS[0], "sha256", "0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        models.download_model("diarization", FIRST)
    assert not rows()[FIRST]["installed"] and models.active_diarization() is None
    assert not list(tmp_path.rglob("*.part"))


def test_deleting_the_model_in_use_falls_back_then_turns_speakers_off(store):
    models.download_model("diarization", FIRST)
    models.download_model("diarization", SECOND)
    models.delete_model("diarization", FIRST)
    assert models.active_diarization() == SECOND
    models.delete_model("diarization", SECOND)
    assert models.active_diarization() is None and not models.segmentation_path().exists()


def test_choosing_a_speaker_model_keeps_the_speech_models(store):
    models.save_active("faster-whisper", "small")
    models.download_model("diarization", FIRST)
    assert models.active_config()["whisper"] == {"backend": "faster-whisper", "model": "small"}
    models.save_active("faster-whisper", "base")
    assert models.active_diarization() == FIRST


# ── HTTP ─────────────────────────────────────────────────────────
@needs_ffmpeg
def test_without_a_model_the_transcript_has_no_speakers_and_says_why(client, store):  # noqa: F811
    body = client.post("/transcribe", files=_audio(), data={"language": "en", "diarize": "true"}).json()
    assert body["text"] and "speaker" not in body["segments"][0]
    assert body["diarizationBackend"] == "none" and "Download one" in body["diarization"]["reason"]
    assert client.get("/health").json()["diarization"] is None


@needs_ffmpeg
def test_model_routes_and_speaker_count_reach_the_engine(client, store, monkeypatch):  # noqa: F811
    asked = {}

    def worker(wav, model, speakers):
        asked.update(model=model, speakers=speakers)
        return [[0.0, 0.4, 3], [0.5, 1.0, 1]]
    monkeypatch.setattr(diarization, "_run_worker", worker)
    pick = {"backend": "diarization", "model": SECOND}
    early = client.post("/models/activate", json=pick)
    assert early.status_code == 400 and "download" in early.json()["error"]
    assert client.post("/models/download", json={**pick, "model": FIRST}).status_code == 200
    assert client.post("/models/download", json=pick).status_code == 200
    assert client.post("/models/activate", json=pick).status_code == 200
    body = client.post("/transcribe", files=_audio(make_wav(1.0)), data={"language": "en", "diarize": "true", "speakers": "2"}).json()
    assert asked == {"model": SECOND, "speakers": 2}
    assert body["segments"][0]["speaker"] in (A, B)
    assert body["diarization"] == {"backend": "sherpa-onnx", "model": SECOND, "speakers": 2}
    assert "diarizeMs" in body["timings"]
    assert client.get("/health").json()["diarization"] == {"model": SECOND}
    assert client.post("/transcribe", files=_audio(), data={"diarize": "true", "speakers": "21"}).status_code == 400


@needs_ffmpeg
def test_a_diarization_failure_keeps_the_transcript(client, store, monkeypatch):  # noqa: F811
    models.download_model("diarization", FIRST)

    def broken(*_):
        raise RuntimeError("/models/secret exploded")
    monkeypatch.setattr(diarization, "_run_worker", broken)
    r = client.post("/transcribe", files=_audio(), data={"language": "en", "diarize": "true"})
    assert r.status_code == 200 and r.json()["text"]
    reason = r.json()["diarization"]["reason"]
    assert "failed" in reason and "secret" not in reason


def test_the_worker_reports_its_error_instead_of_hanging(store, tmp_path):
    """The real child process, given files that are not models."""
    models.download_model("diarization", FIRST)
    wav = tmp_path / "a.wav"
    wav.write_bytes(make_wav(1.0))
    with pytest.raises(RuntimeError, match="diarization worker exited"):
        diarization._run_worker(str(wav), FIRST, 0)


def test_the_answer_is_read_past_noise_printed_by_native_code(store, monkeypatch, tmp_path):
    models.download_model("diarization", FIRST)
    out = "native library chatter\n" + json.dumps({"turns": [[0, 1, 0]]}) + "\n"
    monkeypatch.setattr(diarization.subprocess, "run",
                        lambda *a, **k: type("Done", (), {"returncode": 0, "stdout": out, "stderr": ""})())
    assert diarization._run_worker("a.wav", FIRST, 0) == [[0, 1, 0]]


# ── Eval scoring ─────────────────────────────────────────────────
def test_the_error_score_ignores_names_and_counts_misplaced_speech():
    from semaje_stt.evals.eval_diarization import speaker_error
    truth = [(0, 5, "ann"), (5, 10, "ben")]
    assert speaker_error(truth, [(0, 5, B), (5, 10, A)]) == 0
    assert speaker_error(truth, [(0, 10, A)]) == 0.5
    assert speaker_error(truth, []) == 1
    assert speaker_error(truth, [(0, 5, A), (5, 7.5, B), (7.5, 10, "Speaker 3")]) == 0.25


def test_eval_conversations_never_repeat_a_speaker_back_to_back():
    import random
    import numpy as np
    from semaje_stt.evals.eval_diarization import build_conversation
    clips = {who: [np.ones(16000, dtype=np.float32)] for who in "abc"}
    samples, truth = build_conversation(clips, list("abc"), 8, random.Random(1))
    assert {t[2] for t in truth} == set("abc") and len(samples) == round(8 * 1.3 * 16000)
    assert all(x[2] != y[2] for x, y in zip(truth, truth[1:]))
