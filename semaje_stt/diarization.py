"""Speaker diarization: who spoke when, and which words are theirs.

Models are chosen and downloaded like speech models (`models.DIARIZATION_MODELS`). With none
installed the transcript simply has no speakers: marking everyone as one speaker would be a guess.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from . import config, models
from .engines.base import Segment

Turn = tuple[float, float, str]
NO_MODEL = "No speaker model is installed. Download one with POST /models/download (backend diarization)."
_pyannote = None


def name_speakers(raw: list) -> list[Turn]:
    """[(start, end, any id)] -> turns named "Speaker 1", "Speaker 2"... in order of first voice. Pure."""
    names: dict = {}
    turns = []
    for start, end, who in sorted(raw, key=lambda t: (t[0], t[1])):
        turns.append((float(start), float(end), names.setdefault(who, f"Speaker {len(names) + 1}")))
    return turns


def _speaker_at(turns: list[Turn], start: float, end: float, previous: str | None) -> str | None:
    """Whoever talks most during [start, end]; when nobody does, the nearest turn. Pure."""
    spoken: dict[str, float] = {}
    for a, b, who in turns:
        overlap = min(b, end) - max(a, start)
        if overlap > 0:
            spoken[who] = spoken.get(who, 0.0) + overlap
    if spoken:
        most = max(spoken.values())
        # People talking over each other: stay with the current speaker on a tie.
        if previous in spoken and spoken[previous] >= most - 1e-6:
            return previous
        return max(spoken, key=spoken.get)
    if not turns:
        return None
    return min(turns, key=lambda t: max(t[0] - end, start - t[1]))[2]


def _join_stray_words(runs: list, turns: list[Turn]) -> list:
    """Where voices overlap, a sentence's first word can land on the person before. Give a run's last word
    to the next speaker when they are also talking then and it sits closer to their words. Pure."""
    out: list = []
    for i, (who, words) in enumerate(runs):
        if i + 1 < len(runs):
            next_who, next_words = runs[i + 1]
            word = words[-1]
            before = words[-2] if len(words) > 1 else out[-1][1][-1] if out else None
            talking = any(w == next_who and min(b, word["end"]) > max(a, word["start"]) for a, b, w in turns)
            gap_before = word["start"] - before["end"] if before else float("inf")
            if talking and next_words[0]["start"] - word["end"] < gap_before:
                next_words.insert(0, words.pop())
        if not words:
            continue
        if out and out[-1][0] == who:
            out[-1][1].extend(words)
        else:
            out.append((who, words))
    return out


def assign_speakers(segments: list[Segment], turns: list[Turn], use_words: bool = True) -> list[Segment]:
    """Label segments, splitting one at each change of speaker when it has word timings. Pure."""
    out: list[Segment] = []
    current = None
    for seg in segments:
        if not (use_words and seg.words):
            current = _speaker_at(turns, seg.start, seg.end, current)
            seg.speaker = current
            out.append(seg)
            continue
        runs: list[tuple[str | None, list]] = []
        for word in seg.words:
            current = _speaker_at(turns, word["start"], max(word["end"], word["start"] + 0.01), current)
            if runs and runs[-1][0] == current:
                runs[-1][1].append(word)
            else:
                runs.append((current, [word]))
        runs = _join_stray_words(runs, turns)
        if len(runs) == 1:
            seg.speaker = runs[0][0]
            out.append(seg)
            continue
        for who, words in runs:
            text = "".join(w["word"] for w in words).strip()
            if text:
                out.append(Segment(start=words[0]["start"], end=words[-1]["end"], text=text,
                                   speaker=who, confidence=seg.confidence, words=words))
    return out


def speaker_changes(turns: list[Turn], min_turn_sec: float = 1.0) -> list[float]:
    """Seconds where the speaker changes, for engines without word timings to cut at. Pure.

    Turns under a second are ignored: a recognizer needs more audio than that to work with.
    """
    cuts = []
    last: Turn | None = None
    for turn in turns:
        if turn[1] - turn[0] < min_turn_sec:
            continue
        if last and turn[2] != last[2]:
            cuts.append(round((last[1] + turn[0]) / 2, 3))
        last = turn if last is None or turn[1] >= last[1] or turn[2] != last[2] else last
    return sorted(set(cuts))


def _run_worker(wav: str, model: str, speakers: int) -> list:
    spec = models.diarization_spec(model)
    job = {
        "wav": os.path.abspath(wav), "segmentation": str(models.segmentation_path().resolve()),
        "embedding": str(models.model_path("diarization", model).resolve()),
        "threshold": config.DIARIZATION_THRESHOLD or spec["threshold"], "speakers": speakers,
        "threads": config.DIARIZATION_THREADS,
    }
    done = subprocess.run(
        [sys.executable, "-m", "semaje_stt.diarize_worker"], input=json.dumps(job), text=True,
        capture_output=True, timeout=config.TRANSCRIBE_TIMEOUT_SEC or None,
        cwd=Path(__file__).resolve().parent.parent,  # so -m finds this package wherever the service was started
    )
    if done.returncode != 0:
        tail = (done.stderr.strip().splitlines() or ["no output"])[-1]
        raise RuntimeError(f"diarization worker exited {done.returncode}: {tail}")
    return json.loads(done.stdout.strip().splitlines()[-1])["turns"]


def _run_pyannote(wav: str, speakers: int) -> list:
    global _pyannote
    if _pyannote is None:
        from pyannote.audio import Pipeline
        _pyannote = Pipeline.from_pretrained(config.PYANNOTE_MODEL, use_auth_token=os.getenv("HF_TOKEN") or None)
    result = _pyannote(wav, **({"num_speakers": speakers} if speakers else {}))
    return [(turn.start, turn.end, who) for turn, _, who in result.itertracks(yield_label=True)]


def find_turns(wav: str, speakers: int = 0) -> tuple[list[Turn], dict]:
    """(turns, how they were found). `backend` is "none" when no speaker model can run."""
    model = models.active_diarization()
    if model:
        turns = name_speakers(_run_worker(wav, model, speakers))
        info = {"backend": "sherpa-onnx", "model": model}
    elif models.pyannote_available():
        turns = name_speakers(_run_pyannote(wav, speakers))
        info = {"backend": "pyannote", "model": config.PYANNOTE_MODEL}
    else:
        reason = models.diarization_unavailable_reason() or NO_MODEL
        return [], {"backend": "none", "model": None, "speakers": 0, "reason": reason}
    return turns, {**info, "speakers": len({t[2] for t in turns})}
