"""Diarization eval: how much speech is credited to the wrong person, on conversations with known speakers.

Conversations are made by alternating clips of different people, so who speaks when is known exactly.
Clips come from a folder (`--clips DIR`, files named `<speaker>__<anything>.wav`) or, by default, from
the WAXAL test split (real Kikuyu/Dholuo speakers; downloads it on first use, like eval_waxal).

    python -m semaje_stt.evals.eval_diarization --models wespeaker-resnet34 --clips DIR

Reports, per model: error (share of speech time credited to the wrong person, best name matching),
with the number of speakers unknown and given, and how often the count was right. Stitched turns are
cleaner than a real meeting (no overlap, no crosstalk), so read results as a best case.
"""
from __future__ import annotations

import argparse
import io
import itertools
import json
import random
import tempfile
import time
import wave
from pathlib import Path

STEP = 0.02  # seconds per scored frame


def speaker_error(truth: list, found: list, step: float = STEP) -> float:
    """Share of true speech time not credited to the matching speaker, under the best matching. Pure."""
    people = sorted({t[2] for t in truth})
    names = sorted({t[2] for t in found})
    shared = {(p, n): 0 for p in people for n in names}
    total = 0
    for a, b, who in truth:
        for k in range(round(a / step), round(b / step)):
            at = (k + 0.5) * step
            total += 1
            for n in {n for s, e, n in found if s <= at < e}:
                shared[who, n] += 1
    if not total:
        return 0.0
    # Pad with None so people can go unmatched when too few speakers were found.
    if len(names) > 8:  # keep the matching small: only the most talkative can matter much
        names = sorted(names, key=lambda n: -sum(shared[p, n] for p in people))[:8]
    slots = names + [None] * len(people)
    best = max(sum(shared.get((p, n), 0) for p, n in zip(people, pick))
               for pick in set(itertools.permutations(slots, len(people))))
    return round(1 - best / total, 4)


def build_conversation(clips: dict, speakers: list, turns: int, rng, sr: int = 16000):
    """(samples, truth): `turns` clips, never the same person twice in a row, 0.3 s apart."""
    import numpy as np
    parts, truth, at, last = [], [], 0.0, None
    order = list(speakers)
    rng.shuffle(order)
    for i in range(turns):
        who = order[i] if i < len(order) else rng.choice([s for s in speakers if s != last])
        clip = rng.choice(clips[who])
        parts += [clip, np.zeros(int(0.3 * sr), dtype=np.float32)]
        truth.append((at, at + len(clip) / sr, who))
        at += len(clip) / sr + 0.3
        last = who
    return np.concatenate(parts), truth


def _decode(path: str):
    from ..audio import normalize, read_wav
    with tempfile.TemporaryDirectory() as tmp:
        normalize(path, f"{tmp}/a.wav")
        return read_wav(f"{tmp}/a.wav")


def load_folder(folder: str) -> dict:
    clips: dict = {}
    for path in sorted(Path(folder).glob("*__*.wav")):
        clips.setdefault(path.name.split("__")[0], []).append(_decode(str(path)))
    return clips


def load_waxal(langs: str, n: int = 48) -> dict:
    from .eval_waxal import load_clips
    clips: dict = {}
    for lang in langs.split(","):
        for clip in load_clips(lang, n)[0]:
            with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                f.write(clip["audio"])
                f.flush()
                clips.setdefault(f"{lang}-{clip['speaker']}", []).append(_decode(f.name))
    return clips


def main(argv=None) -> int:
    from .. import models
    from ..diarization import _run_worker, name_speakers
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="", help="comma list; default: every installed speaker model")
    parser.add_argument("--clips", default="", help="folder of <speaker>__*.wav; default: WAXAL")
    parser.add_argument("--langs", default="kik,luo")
    parser.add_argument("--speakers", default="2,3,4")
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-error", type=float, default=0.15, help="fail above this error with the count given")
    parser.add_argument("--report", default="")
    args = parser.parse_args(argv)
    chosen = [m for m in args.models.split(",") if m] or [
        m["id"] for m in models.DIARIZATION_MODELS if models.is_installed("diarization", m["id"])]
    if not chosen:
        print("no speaker model installed: POST /models/download, or pass --models after downloading")
        return 1
    clips = load_folder(args.clips) if args.clips else load_waxal(args.langs)
    rows = []
    for model in chosen:
        rng = random.Random(7)
        for count in (int(c) for c in args.speakers.split(",")):
            if count > len(clips):
                continue
            auto, given, right, audio_s, took = [], [], 0, 0.0, 0.0
            for _ in range(args.rounds):
                samples, truth = build_conversation(clips, rng.sample(sorted(clips), count), args.turns, rng)
                with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                    buf = io.BytesIO()
                    with wave.open(buf, "wb") as wf:
                        wf.setparams((1, 2, 16000, 0, "NONE", ""))
                        wf.writeframes((samples * 32767).astype("<i2").tobytes())
                    f.write(buf.getvalue())
                    f.flush()
                    started = time.perf_counter()
                    found = name_speakers(_run_worker(f.name, model, 0))
                    took += time.perf_counter() - started
                    auto.append(speaker_error(truth, found))
                    given.append(speaker_error(truth, name_speakers(_run_worker(f.name, model, count))))
                right += len({t[2] for t in found}) == count
                audio_s += len(samples) / 16000
            row = {"model": model, "speakers": count, "conversations": args.rounds, "audioSec": round(audio_s),
                   "errorAuto": round(sum(auto) / len(auto), 3), "errorCountGiven": round(sum(given) / len(given), 3),
                   "countRight": right, "timesRealtime": round(audio_s / took, 1)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    if args.report:
        Path(args.report).write_text(json.dumps({"source": args.clips and "folder" or f"waxal:{args.langs}", "rows": rows}, indent=2) + "\n")
    failed = [r for r in rows if r["errorCountGiven"] > args.max_error]
    for r in failed:
        print(f"FAIL {r['model']} {r['speakers']} speakers: error {r['errorCountGiven']} > {args.max_error}")
    return 1 if failed or not rows else 0


if __name__ == "__main__":
    raise SystemExit(main())
