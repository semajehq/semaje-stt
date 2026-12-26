"""Omnilingual ASR engine — Meta's 1600+ language recognizer (Apache-2.0).

CTC and LLM model cards only accept inputs shorter than 40 s, so long audio is
cut at silences into <= STT_OMNILINGUAL_MAX_CHUNK_SEC pieces, transcribed in
batches, and stitched back with chunk-level timestamps. The model emits no word
timings or confidences, so segments carry neither.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

from .base import Engine, TranscriptResult, Segment, AudioInput
from .. import config
from ..audio import split_at_cuts
from ..models import MODEL_ROOT, omnilingual_marker


# fairseq2 keeps per-thread state (its "gangs"). A model loaded on one thread
# fails on another with "_thread._local has no attribute current_gangs", which
# broke switching Omnilingual models from the API (requests run on a worker
# pool). Every fairseq2 call therefore runs on this one dedicated thread.
_FAIRSEQ2_THREAD = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fairseq2")


def on_fairseq2_thread(fn, *args, **kwargs):
    return _FAIRSEQ2_THREAD.submit(fn, *args, **kwargs).result()


def assemble_segments(chunks: list[tuple[int, int]], texts: list[str], sample_rate: int) -> list[Segment]:
    """Pair chunk boundaries with recognized text; drop empty chunks. Pure."""
    if len(chunks) != len(texts):
        raise ValueError(f"chunk/text count mismatch: {len(chunks)} chunks, {len(texts)} texts")
    segments = []
    for (start, end), text in zip(chunks, texts):
        text = " ".join((text or "").split())
        if text:
            segments.append(Segment(
                start=round(start / sample_rate, 3), end=round(end / sample_rate, 3), text=text,
            ))
    return segments


def _resolve_device(choice: str) -> str:
    if choice != "auto":
        return choice
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


class OmnilingualEngine(Engine):
    name = "omnilingual"
    family = "omnilingual"

    def __init__(self, model_name=None):
        self.model_name = model_name or config.OMNILINGUAL_MODEL
        self.model = self.model_name
        self._pipeline = None

    @property
    def is_ctc(self) -> bool:
        return "_CTC_" in self.model_name

    def load(self) -> None:
        if self._pipeline is None:
            on_fairseq2_thread(self._load)

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        cache = MODEL_ROOT / "omnilingual"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("FAIRSEQ2_CACHE_DIR", str(cache))
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
        import torch

        device = _resolve_device(config.OMNILINGUAL_DEVICE)
        # The pipeline defaults to bfloat16, which is slow on CPU; float32 there
        # unless the operator trades speed for memory (STT_OMNILINGUAL_DTYPE).
        choice = config.OMNILINGUAL_DTYPE
        if choice == "auto":
            choice = "float32" if device == "cpu" else "bfloat16"
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[choice]
        self._pipeline = ASRInferencePipeline(model_card=self.model_name, device=device, dtype=dtype)
        omnilingual_marker(self.model_name).touch()
        self.ready = True

    def _run(self, inputs: list[dict], language: str | None) -> list[str]:
        out: list[str] = []
        size = max(1, config.OMNILINGUAL_BATCH)
        for i in range(0, len(inputs), size):
            batch = inputs[i:i + size]
            kwargs = {"batch_size": len(batch)}
            # CTC models are language-agnostic; LLM models accept an optional hint.
            if language and not self.is_ctc:
                kwargs["lang"] = [language] * len(batch)
            out.extend(str(t) for t in on_fairseq2_thread(self._pipeline.transcribe, batch, **kwargs))
        return out

    def transcribe(self, audio: AudioInput, language, task) -> TranscriptResult:
        if task != "transcribe":
            raise ValueError("The Omnilingual engine only supports task=transcribe.")
        self.load()
        sr = audio.sample_rate
        chunks = split_at_cuts(audio.samples, audio.cuts, sr, max_chunk_sec=config.OMNILINGUAL_MAX_CHUNK_SEC)
        inputs = [{"waveform": audio.samples[s:e], "sample_rate": sr} for s, e in chunks]
        texts = self._run(inputs, language) if inputs else []
        segments = assemble_segments(chunks, texts, sr)
        return TranscriptResult(
            text=" ".join(s.text for s in segments),
            language=language or "",
            duration=audio.duration,
            segments=segments,
            backend=self.name,
            model=self.model_name,
        )
