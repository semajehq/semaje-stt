"""Runs speaker diarization in its own process: `python -m semaje_stt.diarize_worker`.

sherpa-onnx holds Python's global lock for the whole analysis, which would freeze the
service (health checks included) for minutes on a long meeting. A process also hands its
memory back when it ends, and a crash in native code cannot take transcription down.

stdin:  {"wav", "segmentation", "embedding", "threshold", "speakers", "threads"}
stdout: {"turns": [[start, end, speaker], ...]}  (last line; native code may print above it)
"""
from __future__ import annotations

import json
import sys
import wave


def run(job: dict) -> list[list]:
    import numpy as np
    import sherpa_onnx as so

    with wave.open(job["wav"], "rb") as wf:
        rate = wf.getframerate()
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    cfg = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=job["segmentation"]),
            num_threads=job["threads"],
        ),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=job["embedding"], num_threads=job["threads"]),
        clustering=so.FastClusteringConfig(num_clusters=job["speakers"] or -1, threshold=job["threshold"]),
    )
    if not cfg.validate():
        raise RuntimeError("speaker model files are missing or damaged")
    engine = so.OfflineSpeakerDiarization(cfg)
    if rate != engine.sample_rate:
        raise RuntimeError(f"expected {engine.sample_rate} Hz audio, got {rate}")
    return [[round(t.start, 3), round(t.end, 3), int(t.speaker)]
            for t in engine.process(samples).sort_by_start_time()]


if __name__ == "__main__":
    turns = run(json.load(sys.stdin))
    print("\n" + json.dumps({"turns": turns}), flush=True)
