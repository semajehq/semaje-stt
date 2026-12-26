"""Local model registry, hardware hints, and persistent cache management.

Every model listed here is open source with its license recorded, so an
operator can see exactly what runs on their hardware and under which terms.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import threading
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from . import config
from .catalog import FASTER_WHISPER_EXTRA, WHISPER_CPP_EXTRA, WHISPER_CPP_REVISION, WHISPER_CPP_SHA256

DEFAULT_MODEL_ROOT = Path(__file__).resolve().parents[1] / "data" / "models"
MODEL_ROOT = Path(os.getenv("STT_MODEL_DIR", os.getenv("WHISPER_MODEL_DIR", os.getenv("HF_HOME", str(DEFAULT_MODEL_ROOT)))))
ACTIVE_FILE = MODEL_ROOT / ".semaje-active.json"

WHISPER_BACKENDS = ("faster-whisper", "whisper.cpp")
ENGINES = (*WHISPER_BACKENDS, "omnilingual", "diarization")

WHISPER_LICENSE = {"spdx": "MIT", "url": "https://github.com/openai/whisper/blob/main/LICENSE"}
OMNILINGUAL_LICENSE = {"spdx": "Apache-2.0", "url": "https://github.com/facebookresearch/omnilingual-asr/blob/main/LICENSE"}

WHISPER_MODELS = [
    {"id": "tiny", "label": "Tiny", "diskMb": 75, "ramMb": 1000, "vramMb": 1000,
     "speed": "fastest", "accuracy": "basic"},
    {"id": "base", "label": "Base", "diskMb": 150, "ramMb": 1500, "vramMb": 1500,
     "speed": "very fast", "accuracy": "good"},
    {"id": "small", "label": "Small", "diskMb": 500, "ramMb": 2500, "vramMb": 2500,
     "speed": "fast", "accuracy": "better"},
    {"id": "medium", "label": "Medium", "diskMb": 1500, "ramMb": 5000, "vramMb": 5000,
     "speed": "balanced", "accuracy": "high"},
    {"id": "large-v3-turbo", "label": "Large v3 Turbo", "diskMb": 1600, "ramMb": 6000, "vramMb": 6000,
     "speed": "fast", "accuracy": "very high"},
    {"id": "large-v3", "label": "Large v3", "diskMb": 3100, "ramMb": 10000, "vramMb": 10000,
     "speed": "slow", "accuracy": "highest"},
]

# Hugging Face repos holding CTranslate2 conversions of each Whisper size.
FASTER_WHISPER_REPOS = {
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}

# Omnilingual ASR model cards. CTC models are fastest and need no language hint;
# LLM models accept an optional language code and are more accurate. The size in
# the name is the speech encoder only: LLM cards add a >1B-parameter decoder.
# diskMb = measured checkpoint size; ramMb = peak while loading in float32 on CPU
# (~1.5-2x the checkpoint); vramMb = bfloat16 on GPU.
OMNILINGUAL_MODELS = [
    {"id": "omniASR_CTC_300M_v2", "label": "Omnilingual CTC 300M", "diskMb": 1304, "ramMb": 2500, "vramMb": 1500,
     "speed": "fast", "accuracy": "good"},
    {"id": "omniASR_CTC_1B_v2", "label": "Omnilingual CTC 1B", "diskMb": 3902, "ramMb": 6000, "vramMb": 3000,
     "speed": "balanced", "accuracy": "better"},
    {"id": "omniASR_LLM_300M_v2", "label": "Omnilingual LLM 300M", "diskMb": 6526, "ramMb": 10000, "vramMb": 5000,
     "speed": "balanced", "accuracy": "better"},
    {"id": "omniASR_LLM_1B_v2", "label": "Omnilingual LLM 1B", "diskMb": 9118, "ramMb": 13000, "vramMb": 7000,
     "speed": "slow", "accuracy": "high"},
    {"id": "omniASR_LLM_3B_v2", "label": "Omnilingual LLM 3B", "diskMb": 17522, "ramMb": 24000, "vramMb": 12000,
     "speed": "slow", "accuracy": "very high"},
    {"id": "omniASR_LLM_7B_v2", "label": "Omnilingual LLM 7B", "diskMb": 31220, "ramMb": 42000, "vramMb": 20000,
     "speed": "slowest", "accuracy": "highest"},
]

# Speaker models (sherpa-onnx, Apache-2.0). Each choice is a voice model that tells people apart,
# paired with one shared model that finds where speech starts, stops and overlaps. Files are pinned
# to a commit and checked against their SHA-256. `threshold`: see config.DIARIZATION_THRESHOLD;
# tuned with evals/eval_diarization.py for CAM++ and ResNet34, the library's default for the rest.
_HF = "https://huggingface.co/csukuangfj"
_VOICE_REPO = f"{_HF}/speaker-embedding-models/resolve/7829dca2f727a909e19d85983779c16db91a8f98"
SEGMENTATION = {
    "file": "pyannote-segmentation-3.0.onnx",
    "url": f"{_HF}/sherpa-onnx-pyannote-segmentation-3-0/resolve/9403a6902bb58e3d5ae8c7e77c3422de279db2e0/model.onnx",
    "sha256": "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
}
_CC_BY = "CC-BY-4.0"
_WESPEAKER = "https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md#model-license"
_3DSPEAKER = "https://github.com/modelscope/3D-Speaker/blob/main/LICENSE"
DIARIZATION_MODELS = [
    {"id": "wespeaker-campplus", "label": "WeSpeaker CAM++", "diskMb": 35, "ramMb": 500, "vramMb": 0,
     "speed": "fastest", "summary": "Good default: fast, and the best in our tests.",
     "file": "wespeaker_en_voxceleb_CAM++_LM.onnx", "threshold": 0.6,
     "sha256": "0be5daa2973ccf935ff75016ac908e78a2b8bba6b0d92a4d51474a6f4e767704", "license": (_CC_BY, _WESPEAKER)},
    {"id": "wespeaker-resnet34", "label": "WeSpeaker ResNet34", "diskMb": 33, "ramMb": 500, "vramMb": 0,
     "speed": "balanced", "summary": "An alternative when CAM++ mixes two people up.",
     "file": "wespeaker_en_voxceleb_resnet34_LM.onnx", "threshold": 0.5,
     "sha256": "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b", "license": (_CC_BY, _WESPEAKER)},
    {"id": "wespeaker-resnet293", "label": "WeSpeaker ResNet293", "diskMb": 120, "ramMb": 900, "vramMb": 0,
     "speed": "slow", "summary": "Largest WeSpeaker voice model offered here.",
     "file": "wespeaker_en_voxceleb_resnet293_LM.onnx", "threshold": 0.5,
     "sha256": "2aabeca5e19cc249b2cffe709953ca7302e7eb6477b9e2ce81ab919be7e9ddcd", "license": (_CC_BY, _WESPEAKER)},
    {"id": "wespeaker-resnet152", "label": "WeSpeaker ResNet152", "diskMb": 85, "ramMb": 800, "vramMb": 0,
     "speed": "slow", "summary": "Between ResNet34 and ResNet221 in size.",
     "file": "wespeaker_en_voxceleb_resnet152_LM.onnx", "threshold": 0.5,
     "sha256": "4ff3f07cad88fb4697ecf3358ab5634f7217e8398b24bd6da43bf48dd3567423", "license": (_CC_BY, _WESPEAKER)},
    {"id": "wespeaker-resnet221", "label": "WeSpeaker ResNet221", "diskMb": 101, "ramMb": 900, "vramMb": 0,
     "speed": "slow", "summary": "A step below ResNet293 in size.",
     "file": "wespeaker_en_voxceleb_resnet221_LM.onnx", "threshold": 0.5,
     "sha256": "e6a9d43b06333420cf01b36c98b0c9b07ed3b07ed401c2eb164c1dd5577b3803", "license": (_CC_BY, _WESPEAKER)},
    {"id": "nemo-titanet-large", "label": "NVIDIA TitaNet Large", "diskMb": 107, "ramMb": 900, "vramMb": 0,
     "speed": "balanced", "summary": "NVIDIA NeMo voice model.",
     "file": "nemo_en_titanet_large.onnx", "threshold": 0.5,
     "sha256": "d51abcf31717ef28162f26acb9d44dd4127c3d44c9b8624f699f3425daca8e77",
     "license": (_CC_BY, "https://huggingface.co/nvidia/speakerverification_en_titanet_large")},
    {"id": "3dspeaker-campplus-zh-en", "label": "3D-Speaker CAM++ (Chinese and English)", "diskMb": 34, "ramMb": 500,
     "vramMb": 0, "speed": "fastest", "summary": "Trained on Chinese and English voices.",
     "file": "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx", "threshold": 0.5,
     "sha256": "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
     "license": ("Apache-2.0", _3DSPEAKER)},
    {"id": "3dspeaker-eres2net-en", "label": "3D-Speaker ERes2Net (English)", "diskMb": 33, "ramMb": 500,
     "vramMb": 0, "speed": "balanced", "summary": "Trained on English recordings.",
     "file": "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx", "threshold": 0.5,
     "sha256": "c4947caf150b8502fdd75bbe4089b971ab1ec42e90ee3ba547faca2cde44d9ee",
     "license": ("Apache-2.0", _3DSPEAKER)},
    {"id": "3dspeaker-eres2netv2-zh", "label": "3D-Speaker ERes2NetV2 (Chinese)", "diskMb": 78, "ramMb": 800,
     "vramMb": 0, "speed": "balanced", "summary": "Trained on Chinese voices.",
     "file": "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx", "threshold": 0.5,
     "sha256": "eda0bf86422a9725a3523d5a1d3d75dedf340664e0ba65cfc1c7b2a78b6cf0b5",
     "license": ("Apache-2.0", _3DSPEAKER)},
]

REGISTRY = {
    "faster-whisper": [*WHISPER_MODELS, *FASTER_WHISPER_EXTRA],
    "whisper.cpp": [*WHISPER_MODELS, *WHISPER_CPP_EXTRA],
    "omnilingual": OMNILINGUAL_MODELS,
    "diarization": DIARIZATION_MODELS,
}

# Kept for callers that only know about Whisper sizes.
MODEL_REGISTRY = WHISPER_MODELS


def _memory_mb() -> int:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 / 1024)
    except (ValueError, OSError, AttributeError):
        return 0


def hardware_info() -> dict:
    cuda_visible = os.getenv("NVIDIA_VISIBLE_DEVICES") not in (None, "", "void")
    device = "cuda" if config.DEVICE == "cuda" or cuda_visible else "cpu"
    ram_mb = _memory_mb()
    if device == "cuda":
        recommended, omni = "large-v3-turbo", "omniASR_LLM_1B_v2"
    elif ram_mb >= 12000:
        recommended, omni = "small", "omniASR_CTC_1B_v2"
    elif ram_mb >= 6000:
        recommended, omni = "base", "omniASR_CTC_300M_v2"
    else:
        recommended, omni = "tiny", "omniASR_CTC_300M_v2"
    return {
        "os": platform.system().lower(),
        "arch": platform.machine(),
        "cpuCount": os.cpu_count() or 1,
        "ramMb": ram_mb,
        "device": device,
        "computeType": config.COMPUTE_TYPE,
        "recommendedModel": recommended,
        "recommendedOmnilingualModel": omni,
        "recommendedDiarizationModel": DIARIZATION_MODELS[0]["id"],
    }


def model_exists(model: str | None, engine: str = "faster-whisper") -> bool:
    return any(item["id"] == model for item in REGISTRY.get(engine, WHISPER_MODELS))


def model_spec(engine: str, model: str) -> dict:
    return next((item for item in REGISTRY.get(engine, ()) if item["id"] == model), {})


def model_language(engine: str, model: str) -> str | None:
    """ISO 639-3 code of the only language this model knows; None for a general model."""
    return model_spec(engine, model).get("language")


def require_known(engine: str, model: str) -> None:
    """Only registry (engine, model) pairs may reach the filesystem. Model ids are a
    fixed allowlist, so a request can never name ".", ".." or any other path."""
    if engine not in ENGINES or not model_exists(model, engine):
        raise ValueError(f"unknown backend or model: {engine}/{model}")


def _default_active() -> dict:
    only = model_language(config.BACKEND, config.MODEL)
    if only:
        raise ValueError(f"STT_WHISPER_MODEL={config.MODEL} only knows one language ({only}). Set a general model such as "
                         "base, then download and use this one from the model list.")
    return {
        "whisper": {"backend": config.BACKEND, "model": config.MODEL},
        "omnilingual": {"model": config.OMNILINGUAL_MODEL},
        "diarization": {"model": config.DIARIZATION_MODEL if model_exists(config.DIARIZATION_MODEL, "diarization") else None},
        "languages": {},  # ISO 639-3 -> {"backend", "model"}: single-language models in use
    }


def active_config() -> dict:
    """{"whisper": {"backend", "model"}, "omnilingual": {"model"}, ...}: persisted choice or env defaults."""
    active = _default_active()
    try:
        stored = json.loads(ACTIVE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return active
    if not isinstance(stored, dict):
        return active
    # v1 file (Whisper-only service) stored {"backend", "model"} at the top level.
    whisper = stored.get("whisper", stored)
    if isinstance(whisper, dict) and whisper.get("backend") in WHISPER_BACKENDS \
            and model_exists(whisper.get("model"), whisper["backend"]) \
            and not model_language(whisper["backend"], whisper["model"]):
        active["whisper"] = {"backend": whisper["backend"], "model": whisper["model"]}
    omni = stored.get("omnilingual")
    if isinstance(omni, dict) and model_exists(omni.get("model"), "omnilingual"):
        active["omnilingual"] = {"model": omni["model"]}
    speakers = stored.get("diarization")
    if isinstance(speakers, dict) and model_exists(speakers.get("model"), "diarization"):
        active["diarization"] = {"model": speakers["model"]}
    languages = stored.get("languages")
    for language, pick in (languages.items() if isinstance(languages, dict) else ()):
        if isinstance(pick, dict) and pick.get("backend") in WHISPER_BACKENDS \
                and model_language(pick["backend"], pick.get("model")) == language:
            active["languages"][language] = {"backend": pick["backend"], "model": pick["model"]}
    return active


def save_active(engine: str, model: str) -> dict:
    if engine not in ENGINES or not model_exists(model, engine):
        raise ValueError("unknown engine or model")
    active = active_config()
    if engine == "omnilingual":
        active["omnilingual"] = {"model": model}
    elif engine == "diarization":
        active["diarization"] = {"model": model}
    elif model_language(engine, model):
        active["languages"][model_language(engine, model)] = {"backend": engine, "model": model}
    else:
        active["whisper"] = {"backend": engine, "model": model}
    return _write_active(active)


def stop_using(engine: str, model: str) -> dict:
    """Hand a single-language model's language back to the general model. Its files stay."""
    require_known(engine, model)
    if not model_language(engine, model):
        raise ValueError("only a single-language model can be switched off; choose another model instead")
    active = active_config()
    active["languages"] = {k: v for k, v in active["languages"].items() if v != {"backend": engine, "model": model}}
    return _write_active(active)


def _write_active(active: dict) -> dict:
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    ACTIVE_FILE.write_text(json.dumps(active), encoding="utf-8")
    return active


def model_path(engine: str, model: str) -> Path:
    if engine == "faster-whisper":
        return MODEL_ROOT / "faster-whisper" / model
    if engine == "omnilingual":
        return MODEL_ROOT / "omnilingual"
    if engine == "diarization":
        return MODEL_ROOT / "diarization" / diarization_spec(model)["file"]
    return MODEL_ROOT / "whisper.cpp" / f"ggml-{model}.bin"


def diarization_spec(model: str) -> dict:
    return next(item for item in DIARIZATION_MODELS if item["id"] == model)


def segmentation_path() -> Path:
    return MODEL_ROOT / "diarization" / SEGMENTATION["file"]


def _has_module(name: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def pyannote_available() -> bool:
    return _has_module("pyannote.audio") if _has_module("pyannote") else False


def diarization_unavailable_reason() -> str | None:
    return None if _has_module("sherpa_onnx") else "sherpa-onnx is not installed (pip install -r requirements.txt)"


def active_diarization() -> str | None:
    """The speaker model in use: selected, on disk, and runnable here."""
    model = active_config()["diarization"]["model"]
    if model and is_installed("diarization", model) and not diarization_unavailable_reason():
        return model
    return None


def omnilingual_marker(model: str) -> Path:
    return MODEL_ROOT / "omnilingual" / f".{model}.ready"


def is_installed(engine: str, model: str) -> bool:
    if engine == "omnilingual":
        return omnilingual_marker(model).exists()
    path = model_path(engine, model)
    if engine == "diarization":
        return path.exists() and segmentation_path().exists()
    return (path / "config.json").exists() if engine == "faster-whisper" else path.exists()


def cache_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        try:
            total += item.stat().st_size if item.is_file() else 0
        except FileNotFoundError:
            pass  # a download just moved it into place
    return total


def omnilingual_unavailable_reason() -> str | None:
    """Why the Omnilingual engine is not installed here, in operator terms; None if it is."""
    if not config.OMNILINGUAL_ENABLED:
        return "disabled by STT_OMNILINGUAL_ENABLED=false"
    if omnilingual_available():
        return None
    if platform.system() == "Linux" and platform.machine().lower() in ("aarch64", "arm64"):
        return ("not available on Linux arm64: fairseq2 (Omnilingual's runtime) ships no Linux arm64 "
                "wheels, so this image is Whisper-only. Run the linux/amd64 image (or the CUDA image), "
                "or run natively on macOS.")
    return "omnilingual-asr is not installed (pip install -r requirements-omnilingual.txt)"


def whisper_cpp_available() -> bool:
    return os.path.exists(config.WHISPER_CPP_BIN)


def omnilingual_available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("omnilingual_asr") is not None
    except (ImportError, ValueError):
        return False


_PRIVATE = ("repo", "revision", "sha256", "files", "whisperLanguage", "options")


def list_models() -> list[dict]:
    from semaje_languages import registry
    rows = []
    active = active_config()
    for backend in WHISPER_BACKENDS:
        for item in REGISTRY[backend]:
            pick, language = {"backend": backend, "model": item["id"]}, item.get("language")
            rows.append({
                **{k: v for k, v in item.items() if k not in _PRIVATE},
                "backend": backend,
                "engine": backend,
                "family": "whisper",
                "languages": 1 if language else 99,
                "language": language,
                "languageName": registry().resolve(language).name if language else None,
                "license": item.get("license", WHISPER_LICENSE),
                "installed": is_installed(backend, item["id"]),
                "cachedBytes": cache_size(model_path(backend, item["id"])),
                "active": active["languages"].get(language) == pick if language else active["whisper"] == pick,
                "available": backend != "whisper.cpp" or whisper_cpp_available(),
            })
    omni_ok = omnilingual_available()
    for item in OMNILINGUAL_MODELS:
        rows.append({
            **item,
            "backend": "omnilingual",
            "engine": "omnilingual",
            "family": "omnilingual",
            "languages": 1600,
            "license": OMNILINGUAL_LICENSE,
            "installed": is_installed("omnilingual", item["id"]),
            "cachedBytes": 0,
            "active": active["omnilingual"]["model"] == item["id"],
            "available": omni_ok,
        })
    speakers_ok = diarization_unavailable_reason() is None
    for item in DIARIZATION_MODELS:
        spdx, url = item["license"]
        rows.append({
            **{k: v for k, v in item.items() if k not in ("file", "sha256", "threshold")},
            "backend": "diarization",
            "engine": "diarization",
            "family": "diarization",
            "license": {"spdx": spdx, "url": url},
            "installed": is_installed("diarization", item["id"]),
            "cachedBytes": cache_size(model_path("diarization", item["id"])),
            "active": active_diarization() == item["id"],
            "available": speakers_ok,
        })
    for row in rows:
        row["download"] = download_state(row["backend"], row["id"])
    return rows


# One download at a time per engine, so two requests never write the same file.
_fetch_locks = {engine: threading.Lock() for engine in ENGINES}


def _offline() -> bool:
    return os.getenv("HF_HUB_OFFLINE", "").strip().upper() in ("1", "ON", "YES", "TRUE")


def _fetch(url: str, target: Path, sha256: str | None) -> None:
    """Download to a temporary name and move into place only when the checksum matches.
    None: a small text file, fixed by the commit in its URL."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    try:
        with urlopen(url, timeout=60) as response, open(part, "wb") as out:  # noqa: S310 - fixed https URLs above
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                out.write(chunk)
        if sha256 and digest.hexdigest() != sha256:
            raise ValueError(f"{target.name}: the downloaded file does not match its published checksum")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def download_model(engine: str, model: str) -> dict:
    require_known(engine, model)
    target = model_path(engine, model)
    spec = model_spec(engine, model)
    if engine != "omnilingual" and _offline() and not is_installed(engine, model):
        raise ValueError("Downloads are switched off on this server (HF_HUB_OFFLINE is set). "
                         "Unset it for the speech service and restart it to download models.")
    target.parent.mkdir(parents=True, exist_ok=True)
    if engine == "faster-whisper" and spec.get("repo"):
        base = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}"
        with _fetch_locks[engine]:
            _fetch(f"{base}/model.bin", target / "model.bin", spec["sha256"])
            for name in spec["files"]:
                _fetch(f"{base}/{name}", target / name, None)
            _fetch(f"{base}/config.json", target / "config.json", None)  # last: it marks the model as installed
    elif engine == "faster-whisper":
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=FASTER_WHISPER_REPOS.get(model, f"Systran/faster-whisper-{model}"),
            local_dir=str(target),
        )
    elif engine == "whisper.cpp":
        with _fetch_locks[engine]:
            _fetch(f"https://huggingface.co/ggerganov/whisper.cpp/resolve/{WHISPER_CPP_REVISION}/ggml-{model}.bin",
                   target, WHISPER_CPP_SHA256[model])
    elif engine == "omnilingual":
        # fairseq2 resolves + caches checkpoints on first load; loading is the download.
        from .engines.omnilingual_engine import OmnilingualEngine
        OmnilingualEngine(model).load()
    elif engine == "diarization":
        with _fetch_locks[engine]:
            _fetch(SEGMENTATION["url"], segmentation_path(), SEGMENTATION["sha256"])
            _fetch(f"{_VOICE_REPO}/{quote(spec['file'])}", target, spec["sha256"])
            if not active_diarization():
                save_active(engine, model)  # the first one downloaded is the one to use
    else:
        raise ValueError(f"unknown engine: {engine}")
    return {"backend": engine, "model": model, "cachedBytes": cache_size(target)}


# (engine, model) -> {"state": "downloading" | "failed", "error"}; a finished download is just installed.
_downloads: dict[tuple[str, str], dict] = {}
_downloads_lock = threading.Lock()


def start_download(engine: str, model: str) -> None:
    """Download in the background: gigabytes take longer than an HTTP request may last.
    Asking again while it runs changes nothing. Progress and failures show in list_models()."""
    require_known(engine, model)
    key = (engine, model)
    with _downloads_lock:
        if _downloads.get(key, {}).get("state") == "downloading":
            return
        _downloads[key] = {"state": "downloading", "error": None}

    def run() -> None:
        try:
            download_model(engine, model)
        except Exception as exc:  # noqa: BLE001 - shown on the model's row
            _downloads[key] = {"state": "failed", "error": str(exc) or type(exc).__name__}
        else:
            _downloads.pop(key, None)

    threading.Thread(target=run, daemon=True, name=f"download-{model}").start()


def download_state(engine: str, model: str) -> dict | None:
    """{"state", "error", "doneBytes", "totalBytes"}; bytes are null when the engine hides them. Total is approximate."""
    state = _downloads.get((engine, model))
    if not state:
        return None
    if engine == "omnilingual":
        return {**state, "doneBytes": None, "totalBytes": None}
    target = model_path(engine, model)
    return {**state, "doneBytes": cache_size(target) + cache_size(target.with_name(target.name + ".part")),
            "totalBytes": model_spec(engine, model)["diskMb"] * 1_000_000}


def delete_model(engine: str, model: str) -> None:
    require_known(engine, model)
    if _downloads.get((engine, model), {}).get("state") == "downloading":
        raise ValueError("this model is still downloading")
    _downloads.pop((engine, model), None)
    active = active_config()
    if engine == "omnilingual":
        if active["omnilingual"]["model"] == model:
            raise ValueError("activate another model before deleting this one")
        omnilingual_marker(model).unlink(missing_ok=True)
        return
    if engine == "diarization":
        # Speaker labels are optional, so the model in use can go too; another downloaded one takes over.
        model_path(engine, model).unlink(missing_ok=True)
        if active["diarization"]["model"] == model:
            other = next((m["id"] for m in DIARIZATION_MODELS if is_installed(engine, m["id"])), None)
            if other:
                save_active(engine, other)
            else:
                segmentation_path().unlink(missing_ok=True)
        return
    if active["whisper"] == {"backend": engine, "model": model}:
        raise ValueError("activate another model before deleting this one")
    if model_language(engine, model):
        stop_using(engine, model)
    target = model_path(engine, model)
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        target.unlink()
