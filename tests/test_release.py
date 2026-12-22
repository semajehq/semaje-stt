"""Gate tests: release discipline, image definitions, committed fixture, no weights in git."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import semaje_stt
from .conftest import make_wav

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import smoke_check  # noqa: E402


def test_version_has_one_source():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1) == semaje_stt.__version__
    app_src = (ROOT / "semaje_stt" / "app.py").read_text(encoding="utf-8")
    assert "VERSION = __version__" in app_src
    assert not re.search(r'VERSION = "\d', app_src)


def test_changelog_lists_the_code_version_or_unreleased_work():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{semaje_stt.__version__}] - " in changelog
    headings = re.findall(r"^## \[([^\]]+)\]", changelog, re.M)
    assert headings[0] in ("Unreleased", semaje_stt.__version__)


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "Dockerfile.cuda"])
def test_images_run_as_non_root_with_oci_labels_and_healthcheck(dockerfile):
    src = (ROOT / dockerfile).read_text(encoding="utf-8")
    assert re.search(r"^USER semaje$", src, re.M)
    assert 'org.opencontainers.image.source="https://github.com/semajehq/semaje-stt"' in src
    assert "org.opencontainers.image.version" in src
    assert "/health/ready" in src.split("HEALTHCHECK", 1)[1]


def test_ci_builds_smokes_and_publishes_both_variants():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "scripts/smoke_image.sh semaje-stt:ci --expect-omnilingual" in ci
    assert "-f Dockerfile.cuda" in ci and "scripts/smoke_image.sh semaje-stt:ci-cuda" in ci
    assert "platforms: linux/amd64,linux/arm64" in ci
    assert "suffix=-cuda" in ci
    assert 'GITHUB_REF_NAME#v' in ci  # tag must equal __version__


def test_smoke_fixture_is_the_synthesized_tone():
    """The committed WAV is generated (public domain): a 1 s 440 Hz tone, byte-identical
    to tests/conftest.make_wav, so its provenance is checkable."""
    assert (ROOT / "tests" / "fixtures" / "tone-1s.wav").read_bytes() == make_wav(1.0, freq=440.0)


def test_no_model_weights_or_large_binaries_are_tracked():
    # Strip GIT_* so a hook or worktree environment (GIT_DIR, GIT_INDEX_FILE) cannot point
    # git at another repository.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True,
                           env=env).stdout.split()
    weights = [f for f in files if Path(f).suffix in (".bin", ".pt", ".pth", ".safetensors", ".onnx", ".gguf", ".ckpt")]
    big = [f for f in files if (ROOT / f).exists() and (ROOT / f).stat().st_size > 256 * 1024]
    assert weights == [] and big == []


# ── smoke_check helpers (pure parts) ─────────────────────────────
def test_smoke_shape_check_accepts_a_contract_payload():
    body = {"text": "", "language": "en", "duration": 1.0, "segments": [{"start": 0, "end": 1, "text": "x"}],
            "backend": "faster-whisper", "model": "base", "requestId": "r", "engine": "whisper",
            "audio": {"container": "wav", "codec": "pcm_s16le", "sampleRate": 16000, "channels": 1,
                      "duration": 1.0, "hasVideo": False},
            "routing": {"engine": "whisper", "language": "en", "canonical": "eng_Latn", "reason": "r"},
            "timings": {"decodeMs": 1, "transcribeMs": 2}}
    assert smoke_check.shape_errors(body) == []
    assert "engine" in smoke_check.shape_errors({**body, "engine": "x"})
    assert any("duration" in e for e in smoke_check.shape_errors({**body, "duration": True}))


def test_smoke_speech_word_count():
    assert smoke_check.content_words_found("The quick brown fox jumps over the lazy dog.") == 5
    assert smoke_check.content_words_found("the quick brown socks") == 2
    assert smoke_check.content_words_found("") == 0


def test_multipart_body_is_well_formed():
    body, ctype = smoke_check.multipart({"language": "en"}, "a.wav", b"RIFF")
    boundary = ctype.split("boundary=")[1]
    assert body.startswith(f"--{boundary}\r\n".encode()) and body.endswith(f"--{boundary}--\r\n".encode())
    assert b'name="language"\r\n\r\nen\r\n' in body and b'filename="a.wav"' in body


def test_project_is_apache_2_licensed_everywhere():
    """Launch item 2.4 / 8.4: a LICENSE file, and the same SPDX id in pyproject, both
    image definitions and the CI metadata labels (GHCR showed licenses="")."""
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in license_text and "Version 2.0, January 2004" in license_text
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^license = "Apache-2.0"$', pyproject, re.M)
    for dockerfile in ("Dockerfile", "Dockerfile.cuda"):
        src = (ROOT / dockerfile).read_text(encoding="utf-8")
        assert 'org.opencontainers.image.licenses="Apache-2.0"' in src, dockerfile
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert ci.count("org.opencontainers.image.licenses=Apache-2.0") == 2  # CPU and CUDA metadata
    assert "## License" in (ROOT / "README.md").read_text(encoding="utf-8")
