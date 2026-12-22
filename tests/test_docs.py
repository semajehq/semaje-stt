"""Gate tests: operator docs cannot drift from the code or the platform compose file."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
DOCS = {p.name: p.read_text(encoding="utf-8") for p in
        [ROOT / "README.md", ROOT / "contract.md", ROOT / "CHANGELOG.md", ROOT / "docs" / "launch-readiness.md"]}

# Env the platform's docker-compose.yml (semajehq/semaje) sets on the stt service.
COMPOSE_STT_ENV = [
    "STT_ROUTING", "STT_WHISPER_BACKEND", "STT_WHISPER_MODEL", "STT_OMNILINGUAL_MODEL", "STT_DEVICE",
    "STT_COMPUTE_TYPE", "STT_MAX_CONCURRENCY", "STT_API_TOKEN", "STT_ALLOW_NONCOMMERCIAL", "STT_MMS_LANGUAGES",
    "EVAL_REPORT_PATH",
]


def env_names_read_by_service() -> set[str]:
    names = set()
    for path in (ROOT / "semaje_stt").rglob("*.py"):
        src = path.read_text(encoding="utf-8")
        # config helpers: _env("NAME", default, *legacy) / _int(...) / _bool(...)
        for call in re.findall(r'_(?:env|int|bool)\(([^)]*)\)', src):
            names |= {n for n in re.findall(r'"([A-Z][A-Z0-9_]+)"', call)}
        names |= set(re.findall(r'(?:os\.getenv|os\.environ\.get|setdefault)\(\s*"([A-Z][A-Z0-9_]+)"', src))
    return names - {"FAIRSEQ2_CACHE_DIR"}  # set by the service for fairseq2, not an operator knob


def test_every_env_var_the_service_reads_is_documented():
    names = env_names_read_by_service()
    assert {"STT_API_TOKEN", "STT_MAX_CONCURRENCY", "STT_TRANSCRIBE_TIMEOUT_SEC", "STT_MODEL_DIR"} <= names
    missing = sorted(n for n in names if f"`{n}`" not in README)
    assert missing == [], f"add to the README env table: {missing}"


@pytest.mark.parametrize("name", COMPOSE_STT_ENV)
def test_every_compose_env_var_is_honoured(name):
    assert name in env_names_read_by_service(), f"compose sets {name} but the service never reads it"


@pytest.mark.parametrize("name,text", DOCS.items())
def test_docs_have_no_em_dashes(name, text):
    assert "—" not in text, name


def test_readme_documents_operator_topics():
    for heading in ("### Hardware sizing", "### Environment variables", "### Model choices",
                    "### Troubleshooting", "### Evals (quality gate)", "### Images"):
        assert heading in README
    assert "arm64" in README and "Whisper-only" in README
    assert "STT_ALLOW_NONCOMMERCIAL" in README and "CC-BY-NC-4.0" in README
