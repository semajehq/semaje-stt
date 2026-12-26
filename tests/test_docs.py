"""Gate tests: operator docs cannot drift from the code or the platform compose file."""
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
DOCS = {p.name: p.read_text(encoding="utf-8") for p in
        [ROOT / "README.md", ROOT / "contract.md", ROOT / "CHANGELOG.md", ROOT / "docs" / "launch-readiness.md"]}

# Env the platform's docker-compose.yml (semajehq/semaje) sets on the stt service.
COMPOSE_STT_ENV = [
    "STT_ROUTING", "STT_WHISPER_BACKEND", "STT_WHISPER_MODEL", "STT_OMNILINGUAL_MODEL", "STT_DIARIZATION_MODEL", "STT_DEVICE",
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


# The platform compose file, when the semajehq/semaje checkout sits next to this repo
# (the documented layout) or SEMAJE_COMPOSE points at it. CI has only this repo, so
# there the hard-coded COMPOSE_STT_ENV above is the contract.
COMPOSE_FILE = Path(os.getenv("SEMAJE_COMPOSE", str(ROOT.parent / "semaje" / "docker-compose.yml")))


def compose_service_block(text: str, service: str) -> str:
    """The indented block of one top-level compose service. Pure; no YAML dependency."""
    match = re.search(rf"^  {re.escape(service)}:\n((?:(?:    .*)?\n)*)", text, re.M)
    assert match, f"service {service!r} not in compose file"
    return match.group(1)


def compose_env_names(block: str) -> set[str]:
    """Keys of the service's `environment:` mapping. Pure."""
    env = re.search(r"^    environment:\n((?:      .*\n)*)", block, re.M)
    return set(re.findall(r"^      ([A-Z][A-Z0-9_]*):", env.group(1), re.M)) if env else set()


SAMPLE_COMPOSE = """services:
  stt:
    image: ghcr.io/semajehq/semaje-stt:2.0.0
    environment:
      STT_ROUTING: ${STT_ROUTING:-auto}
      STT_API_TOKEN: ${STT_API_TOKEN:-}

    healthcheck:
      test: ["CMD", "curl", "http://127.0.0.1:8011/health/ready"]
  tts:
    environment:
      TTS_X: "1"
"""


def test_compose_parser():
    block = compose_service_block(SAMPLE_COMPOSE, "stt")
    assert compose_env_names(block) == {"STT_ROUTING", "STT_API_TOKEN"}
    assert "/health/ready" in block and "TTS_X" not in block


@pytest.mark.skipif(not COMPOSE_FILE.exists(), reason="platform compose file not checked out next to this repo")
def test_platform_compose_matches_what_this_service_reads():
    """Launch item 7.3: the real compose file sets exactly COMPOSE_STT_ENV on stt, every
    one is read by the service, and its healthcheck uses the public readiness probe."""
    block = compose_service_block(COMPOSE_FILE.read_text(encoding="utf-8"), "stt")
    names = compose_env_names(block)
    assert names == set(COMPOSE_STT_ENV), f"compose drifted: update COMPOSE_STT_ENV ({sorted(names ^ set(COMPOSE_STT_ENV))})"
    assert names <= env_names_read_by_service()
    assert "/health/ready" in block


def registry_coverage() -> dict[str, int]:
    """Listed / routed-per-engine / refused counts under the default `auto` policy with
    both engines installed, computed from the pinned registry. Deterministic."""
    from semaje_languages import UnknownLanguage, registry
    from semaje_stt.router import route

    counts = {"listed": 0, "whisper": 0, "omnilingual": 0, "refused": 0}
    for language in registry().languages:
        counts["listed"] += 1
        try:
            counts[route(language, "auto", {"whisper", "omnilingual"}).engine] += 1
        except UnknownLanguage:
            counts["refused"] += 1
    return counts


def test_coverage_numbers_in_docs_match_the_registry():
    """Docs state counted coverage, not a catalog claim. When semaje-languages changes,
    this fails until README.md and contract.md are updated."""
    c = registry_coverage()
    routed = c["whisper"] + c["omnilingual"]
    for name in ("README.md", "contract.md"):
        text = " ".join(DOCS[name].replace("**", "").split())
        assert f"{c['listed']:,} languages" in text, name
        assert f"{routed:,} are routed to an installed engine by default" in text, name
        assert f"{c['omnilingual']:,} Omnilingual" in text or f"{c['omnilingual']:,} to Omnilingual" in text, name
        assert f"{c['whisper']} Whisper" in text or f"{c['whisper']} to Whisper" in text, name
    assert f"other {c['refused']} get a clear 400" in " ".join(README.replace("**", "").split())


@pytest.mark.parametrize("name", ["README.md", "contract.md"])
def test_docs_make_no_unqualified_catalog_size_claim(name):
    """"1,600+ languages" is Meta's claim for the model; the service may only repeat it
    attributed to Meta, never as its own coverage."""
    for line in DOCS[name].splitlines():
        if "1,600+" in line or "1600+" in line:
            assert "Meta lists" in line, f"{name}: {line.strip()}"


def readiness_rows(text: str) -> list[list[str]]:
    """Table rows of docs/launch-readiness.md as [num, item, status, evidence, fix]. Pure."""
    rows = []
    for line in text.splitlines():
        if line.startswith("| ") and line[2:3].isdigit():
            rows.append([c.strip() for c in line.strip().strip("|").split(" | ")])
    return rows


def test_every_open_launch_item_names_its_blocker():
    """No launch-readiness row may be left open silently: a status still GAP must say why
    in the Fix column; a DONE row must cite a test or the CI job that proves it."""
    rows = readiness_rows(DOCS["launch-readiness.md"])
    assert len(rows) >= 50
    for num, _item, status, _evidence, fix in rows:
        current = status.split(" (was")[0]
        if current.startswith("GAP"):
            assert fix and ("Blocked" in fix or "blocked" in fix or "see " in fix), f"{num}: GAP without a blocker"
        if current.startswith("DONE"):
            assert "test_" in fix or "see " in fix, f"{num}: DONE without a test"


def test_tests_cited_in_launch_readiness_exist():
    """A cited test name that was renamed or deleted would make the evidence a lie."""
    defined = set()
    for path in (ROOT / "tests").glob("test_*.py"):
        defined |= set(re.findall(r"^def (test_\w+)", path.read_text(encoding="utf-8"), re.M))
    cited = set()
    for row in readiness_rows(DOCS["launch-readiness.md"]):
        cited |= set(re.findall(r"(test_\w+)", row[4]))
    cited -= {p.stem for p in (ROOT / "tests").glob("test_*.py")}  # file names, e.g. test_contract
    missing = sorted(cited - defined)
    assert cited and missing == [], f"launch-readiness.md cites tests that do not exist: {missing}"
