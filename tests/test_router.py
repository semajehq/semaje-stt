"""Gate tests: engine routing decisions. Pure, deterministic."""
import pytest

from semaje_languages import UnknownLanguage, registry
from semaje_stt.router import DEFAULT_WHISPER_STRONG, route, whisper_strong

BOTH = {"whisper", "omnilingual"}
R = registry()


def lang(code):
    return R.resolve(code)


def test_strong_whisper_language_goes_to_whisper():
    d = route(lang("fr"), "auto", BOTH)
    assert (d.engine, d.language, d.canonical) == ("whisper", "fr", "fra_Latn")


@pytest.mark.parametrize("code,expected_engine_code", [
    ("sw", "swh_Latn"),     # Whisper "supports" Swahili, but poorly → Omnilingual
    ("yo", "yor_Latn"),
    ("am", "amh_Ethi"),
    ("kik", "kik_Latn"),    # Kikuyu: Whisper never saw it
    ("luo", "luo_Latn"),
    ("ig", "ibo_Latn"),
])
def test_low_resource_languages_go_to_omnilingual(code, expected_engine_code):
    d = route(lang(code), "auto", BOTH)
    assert d.engine == "omnilingual"
    assert d.language == expected_engine_code


def test_whisper_only_language_stays_on_whisper_in_auto():
    d = route(lang("nn"), "auto", BOTH)  # Nynorsk: not in Omnilingual
    assert (d.engine, d.language) == ("whisper", "nn")


def test_policy_whisper_forces_whisper_for_whisper_languages():
    d = route(lang("sw"), "whisper", BOTH)
    assert (d.engine, d.language) == ("whisper", "sw")


def test_policy_whisper_still_routes_non_whisper_language_to_omnilingual():
    d = route(lang("kik"), "whisper", BOTH)
    assert d.engine == "omnilingual"


def test_policy_omnilingual_forces_omnilingual():
    d = route(lang("fr"), "omnilingual", BOTH)
    assert (d.engine, d.language) == ("omnilingual", "fra_Latn")


def test_policy_omnilingual_falls_back_for_languages_it_lacks():
    d = route(lang("nn"), "omnilingual", BOTH)
    assert (d.engine, d.language) == ("whisper", "nn")


def test_missing_omnilingual_engine_degrades_to_whisper():
    d = route(lang("sw"), "auto", {"whisper"})
    assert (d.engine, d.language) == ("whisper", "sw")
    assert "not installed" in d.reason


def test_missing_omnilingual_engine_rejects_non_whisper_language():
    with pytest.raises(UnknownLanguage, match="Omnilingual"):
        route(lang("kik"), "auto", {"whisper"})


def test_missing_whisper_engine_uses_omnilingual():
    d = route(lang("en"), "auto", {"omnilingual"})
    assert (d.engine, d.language) == ("omnilingual", "eng_Latn")


def test_translate_always_runs_on_whisper():
    d = route(lang("sw"), "auto", BOTH, task="translate")
    assert (d.engine, d.language) == ("whisper", "sw")


def test_translate_rejects_non_whisper_language():
    with pytest.raises(UnknownLanguage, match="Translation"):
        route(lang("kik"), "auto", BOTH, task="translate")


def test_translate_without_whisper_engine_is_an_error():
    with pytest.raises(RuntimeError):
        route(None, "auto", {"omnilingual"}, task="translate")


def test_auto_detect_confident_strong_language_uses_whisper():
    d = route(None, "auto", BOTH, detected=("de", 0.97))
    assert (d.engine, d.canonical) == ("whisper", "deu_Latn")


def test_auto_detect_low_confidence_goes_to_omnilingual():
    d = route(None, "auto", BOTH, detected=("en", 0.31))
    assert d.engine == "omnilingual"


def test_auto_detect_weak_whisper_language_goes_to_omnilingual_with_hint():
    d = route(None, "auto", BOTH, detected=("sw", 0.9))
    assert (d.engine, d.language) == ("omnilingual", "swh_Latn")


def test_no_language_no_detection_lets_whisper_auto_detect():
    d = route(None, "auto", BOTH)
    assert (d.engine, d.language) == ("whisper", None)


def test_no_engines_is_an_error():
    with pytest.raises(RuntimeError):
        route(lang("en"), "auto", set())


def test_strong_set_override(monkeypatch):
    monkeypatch.setenv("STT_WHISPER_STRONG", "sw, en")
    strong = whisper_strong()
    assert strong == frozenset({"sw", "en"})
    assert route(lang("sw"), "auto", BOTH, strong=strong).engine == "whisper"
    assert route(lang("fr"), "auto", BOTH, strong=strong).engine == "omnilingual"


def test_every_strong_language_is_a_real_whisper_code():
    whisper_codes = {l.whisper for l in R.languages if l.whisper}
    assert DEFAULT_WHISPER_STRONG <= whisper_codes


# ── MMS-1b-all opt-in swap (non-commercial, measured-better languages only) ──
from semaje_stt.router import prefer_mms

MMS_LANGS = frozenset({"kik", "luo"})


def test_mms_used_for_measured_languages_when_allowed():
    d = route(lang("kik"), "auto", BOTH)
    assert prefer_mms(d, lang("kik"), allowed=True, mms_languages=MMS_LANGS, mms_available=True)


def test_mms_never_used_without_noncommercial_opt_in():
    d = route(lang("kik"), "auto", BOTH)
    assert not prefer_mms(d, lang("kik"), allowed=False, mms_languages=MMS_LANGS, mms_available=True)


def test_mms_not_used_for_unmeasured_languages_or_whisper_routes():
    assert not prefer_mms(route(lang("yo"), "auto", BOTH), lang("yo"), True, MMS_LANGS, True)
    assert not prefer_mms(route(lang("fr"), "auto", BOTH), lang("fr"), True, MMS_LANGS, True)


def test_mms_not_used_when_runtime_missing_or_no_language():
    d = route(lang("luo"), "auto", BOTH)
    assert not prefer_mms(d, lang("luo"), True, MMS_LANGS, mms_available=False)
    assert not prefer_mms(route(None, "auto", BOTH), None, True, MMS_LANGS, True)


# Entries that come only from the MMS-TTS voice list (no Whisper code, not in Omnilingual's list).
TTS_ONLY = ["ara_Arab", "sqi_Latn", "azj_Latn", "zlm_Latn", "kxv_Latn", "unr_Beng"]


@pytest.mark.parametrize("code", TTS_ONLY)
@pytest.mark.parametrize("policy", ["auto", "whisper", "omnilingual"])
def test_language_without_any_recognition_engine_is_refused(code, policy):
    """Regression: auto used to send these to Whisper with no language ("only covered by Whisper"),
    and policy=whisper sent them to language-agnostic Omnilingual CTC."""
    language = lang(code)
    assert not language.whisper and not language.omnilingual, f"{code} gained an engine: update TTS_ONLY"
    with pytest.raises(UnknownLanguage, match="no speech recognition engine"):
        route(language, policy, BOTH)


def test_every_registry_language_routes_to_an_engine_that_lists_it_or_is_refused():
    """The coverage claim, checked for every entry: a route is only ever to an engine whose own
    language list contains the language. (Routing, not accuracy.)"""
    routed = refused = 0
    for language in R.languages:
        try:
            d = route(language, "auto", BOTH)
        except UnknownLanguage:
            assert not language.whisper and not language.omnilingual
            refused += 1
            continue
        if d.engine == "whisper":
            assert language.whisper and d.language == language.whisper
        else:
            assert language.omnilingual and d.language == language.code
        routed += 1
    assert routed > 1600 and refused < 50
