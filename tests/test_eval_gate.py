"""Gate tests: the FLEURS eval's baseline gate (fail on >10% relative CER regression).

The eval itself is periodic (real models, network); its pass/fail logic is pure and
tested here so a broken gate cannot silently pass a regression.
"""
import json

import pytest

from semaje_stt.evals import eval_fleurs
from semaje_stt.evals.eval_fleurs import compare_to_baseline, latest_baseline

OMNI = ["omnilingual:omniASR_CTC_300M_v2"]
WHISPER = ["whisper:base"]


def _row(cfg="sw_ke", engine="auto", cer=0.0487, clips=5, served=OMNI):
    return {"fleurs": cfg, "engine": engine, "cer": cer, "clips": clips, "served_by": served}


BASE = [_row(), _row("am_et", cer=0.1158), _row("sw_ke", "whisper", 0.2431, served=WHISPER)]


def test_quality_bar_is_pinned_in_the_baseline():
    """The launch quality bar (README): Swahili 4.9% vs 24.3%, Amharic 11.6% vs 148% CER."""
    rows = {(r["fleurs"], r["engine"]): r for r in json.loads(latest_baseline().read_text())["results"]}
    assert rows[("sw_ke", "auto")]["cer"] == 0.0487 and rows[("sw_ke", "whisper")]["cer"] == 0.2431
    assert rows[("am_et", "auto")]["cer"] == 0.1158 and rows[("am_et", "whisper")]["cer"] == 1.4815
    assert rows[("sw_ke", "auto")]["served_by"] == OMNI


def test_absolute_thresholds_never_sit_below_the_baseline():
    thresholds = json.loads((eval_fleurs.HERE / "fleurs_thresholds.json").read_text())
    rows = {(r["fleurs"], r["engine"]): r for r in json.loads(latest_baseline().read_text())["results"]}
    for cfg, limits in thresholds.items():
        if cfg.startswith("_"):
            continue
        for engine, limit in limits.items():
            if (cfg, engine) in rows:
                assert limit >= rows[(cfg, engine)]["cer"], (cfg, engine)


@pytest.mark.parametrize("cer,status", [
    (0.0487, "pass"), (0.0400, "pass"),
    (round(0.0487 * 1.10, 6), "pass"),   # exactly +10% is allowed
    (0.0487 * 1.11, "fail"),             # +11% fails
    (0.2431, "fail"),                    # Whisper-level Swahili through `auto` = routing regression
])
def test_relative_gate(cer, status):
    [check] = compare_to_baseline([_row(cer=cer)], BASE, 0.10)
    assert check["status"] == status
    assert check["baseline_cer"] == 0.0487


def test_amharic_regression_is_caught():
    [check] = compare_to_baseline([_row("am_et", cer=0.13)], BASE, 0.10)  # +12%
    assert check["status"] == "fail" and check["rel_change"] > 0.10


@pytest.mark.parametrize("row,reason", [
    (_row(clips=10), "clips"),
    (_row(served=["omnilingual:omniASR_LLM_1B_v2"]), "served by"),
    (_row("yo_ng"), "no baseline"),
])
def test_non_comparable_rows_are_skipped_not_passed(row, reason):
    [check] = compare_to_baseline([row], BASE, 0.10)
    assert check["status"] == "skip" and reason in check["reason"]


def _fake_run(monkeypatch, tmp_path, texts: dict, extra=()):
    refs = {"sw_ke": "habari ya asubuhi rafiki yangu", "am_et": "ሰላም እንዴት ነህ ዛሬ"}
    monkeypatch.setattr(eval_fleurs, "fetch_clips", lambda cfg, n: [(tmp_path / f"{cfg}-{i}.wav", refs[cfg])
                                                                      for i in range(n)])

    def transcribe(url, path, language, engine, token):
        cfg = path.name.split("-")[0]
        return {"text": texts[cfg], "duration": 5.0, "engine": "omnilingual", "model": "omniASR_CTC_300M_v2"}

    monkeypatch.setattr(eval_fleurs, "transcribe", transcribe)
    baseline = tmp_path / "base.json"
    baseline.write_text(json.dumps({"results": [
        _row("sw_ke", cer=0.04, served=["omnilingual:omniASR_CTC_300M_v2"]),
        _row("am_et", cer=0.10, served=["omnilingual:omniASR_CTC_300M_v2"]),
    ]}))
    report = tmp_path / "report.json"
    code = eval_fleurs.main(["--langs", "sw_ke,am_et", "--n", "5", "--baseline", str(baseline),
                             "--report", str(report), *extra])
    return code, json.loads(report.read_text())


def test_eval_passes_when_cer_holds(monkeypatch, tmp_path):
    code, report = _fake_run(monkeypatch, tmp_path, {"sw_ke": "habari ya asubuhi rafiki yangu",
                                                      "am_et": "ሰላም እንዴት ነህ ዛሬ"})
    assert code == 0 and report["passed"] is True
    assert report["baseline"]["compared"] == 2


def test_eval_fails_on_relative_regression_within_absolute_threshold(monkeypatch, tmp_path):
    # Swahili CER ~0.08: inside the absolute 0.08 threshold region, but double the 0.04 baseline.
    code, report = _fake_run(monkeypatch, tmp_path, {"sw_ke": "habari ya asubuhi rafiki yan",
                                                      "am_et": "ሰላም እንዴት ነህ ዛሬ"})
    assert code == 1 and report["passed"] is False
    failed = [c for c in report["baseline"]["checks"] if c["status"] == "fail"]
    assert [c["fleurs"] for c in failed] == ["sw_ke"]


def test_require_baseline_fails_on_uncomparable_rows(monkeypatch, tmp_path):
    ok = {"sw_ke": "habari ya asubuhi rafiki yangu", "am_et": "ሰላም እንዴት ነህ ዛሬ"}
    code, _ = _fake_run(monkeypatch, tmp_path, ok, extra=("--n", "4"))
    assert code == 0  # different N: skipped, absolute thresholds only
    code, report = _fake_run(monkeypatch, tmp_path, ok, extra=("--n", "4", "--require-baseline"))
    assert code == 1 and report["baseline"]["compared"] == 0
