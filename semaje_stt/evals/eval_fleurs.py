"""Periodic eval: real-speech accuracy per language on Google FLEURS (CC-BY-4.0).

Streams the first N test clips per language straight out of FLEURS' tar.gz
(no full download), sends them to the RUNNING STT service as a black box, and
scores WER and CER against FLEURS' normalized transcriptions. Three gates, any
failure exits 1:

1. absolute: CER per language/engine <= fleurs_thresholds.json;
2. baseline: CER <= dated baseline CER * (1 + --max-rel-regression), default 10%,
   wherever the run is comparable (same language, engine policy, clip count and
   serving engine:model). Non-comparable rows (other models, other N) print SKIP
   and are held to the absolute thresholds only;
3. routing: where both ran, `auto` must not lose to forced Whisper.

    make eval-fleurs                                                               # default set
    ... -m semaje_stt.evals.eval_fleurs --langs sw_ke,yo_ng --n 10 --engines auto,whisper
    ... -m semaje_stt.evals.eval_fleurs --engines auto,whisper --max-rel-regression 0.10
    STT_URL=http://gpu-box:8011 ... -m semaje_stt.evals.eval_fleurs

Writes data/observability/stt-fleurs-eval.json (published by the Signal Room).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import tarfile
import time
import unicodedata
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = Path(os.getenv("FLEURS_CACHE", str(Path.home() / ".cache" / "semaje" / "fleurs")))
BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{cfg}"

# FLEURS config → language we send to semaje. A mix of Whisper-strong and
# low-resource languages so both routing paths are always exercised.
FLEURS = {
    "en_us": "en", "fr_fr": "fr", "sw_ke": "sw", "yo_ng": "yo", "am_et": "am", "ha_ng": "ha",
    "lg_ug": "lg", "luo_ke": "luo", "zu_za": "zu", "xh_za": "xh", "wo_sn": "wo", "ig_ng": "ig",
    "so_so": "so", "ny_mw": "ny", "sn_zw": "sn", "om_et": "om", "kam_ke": "kam", "ln_cd": "ln",
}
DEFAULT_LANGS = ["en_us", "sw_ke", "yo_ng", "am_et", "luo_ke", "lg_ug"]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref).split(), normalize(hyp).split()
    return edit_distance(r, h) / max(1, len(r))


def cer(ref: str, hyp: str) -> float:
    r, h = list(normalize(ref).replace(" ", "")), list(normalize(hyp).replace(" ", ""))
    return edit_distance(r, h) / max(1, len(r))


def latest_baseline() -> Path:
    """Newest dated baseline (fleurs-baseline-YYYY-MM-DD.json) next to this file."""
    found = sorted(HERE.glob("fleurs-baseline-*.json"))
    if not found:
        raise FileNotFoundError("no fleurs-baseline-*.json next to eval_fleurs.py")
    return found[-1]


def compare_to_baseline(rows: list[dict], baseline: list[dict], max_rel: float) -> list[dict]:
    """Relative CER gate. Pure.

    A row is comparable when the baseline has the same FLEURS config and engine
    policy, the same clip count, and was served by the same engine:model set
    (FLEURS clips are taken in a fixed order, so equal N means equal clips).
    Fails when cer > baseline_cer * (1 + max_rel)."""
    index = {(b["fleurs"], b["engine"]): b for b in baseline}
    out = []
    for row in rows:
        base = index.get((row["fleurs"], row["engine"]))
        check = {"fleurs": row["fleurs"], "engine": row["engine"], "cer": row["cer"],
                 "baseline_cer": base["cer"] if base else None, "max_rel": max_rel}
        if base is None:
            check.update(status="skip", reason="no baseline row")
        elif base.get("clips") != row.get("clips"):
            check.update(status="skip", reason=f"clips {row.get('clips')} != baseline {base.get('clips')}")
        elif sorted(base.get("served_by") or []) != sorted(row.get("served_by") or []):
            check.update(status="skip", reason=f"served by {row.get('served_by')} != baseline {base.get('served_by')}")
        else:
            limit = base["cer"] * (1 + max_rel)
            rel = (row["cer"] - base["cer"]) / base["cer"] if base["cer"] > 0 else (0.0 if row["cer"] == 0 else float("inf"))
            check.update(limit=round(limit, 4), rel_change=round(rel, 4),
                         status="pass" if row["cer"] <= limit + 1e-9 else "fail",
                         reason=f"CER {row['cer']:.4f} vs baseline {base['cer']:.4f} ({rel:+.1%}, limit +{max_rel:.0%})")
        out.append(check)
    return out


def fetch_clips(cfg: str, n: int) -> list[tuple[Path, str]]:
    """First n FLEURS test clips for a config, cached locally. Streams only what it needs."""
    out_dir = CACHE / cfg
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv = out_dir / "test.tsv"
    if not tsv.exists():
        urllib.request.urlretrieve(BASE.format(cfg=cfg) + "/test.tsv", tsv)
    refs = {}
    with open(tsv, encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) >= 4:
                refs[row[1]] = row[3]
    have = sorted(p for p in out_dir.glob("*.wav"))
    if len(have) < n:
        with urllib.request.urlopen(BASE.format(cfg=cfg) + "/audio/test.tar.gz", timeout=120) as res:
            with tarfile.open(fileobj=res, mode="r|gz") as tar:
                for member in tar:
                    if not member.isfile() or not member.name.endswith(".wav"):
                        continue
                    name = Path(member.name).name
                    if name in refs and not (out_dir / name).exists():
                        (out_dir / name).write_bytes(tar.extractfile(member).read())
                    if len(list(out_dir.glob("*.wav"))) >= n:
                        break
        have = sorted(out_dir.glob("*.wav"))
    return [(p, refs[p.name]) for p in have[:n] if p.name in refs]


def transcribe(url: str, path: Path, language: str, engine: str, token: str) -> dict:
    boundary = "semajeEvalBoundary"
    fields = {"language": language, "engine": engine}
    body = io.BytesIO()
    for k, v in fields.items():
        body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"{path.name}\"\r\n"
               f"Content-Type: audio/wav\r\n\r\n".encode())
    body.write(path.read_bytes())
    body.write(f"\r\n--{boundary}--\r\n".encode())
    req = urllib.request.Request(f"{url}/transcribe", data=body.getvalue(), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                                          **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=3600) as res:
        return json.loads(res.read())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default=",".join(DEFAULT_LANGS))
    ap.add_argument("--n", type=int, default=int(os.getenv("FLEURS_N", "5")))
    ap.add_argument("--engines", default="auto")
    ap.add_argument("--report", default=os.getenv("EVAL_REPORT_PATH", "data/observability/stt-fleurs-eval.json"))
    ap.add_argument("--baseline", default=os.getenv("FLEURS_BASELINE", ""),
                    help="baseline report (default: newest fleurs-baseline-*.json next to this file)")
    ap.add_argument("--max-rel-regression", type=float,
                    default=float(os.getenv("FLEURS_MAX_REL_REGRESSION", "0.10")),
                    help="fail when CER exceeds baseline CER by more than this fraction (default 0.10)")
    ap.add_argument("--require-baseline", action="store_true",
                    default=os.getenv("FLEURS_REQUIRE_BASELINE", "") in ("1", "true"),
                    help="fail when a row cannot be compared to the baseline (use for the periodic gate)")
    args = ap.parse_args(argv)
    baseline_path = Path(args.baseline) if args.baseline else latest_baseline()
    baseline_rows = json.loads(baseline_path.read_text(encoding="utf-8"))["results"]

    url = os.getenv("STT_URL", os.getenv("WHISPER_URL", "http://localhost:8011")).rstrip("/")
    token = os.getenv("STT_API_TOKEN", "")
    thresholds = {k: v for k, v in json.loads((HERE / "fleurs_thresholds.json").read_text(encoding="utf-8")).items() if not k.startswith("_")}
    rows, failures = [], []

    for cfg in [c.strip() for c in args.langs.split(",") if c.strip()]:
        if cfg not in FLEURS:
            print(f"skip {cfg}: not in FLEURS map", file=sys.stderr)
            continue
        clips = fetch_clips(cfg, args.n)
        for engine in [e.strip() for e in args.engines.split(",")]:
            werr, cerr, secs, audio = [], [], 0.0, 0.0
            used = set()
            for path, ref in clips:
                t0 = time.perf_counter()
                out = transcribe(url, path, FLEURS[cfg], engine, token)
                secs += time.perf_counter() - t0
                audio += float(out.get("duration") or 0)
                used.add(f"{out.get('engine')}:{out.get('model')}")
                werr.append(wer(ref, out.get("text", "")))
                cerr.append(cer(ref, out.get("text", "")))
            row = {
                "fleurs": cfg, "language": FLEURS[cfg], "engine": engine, "served_by": sorted(used),
                "clips": len(clips), "wer": round(sum(werr) / max(1, len(werr)), 4),
                "cer": round(sum(cerr) / max(1, len(cerr)), 4),
                "rtf": round(secs / max(audio, 1e-6), 3),
            }
            limit = thresholds.get(cfg, {}).get(engine)
            row["threshold_cer"] = limit
            row["passed"] = limit is None or row["cer"] <= limit
            if not row["passed"]:
                failures.append(row)
            rows.append(row)
            print(f"[{'PASS' if row['passed'] else 'FAIL'}] {cfg:7} engine={engine:11} served={','.join(row['served_by']):34} "
                  f"WER={row['wer']:.3f} CER={row['cer']:.3f} RTF={row['rtf']:.2f} (limit CER {limit})")

    # Routing check: wherever both policies ran, auto must not lose to forced Whisper.
    by_lang = {}
    for row in rows:
        by_lang.setdefault(row["fleurs"], {})[row["engine"]] = row
    for cfg, runs in by_lang.items():
        if "auto" in runs and "whisper" in runs and runs["auto"]["cer"] > runs["whisper"]["cer"] + 0.01:
            failures.append({"fleurs": cfg, "check": "routing", "auto": runs["auto"]["cer"], "whisper": runs["whisper"]["cer"]})
            print(f"[FAIL] routing {cfg}: auto CER {runs['auto']['cer']:.3f} > whisper CER {runs['whisper']['cer']:.3f}")

    print(f"\nbaseline {baseline_path.name} (fail above +{args.max_rel_regression:.0%} relative CER):")
    comparisons = compare_to_baseline(rows, baseline_rows, args.max_rel_regression)
    for check in comparisons:
        print(f"[{check['status'].upper()}] {check['fleurs']:7} engine={check['engine']:11} {check['reason']}")
        if check["status"] == "fail":
            failures.append({**check, "check": "baseline"})
    compared = sum(1 for c in comparisons if c["status"] != "skip")
    skipped = [c for c in comparisons if c["status"] == "skip"]
    if args.require_baseline and skipped:
        failures.extend({**c, "check": "baseline-missing"} for c in skipped)
        print(f"[FAIL] --require-baseline: {len(skipped)} row(s) not comparable to the baseline")
    elif rows and not compared:
        print("note: no row was comparable to the baseline; only absolute thresholds applied")

    report = {"dataset": "google/fleurs test", "clipsPerLanguage": args.n, "results": rows,
              "baseline": {"file": baseline_path.name, "maxRelRegression": args.max_rel_regression,
                           "compared": compared, "checks": comparisons},
              "passed": not failures}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nreport → {args.report}")
    print("EVAL PASS" if not failures else f"EVAL FAIL ({len(failures)} regressions)")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
