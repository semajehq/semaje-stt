"""More models from Hugging Face. Data only; models.py downloads and runs them.

Every file comes from a fixed commit, and every weight file is checked against its SHA-256.
Listed only if: the license is open for commercial use, no account is needed, and the engine
reads the format as is.

`language` (ISO 639-3) marks a model that knows one language. It works next to the general
Whisper model and only gets recordings in that language, so choosing one never breaks the others.
"""
from __future__ import annotations

_MIT, _APACHE = "MIT", "Apache-2.0"
_NO_CARRY = {"condition_on_previous_text": False}  # what the authors of the distilled models advise


def _ct2(id, label, repo, revision, sha256, mb, ram, speed, summary, *, language=None, license=_MIT,
         vocabulary="vocabulary.json", whisper_language=None, options=None):
    files = ["tokenizer.json", vocabulary, *(["preprocessor_config.json"] if vocabulary.endswith("json") else [])]
    return {"id": id, "label": label, "diskMb": mb, "ramMb": ram, "vramMb": ram, "speed": speed, "summary": summary,
            "language": language, "license": {"spdx": license, "url": f"https://huggingface.co/{repo}"},
            "repo": repo, "revision": revision, "sha256": sha256, "files": files,
            "whisperLanguage": whisper_language, "options": options or {}}


_TXT = "vocabulary.txt"
FASTER_WHISPER_EXTRA = [
    _ct2("large-v2", "Large v2", "Systran/faster-whisper-large-v2", "f0fe81560cb8b68660e564f55dd99207059c092e",
         "bf2a9746382e1aa7ffff6b3a0d137ed9edbd9670c3b87e5d35f5e85e70d0333a", 3090, 10000, "slow",
         "The version before Large v3. Worth a try if v3 invents words in silences.", vocabulary=_TXT),
    _ct2("tiny.en", "Tiny English", "Systran/faster-whisper-tiny.en", "0d3d19a32d3338f10357c0889762bd8d64bbdeba",
         "1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a", 78, 1000, "fastest",
         "Smallest English model.", language="eng", vocabulary=_TXT),
    _ct2("base.en", "Base English", "Systran/faster-whisper-base.en", "3d3d5dee26484f91867d81cb899cfcf72b96be6c",
         "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef", 148, 1500, "very fast",
         "English version of Base.", language="eng", vocabulary=_TXT),
    _ct2("small.en", "Small English", "Systran/faster-whisper-small.en", "d1d751a5f8271d482d14ca55d9e2deeebbae577f",
         "62b2a45b05ee59acb4a5341b33ee35e041395d378d418a18acfe4c9e768ee37a", 486, 2500, "fast",
         "English version of Small.", language="eng", vocabulary=_TXT),
    _ct2("medium.en", "Medium English", "Systran/faster-whisper-medium.en", "a29b04bd15381511a9af671baec01072039215e3",
         "11b220779aea4c6f3ce9d2549c8a95ea869ed84066864b999531ef53e594fe5b", 1530, 5000, "balanced",
         "English version of Medium.", language="eng", vocabulary=_TXT),
    _ct2("distil-small.en", "Distil-Whisper Small English", "Systran/faster-distil-whisper-small.en",
         "ef77d90526ccd62cde3808ee70626a01e5cf83e4",
         "1187de3982cdcf962a2fb8f797e429fb4651b875b18fe9ce50b58b52fc9072b7", 336, 2000, "very fast",
         "Small English, cut down for speed.", language="eng", options=_NO_CARRY),
    _ct2("distil-medium.en", "Distil-Whisper Medium English", "Systran/faster-distil-whisper-medium.en",
         "80ddfce281f77766d8943d63109199fc8145dfa5",
         "d4cb75d823dcd2647191064da76f026774c06c036908f38456165368d0e2d66a", 792, 3000, "fast",
         "Medium English, cut down for speed.", language="eng", options=_NO_CARRY),
    _ct2("distil-large-v3.5", "Distil-Whisper Large v3.5", "distil-whisper/distil-large-v3.5-ct2",
         "9793ccc07920e0f830e1dba0343efcdf0ef8c903",
         "c58b88b8585ffcd2135fddaaf421ce72cb223b32edea70d156aed1dea319a119", 1517, 5000, "fast",
         "Large v3 cut down for speed.", language="eng", options=_NO_CARRY),
    _ct2("kb-whisper-small", "KB-Whisper Small", "KBLab/kb-whisper-small", "3564d61a42fc210ceaa55a22a96dd64478959c78",
         "58bf16e6878108f898c4db7983d0f4ec01c4891500f7a2b3a2c9ce98b3c0029d", 488, 2500, "fast",
         "By the National Library of Sweden.", language="swe", license=_APACHE),
    _ct2("kb-whisper-large", "KB-Whisper Large", "KBLab/kb-whisper-large", "d5d5984b4d8f7c4847a8ea203f1976285fb28300",
         "69ed56887f68417f651d50fd5f225c60dfc0f9515bef85bb0f1404825c6f01de", 3091, 10000, "slow",
         "By the National Library of Sweden.", language="swe", license=_APACHE),
    _ct2("ivrit-large-v3-turbo", "ivrit.ai Large v3 Turbo", "ivrit-ai/whisper-large-v3-turbo-ct2",
         "72ad623a37947395efcc3933132353790e5a12f5",
         "db2a2265aa012c16c7db9edda3d699c99f984efdd3f2e22a72a8ce7e9720f3a2", 1622, 6000, "fast",
         "Large v3 Turbo trained further on Hebrew.", language="heb", license=_APACHE),
    _ct2("kotoba-whisper-v2", "Kotoba-Whisper v2.0", "kotoba-tech/kotoba-whisper-v2.0-faster",
         "f44edd35eaeb2274e85ac7b31fb2c6f59ff1c4bc",
         "60d2bc2e33de9d43f2745be09caefe1161acab670f6796d4a750d8d848382b36", 1517, 5000, "fast",
         "Large v3 cut down for Japanese.", language="jpn", options=_NO_CARRY),
    # Whisper has no Kinyarwanda, so its author trained this one in the Swahili slot. It does not write Swahili.
    _ct2("kinyarwanda-large-v3-turbo", "Kinyarwanda Large v3 Turbo", "leophill/whisper-large-v3-turbo-sw-kinyarwanda-ct2",
         "a5b5625d7f8032581d1852e5d4b2f41ac8b93849",
         "08acf8e0a279272921ac18162a9efc5e726fae732525cd6ccce051d9acece193", 1623, 6000, "fast",
         "Large v3 Turbo trained on 500 hours of Kinyarwanda.", language="kin", license=_APACHE, whisper_language="sw"),
]

WHISPER_CPP_REVISION = "5359861c739e955e79d9a303bcbc70fb988958b1"
WHISPER_CPP_SHA256 = {
    "tiny": "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21",
    "base": "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
    "small": "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
    "medium": "6c14d5adee5f86394037b4e4e8b59f1673b6cee10e3cf0b11bbdbee79c156208",
    "large-v3-turbo": "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
    "large-v3": "64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2",
    "base-q5_1": "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898",
    "small-q5_1": "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
    "medium-q5_0": "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f",
    "large-v3-turbo-q5_0": "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
    "large-v3-q5_0": "d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1",
    "base.en": "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002",
    "small.en": "c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d",
    "medium.en": "cc37e93478338ec7700281a7ac30a10128929eb8f427dda2e865faa8f6da4356",
}


def _ggml(id, label, mb, ram, speed, summary, language=None):
    return {"id": id, "label": label, "diskMb": mb, "ramMb": ram, "vramMb": ram, "speed": speed,
            "summary": summary, "language": language}


_PACKED = "Compressed copy: much smaller, slightly less exact."
WHISPER_CPP_EXTRA = [
    _ggml("base-q5_1", "Base, compressed", 60, 700, "very fast", _PACKED),
    _ggml("small-q5_1", "Small, compressed", 190, 1200, "fast", _PACKED),
    _ggml("medium-q5_0", "Medium, compressed", 539, 2000, "balanced", _PACKED),
    _ggml("large-v3-turbo-q5_0", "Large v3 Turbo, compressed", 574, 2000, "fast", _PACKED),
    _ggml("large-v3-q5_0", "Large v3, compressed", 1081, 3500, "slow", _PACKED),
    _ggml("base.en", "Base English", 148, 1500, "very fast", "English version of Base.", "eng"),
    _ggml("small.en", "Small English", 488, 2500, "fast", "English version of Small.", "eng"),
    _ggml("medium.en", "Medium English", 1534, 5000, "balanced", "English version of Medium.", "eng"),
]
