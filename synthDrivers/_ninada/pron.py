# -*- coding: utf-8 -*-
"""A pronunciation dictionary you can edit: the file pronunciation.txt in the NinadaTTS folder.
One entry per line:  written word = how it should be written for the voice.   Lines with # are comments."""
import os
import re

from . import common

PATH = os.path.join(common.DATA, "pronunciation.txt")
_DEFAULT = """# Pronunciation dictionary of Ninada TTS.
# Each line:  word = how the voice should read it   (the right side is written in the letters of the voice)
# Examples (remove the # to use them):
# NVDA = എൻ വി ഡി എ
# Nvidia = എൻവിഡിയ
"""
_cache = {"mtime": None, "rules": []}


def _load():
    try:
        mtime = os.path.getmtime(PATH)
    except OSError:
        try:
            os.makedirs(common.DATA, exist_ok=True)
            with open(PATH, "w", encoding="utf-8") as f:
                f.write(_DEFAULT)
            mtime = os.path.getmtime(PATH)
        except OSError:
            return []
    if _cache["mtime"] == mtime:
        return _cache["rules"]
    rules = []
    try:
        with open(PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                left, right = [x.strip() for x in line.split("=", 1)]
                if left:
                    rules.append((re.compile(r"(?<!\w)" + re.escape(left) + r"(?!\w)", re.IGNORECASE), right))
    except OSError:
        pass
    _cache["mtime"], _cache["rules"] = mtime, rules
    return rules


def apply(text):
    for pattern, replacement in _load():
        text = pattern.sub(replacement, text)
    return text
