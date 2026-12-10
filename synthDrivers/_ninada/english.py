# -*- coding: utf-8 -*-
"""English text for the English voices: acronyms are spelled letter by letter ("NVDA" -> "en vee dee ay")."""
import re

_LETTERS = {"A": "ay", "B": "bee", "C": "see", "D": "dee", "E": "ee", "F": "eff", "G": "jee", "H": "aitch",
            "I": "eye", "J": "jay", "K": "kay", "L": "el", "M": "em", "N": "en", "O": "oh", "P": "pee",
            "Q": "cue", "R": "ar", "S": "ess", "T": "tee", "U": "you", "V": "vee", "W": "double you",
            "X": "ex", "Y": "why", "Z": "zed"}
# acronyms that are said as words
_WORDS = {"NASA", "NATO", "UNESCO", "UNICEF", "OPEC", "FIFA", "LASER", "RADAR", "SCUBA", "COVID", "AIDS", "ASAP",
          "IKEA", "ISRO", "ASEAN", "SEBI", "AIIMS", "NEET", "OK", "WIFI", "LAN", "WAN", "RAM", "ROM", "PIN",
          "SIM", "GIF", "JPEG", "SQL", "BIOS", "LINUX", "UNIX", "ZIP", "PDF", "MP", "TV"}
_SPELL_ALWAYS = {"PDF", "TV", "MP"}
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z]{2,})")
_ACRONYM = re.compile(r"(?<![A-Za-z])[A-Z]{2,6}(?![A-Za-z])")


_RESPELL = {"NVIDIA": "en vidia", "NVDA": "en vee dee ay"}


def _spell(m):
    word = m.group(0)
    if word in _RESPELL:
        return _RESPELL[word]
    if word in _WORDS and word not in _SPELL_ALWAYS:
        return word
    return " ".join(_LETTERS[c] for c in word)


def prepare(text):
    text = _CAMEL.sub(" ", text)                  # "ChatGPT" -> "Chat GPT"
    return _ACRONYM.sub(_spell, text)
