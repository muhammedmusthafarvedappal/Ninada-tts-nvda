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


# the names of the letters as eSpeak phonemes (British English), so that "NVDA" is said en-vee-dee-ay
_PHON = {"A": "eI", "B": "bi:", "C": "si:", "D": "di:", "E": "i:", "F": "Ef", "G": "dZi:", "H": "eItS", "I": "aI",
         "J": "dZeI", "K": "keI", "L": "El", "M": "Em", "N": "En", "O": "@U", "P": "pi:", "Q": "kju:", "R": "A:",
         "S": "Es", "T": "ti:", "U": "ju:", "V": "vi:", "W": "d'V@lju:", "X": "Eks", "Y": "waI", "Z": "zEd"}
_PHON_WORDS = {"NVIDIA": "[[En'vIdi@]]"}


def to_espeak(text):
    """Text for eSpeak NG: acronyms become letter names written as phonemes, CamelCase is split."""
    text = _CAMEL.sub(" ", text)

    def sub(m):
        word = m.group(0)
        if word in _PHON_WORDS:
            return _PHON_WORDS[word]
        if word in _WORDS and word not in _SPELL_ALWAYS:
            return word
        return " ".join("[[%s]]" % _PHON[c] for c in word)

    return _ACRONYM.sub(sub, text)


_SYMBOLS = {".": "dot", ",": "comma", "?": "question mark", "!": "exclamation mark", ":": "colon", ";": "semicolon",
            "-": "dash", "'": "apostrophe", '"': "quote", "(": "left paren", ")": "right paren", "@": "at",
            "#": "hash", "&": "and", "*": "star", "/": "slash", "\\": "backslash", "_": "underscore", "=": "equals",
            "+": "plus", "%": "percent", "$": "dollar", "^": "caret", "~": "tilde", "`": "backtick", "<": "less",
            ">": "greater", "{": "left brace", "}": "right brace", "[": "left bracket", "]": "right bracket",
            "|": "bar", "\u2026": "ellipsis", "\u2013": "dash", "\u2014": "dash", "\u2018": "apostrophe",
            "\u2019": "apostrophe", "\u201c": "quote", "\u201d": "quote", "\u20b9": "rupee", "\u00a3": "pound",
            "\u20ac": "euro", "\u00a9": "copyright", "\u00b0": "degree"}


def symbol_names(text):
    """A text that is only punctuation (typed symbols) -> their names; otherwise None."""
    t = text.strip()
    if not t or len(t) > 4 or any(ch.isalnum() for ch in t):
        return None
    names = [_SYMBOLS[ch] for ch in t if ch in _SYMBOLS]
    return " ".join(names) if names else None
