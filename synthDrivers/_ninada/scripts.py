# -*- coding: utf-8 -*-
"""Which language a piece of text is in, from its letters: English words inside Malayalam text and so on."""

_RANGES = [
    (0x0900, 0x097F, "hi"), (0x0980, 0x09FF, "bn"), (0x0A00, 0x0A7F, "pa"), (0x0A80, 0x0AFF, "gu"),
    (0x0B00, 0x0B7F, "or"), (0x0B80, 0x0BFF, "ta"), (0x0C00, 0x0C7F, "te"), (0x0C80, 0x0CFF, "kn"),
    (0x0D00, 0x0D7F, "ml"),
]
DEVANAGARI = ("hi", "mr", "sa")


def char_lang(ch, own):
    """'en' for Latin letters and digits, the language of an Indian script, or None (space, punctuation)."""
    o = ord(ch)
    if o < 128:
        return "en" if ch.isalpha() else None                   # digits and marks belong to the words around them
    for lo, hi, lang in _RANGES:
        if lo <= o <= hi:
            if lang == "hi" and own in DEVANAGARI:
                return own                                # Hindi, Marathi and Sanskrit share the script
            return lang
    return None


def split_languages(text, own):
    """[(language, text)]: the text cut where the language (script) changes; spaces and marks stay with the
    word before them."""
    segs = []
    cur_lang, cur = None, []
    pending = []                                          # characters before the first letter
    for ch in text:
        lang = char_lang(ch, own)
        if lang is None:
            (cur if cur_lang else pending).append(ch)
            continue
        if cur_lang is None:
            cur_lang = lang
            cur = pending + [ch]
            pending = []
        elif lang == cur_lang:
            cur.append(ch)
        else:
            segs.append((cur_lang, "".join(cur)))
            cur_lang, cur = lang, [ch]
    if cur_lang is None:
        return [(own, "".join(pending))] if "".join(pending).strip() else []
    segs.append((cur_lang, "".join(cur)))
    return segs
