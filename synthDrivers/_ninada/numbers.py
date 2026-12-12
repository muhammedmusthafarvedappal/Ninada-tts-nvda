# -*- coding: utf-8 -*-
"""Numbers in the language of the voice: digit by digit in every Indian language (Odia, Malayalam, Tamil ...),
and as a whole number in Hindi. Indian digits (୦୧୨ ०१२ ...) are understood too."""
import re

DIGITS = {
    "or": "ଶୂନ୍ୟ ଏକ ଦୁଇ ତିନି ଚାରି ପାଞ୍ଚ ଛଅ ସାତ ଆଠ ନଅ",
    "ml": "പൂജ്യം ഒന്ന് രണ്ട് മൂന്ന് നാല് അഞ്ച് ആറ് ഏഴ് എട്ട് ഒമ്പത്",
    "ta": "பூஜ்ஜியம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது",
    "te": "సున్నా ఒకటి రెండు మూడు నాలుగు ఐదు ఆరు ఏడు ఎనిమిది తొమ్మిది",
    "kn": "ಸೊನ್ನೆ ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕು ಐದು ಆರು ಏಳು ಎಂಟು ಒಂಬತ್ತು",
    "hi": "शून्य एक दो तीन चार पाँच छह सात आठ नौ",
    "mr": "शून्य एक दोन तीन चार पाच सहा सात आठ नऊ",
    "sa": "शून्य एक द्वे त्रीणि चत्वारि पञ्च षट् सप्त अष्ट नव",
    "bn": "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয়",
    "gu": "શૂન્ય એક બે ત્રણ ચાર પાંચ છ સાત આઠ નવ",
    "pa": "ਸਿਫਰ ਇੱਕ ਦੋ ਤਿੰਨ ਚਾਰ ਪੰਜ ਛੇ ਸੱਤ ਅੱਠ ਨੌਂ",
}
DIGITS = {k: v.split() for k, v in DIGITS.items()}
_ZERO = {0x966: None, 0x9E6: None, 0xA66: None, 0xAE6: None, 0xB66: None, 0xBE6: None, 0xC66: None, 0xCE6: None,
         0xD66: None}
_HINDI = ("शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस "
          "इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस "
          "सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास "
          "इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ "
          "अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी अस्सी इक्यासी "
          "बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे "
          "छियानवे सत्तानवे अट्ठानवे निन्यानवे").split()


def hindi_int(n):
    if n < 100:
        return [_HINDI[n]]
    out = []
    for size, name in ((10 ** 7, "करोड़"), (10 ** 5, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        if n >= size:
            q, n = divmod(n, size)
            out += hindi_int(q) + [name]
    if n:
        out += hindi_int(n)
    return out


def _ascii_digits(text):
    out = []
    for ch in text:
        o = ord(ch)
        base = o - (o - 0x0900) % 0x80 + 0x66 if False else None
        for z in _ZERO:
            if z <= o <= z + 9:
                ch = str(o - z)
                break
        out.append(ch)
    return "".join(out)


def expand(text, lang):
    """Numbers in the text -> words of the language."""
    words = DIGITS.get(lang)
    if not words:
        return text
    text = _ascii_digits(text)
    text = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", text)             # 1,25,000 -> 125000

    def sub(m):
        s = m.group(0)
        if lang == "hi" and len(s) <= 9 and not (len(s) > 1 and s[0] == "0"):
            return " ".join(hindi_int(int(s)))
        return " ".join(words[int(c)] for c in s)

    return re.sub(r"\d+(?=[^\W\d_])", lambda m: sub(m) + " ", re.sub(r"\d+", lambda m: m.group(0), text)) \
        if False else re.sub(r"\d+", lambda m: sub(m) + (" " if m.end() < len(text) and text[m.end()].isalpha() else ""), text)
