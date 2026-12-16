# -*- coding: utf-8 -*-
"""Numbers in the language of the voice: digit by digit in every Indian language (Odia, Malayalam, Tamil ...),
and as a whole number in Hindi. Indian digits (୦୧୨ ०१२ ...) are understood too."""
import os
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
    """Numbers (and dates) in the text -> words of the language."""
    words = DIGITS.get(lang)
    if not words:
        return text
    text = expand_dates(_ascii_digits(text), lang)
    text = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", text)             # 1,25,000 -> 125000

    def sub(m):
        s = m.group(0)
        if len(s) <= 2 and not (len(s) > 1 and s[0] == "0") and (_table(lang) or lang == "hi"):
            return _small(int(s), lang)
        if lang == "hi" and len(s) <= 9 and not (len(s) > 1 and s[0] == "0"):
            return " ".join(hindi_int(int(s)))
        return " ".join(words[int(c)] for c in s)

    return re.sub(r"\d+(?=[^\W\d_])", lambda m: sub(m) + " ", re.sub(r"\d+", lambda m: m.group(0), text)) \
        if False else re.sub(r"\d+", lambda m: sub(m) + (" " if m.end() < len(text) and text[m.end()].isalpha() else ""), text)


MONTHS = {
    "hi": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर",
    "sa": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर",
    "mr": "जानेवारी फेब्रुवारी मार्च एप्रिल मे जून जुलै ऑगस्ट सप्टेंबर ऑक्टोबर नोव्हेंबर डिसेंबर",
    "bn": "জানুয়ারি ফেব্রুয়ারি মার্চ এপ্রিল মে জুন জুলাই আগস্ট সেপ্টেম্বর অক্টোবর নভেম্বর ডিসেম্বর",
    "gu": "જાન્યુઆરી ફેબ્રુઆરી માર્ચ એપ્રિલ મે જૂન જુલાઈ ઑગસ્ટ સપ્ટેમ્બર ઑક્ટોબર નવેમ્બર ડિસેમ્બર",
    "pa": "ਜਨਵਰੀ ਫ਼ਰਵਰੀ ਮਾਰਚ ਅਪ੍ਰੈਲ ਮਈ ਜੂਨ ਜੁਲਾਈ ਅਗਸਤ ਸਤੰਬਰ ਅਕਤੂਬਰ ਨਵੰਬਰ ਦਸੰਬਰ",
    "or": "ଜାନୁଆରୀ ଫେବୃଆରୀ ମାର୍ଚ୍ଚ ଏପ୍ରିଲ ମଇ ଜୁନ ଜୁଲାଇ ଅଗଷ୍ଟ ସେପ୍ଟେମ୍ବର ଅକ୍ଟୋବର ନଭେମ୍ବର ଡିସେମ୍ବର",
    "ta": "ஜனவரி பிப்ரவரி மார்ச் ஏப்ரல் மே ஜூன் ஜூலை ஆகஸ்ட் செப்டம்பர் அக்டோபர் நவம்பர் டிசம்பர்",
    "te": "జనవరి ఫిబ్రవరి మార్చి ఏప్రిల్ మే జూన్ జూలై ఆగస్టు సెప్టెంబర్ అక్టోబర్ నవంబర్ డిసెంబర్",
    "kn": "ಜನವರಿ ಫೆಬ್ರವರಿ ಮಾರ್ಚ್ ಏಪ್ರಿಲ್ ಮೇ ಜೂನ್ ಜುಲೈ ಆಗಸ್ಟ್ ಸೆಪ್ಟೆಂಬರ್ ಅಕ್ಟೋಬರ್ ನವೆಂಬರ್ ಡಿಸೆಂಬರ್",
    "ml": "ജനുവരി ഫെബ്രുവരി മാർച്ച് ഏപ്രിൽ മേയ് ജൂൺ ജൂലൈ ഓഗസ്റ്റ് സെപ്റ്റംബർ ഒക്ടോബർ നവംബർ ഡിസംബർ",
}
MONTHS = {k: v.split() for k, v in MONTHS.items()}

# A speaker of the language can make the file numbers/<code>.txt in the NinadaTTS folder: the words of 0 to 99,
# one per line (100 lines). Then numbers up to 99 are read as whole numbers (days and months in dates too).
_TABLES = {}


def _table(lang):
    if lang in _TABLES:
        return _TABLES[lang]
    words = None
    try:
        from . import common
        with open(os.path.join(common.DATA, "numbers", lang + ".txt"), encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
        if len(lines) >= 100:
            words = lines[:100]
    except Exception:
        pass
    _TABLES[lang] = words
    return words


_DATE = re.compile(r"(?<!\d)(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})(?!\d)|(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")


def _small(n, lang):
    t = _table(lang)
    if t and 0 <= n <= 99:
        return t[n]
    if lang == "hi" and 0 <= n <= 99:
        return " ".join(hindi_int(n))
    return " ".join(DIGITS[lang][int(c)] for c in str(n))


def expand_dates(text, lang):
    """12/05/2026 -> day, month name, year. (Indian order: day first. 2026-05-12 is year first.)"""
    months = MONTHS.get(lang)
    if not months:
        return text

    def sub(m):
        if m.group(1):
            d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        else:
            y, mo, d = m.group(4), int(m.group(5)), int(m.group(6))
        if not (1 <= mo <= 12 and 1 <= d <= 31):
            return m.group(0)
        year = " ".join(hindi_int(int(y))) if lang == "hi" else " ".join(DIGITS[lang][int(c)] for c in y)
        return "%s %s %s" % (_small(d, lang), months[mo - 1], year)

    return _DATE.sub(sub, _ascii_digits(text))
