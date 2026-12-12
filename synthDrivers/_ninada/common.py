# -*- coding: utf-8 -*-
"""Paths and helpers of the Ninada TTS add-on."""
import os
import sys
import threading
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "ninada_pkg")             # Ninada's own Python code (MIT licence), included unchanged


def data_dir():
    try:
        import globalVars
        base = globalVars.appArgs.configPath
    except Exception:
        base = os.path.expanduser("~")
    return os.path.join(base, "NinadaTTS")


DATA = data_dir()
MODELS = os.path.join(DATA, "models")
LIB = os.path.join(DATA, "lib")
CACHE = os.path.join(DATA, "cache")
_LAST = os.path.join(DATA, "last_voice.txt")
HF_BASE = os.environ.get("NINADA_HF_BASE", "https://huggingface.co/gnumanth/ninada/resolve/main/onnx_mobile/")

# code, English name, NVDA language, size in bytes of the mobile model (male, female)
LANGS = [
    ("hi", "Hindi", "hi_IN", (22739058, 22739058)),
    ("ml", "Malayalam", "ml_IN", (22735334, 22735334)),
    ("ta", "Tamil", "ta_IN", (22727492, 22727492)),
    ("te", "Telugu", "te_IN", (22737098, 22737098)),
    ("kn", "Kannada", "kn_IN", (22732196, 22732197)),
    ("mr", "Marathi", "mr_IN", (22743764, 22743764)),
    ("bn", "Bengali", "bn_IN", (22735138, 22735138)),
    ("gu", "Gujarati", "gu_IN", (22739842, 22739842)),
    ("pa", "Punjabi", "pa_IN", (22732196, 22732196)),
    ("or", "Odia", "or_IN", (22733962, 22733962)),
    ("sa", "Sanskrit", "sa_IN", (22743764, 22743764)),
]


def all_voices():
    """[(voice id, language code, gender, label, NVDA language, bytes)] of everything that can be downloaded."""
    out = []
    for code, name, nvda, sizes in LANGS:
        out.append((code, code, "male", "%s, male voice" % name, nvda, sizes[0]))
        out.append((code + "_female", code, "female", "%s, female voice" % name, nvda, sizes[1]))
    return out


_BY_ID = {v[0]: v for v in all_voices()}
BUILTIN = "english_gb"
_BY_ID[BUILTIN] = (BUILTIN, "en", "male", "English (Great Britain), eSpeak Max", "en_GB", 0)


def voice_info(voice_id):
    return _BY_ID.get(voice_id)


def model_path(voice_id):
    return os.path.join(MODELS, voice_id + ".onnx")


def _complete(voice_id):
    if voice_id == BUILTIN:
        return True
    p = model_path(voice_id)
    try:
        size = os.path.getsize(p)
    except OSError:
        return False
    if os.environ.get("NINADA_SKIP_SIZE_CHECK"):          # for tests with other model files
        return size > 1000000
    return size == _BY_ID[voice_id][5]


def installed():
    """The built-in English voice first, then the downloaded voices."""
    return [BUILTIN] + [v[0] for v in all_voices() if _complete(v[0])]


def get_last_voice():
    try:
        with open(_LAST, encoding="utf-8") as f:
            v = f.read().strip()
        return v if v in installed() else None
    except OSError:
        return None


def set_last_voice(v):
    try:
        os.makedirs(DATA, exist_ok=True)
        with open(_LAST, "w", encoding="utf-8") as f:
            f.write(v)
    except OSError:
        pass


# ----------------------------------------------------------------------- numpy / onnxruntime
def _limit_threads():
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")


def import_numpy():
    _limit_threads()
    if "numpy" not in sys.modules and os.path.isdir(os.path.join(LIB, "numpy")):
        if LIB in sys.path:
            sys.path.remove(LIB)
        sys.path.insert(0, LIB)
    try:
        import numpy
    except ImportError:
        if LIB not in sys.path:
            sys.path.insert(0, LIB)
        import importlib
        importlib.invalidate_caches()
        import numpy
    return numpy


def import_onnxruntime():
    try:
        import_numpy()
        try:
            import onnxruntime
        except ImportError:
            if LIB not in sys.path:
                sys.path.insert(0, LIB)
            import importlib
            importlib.invalidate_caches()
            import onnxruntime
        return onnxruntime
    except Exception:
        return None


def ready():
    try:
        import_numpy()
    except Exception:
        return False
    return import_onnxruntime() is not None


def add_ninada_path():
    if PKG not in sys.path:
        sys.path.insert(0, PKG)


def _log(text):
    try:
        from logHandler import log
        log.info("Ninada TTS: " + text)
    except Exception:
        pass


# ----------------------------------------------------------------------- loaded voices
_ENGINES = OrderedDict()
_LOCK = threading.Lock()


def load_voice(voice_id):
    with _LOCK:
        v = _ENGINES.get(voice_id)
        if v is None:
            from .voice import EspeakVoice, NinadaVoice
            v = _ENGINES[voice_id] = EspeakVoice() if voice_id == BUILTIN else NinadaVoice(voice_id)
            while len(_ENGINES) > 3:
                _ENGINES.popitem(last=False)
        else:
            _ENGINES.move_to_end(voice_id)
        return v


def abort_running():
    for v in list(_ENGINES.values()):
        try:
            v.abort()
        except Exception:
            pass
