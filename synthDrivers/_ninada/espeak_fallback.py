# -*- coding: utf-8 -*-
"""English with eSpeak NG, for text and letters when no Ninada English voice has been downloaded.

A small copy of eSpeak NG (English only, 1.4 MB) is part of the add-on; it is the same engine that NVDA
includes. It writes a WAV file to its standard output."""
import io
import os
import shutil
import subprocess
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "espeak", "bin")
EXE = os.environ.get("NINADA_ESPEAK_EXE") or os.path.join(BIN, "espeak-ng.exe")
PATH = os.environ.get("NINADA_ESPEAK_PATH") or BIN
_RUNTIME = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "concrt140.dll")
_prepared = []


def _prepare_runtime():
    if _prepared or os.name != "nt":
        return
    _prepared.append(1)
    dirs = []
    try:
        import globalVars
        dirs.append(getattr(globalVars, "appDir", ""))
    except Exception:
        pass
    dirs += [os.path.dirname(sys.executable), sys.exec_prefix]
    for name in _RUNTIME:
        target = os.path.join(BIN, name)
        if os.path.isfile(target):
            continue
        for d in dirs:
            src = os.path.join(d, name) if d else ""
            if src and os.path.isfile(src):
                try:
                    shutil.copy2(src, target)
                except Exception:
                    pass
                break


def available():
    return os.path.isfile(EXE)


def speak(text, speed=1.0, pitch=1.0, voice="en-gb+max"):
    """(sample rate, int16 bytes) of the text, or None."""
    _prepare_runtime()
    si, flags = None, 0
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0
        flags = 0x08000000
    env = dict(os.environ)
    env["PATH"] = BIN + os.pathsep + env.get("PATH", "")
    wpm = max(80, min(450, int(175 * speed)))
    p = max(0, min(99, int(50 * pitch)))
    proc = subprocess.run([EXE, "--path=" + PATH, "-v", voice, "-s", str(wpm), "-p", str(p), "--stdout", "--stdin"],
                          input=(text + "\n").encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env=env, startupinfo=si, creationflags=flags, timeout=30)
    data = proc.stdout
    if len(data) < 100:
        return None
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            return w.getframerate(), w.readframes(w.getnframes())
    except Exception:
        return None
