# -*- coding: utf-8 -*-
"""Text to an audio file: the same voices as the synthesizer, the result is saved as a WAV file."""
import os
import time
import wave

from . import common, english, espeak_fallback, numbers, pron, scripts
from .voice import trim_silence


def downloads_folder():
    d = os.path.join(os.path.expanduser("~"), "Downloads")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
    return d


def render_to_wav(text, voice_id, rate_percent=50, progress=lambda f: None, cancel=lambda: False, out_dir=None):
    out_dir = out_dir or None
    """Make the audio file. Returns its path. rate_percent: 0..100, 50 = normal speed."""
    np = common.import_numpy()
    base = common.load_voice(voice_id)
    speed = 2.0 ** ((rate_percent - 50) / 35.0)
    suffix = "_female" if base.gender == "female" else ""
    chunks = []
    rest = pron.apply(text).strip()
    total = max(1, len(rest))
    done = 0
    while rest:
        if cancel():
            raise RuntimeError("cancelled")
        piece, pause, rest = base.take(rest, 100)
        names = english.symbol_names(piece)
        piece = names or piece
        done += len(piece)
        if piece:
            for lang, seg in scripts.split_languages(piece, base.lang):
                if not seg.strip():
                    continue
                if lang != "en":
                    seg = numbers.expand(seg, lang)
                v = base
                use_espeak = False
                if lang == "en" or (base.voice_id == common.BUILTIN and lang == base.lang):
                    use_espeak = True
                elif lang != base.lang:
                    for other in (lang + suffix, lang, lang + "_female"):
                        if other in common.installed():
                            v = common.load_voice(other)
                            break
                if use_espeak:
                    res = espeak_fallback.speak(english.to_espeak(seg), speed, 1.0)
                    if res:
                        rate, raw = res
                        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                        n = max(2, int(len(pcm) * 24000.0 / rate))
                        pcm = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.float32)
                        chunks.append(trim_silence(np, pcm * (0.9 / max(0.05, float(np.abs(pcm).max()))), 24000))
                else:
                    pcm = v.synth(seg, speed, 1.0, cancel) if v is not base or base.voice_id != common.BUILTIN else None
                    if pcm is not None:
                        chunks.append(trim_silence(np, pcm, v.sample_rate))
            if pause > 0:
                chunks.append(base.silence(pause / max(0.6, speed ** 0.5), seed=len(piece)))
        progress(min(1.0, done / float(total)))
    if not chunks:
        raise RuntimeError("there was nothing to speak in the text")
    audio = np.concatenate(chunks)
    out = os.path.join(out_dir or downloads_folder(),
                       "Ninada-%s-%s.wav" % (voice_id, time.strftime("%Y%m%d-%H%M%S")))
    data = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(base.sample_rate)
        w.writeframes(data.tobytes())
    return out
