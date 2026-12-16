# -*- coding: utf-8 -*-
"""NVDA synthesizer: Ninada, neural voices for Indian languages (ONNX, mobile models)."""
import hashlib
import heapq
import os
import queue
import threading
import time
from collections import OrderedDict

import config
import nvwave
from autoSettingsUtils.driverSetting import NumericDriverSetting
from logHandler import log
from speech.commands import BreakCommand, CharacterModeCommand, IndexCommand, LangChangeCommand
from synthDriverHandler import SynthDriver, VoiceInfo, synthDoneSpeaking, synthIndexReached

from concurrent.futures import ThreadPoolExecutor

from ._ninada import common, english, espeak_fallback, numbers, pron, scripts
from ._ninada.voice import Cancelled, trim_silence


def _numeric(id_, label, default):
    try:
        return NumericDriverSetting(id_, label, availableInSettingsRing=True, defaultVal=default,
                                    minVal=0, maxVal=100, minStep=1, normalStep=5, largeStep=10)
    except TypeError:
        return NumericDriverSetting(id_, label, True, default)


class _Notifier(object):
    """Calls NVDA's index / done notifications on time, using our own clock."""

    def __init__(self):
        self._heap = []
        self._seq = 0
        self._cond = threading.Condition()
        self._alive = True
        threading.Thread(target=self._run, daemon=True, name="ninada-notify").start()

    def schedule(self, due, fn):
        with self._cond:
            self._seq += 1
            heapq.heappush(self._heap, (due, self._seq, fn))
            self._cond.notify()

    def clear(self):
        with self._cond:
            del self._heap[:]

    def stop(self):
        with self._cond:
            self._alive = False
            self._cond.notify()

    def _run(self):
        while True:
            with self._cond:
                while self._alive and not self._heap:
                    self._cond.wait()
                if not self._alive:
                    return
                due, _, fn = self._heap[0]
                delay = due - time.time()
                if delay > 0:
                    self._cond.wait(delay)
                    continue
                heapq.heappop(self._heap)
            try:
                fn()
            except Exception:
                log.error("Ninada TTS: notification failed", exc_info=True)


class SynthDriver(SynthDriver):
    name = "ninada"
    description = "Ninada TTS (Indian languages)"
    supportedSettings = (
        SynthDriver.VoiceSetting(),
        SynthDriver.RateSetting(),
        SynthDriver.PitchSetting(),
        SynthDriver.VolumeSetting(),
        _numeric("variation", "Voice variation", 50),
        _numeric("gap", "Sentence pause length", 50),
    )
    supportedCommands = {IndexCommand, CharacterModeCommand, LangChangeCommand, BreakCommand}
    supportedNotifications = {synthIndexReached, synthDoneSpeaking}

    @classmethod
    def check(cls):
        return True

    def __init__(self):
        super().__init__()
        self._np = None
        for attempt in range(4):                     # just after Windows starts, antivirus programs may block files
            try:
                self._np = common.import_numpy()
                break
            except Exception:
                log.error("Ninada TTS: numpy could not be loaded (try %d)" % (attempt + 1), exc_info=True)
                time.sleep(1.5)
        if self._np is None:
            raise RuntimeError("Ninada TTS needs numpy, which has not been downloaded yet. Open the NVDA menu, "
                               "Tools, Ninada settings, Voice manager.")
        self._ready = common.installed()
        last = common.get_last_voice()
        indian = [v for v in self._ready if v != common.BUILTIN]
        self._voice = last or (indian[0] if indian else self._ready[0])
        common.set_last_voice(self._voice)
        self._rate = 50
        self._pitch = 50
        self._volume = 100
        self._variation = 50
        self._gap = 50
        self._cache = OrderedDict()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ninada-espeak")
        self._computeLock = threading.Lock()      # one calculation at a time (speech goes before preparation)
        self._lastSpeak = 0.0
        self._prefillBusy = False
        self._stopPrefill = False
        self._prefilled = None
        self._rtf = 0.9            # seconds of work per second of speech (a careful start; measured while speaking)
        self._spc = 0.075          # seconds of speech per character (measured)
        self._gen = 0
        self._playEnd = 0.0
        self._notifier = _Notifier()
        self._player = None
        self._playerLock = threading.RLock()
        self._q = queue.Queue()
        self._alive = True
        self._thread = threading.Thread(target=self._worker, daemon=True, name="ninada")
        self._thread.start()
        threading.Thread(target=self._preload, args=(self._voice,), daemon=True, name="ninada-load").start()

    # ------------------------------------------------------------------ settings
    def _get_availableVoices(self):
        self._ready = common.installed() or self._ready
        out = OrderedDict()
        for v in self._ready:
            info = common.voice_info(v)
            out[v] = VoiceInfo(v, info[3], info[4])
        return out

    def _get_voice(self):
        return self._voice

    def _set_voice(self, v):
        if v in common.installed() and v != self._voice:
            self._voice = v
            common.set_last_voice(v)
            threading.Thread(target=self._preload, args=(v,), daemon=True, name="ninada-load").start()

    def _get_language(self):
        return common.voice_info(self._voice)[4]

    def _get_rate(self):
        return self._rate

    def _set_rate(self, v):
        self._rate = int(v)

    def _get_pitch(self):
        return self._pitch

    def _set_pitch(self, v):
        self._pitch = int(v)

    def _get_volume(self):
        return self._volume

    def _set_volume(self, v):
        self._volume = int(v)

    def _get_variation(self):
        return self._variation

    def _set_variation(self, v):
        self._variation = int(v)

    def _get_gap(self):
        return self._gap

    def _set_gap(self, v):
        self._gap = int(v)

    # ------------------------------------------------------------------ speaking
    def speak(self, speechSequence):
        self._lastSpeak = time.time()
        if self._prefillBusy:                       # real speech goes first: stop the background preparation
            self._stopPrefill = True
            common.abort_running()
        gen = self._gen
        P = {"voice": self._voice, "rate": self._rate, "pitch": self._pitch, "vol": self._volume,
             "var": self._variation, "gap": self._gap}
        buf = []
        marks = []

        def flush():
            text = "".join(buf).strip()
            del buf[:]
            if text:
                self._q.put((gen, "text", text, P))
            for index in marks:                      # the sound is queued: NVDA may send the next part at once
                self._q.put((gen, "index", index, P))
            del marks[:]

        for item in speechSequence:
            if isinstance(item, str):
                if buf and buf[-1] and item and not buf[-1][-1].isspace() and not item[0].isspace() \
                        and buf[-1][-1].isalnum() and item[0].isalnum():
                    buf.append(" ")
                buf.append(item)
            elif isinstance(item, IndexCommand):
                marks.append(item.index)
            elif isinstance(item, BreakCommand):
                flush()
                self._q.put((gen, "break", item.time, P))
        flush()
        self._q.put((gen, "done", None, P))

    def cancel(self):
        self._gen += 1
        self._notifier.clear()
        self._playEnd = 0.0
        common.abort_running()
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        with self._playerLock:
            if self._player:
                try:
                    self._player.stop()
                except Exception:
                    pass

    def pause(self, switch):
        with self._playerLock:
            if self._player:
                try:
                    self._player.pause(switch)
                except Exception:
                    pass

    def terminate(self):
        self._alive = False
        self.cancel()
        self._q.put(None)
        self._notifier.stop()
        self._thread.join(3)
        self._pool.shutdown(wait=False)
        with self._playerLock:
            if self._player:
                try:
                    self._player.close()
                except Exception:
                    pass
                self._player = None

    # ------------------------------------------------------------------ audio
    def _ensurePlayer(self, rate):
        with self._playerLock:
            if self._player is None:
                try:
                    dev = config.conf["audio"]["outputDevice"]
                except Exception:
                    dev = config.conf["speech"]["outputDevice"]
                kw = dict(channels=1, samplesPerSec=rate, bitsPerSample=16, outputDevice=dev, wantDucking=False)
                try:
                    self._player = nvwave.WavePlayer(**kw)
                except TypeError:
                    kw.pop("wantDucking", None)
                    self._player = nvwave.WavePlayer(**kw)
            return self._player

    def _feedFloat(self, rate, pcm, gain):
        np = self._np
        w = pcm * gain
        a = np.abs(w)
        w = np.where(a > 0.8, np.sign(w) * (0.8 + 0.2 * np.tanh((a - 0.8) / 0.2)), w)
        data = (np.clip(w, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        self._ensurePlayer(rate).feed(data)
        self._playEnd = max(self._playEnd, time.time()) + len(pcm) / float(rate)

    # ------------------------------------------------------------------ worker
    def _worker(self):
        try:
            import ctypes
            k = ctypes.windll.kernel32
            k.SetThreadPriority(k.GetCurrentThread(), -1)
        except Exception:
            pass
        while self._alive:
            item = self._q.get()
            if item is None:
                break
            gen, kind, arg, P = item
            if gen != self._gen:
                continue
            try:
                if kind == "text":
                    self._speakText(arg, P, gen)
                elif kind == "index":
                    self._notifier.schedule(time.time(), lambda i=arg: synthIndexReached.notify(synth=self, index=i))
                elif kind == "break":
                    self._feedFloat(24000, self._np.zeros(int(24000 * arg / 1000.0), dtype=self._np.float32), 1.0)
                elif kind == "done":
                    self._notifier.schedule(max(time.time(), self._playEnd) + 0.02,
                                            lambda: synthDoneSpeaking.notify(synth=self))
            except Exception:
                log.error("Ninada TTS worker error", exc_info=True)

    def _preload(self, voice_id):
        try:
            self._trimDiskCache()
            v = common.load_voice(voice_id)
            if voice_id != common.BUILTIN:
                for attempt in range(4):
                    try:
                        v.synth("a", 1.0, 1.0)
                        break
                    except Exception:
                        log.error("Ninada TTS: the voice is not ready yet (try %d)" % (attempt + 1), exc_info=True)
                        time.sleep(2.0)
            self._prefillLoop(voice_id)
        except Exception:
            log.error("Ninada TTS: preparing %s failed" % voice_id, exc_info=True)

    # ---- disk cache
    def _diskPath(self, key):
        return os.path.join(common.CACHE, hashlib.sha1(repr(key).encode("utf-8")).hexdigest() + ".npy")

    def _diskGet(self, key):
        try:
            p = self._diskPath(key)
            if os.path.isfile(p):
                arr = self._np.load(p).astype("float32")
                os.utime(p, None)
                return arr
        except Exception:
            pass
        return None

    def _diskPut(self, key, pcm):
        try:
            if len(pcm) < 3000 or len(pcm) > 90 * 24000:
                return
            os.makedirs(common.CACHE, exist_ok=True)
            tmp = self._diskPath(key) + ".tmp"
            with open(tmp, "wb") as f:
                self._np.save(f, pcm.astype("float16"))
            os.replace(tmp, self._diskPath(key))
        except Exception:
            pass

    def _trimDiskCache(self, limit_mb=300):
        try:
            files = []
            for n in os.listdir(common.CACHE):
                p = os.path.join(common.CACHE, n)
                if n.endswith(".npy"):
                    st = os.stat(p)
                    files.append((st.st_mtime, st.st_size, p))
            total = sum(f[1] for f in files)
            for _, size, p in sorted(files):
                if total <= limit_mb * 1024 * 1024:
                    break
                os.remove(p)
                total -= size
        except Exception:
            pass

    # ---- text -> sound
    _COMMON = ("a b c d e f g h i j k l m n o p q r s t u v w x y z 0 1 2 3 4 5 6 7 8 9 "
               "space enter tab escape shift control alt delete backspace home end page up down left right "
               "button edit list item menu window dialog link heading checked unchecked selected not selected "
               "expanded collapsed blank disabled read only desktop documents downloads pictures music videos "
               "this PC network recycle bin start search apps settings taskbar clock volume close minimize "
               "maximize restore file folder open save cancel ok yes no apply help new copy paste cut undo redo "
               "name date size type tree view toolbar status bar combo box check box radio button slider "
               "progress bar document page table row column cell unavailable busy loading error warning").split()

    def _suffix(self, base):
        return "_female" if base.gender == "female" else ""

    def _voiceForLang(self, base, lang):
        """(voice id or 'espeak', voice) that speaks a piece of this language for the chosen voice."""
        if lang == "en" or lang is None and base.voice_id == common.BUILTIN:
            return "espeak", None                      # English is always spoken by eSpeak NG (Great Britain, Max)
        if lang is None or lang == base.lang:
            return base.voice_id, base
        for other in (lang + self._suffix(base), lang, lang + "_female"):
            if other in common.installed():
                return other, common.load_voice(other)
        if base.voice_id == common.BUILTIN:
            return "espeak", None
        return base.voice_id, base

    def _getPcm(self, voice_id, v, text, speed, ratio, var, cancelled, blocking=True):
        """float32 sound of the text (None = nothing to say, False = could not start now)."""
        np = self._np
        key = (voice_id, text, round(speed / ratio, 3), round(var, 2), round(ratio, 3))
        pcm = self._cache.get(key)
        if pcm is None:
            pcm = self._diskGet(key)
        if pcm is None:
            if voice_id != "espeak" and not self._computeLock.acquire(blocking):
                return False
            try:
                t0 = time.time()
                if voice_id == "espeak":
                    if cancelled():
                        return None
                    res = espeak_fallback.speak(english.to_espeak(text), speed / ratio, 1.0)
                    if not res:
                        return None
                    rate, raw = res
                    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    n = max(2, int(len(pcm) * 24000.0 / rate))
                    pcm = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.float32)
                    pcm *= 0.9 / max(0.05, float(np.abs(pcm).max()))
                    sr = 24000
                else:
                    pcm = v.synth(text, speed / ratio, var, cancelled)
                    if pcm is None:
                        return None
                    sr = v.sample_rate
                if abs(ratio - 1.0) > 0.01 and voice_id != "espeak":
                    n = max(2, int(len(pcm) / ratio))
                    pcm = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.float32)
                pcm = trim_silence(np, pcm, sr)
                secs = len(pcm) / float(sr)
                if secs > 0.3 and voice_id != "espeak" and not self._prefillBusy:
                    took = time.time() - t0
                    self._rtf = 0.6 * self._rtf + 0.4 * (took / secs)
                    self._spc = 0.7 * self._spc + 0.3 * (secs * speed / max(1, len(text)))
                    log.info("Ninada TTS: %.1f s of speech made in %.2f s" % (secs, took))
            finally:
                if voice_id != "espeak":
                    self._computeLock.release()
            if cancelled():
                return None
            self._diskPut(key, pcm)
        self._cache[key] = pcm
        self._cache.move_to_end(key)
        while len(self._cache) > 80:
            self._cache.popitem(last=False)
        return pcm

    def _speakText(self, text, P, gen):
        """Speak the text in pieces: the first is short (sound starts early), each next one is as long as can be
        calculated while the sound already queued plays. Words of another language (English inside Malayalam
        text, numbers) are spoken by that language's voice. A slow computer waits a little before the first
        sound, and then speaks on without stopping."""
        speed = 2.0 ** ((P["rate"] - 50) / 35.0)
        ratio = 2.0 ** ((P["pitch"] - 50) / 100.0)
        var = max(0.0, P["var"] / 50.0)
        gain = (P["vol"] / 100.0) ** 1.6
        pause_scale = P["gap"] / 50.0
        cancelled = lambda: gen != self._gen
        text = pron.apply(text)                               # the editable pronunciation dictionary
        names = english.symbol_names(text)
        if names:                                              # only symbols (typing): say their names
            text = names
        base = common.load_voice(P["voice"])
        est_total = len(text) * self._spc / speed
        need = 0.0 if self._rtf * 1.3 <= 1.0 else max(0.0, est_total * (1.0 - 1.0 / (self._rtf * 1.3)))
        held, made, started = [], 0.0, False
        rest, first = text, True

        def emit(rate, pcm, g):
            nonlocal made, started
            if started:
                self._feedFloat(rate, pcm, g)
                return
            held.append((rate, pcm, g))
            made += len(pcm) / float(rate)
            queued = max(0.0, self._playEnd - time.time())            # sound of the earlier text is still playing
            if made + queued >= need:
                for r, p_, g_ in held:
                    self._feedFloat(r, p_, g_)
                del held[:]
                started = True

        while rest and not cancelled():
            queued = max(0.0, self._playEnd - time.time())
            if first and queued < 0.3:
                max_chars = 36
            else:
                lead = queued if started or first else made + queued
                max_chars = int(max(0.5, lead) * 0.85 / (max(0.15, self._rtf) * self._spc / speed))
                max_chars = max(30, min(100, max_chars))          # long pieces make the voice worse
            first = False
            piece, pause, rest = base.take(rest, max_chars)
            if not piece:
                continue
            jobs = []                              # (voice id, voice, text, finished sound or a running job)
            for lang, seg in scripts.split_languages(piece, base.lang):
                if not seg.strip() or cancelled():
                    continue
                if lang != "en":
                    seg = numbers.expand(seg, lang)            # 63 -> the words of the language
                voice_id, v = self._voiceForLang(base, lang)
                if voice_id == "espeak":               # made by another program, at the same time as the rest
                    jobs.append((voice_id, v, self._pool.submit(self._getPcm, voice_id, v, seg, speed, ratio, var,
                                                                   cancelled)))
                else:
                    jobs.append((voice_id, v, seg))
            for voice_id, v, job in jobs:
                if cancelled():
                    break
                try:
                    pcm = job.result() if voice_id == "espeak" else self._getPcm(voice_id, v, job, speed, ratio, var,
                                                                                  cancelled)
                except Cancelled:
                    return
                if pcm is None or pcm is False:
                    continue
                emit(24000 if voice_id == "espeak" else v.sample_rate, pcm, gain)
            gap = pause * pause_scale / max(0.6, speed ** 0.5)
            if gap > 0 and not cancelled():
                emit(base.sample_rate, base.silence(gap, seed=len(piece)), 1.0)
        if held and not cancelled():
            for r, p_, g_ in held:
                self._feedFloat(r, p_, g_)

    # ---- letters, digits and common words, made ready while nothing is being spoken
    def _prefillLoop(self, voice_id):
        time.sleep(15)                                              # let NVDA and the voice settle first
        while self._alive and voice_id == self._voice:
            sig = (voice_id, self._rate, self._pitch, self._variation, tuple(common.installed()))
            if sig != self._prefilled:
                if time.time() - self._lastSpeak < 8:
                    time.sleep(2)
                    continue
                self._prefilled = sig
                self._prefillOnce(voice_id)
            time.sleep(5)

    def _prefillOnce(self, voice_id):
        base = common.load_voice(voice_id)
        speed = 2.0 ** ((self._rate - 50) / 35.0)
        ratio = 2.0 ** ((self._pitch - 50) / 100.0)
        var = max(0.0, self._variation / 50.0)
        own = "hi" if base.lang in scripts.DEVANAGARI else base.lang
        items = []
        for lo, hi, lang in scripts._RANGES:
            if lang == own:
                items += [(chr(cp), base.lang) for cp in range(lo, hi + 1) if chr(cp).isalpha()]
        items += [(t, "en") for t in self._COMMON]
        cancelled = lambda: self._stopPrefill or not self._alive or voice_id != self._voice
        for text, lang in items:
            while self._alive and (time.time() - self._lastSpeak < 8 or not self._q.empty()):
                time.sleep(1.0)
            if not self._alive or voice_id != self._voice:
                return
            voice, v = self._voiceForLang(base, lang)
            self._stopPrefill = False
            self._prefillBusy = True
            try:
                self._getPcm(voice, v, text, speed, ratio, var, cancelled, blocking=False)
            except Cancelled:
                pass
            except Exception:
                log.error("Ninada TTS: preparing a sound failed", exc_info=True)
            finally:
                self._prefillBusy = False
            time.sleep(0.1)
        log.info("Ninada TTS: letters and common words are ready")
