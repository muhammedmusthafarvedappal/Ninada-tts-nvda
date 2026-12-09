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

from ._ninada import common
from ._ninada.voice import Cancelled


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
        if not common.ready():
            msg = "Ninada TTS needs numpy and onnxruntime, which have not been downloaded yet. Open the NVDA menu, Tools, Ninada voices."
            log.error(msg)
            raise RuntimeError(msg)
        self._np = common.import_numpy()
        self._ready = common.installed()
        if not self._ready:
            msg = "No Ninada voice has been downloaded yet. Open the NVDA menu, Tools, Ninada voices."
            log.error(msg)
            raise RuntimeError(msg)
        last = common.get_last_voice()
        self._voice = last or self._ready[0]
        common.set_last_voice(self._voice)
        self._rate = 50
        self._pitch = 50
        self._volume = 100
        self._variation = 50
        self._gap = 50
        self._cache = OrderedDict()
        self._rtf = 0.5            # seconds of work per second of speech (measured while speaking)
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
            v.synth("a", 1.0, 1.0)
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
    def _voiceFor(self, voice, piece):
        """The voice for the piece: the language Ninada finds in the text, in the same gender, if downloaded."""
        v = common.load_voice(voice)
        lang = v.target_lang(piece)
        if lang != v.lang:
            other = lang + ("_female" if v.gender == "female" else "")
            if other in common.installed():
                return other, common.load_voice(other)
        return voice, v

    def _speakText(self, text, P, gen):
        """Speak the text in pieces. The first piece is short (sound starts early); each next piece is as long
        as can be calculated while the sound already queued is playing, so that nothing is cut in the middle.
        If the computer is slower than the speech, the first sound waits until the rest can be finished in time."""
        np = self._np
        speed = 2.0 ** ((P["rate"] - 50) / 35.0)
        ratio = 2.0 ** ((P["pitch"] - 50) / 100.0)
        var = max(0.0, P["var"] / 50.0)
        gain = (P["vol"] / 100.0) ** 1.6
        pause_scale = P["gap"] / 50.0
        cancelled = lambda: gen != self._gen
        base = common.load_voice(P["voice"])
        est_total = len(text) * self._spc / speed
        need = 0.0 if self._rtf * 1.15 <= 1.0 else max(0.0, est_total * (1.0 - 1.0 / (self._rtf * 1.15)))
        held, made, started = [], 0.0, False
        rest, first = text, True

        def emit(rate, pcm, g):
            nonlocal made, started
            if started:
                self._feedFloat(rate, pcm, g)
                return
            held.append((rate, pcm, g))
            made += len(pcm) / float(rate)
            if made >= need:
                for r, p_, g_ in held:
                    self._feedFloat(r, p_, g_)
                del held[:]
                started = True

        while rest and not cancelled():
            if first:
                max_chars = 36
            else:
                lead = max(0.0, self._playEnd - time.time()) if started else made
                max_chars = int(max(0.5, lead) * 0.85 / (max(0.15, self._rtf) * self._spc / speed))
                max_chars = max(30, min(150, max_chars))
            piece, pause, rest = base.take(rest, max_chars)
            first = False
            if not piece:
                continue
            voice_id, v = self._voiceFor(P["voice"], piece)
            key = (voice_id, piece, round(speed / ratio, 3), round(var, 2), round(ratio, 3))
            pcm = self._cache.get(key)
            if pcm is None:
                pcm = self._diskGet(key)
            try:
                if pcm is None:
                    t0 = time.time()
                    pcm = v.synth(piece, speed / ratio, var, cancelled)
                    if pcm is None:
                        continue
                    if abs(ratio - 1.0) > 0.01:
                        n = max(2, int(len(pcm) / ratio))
                        pcm = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.float32)
                    secs = len(pcm) / float(v.sample_rate)
                    if secs > 0.3:
                        took = time.time() - t0
                        self._rtf = 0.6 * self._rtf + 0.4 * (took / secs)
                        self._spc = 0.7 * self._spc + 0.3 * (secs * speed / max(1, len(piece)))
                        log.info("Ninada TTS: %.1f s of speech made in %.2f s" % (secs, took))
                    if cancelled():
                        return
                    self._diskPut(key, pcm)
                self._cache[key] = pcm
                self._cache.move_to_end(key)
                while len(self._cache) > 60:
                    self._cache.popitem(last=False)
            except Cancelled:
                return
            emit(v.sample_rate, pcm, gain)
            gap = pause * pause_scale / max(0.6, speed ** 0.5)
            if gap > 0 and not cancelled():
                emit(v.sample_rate, v.silence(gap, seed=len(piece)), 1.0)
        if held and not cancelled():
            for r, p_, g_ in held:
                self._feedFloat(r, p_, g_)
