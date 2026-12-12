# -*- coding: utf-8 -*-
"""One Ninada voice (a mobile ONNX model of one language and gender)."""
import math
import os
import re

from . import common


class Cancelled(Exception):
    pass


def trim_silence(np, pcm, sr, keep=0.03):
    """Cut the silence at the beginning and the end of a piece (the model adds some): no gaps between pieces."""
    if pcm is None or len(pcm) < sr * 0.1:
        return pcm
    a = np.abs(pcm)
    thr = max(0.004, 0.02 * float(a.max()))
    idx = np.nonzero(a > thr)[0]
    if len(idx) == 0:
        return pcm
    k = int(keep * sr)
    return pcm[max(0, idx[0] - k):min(len(pcm), idx[-1] + k)]


class EspeakVoice(object):
    """The built-in English (Great Britain) voice: eSpeak NG, variant Max. It needs no download."""

    def __init__(self):
        self.voice_id = common.BUILTIN
        self.lang = "en"
        self.gender = "male"
        self.nvda_lang = "en_GB"
        self.sample_rate = 24000
        self.np = common.import_numpy()

    def abort(self):
        pass

    def target_lang(self, piece):
        return "en"

    def silence(self, seconds, seed=1337):
        return self.np.zeros(int(seconds * self.sample_rate), dtype=self.np.float32)

    take = staticmethod(lambda text, max_chars: NinadaVoice.take(text, max_chars))


class NinadaVoice(object):
    def __init__(self, voice_id):
        info = common.voice_info(voice_id)
        self.voice_id = voice_id
        self.lang = info[1]
        self.gender = info[2]
        self.nvda_lang = info[4]
        self.np = common.import_numpy()
        ort = common.import_onnxruntime()
        if ort is None:
            raise RuntimeError("onnxruntime is not available")
        common.add_ninada_path()
        import ninada.g2p as g2p
        import ninada.studio_g2p as sg
        import ninada.engine as eng
        self._text_to_ids = g2p.text_to_ids
        self._studio_ids = sg.studio_text_to_ids
        self._pronounceable = eng._has_pronounceable_content
        self._dc = eng.apply_dc_blocker_1pole
        self._room = eng.generate_room_tone
        self.sample_rate = eng.SAMPLE_RATE
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(os.environ.get("NINADA_ORT_THREADS", max(1, min(8, (os.cpu_count() or 2) - 1))))
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(common.model_path(voice_id), opts, providers=["CPUExecutionProvider"])
        self._names = [i.name for i in self.session.get_inputs()]
        self._ort = ort
        self._run_options = None
        self._dc_state = (0.0, 0.0)

    def abort(self):
        o = self._run_options
        if o is not None:
            o.terminate = True

    def target_lang(self, piece):
        """The language Ninada finds in the text (a Hindi voice may be given English words)."""
        try:
            return self._text_to_ids(piece, lang=self.lang)["lang"]
        except Exception:
            return self.lang

    def synth(self, piece, rate=1.0, variation=1.0, cancel=None):
        """float32 array of 24 kHz sound for one sentence or clause (None when there is nothing to say)."""
        np = self.np
        parsed = self._text_to_ids(piece, lang=self.lang)
        if not self._pronounceable(parsed):
            return None
        ids, _lc, _ = self._studio_ids(piece, lang=parsed["lang"])
        if cancel and cancel():
            raise Cancelled()
        eff = max(0.45, min(2.5, float(rate)))
        noise = (0.56 if self.lang == "en" else 0.40) * max(0.0, min(2.0, variation))
        noise = max(0.0, min(1.2, noise))
        noise_dp = min(0.80, noise * 1.10) if self.lang == "en" else 0.0
        scales = np.asarray([1.0 / eff, noise, noise_dp], dtype=np.float32)
        feed = {"input_ids": np.asarray([ids], dtype=np.int64), "scales": scales}
        self._run_options = self._ort.RunOptions()
        try:
            out = self.session.run(None, feed, self._run_options)
        except Exception:
            if self._run_options is not None and getattr(self._run_options, "terminate", False):
                raise Cancelled()
            raise
        pcm = np.asarray(out[0], dtype=np.float32).reshape(-1).copy()
        self._raw_len = len(pcm)
        pcm, self._dc_state = self._dc(pcm, r=0.9965, state=self._dc_state)
        n = len(pcm)
        if n > 0:
            mean = float(np.mean(pcm))
            if abs(mean) > 1e-6:
                k = np.arange(n, dtype=np.float32)
                pcm = (pcm - mean * (1.0 - np.cos(2.0 * math.pi * (k + 0.5) / float(n)))).astype(np.float32)
        if n > 192:
            pcm[:192] *= 0.5 * (1.0 - np.cos(math.pi * np.arange(192, dtype=np.float32) / 191.0))
        if n > 256:
            pcm[-256:] *= 0.5 * (1.0 + np.cos(math.pi * np.arange(256, dtype=np.float32) / 255.0))
        hi, lo = pcm > 0.96, pcm < -0.96
        if hi.any():
            pcm[hi] = 0.96 + 0.03 * np.tanh((pcm[hi] - 0.96) / 0.04)
        if lo.any():
            pcm[lo] = -0.96 - 0.03 * np.tanh((-pcm[lo] - 0.96) / 0.04)
        return pcm

    def silence(self, seconds, seed=1337):
        n = int(seconds * self.sample_rate)
        return self._room(num_samples=n, seed=seed) if n > 0 else self.np.zeros(0, dtype=self.np.float32)

    @staticmethod
    def take(text, max_chars):
        """Cut the next piece (at most max_chars long, at a sentence end, a comma or a space) off the text.
        Returns (piece, pause in seconds, the rest)."""
        text = text.strip()
        if len(text) <= max_chars:
            cut = len(text)
        else:
            window = text[:max_chars + 1]
            cut = -1
            for pos in range(len(window) - 1, 17, -1):                  # a sentence end first
                if window[pos - 1] in ".!?\u0964\u0965;:\n":
                    cut = pos
                    break
            if cut < 0:
                for pos in range(len(window) - 1, 17, -1):              # then a comma
                    if window[pos - 1] in ",\u060c":
                        cut = pos
                        break
            if cut < 0:
                sp = window.rfind(" ", 18)
                cut = sp if sp > 0 else max_chars
        piece = text[:cut].strip()
        end = piece[-1:] if piece else ""
        pause = 0.14 if end in ".!?\u0964\u0965" else (0.08 if end in ";:\n" else (0.0 if end == "," else 0.0))
        return piece, pause, text[cut:].strip()

    # (old) sentences and clauses: a short first piece (sound starts early), longer ones afterwards
    @staticmethod
    def pieces(text, first=44, limit=150):
        out = []
        for m in re.finditer(r"[^.!?\u0964\u0965;:\n]+[.!?\u0964\u0965;:\n]*", text):
            s = m.group(0).strip()
            if not s:
                continue
            end = s[-1]
            pause = 0.14 if end in ".!?\u0964\u0965" else (0.08 if end in ";:" else 0.0)
            while len(s) > limit:
                cut = max(s.rfind(",", 0, limit), s.rfind("\u060c", 0, limit))
                if cut < 30:
                    cut = s.rfind(" ", 0, limit)
                cut = cut + 1 if cut >= 30 else limit
                out.append((s[:cut].strip(), 0.03))
                s = s[cut:].strip()
            if s:
                out.append((s, pause))
        if out and len(out[0][0]) > first + 16:
            s, pause = out[0]
            cut = max(s.rfind(",", 0, first + 10), s.rfind(" ", 0, first + 6))
            if cut >= 16:
                cut = cut + 1 if s[cut] == "," else cut
                out[0:1] = [(s[:cut].strip(), 0.02), (s[cut:].strip(), pause)]
        return out
