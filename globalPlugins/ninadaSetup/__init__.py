# -*- coding: utf-8 -*-
"""Ninada voice manager: search, choose a voice (language and gender), download or delete it."""
import hashlib
import importlib
import json
import os
import struct
import sys
import threading
import time
import urllib.request
import zipfile

import globalPluginHandler
import gui
import ui
import wx
from logHandler import log

from synthDrivers._ninada import common
from synthDrivers._ninada import render

PYPI_URL = os.environ.get("NINADA_PYPI_URL", "https://pypi.org/pypi/%s/json")
_UA = {"User-Agent": "NVDA-NinadaTTS-manager"}


# ----------------------------------------------------------------------- downloading
def _fetch(url, dest, report, cancel=lambda: False, expected=0):
    resp = urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=60)
    total = int(resp.headers.get("Content-Length") or 0) or expected
    got = 0
    part = dest + ".part"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(part, "wb") as f:
        while True:
            if cancel():
                raise RuntimeError("cancelled")
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total:
                report(min(1.0, got / float(total)))
    os.replace(part, dest)
    return got


def install_wheel(package, top_dirs, check, report, cancel=lambda: False):
    with urllib.request.urlopen(urllib.request.Request(PYPI_URL % package, headers=_UA), timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    tag = "cp%d%d-cp%d%d-win_amd64" % (sys.version_info[0], sys.version_info[1],
                                        sys.version_info[0], sys.version_info[1])
    if struct.calcsize("P") != 8:
        raise RuntimeError("only 64-bit NVDA is supported")
    entry = next((f for f in data["urls"] if tag in f["filename"] and f["filename"].endswith(".whl")), None)
    if entry is None:
        raise RuntimeError("no %s build for %s was found on PyPI" % (package, tag))
    tmp = os.path.join(common.DATA, package + ".whl")
    _fetch(entry["url"], tmp, lambda f: report(0.9 * f), cancel)
    sha = hashlib.sha256()
    with open(tmp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    want = entry.get("digests", {}).get("sha256")
    if want and sha.hexdigest() != want:
        os.remove(tmp)
        raise RuntimeError("the %s download is corrupt, please try again" % package)
    os.makedirs(common.LIB, exist_ok=True)
    with zipfile.ZipFile(tmp) as z:
        for n in z.namelist():
            if n.startswith(top_dirs):
                z.extract(n, common.LIB)
    os.remove(tmp)
    importlib.invalidate_caches()
    report(1.0)
    if not check():
        raise RuntimeError("%s was downloaded but NVDA cannot load it (see the NVDA log)" % package)


def _own(package):
    return os.path.isdir(os.path.join(common.LIB, package))


def install_own_libraries(report=lambda f, t="": None):
    """numpy and onnxruntime into the folder of this add-on (the ones of other add-ons are not relied upon)."""
    if not _own("numpy"):
        install_wheel("numpy", ("numpy/", "numpy.libs/"), _numpy_ok, lambda f: report(0.4 * f, "numpy"))
    if not _own("onnxruntime"):
        install_wheel("onnxruntime", ("onnxruntime/",), lambda: common.import_onnxruntime() is not None,
                      lambda f: report(0.4 + 0.6 * f, "onnxruntime"))


def _numpy_ok():
    try:
        common.import_numpy()
        return True
    except Exception:
        return False


def download_voice(voice_id, report, cancel=lambda: False):
    """numpy and onnxruntime if they are missing, then the model. report(fraction, text)."""
    info = common.voice_info(voice_id)
    need_np = not _own("numpy")                  # always its own copy: other add-ons may be removed one day
    need_ort = not _own("onnxruntime")
    w_np = 0.05 if need_np else 0.0
    w_ort = 0.10 if need_ort else 0.0
    done = 0.0
    if need_np:
        install_wheel("numpy", ("numpy/", "numpy.libs/"), _numpy_ok,
                      lambda f: report(w_np * f, "Downloading numpy"), cancel)
        done = w_np
    if need_ort:
        install_wheel("onnxruntime", ("onnxruntime/",), lambda: common.import_onnxruntime() is not None,
                      lambda f, b=done: report(b + w_ort * f, "Downloading onnxruntime"), cancel)
        done += w_ort
    fname = voice_id + ".onnx"
    dest = common.model_path(voice_id)
    got = _fetch(common.HF_BASE + fname, dest,
                 lambda f: report(done + (1.0 - done) * f, "Downloading " + info[3]), cancel, expected=info[5])
    if not common._complete(voice_id):
        try:
            os.remove(dest)
        except OSError:
            pass
        raise RuntimeError("the voice file is incomplete (%d of %d bytes)" % (got, info[5]))
    report(1.0, "Finished")


# ----------------------------------------------------------------------- dialogs
class ProgressDialog(wx.Dialog):
    def __init__(self, parent):
        super().__init__(parent, title="Downloading voice", style=wx.CAPTION)
        sizer = wx.BoxSizer(wx.VERTICAL)
        self.status = wx.StaticText(self, label="Starting...")
        self.gauge = wx.Gauge(self, range=100, size=(360, 22))
        sizer.Add(self.status, 0, wx.ALL, 10)
        sizer.Add(self.gauge, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM | wx.EXPAND, 10)
        self.SetSizerAndFit(sizer)
        self.CenterOnScreen()
        self.Bind(wx.EVT_CLOSE, lambda e: None)
        self._last = -10

    def update(self, fraction, text):
        pct = int(max(0.0, min(1.0, fraction)) * 100)
        self.gauge.SetValue(pct)
        self.status.SetLabel("%s: %d percent" % (text, pct))
        if pct - self._last >= 10 or pct == 100:
            self._last = pct
            ui.message("%s, %d percent" % (text, pct))


class VoiceManager(wx.Dialog):
    """Search, then the list of voices -> Download / Delete."""

    def __init__(self, parent):
        super().__init__(parent, title="Ninada voices")
        self.all = common.all_voices()
        self.view = list(self.all)
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(wx.StaticText(self, label="&Search (type part of a language name, or male or female):"),
                  0, wx.ALL, 8)
        self.search = wx.TextCtrl(self)
        sizer.Add(self.search, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 8)
        sizer.Add(wx.StaticText(self, label="&Voices:"), 0, wx.LEFT | wx.TOP, 8)
        self.voiceList = wx.ListBox(self, choices=[], style=wx.LB_SINGLE)
        sizer.Add(self.voiceList, 1, wx.EXPAND | wx.ALL, 8)
        row = wx.BoxSizer(wx.HORIZONTAL)
        self.download = wx.Button(self, label="&Download")
        self.delete = wx.Button(self, label="D&elete voice")
        self.close = wx.Button(self, wx.ID_CANCEL, label="&Close")
        for b in (self.download, self.delete, self.close):
            row.Add(b, 0, wx.ALL, 8)
        sizer.Add(row, 0, wx.ALIGN_RIGHT)
        self.SetSizerAndFit(sizer)
        self.SetMinSize((520, 520))
        self.CenterOnScreen()
        self.download.SetDefault()
        self.search.Bind(wx.EVT_TEXT, lambda e: self._onSearch())
        self.voiceList.Bind(wx.EVT_LISTBOX, lambda e: (self._updateButtons(), e.Skip()))
        self.download.Bind(wx.EVT_BUTTON, self._onDownload)
        self.delete.Bind(wx.EVT_BUTTON, self._onDelete)
        self._onSearch()

    def _have(self):
        return set(common.installed())

    def _onSearch(self, keep=None):
        q = self.search.GetValue().strip().lower()
        self.view = [v for v in self.all if not q or q in v[3].lower() or q in v[0]]
        have = self._have()
        self.voiceList.Set(["%s - %s" % (v[3], "downloaded" if v[0] in have else
                                         "not downloaded (%d MB)" % round(v[5] / 1e6)) for v in self.view])
        if self.view:
            ids = [v[0] for v in self.view]
            self.voiceList.SetSelection(ids.index(keep) if keep in ids else 0)
        self._updateButtons()

    def _selected(self):
        i = self.voiceList.GetSelection()
        return self.view[i] if 0 <= i < len(self.view) else None

    def _updateButtons(self):
        v = self._selected()
        self.delete.Show(bool(v) and v[0] in self._have())
        self.Layout()

    def _onDownload(self, evt):
        v = self._selected()
        if not v:
            return
        if v[0] in self._have():
            gui.messageBox("This voice is already downloaded.", "Ninada voices", wx.OK | wx.ICON_INFORMATION)
            return
        progress = ProgressDialog(self)
        result = []

        def report(fraction, text):
            wx.CallAfter(progress.update, fraction, text)

        def worker():
            try:
                download_voice(v[0], report)
                result.append(None)
            except Exception as ex:
                log.error("Ninada voice manager: download failed", exc_info=True)
                result.append(ex)
            finally:
                wx.CallAfter(progress.EndModal, wx.ID_OK)

        threading.Thread(target=worker, daemon=True, name="ninada-download").start()
        progress.ShowModal()
        progress.Destroy()
        if result and result[0] is None:
            gui.messageBox("The voice is ready. Choose Ninada TTS in the NVDA speech settings, then the voice.",
                           "Ninada voices", wx.OK | wx.ICON_INFORMATION)
        else:
            gui.messageBox("The download failed: %s" % (result[0] if result else "unknown error"),
                           "Ninada voices", wx.OK | wx.ICON_ERROR)
        self._onSearch(keep=v[0])
        self.voiceList.SetFocus()

    def _onDelete(self, evt):
        v = self._selected()
        if not v or v[0] not in self._have():
            return
        if gui.messageBox("Do you want to delete the voice %s?" % v[3], "Delete voice",
                          wx.YES_NO | wx.ICON_QUESTION) != wx.YES:
            return
        try:
            os.remove(common.model_path(v[0]))
        except OSError:
            log.error("Ninada voice manager: cannot delete the voice", exc_info=True)
        ui.message("Voice deleted")
        self._onSearch(keep=v[0])
        self.voiceList.SetFocus()


class TextToAudioDialog(wx.Dialog):
    """Paste or type a text, choose the voice, and save it as an audio file in the Downloads folder."""

    def __init__(self, parent):
        super().__init__(parent, title="Ninada - text to audio")
        self.ids = common.installed()
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(wx.StaticText(self, label="&Text (paste it here):"), 0, wx.ALL, 8)
        self.text = wx.TextCtrl(self, style=wx.TE_MULTILINE, size=(520, 240))
        sizer.Add(self.text, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 8)
        sizer.Add(wx.StaticText(self, label="&Voice (language):"), 0, wx.LEFT | wx.TOP, 8)
        self.voice = wx.Choice(self, choices=[common.voice_info(v)[3] for v in self.ids])
        last = common.get_last_voice()
        self.voice.SetSelection(self.ids.index(last) if last in self.ids else 0)
        sizer.Add(self.voice, 0, wx.EXPAND | wx.ALL, 8)
        sizer.Add(wx.StaticText(self, label="S&peed (50 = normal):"), 0, wx.LEFT, 8)
        self.speed = wx.Slider(self, value=50, minValue=0, maxValue=100)
        sizer.Add(self.speed, 0, wx.EXPAND | wx.ALL, 8)
        sizer.Add(wx.StaticText(self, label="Save in &folder (empty: your Downloads folder):"), 0, wx.LEFT, 8)
        folderRow = wx.BoxSizer(wx.HORIZONTAL)
        self.folder = wx.TextCtrl(self)
        self.browse = wx.Button(self, label="&Browse...")
        folderRow.Add(self.folder, 1, wx.EXPAND | wx.RIGHT, 6)
        folderRow.Add(self.browse, 0)
        sizer.Add(folderRow, 0, wx.EXPAND | wx.ALL, 8)
        self.browse.Bind(wx.EVT_BUTTON, self._onBrowse)
        row = wx.BoxSizer(wx.HORIZONTAL)
        self.save = wx.Button(self, label="&Save as audio file")
        self.close = wx.Button(self, wx.ID_CANCEL, label="&Close")
        row.Add(self.save, 0, wx.ALL, 8)
        row.Add(self.close, 0, wx.ALL, 8)
        sizer.Add(row, 0, wx.ALIGN_RIGHT)
        self.SetSizerAndFit(sizer)
        self.CenterOnScreen()
        self.save.SetDefault()
        self.save.Bind(wx.EVT_BUTTON, self._onSave)

    def _onBrowse(self, evt):
        dlg = wx.DirDialog(self, "Choose the folder for the audio file", defaultPath=self.folder.GetValue() or "")
        if dlg.ShowModal() == wx.ID_OK:
            self.folder.SetValue(dlg.GetPath())
        dlg.Destroy()

    def _onSave(self, evt):
        text = self.text.GetValue().strip()
        if not text:
            gui.messageBox("There is no text.", "Ninada - text to audio", wx.OK | wx.ICON_INFORMATION)
            return
        if not self.ids:
            return
        voice_id = self.ids[max(0, self.voice.GetSelection())]
        speed = self.speed.GetValue()
        progress = ProgressDialog(self)
        progress.SetTitle("Making the audio file")
        result = []
        flag = {"cancel": False}

        def report(f):
            wx.CallAfter(progress.update, f, "Making the audio")

        def worker():
            try:
                folder = self.folder.GetValue().strip()
                if folder and not os.path.isdir(folder):
                    folder = ""
                result.append(render.render_to_wav(text, voice_id, speed, report, lambda: flag["cancel"], folder or None))
            except Exception as ex:
                log.error("Ninada text to audio failed", exc_info=True)
                result.append(ex)
            finally:
                wx.CallAfter(progress.EndModal, wx.ID_OK)

        threading.Thread(target=worker, daemon=True, name="ninada-render").start()
        progress.ShowModal()
        progress.Destroy()
        if result and not isinstance(result[0], Exception):
            gui.messageBox("Saved: %s" % result[0], "Ninada - text to audio", wx.OK | wx.ICON_INFORMATION)
        else:
            gui.messageBox("It failed: %s" % (result[0] if result else "unknown error"), "Ninada - text to audio",
                           wx.OK | wx.ICON_ERROR)


class GlobalPlugin(globalPluginHandler.GlobalPlugin):
    def __init__(self):
        super().__init__()
        self._open = False
        tools = gui.mainFrame.sysTrayIcon.toolsMenu
        self._menu = wx.Menu()
        itemVoices = self._menu.Append(wx.ID_ANY, "Voice manager...")
        itemAudio = self._menu.Append(wx.ID_ANY, "Text to audio...")
        itemPron = self._menu.Append(wx.ID_ANY, "Pronunciation dictionary...")
        gui.mainFrame.sysTrayIcon.Bind(wx.EVT_MENU, self._onPron, itemPron)
        self._item = tools.AppendSubMenu(self._menu, "Ninada settings")
        gui.mainFrame.sysTrayIcon.Bind(wx.EVT_MENU, self._onMenu, itemVoices)
        gui.mainFrame.sysTrayIcon.Bind(wx.EVT_MENU, self._onAudio, itemAudio)
        threading.Thread(target=self._preload, daemon=True, name="ninada-preload").start()
        wx.CallLater(8000, self._startupCheck)

    def terminate(self):
        try:
            gui.mainFrame.sysTrayIcon.toolsMenu.Remove(self._item)
        except Exception:
            pass
        super().terminate()

    def _preload(self):
        """The last used voice is made ready when NVDA starts, so that the first speech is not slow."""
        try:
            time.sleep(3)
            voice = common.get_last_voice() or next(iter(common.installed()), None)
            if voice and (voice == common.BUILTIN or common.ready()):
                t0 = time.time()
                v = common.load_voice(voice)
                v.synth("a", 1.0, 1.0)
                log.info("Ninada TTS: the %s voice was made ready in %.1f s" % (voice, time.time() - t0))
        except Exception:
            log.error("Ninada TTS: preparing the voice failed", exc_info=True)

    def _startupCheck(self):
        try:
            if len(common.installed()) > 1 and not (_own("numpy") and _own("onnxruntime")):
                threading.Thread(target=self._ownLibraries, daemon=True, name="ninada-libs").start()
            if len(common.installed()) <= 1 and not self._open:
                if gui.messageBox("Ninada TTS needs a voice from the internet. Open the voice manager now?",
                                  "Ninada TTS", wx.YES_NO | wx.ICON_QUESTION) == wx.YES:
                    self._onMenu(None)
        except Exception:
            log.error("Ninada TTS: startup check failed", exc_info=True)

    def _ownLibraries(self):
        try:
            install_own_libraries()
            log.info("Ninada TTS: its own numpy and onnxruntime are in place")
        except Exception:
            log.error("Ninada TTS: could not make its own copy of numpy and onnxruntime", exc_info=True)

    def _onPron(self, evt):
        from synthDrivers._ninada import pron
        pron._load()                                         # makes the file with its explanation if it is not there
        try:
            os.startfile(pron.PATH)
        except Exception:
            gui.messageBox("The file is: %s" % pron.PATH, "Ninada - pronunciation dictionary")

    def _onAudio(self, evt):
        if self._open:
            return
        self._open = True
        try:
            try:
                gui.mainFrame.prePopup()
            except Exception:
                pass
            dlg = TextToAudioDialog(gui.mainFrame)
            dlg.ShowModal()
            dlg.Destroy()
            try:
                gui.mainFrame.postPopup()
            except Exception:
                pass
        finally:
            self._open = False

    def _onMenu(self, evt):
        if self._open:
            return
        self._open = True
        try:
            try:
                gui.mainFrame.prePopup()
            except Exception:
                pass
            dlg = VoiceManager(gui.mainFrame)
            dlg.ShowModal()
            dlg.Destroy()
            try:
                gui.mainFrame.postPopup()
            except Exception:
                pass
        finally:
            self._open = False
