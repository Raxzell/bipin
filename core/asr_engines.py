"""Speech-to-text engines (Strategy pattern).

Every engine takes Bipin audio (float32, mono, 16 kHz) and returns words in the
ASR contract::

    [{"word": str, "start": float, "end": float, "confidence": float}]

``start`` / ``end`` are seconds in *stream time*: pass ``offset`` (the stream time of
``audio[0]``) so timestamps line up with the ring buffer.

Engines never raise on missing setup. Call :meth:`ASREngine.status` first; if it is
not ready, :meth:`ASREngine.transcribe` returns ``[]`` and the status message can be
shown in the UI as-is.
"""

from __future__ import annotations

import copy
import io
import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from core import SAMPLE_RATE

Word = dict[str, object]

_PUNCT = re.compile(r"[^\w'\-]+", flags=re.UNICODE)


@dataclass(frozen=True)
class EngineStatus:
    """Readiness of an engine for the UI status line."""

    ready: bool
    message: str


def clean_word(text: str) -> str:
    """Strip punctuation and spaces that ASR engines attach to words."""
    return _PUNCT.sub("", text).strip("-'").strip()


def make_word(word: str, start: float, end: float, confidence: float) -> Optional[Word]:
    """Build one contract-shaped word dict, or ``None`` if the word is empty."""
    w = clean_word(word)
    if not w:
        return None
    return {"word": w, "start": round(float(start), 3), "end": round(float(end), 3),
            "confidence": round(float(min(max(confidence, 0.0), 1.0)), 3)}


# --------------------------------------------------------------------------- #
# Hallucination clean-up (Whisper repetition loops)
# --------------------------------------------------------------------------- #
_CHAR_LOOP = re.compile(r"(.{1,6}?)\1{3,}", flags=re.IGNORECASE)
MAX_LOOP_LEN = 20
MAX_REPEATS = 3


def is_char_loop(word: str) -> bool:
    """True for a long token made of one short unit repeated (``"hahahahaha..."``)."""
    w = str(word)
    if len(w) <= MAX_LOOP_LEN:
        return False
    m = _CHAR_LOOP.search(w)
    return bool(m and len(m.group(0)) >= 0.6 * len(w))


def drop_char_loops(words: list[Word]) -> list[Word]:
    """Remove tokens longer than 20 characters that are one repeated syllable."""
    return [w for w in words if not is_char_loop(str(w["word"]))]


def collapse_repeats(words: list[dict], max_repeats: int = MAX_REPEATS,
                     max_n: int = 3) -> list[dict]:
    """Collapse a 1-3 word phrase repeated more than ``max_repeats`` times in a row.

    ``"di bawah di bawah di bawah di bawah"`` becomes ``"di bawah"``. The kept copy
    keeps the first copy's times and is marked ``censored`` if any copy was.
    Runs of ``max_repeats`` or fewer are left alone (real speech repeats too).
    """
    out = [dict(w) for w in words]
    key = [str(w["word"]).lower() for w in out]
    for n in range(max_n, 0, -1):
        i, res, rkey = 0, [], []
        while i < len(out):
            phrase = key[i:i + n]
            runs = 1
            if len(phrase) == n:
                while key[i + runs * n:i + (runs + 1) * n] == phrase:
                    runs += 1
            if runs > max_repeats:
                block = out[i:i + runs * n]
                kept = [dict(w) for w in out[i:i + n]]
                if any(w.get("censored") for w in block):
                    for w in kept:
                        w["censored"] = True
                res.extend(kept)
                rkey.extend(phrase)
                i += runs * n
            else:
                res.append(out[i])
                rkey.append(key[i])
                i += 1
        out, key = res, rkey
    return out


class ASREngine(ABC):
    """Common interface for all speech recognizers.

    Args:
        language: ISO code (``"id"``, ``"en"``) or ``None`` for auto-detect where supported.
    """

    name: str = "ASR engine"

    def __init__(self, language: Optional[str] = "id") -> None:
        self.language = language

    def with_language(self, language: Optional[str]) -> "ASREngine":
        """Shallow copy that shares the loaded model but uses another language.

        Lets the UI cache one model per size and still switch id / en / auto freely.
        """
        clone = copy.copy(self)
        clone.language = language
        return clone

    @abstractmethod
    def status(self) -> EngineStatus:
        """Report whether the engine can transcribe right now."""

    @abstractmethod
    def _transcribe(self, audio: np.ndarray) -> list[Word]:
        """Engine-specific transcription with timestamps relative to ``audio[0]``."""

    def transcribe(self, audio: np.ndarray, offset: float = 0.0) -> list[Word]:
        """Transcribe ``audio`` and shift timestamps by ``offset`` seconds.

        Returns ``[]`` when the engine is not ready or the audio is too short.
        """
        if audio.size < int(0.1 * SAMPLE_RATE) or not self.status().ready:
            return []
        words = drop_char_loops(self._transcribe(np.ascontiguousarray(audio, dtype=np.float32)))
        if offset:
            for w in words:
                w["start"] = round(float(w["start"]) + offset, 3)
                w["end"] = round(float(w["end"]) + offset, 3)
        return words


# --------------------------------------------------------------------------- #
# Faster-Whisper (default)
# --------------------------------------------------------------------------- #
class FasterWhisperEngine(ASREngine):
    """CTranslate2 Whisper with word timestamps.

    The model downloads from Hugging Face on first use and is then cached.

    Args:
        model_size: ``"tiny"`` or ``"base"`` (any faster-whisper size also works).
        compute_type: ``"int8"`` for CPU; ``"int8_float16"`` / ``"float16"`` on CUDA.
        device: ``"cpu"``, ``"cuda"`` or ``"auto"``.
        language: ``"id"``, ``"en"`` or ``None`` (auto-detect).
        beam_size: 1 is fastest; higher is more accurate.
        initial_prompt: Optional text that biases decoding, e.g. a few blacklist words.
    """

    name = "Faster-Whisper"
    SIZES: tuple[str, ...] = ("tiny", "base")

    def __init__(self, model_size: str = "tiny", compute_type: str = "int8",
                 device: str = "cpu", language: Optional[str] = "id", beam_size: int = 1,
                 initial_prompt: Optional[str] = None) -> None:
        super().__init__(language)
        self.model_size = model_size
        self.compute_type = compute_type
        self.device = device
        self.beam_size = int(beam_size)
        self.initial_prompt = initial_prompt
        self._model = None
        self._error: Optional[str] = None
        self._load()

    def _load(self) -> None:
        try:
            from faster_whisper import WhisperModel
        except Exception:  # noqa: BLE001
            self._error = "faster-whisper is not installed. Run: pip install faster-whisper"
            return
        try:
            self._model = WhisperModel(self.model_size, device=self.device,
                                       compute_type=self.compute_type)
        except Exception as err:  # noqa: BLE001 - offline first run, bad compute type, ...
            self._error = (f"Could not load Whisper '{self.model_size}' ({self.compute_type}). "
                           f"The first run needs internet to download it. Detail: {err}")

    def status(self) -> EngineStatus:
        if self._model is None:
            return EngineStatus(False, self._error or "Model not loaded.")
        return EngineStatus(True, f"Whisper {self.model_size} / {self.compute_type} "
                                  f"on {self.device} is ready.")

    def _transcribe(self, audio: np.ndarray) -> list[Word]:
        segments, _info = self._model.transcribe(
            audio, language=self.language, beam_size=self.beam_size, word_timestamps=True,
            vad_filter=False, condition_on_previous_text=False,
            initial_prompt=self.initial_prompt, without_timestamps=False,
            # Anti-loop: only a too-repetitive decode (compression ratio > 2.2) is
            # retried once at 0.2; repeated tokens are penalised. The log-prob
            # retry is off: Whisper tiny is often unsure, and that retry made
            # results random and slower (about +300 ms) without fixing loops.
            compression_ratio_threshold=2.2, repetition_penalty=1.15,
            log_prob_threshold=None, temperature=(0.0, 0.2),
        )
        words: list[Word] = []
        for seg in segments:
            for w in seg.words or []:
                item = make_word(w.word, w.start, w.end, w.probability)
                if item:
                    words.append(item)
        return words


# --------------------------------------------------------------------------- #
# Vosk (offline, Kaldi)
# --------------------------------------------------------------------------- #
class VoskEngine(ASREngine):
    """Offline Kaldi recognizer. Needs an unzipped model folder.

    Download e.g. ``vosk-model-small-en-us-0.15`` or an Indonesian model from
    https://alphacephei.com/vosk/models and put it in ``models/``.

    Args:
        model_path: Folder of the unzipped model. If ``None``, the first
            ``models/vosk-model*`` folder next to this project is used, or the
            ``VOSK_MODEL_PATH`` environment variable.
        language: Informational only; the model decides the language.
    """

    name = "Vosk"

    def __init__(self, model_path: Optional[str] = None, language: Optional[str] = "id") -> None:
        super().__init__(language)
        self.model_path: Optional[Path] = self._resolve(model_path)
        self._model = None
        self._error: Optional[str] = None
        self._load()

    @staticmethod
    def _resolve(model_path: Optional[str]) -> Optional[Path]:
        if model_path:
            return Path(model_path)
        env = os.environ.get("VOSK_MODEL_PATH")
        if env:
            return Path(env)
        models_dir = Path(__file__).resolve().parent.parent / "models"
        found = sorted(models_dir.glob("vosk-model*")) if models_dir.is_dir() else []
        return next((p for p in found if p.is_dir()), None)

    def _load(self) -> None:
        try:
            import vosk
        except Exception:  # noqa: BLE001
            self._error = "Vosk is not installed. Run: pip install vosk"
            return
        if self.model_path is None or not self.model_path.is_dir():
            where = self.model_path or "models/vosk-model-..."
            self._error = (f"No Vosk model found at {where}. Download a model from "
                           "alphacephei.com/vosk/models and unzip it into the models folder.")
            return
        try:
            vosk.SetLogLevel(-1)
            self._model = vosk.Model(str(self.model_path))
        except Exception as err:  # noqa: BLE001
            self._error = f"Vosk could not open the model folder: {err}"

    def status(self) -> EngineStatus:
        if self._model is None:
            return EngineStatus(False, self._error or "Model not loaded.")
        return EngineStatus(True, f"Vosk model '{self.model_path.name}' is ready.")

    def _transcribe(self, audio: np.ndarray) -> list[Word]:
        import vosk

        rec = vosk.KaldiRecognizer(self._model, SAMPLE_RATE)
        rec.SetWords(True)
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
        results: list[dict] = []
        step = SAMPLE_RATE * 2  # 1 s of int16 per feed
        for i in range(0, len(pcm), step):
            if rec.AcceptWaveform(pcm[i:i + step]):
                results.append(json.loads(rec.Result()))
        results.append(json.loads(rec.FinalResult()))

        words: list[Word] = []
        for res in results:
            for w in res.get("result", []):
                item = make_word(w.get("word", ""), w.get("start", 0.0),
                                 w.get("end", 0.0), w.get("conf", 1.0))
                if item:
                    words.append(item)
        return words


# --------------------------------------------------------------------------- #
# Cloud API (Deepgram)
# --------------------------------------------------------------------------- #
class CloudAPIEngine(ASREngine):
    """Deepgram pre-recorded REST adapter.

    Each call sends one buffer window as WAV. Network round-trip adds latency, so
    keep the buffer delay at 3 s or more with this engine.

    Args:
        api_key: Deepgram key; falls back to the ``DEEPGRAM_API_KEY`` environment variable.
        provider: Only ``"deepgram"`` is implemented in v0.1.
        model: Deepgram model name.
        language: ``"id"``, ``"en"``, ...
        timeout: HTTP timeout in seconds.
    """

    name = "Cloud API"
    ENDPOINT = "https://api.deepgram.com/v1/listen"

    def __init__(self, api_key: Optional[str] = None, provider: str = "deepgram",
                 model: str = "nova-2", language: Optional[str] = "id",
                 timeout: float = 10.0) -> None:
        super().__init__(language)
        self.api_key = (api_key or os.environ.get("DEEPGRAM_API_KEY", "")).strip()
        self.provider = provider.lower()
        self.model = model
        self.timeout = float(timeout)
        self.last_error: Optional[str] = None

    def status(self) -> EngineStatus:
        if self.provider != "deepgram":
            return EngineStatus(False, f"Provider '{self.provider}' is not supported yet.")
        try:
            import requests  # noqa: F401
        except Exception:  # noqa: BLE001
            return EngineStatus(False, "The requests package is missing. Run: pip install requests")
        if not self.api_key:
            return EngineStatus(False, "Add a Deepgram API key to use the cloud engine.")
        if self.last_error:
            return EngineStatus(True, f"Deepgram is set up. Last request failed: {self.last_error}")
        return EngineStatus(True, f"Deepgram {self.model} is set up.")

    @staticmethod
    def _wav_bytes(audio: np.ndarray) -> bytes:
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def _transcribe(self, audio: np.ndarray) -> list[Word]:
        import requests

        params = {"model": self.model, "punctuate": "false", "smart_format": "false",
                  "profanity_filter": "false"}
        if self.language:
            params["language"] = self.language
        try:
            resp = requests.post(
                self.ENDPOINT, params=params, data=self._wav_bytes(audio), timeout=self.timeout,
                headers={"Authorization": f"Token {self.api_key}", "Content-Type": "audio/wav"},
            )
        except requests.RequestException as err:
            self.last_error = f"network error ({err.__class__.__name__})"
            return []
        if resp.status_code == 401:
            self.last_error = "the API key was rejected (401)"
            return []
        if resp.status_code >= 400:
            self.last_error = f"HTTP {resp.status_code}"
            return []
        self.last_error = None

        try:
            alt = resp.json()["results"]["channels"][0]["alternatives"][0]
        except (KeyError, IndexError, ValueError):
            return []
        words: list[Word] = []
        for w in alt.get("words", []):
            item = make_word(w.get("word", ""), w.get("start", 0.0), w.get("end", 0.0),
                             w.get("confidence", 1.0))
            if item:
                words.append(item)
        return words


ENGINES: dict[str, type[ASREngine]] = {
    FasterWhisperEngine.name: FasterWhisperEngine,
    VoskEngine.name: VoskEngine,
    CloudAPIEngine.name: CloudAPIEngine,
}
"""UI label -> engine class."""
