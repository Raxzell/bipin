"""Streaming censor pipeline: VAD -> ASR -> Matcher -> RingBuffer masking.

One :class:`CensorPipeline` is the single engine behind every input mode of the
Streamlit app. Feed it audio chunks of any length with :meth:`CensorPipeline.process`;
it returns the audio that has finished its delay, already censored.

How timing works::

    stream ──push──> RingBuffer (holds `delay` s) ──pop──> output (censored)
                         │
           every `hop` s ▼  newest `window` s
                VAD ─> ASR ─> Matcher ─> buffer.censor(start, end)

A word that ends at time ``e`` is analysed at most ``hop`` seconds later and must be
masked before it leaves the buffer at ``e + delay``, so ``hop + processing`` has to
stay under ``delay``. Any part that escapes is reported as ``late`` in the log.

Thread safety: every public method takes an internal lock, so a capture thread can
call :meth:`process` while the UI thread calls :meth:`snapshot`. :class:`LiveRunner`
runs a live source on its own thread; for files, call :meth:`CensorPipeline.run`
(or :meth:`process` in your own loop) from the caller's thread.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

import numpy as np

from core import SAMPLE_RATE
from rapidfuzz import fuzz

from core.asr_engines import ASREngine, collapse_repeats
from core.audio_sources import AudioSource
from core.buffer import DEFAULT_DELAY, DEFAULT_PADDING, MaskMode, RingBuffer
from core.matchers import BaseMatcher, normalize
from core.vad import SileroVAD
from utils.audio_metrics import LatencyTracker

# Status labels shown in the UI pill.
STANDBY = "Standby"
LISTENING = "Listening"
SPEECH = "Speech Detected"
CENSORED = "Censored"

DEFAULT_HOP: float = 1.0
DEFAULT_OVERLAP: float = 1.5
CENSORED_HOLD: float = 1.5   # seconds the "Censored" status stays lit after a hit


@dataclass
class LogEntry:
    """One censored word in the Censorship Log."""

    timestamp: float
    word: str
    matched_term: str
    score: float
    start: float
    end: float
    action: str
    late_seconds: float = 0.0

    def as_row(self) -> dict[str, object]:
        """Row for the UI table."""
        action = self.action if self.late_seconds <= 1e-6 else f"{self.action} (late {self.late_seconds:.2f}s)"
        return {"Timestamp": round(self.timestamp, 2), "Detected Word": self.word,
                "Matched Term": self.matched_term, "Similarity (%)": round(self.score, 1),
                "Action": action}


@dataclass
class Snapshot:
    """Read-only copy of the pipeline state for the UI."""

    status: str
    stream_time: float
    delay: float
    mode: str
    words_censored: int
    late_seconds: float
    latency: dict[str, float]
    log: list[LogEntry] = field(default_factory=list)
    last_words: list[dict] = field(default_factory=list)


class _History:
    """Keeps the last ``max_seconds`` of a signal with its absolute start sample."""

    def __init__(self, max_seconds: Optional[float]) -> None:
        self.max_samples = None if max_seconds is None else int(max_seconds * SAMPLE_RATE)
        self._parts: list[np.ndarray] = []
        self._size = 0
        self.start_sample = 0

    def append(self, data: np.ndarray) -> None:
        if data.size == 0:
            return
        self._parts.append(data.astype(np.float32, copy=True))
        self._size += data.size
        if self.max_samples is not None and self._size > self.max_samples * 1.5:
            arr = self.get()
            drop = arr.size - self.max_samples
            self._parts = [arr[drop:].copy()]
            self._size = self.max_samples
            self.start_sample += drop

    def get(self) -> np.ndarray:
        if not self._parts:
            return np.zeros(0, dtype=np.float32)
        if len(self._parts) > 1:
            self._parts = [np.concatenate(self._parts)]
        return self._parts[0]


class CensorPipeline:
    """Live profanity filter around one ring buffer.

    Args:
        engine: Any :class:`~core.asr_engines.ASREngine`.
        matcher: Any :class:`~core.matchers.BaseMatcher`.
        vad: Shared :class:`~core.vad.SileroVAD`; ``None`` sends every window to ASR.
        delay: Buffer delay in seconds (1.5-5.0).
        mode: ``"beep"`` or ``"mute"``.
        hop: Seconds of new audio between analyses.
        overlap: Extra seconds of older audio in each analysis window, so a word cut
            by one window is whole in the next. Window = ``hop + overlap``.
        padding: Seconds added before and after each censored word.
        history_seconds: How much original/censored audio to keep for the waveform.
            ``None`` keeps everything (file mode); live mode should cap it.
    """

    def __init__(self, engine: ASREngine, matcher: BaseMatcher, vad: Optional[SileroVAD] = None,
                 delay: float = DEFAULT_DELAY, mode: MaskMode = "beep", hop: float = DEFAULT_HOP,
                 overlap: float = DEFAULT_OVERLAP, padding: float = DEFAULT_PADDING,
                 history_seconds: Optional[float] = None) -> None:
        self.engine = engine
        self.matcher = matcher
        self.vad = vad
        self.mode: MaskMode = mode
        self.hop = float(hop)
        self.overlap = float(overlap)
        self.padding = float(padding)
        self.history_seconds = history_seconds
        self._lock = threading.RLock()
        self.buffer = RingBuffer(delay=delay)
        self.latency = LatencyTracker()
        self.reset()

    # ------------------------------------------------------------------ #
    @property
    def window(self) -> float:
        """Analysis window length in seconds."""
        return min(self.buffer.delay + 1.0, self.hop + self.overlap)

    def reset(self) -> None:
        """Clear audio, log and metrics; stream time restarts at 0."""
        with self._lock:
            self.buffer.reset()
            self.latency.reset()
            self._next_analysis = self.hop
            self._log: list[LogEntry] = []
            self._late = 0.0
            self._speech_until = -1.0
            self._censored_until = -1.0
            self._last_words: list[dict] = []
            self._committed: list[dict] = []   # final transcript words
            self._partial: list[dict] = []     # newest words, may still change
            self._active = False
            self._original = _History(self.history_seconds)
            self._output = _History(self.history_seconds)

    def set_delay(self, delay: float) -> None:
        """Change the buffer delay while running (clamped to 1.5-5.0 s)."""
        with self._lock:
            self.buffer.delay = delay

    def set_mode(self, mode: MaskMode) -> None:
        """Switch between ``"beep"`` and ``"mute"`` for future hits."""
        with self._lock:
            self.mode = mode

    def set_terms(self, terms: Iterable[str]) -> None:
        """Replace the blacklist while running."""
        with self._lock:
            self.matcher.set_terms(terms)

    def set_whitelist(self, words: Iterable[str]) -> None:
        """Replace the safe-word list while running; checked before the blacklist."""
        with self._lock:
            self.matcher.set_whitelist(words)

    # ------------------------------------------------------------------ #
    def process(self, chunk: np.ndarray, final: bool = False) -> np.ndarray:
        """Push a chunk, analyse when due, and return audio that is ready to play.

        Args:
            chunk: float32 mono 16 kHz audio (any length, may be empty).
            final: True on the last chunk of a finite stream; analyses the tail and
                flushes the buffer so the output length equals the input length.

        Returns:
            Censored audio leaving the buffer (may be empty while it fills up).
        """
        with self._lock:
            self._active = True
            chunk = np.asarray(chunk, dtype=np.float32).ravel()
            self.buffer.push(chunk)
            self._original.append(chunk)
            if final or self.buffer.write_time + 1e-6 >= self._next_analysis:
                while self._next_analysis <= self.buffer.write_time + 1e-6:
                    self._next_analysis += self.hop
                self._analyse()
            out = self.buffer.flush() if final else self.buffer.pop_ready()
            self._output.append(out)
            if final:
                self._commit_partial()
                self._active = False
            return out

    def _analyse(self) -> None:
        """Run VAD -> ASR -> Matcher on the newest window and mask the hits."""
        window, w0 = self.buffer.latest(self.window)
        now = self.buffer.write_time
        with self.latency.measure(audio_seconds=self.hop):
            if self.vad is not None:
                speech = self.vad.segments(window, offset=w0)
                if not speech:
                    self._commit_partial()
                    return
                # ASR only from the first speech onset; saves decoding silence.
                cut = max(0, int((speech[0]["start"] - w0) * SAMPLE_RATE))
                window, w0 = window[cut:], w0 + cut / SAMPLE_RATE
            self._speech_until = now + 0.5
            words = self.engine.transcribe(window, offset=w0)
            self._last_words = words
            self._update_transcript(words, w0)
            hits = self.matcher.match(words)
            for h in hits:
                res = self.buffer.censor(float(h["start"]), float(h["end"]), mode=self.mode,
                                         padding=self.padding)
                if self._already_logged(str(h["matched_term"]), float(h["start"]), float(h["end"])):
                    continue  # same word seen again by an overlapping window
                self._late += res.late_seconds
                self._censored_until = now + CENSORED_HOLD
                self._log.append(LogEntry(
                    timestamp=float(h["start"]), word=str(h["word"]),
                    matched_term=str(h["matched_term"]), score=float(h["score"]),
                    start=float(h["start"]), end=float(h["end"]),
                    action="Beep 1000 Hz" if self.mode == "beep" else "Mute",
                    late_seconds=res.late_seconds))

    # ------------------------------------------------------------------ #
    # Live partial transcript
    # ------------------------------------------------------------------ #
    MAX_TRANSCRIPT_WORDS = 5000

    def _update_transcript(self, words: list[dict], window_start: float) -> None:
        """Merge one window's words into the running transcript.

        Windows overlap, so a word can be heard several times. Words already
        final are skipped. New words that will not appear whole in the next
        window become final; the rest stay partial and are replaced next time.
        """
        last_end = self._committed[-1]["end"] if self._committed else -1.0
        fresh = [dict(w) for w in words if float(w["start"]) >= last_end - 0.05]

        # A partial word is only replaced when the new window hears something at the
        # same time. If the new window returns nothing there (silence cut, Whisper
        # dropping an edge word), the old word is kept. Before, it was thrown away,
        # which made live text appear and then vanish.
        def _overlaps(w: dict) -> bool:
            s, e = float(w["start"]), float(w["end"])
            return any(s < float(f["end"]) and e > float(f["start"]) for f in fresh)

        kept = [w for w in self._partial if not _overlaps(w)]
        merged = sorted(kept + fresh, key=lambda w: float(w["start"]))

        # Words that end before the next window starts can never be heard again:
        # lock them. The rest stay partial and may still be corrected.
        next_window_start = self.buffer.write_time + self.hop - self.window
        self._committed.extend(w for w in merged if float(w["end"]) <= next_window_start)
        self._partial = [w for w in merged if float(w["end"]) > next_window_start]
        if len(self._committed) > self.MAX_TRANSCRIPT_WORDS:
            self._committed = self._committed[-self.MAX_TRANSCRIPT_WORDS:]

    def _commit_partial(self) -> None:
        """Silence or end of stream: the partial words become final."""
        self._committed.extend(self._partial)
        self._partial = []

    def transcript(self) -> list[dict]:
        """Running transcript for the live view.

        Returns:
            ``[{"word", "start", "end", "final": bool, "censored": bool}]`` in time
            order. ``censored`` is True when the word overlaps a censored segment.
        """
        with self._lock:
            out = [{"word": str(w["word"]), "start": float(w["start"]),
                    "end": float(w["end"]), "final": flag, "censored": False}
                   for flag, group in ((True, self._committed), (False, self._partial))
                   for w in group]
            # Mark from the censor log, so the red words always match what was
            # masked in the audio. Overlapping windows can give the same word
            # slightly different times, so fall back to the nearest word
            # (within 0.6 s); if the transcript lost the word, add it back.
            for entry in self._log:
                a, b = entry.start, entry.end
                found = [w for w in out if w["start"] < b - 0.02 and w["end"] > a + 0.02]
                if not found:
                    # Nearby word with (almost) the same spelling, never a neighbour.
                    mid = (entry.start + entry.end) / 2
                    target = normalize(entry.word)
                    found = [w for w in out
                             if abs((w["start"] + w["end"]) / 2 - mid) <= 0.6
                             and fuzz.ratio(normalize(w["word"]), target) >= 80]
                if found:
                    for w in found:
                        w["censored"] = True
                else:
                    out.append({"word": entry.word, "start": entry.start, "end": entry.end,
                                "final": True, "censored": True})
            out.sort(key=lambda w: w["start"])
            return collapse_repeats(out)

    def _already_logged(self, term: str, start: float, end: float) -> bool:
        """True if an overlapping hit for ``term`` is already in the recent log."""
        for e in reversed(self._log[-20:]):
            if e.matched_term == term and start < e.end + 0.15 and end > e.start - 0.15:
                return True
        return False

    def finish(self) -> np.ndarray:
        """Analyse the tail and release everything still held."""
        return self.process(np.zeros(0, dtype=np.float32), final=True)

    def run(self, source: AudioSource,
            on_update: Optional[Callable[["CensorPipeline", np.ndarray], None]] = None,
            stop: Optional[Callable[[], bool]] = None) -> np.ndarray:
        """Process a finite source to the end in the calling thread.

        Args:
            source: Usually a :class:`~core.audio_sources.FileSimulatorSource`.
            on_update: Called after every chunk with ``(pipeline, released_audio)``.
            stop: Return True to stop early (the buffer is still flushed).

        Returns:
            The full censored output.
        """
        self.reset()
        with source:
            for chunk in source.stream():
                out = self.process(chunk)
                if on_update:
                    on_update(self, out)
                if stop and stop():
                    break
        out = self.finish()
        if on_update:
            on_update(self, out)
        return self.censored_audio()

    # ------------------------------------------------------------------ #
    def status(self) -> str:
        """Current status label (Standby / Listening / Speech Detected / Censored)."""
        with self._lock:
            if not self._active:
                return STANDBY
            now = self.buffer.write_time
            if now <= self._censored_until:
                return CENSORED
            if now <= self._speech_until:
                return SPEECH
            return LISTENING

    def snapshot(self) -> Snapshot:
        """Thread-safe copy of everything the UI shows."""
        with self._lock:
            return Snapshot(status=self.status(), stream_time=self.buffer.write_time,
                            delay=self.buffer.delay, mode=self.mode,
                            words_censored=len(self._log), late_seconds=self._late,
                            latency=self.latency.summary(), log=list(self._log),
                            last_words=list(self._last_words))

    def original_audio(self) -> tuple[np.ndarray, float]:
        """Kept input audio and the stream time of its first sample."""
        with self._lock:
            return self._original.get().copy(), self._original.start_sample / SAMPLE_RATE

    def censored_audio(self) -> np.ndarray:
        """Kept censored output, aligned sample-for-sample with :meth:`original_audio`."""
        with self._lock:
            out = self._output.get()
            orig_start = self._original.start_sample
            # Output starts `delay` later; align both to the same absolute time.
            skip = max(0, orig_start - self._output.start_sample)
            return out[skip:].copy()

    def segments(self) -> list[dict]:
        """Censored segments as ``[{"start", "end"}]`` for the waveform chart."""
        with self._lock:
            return [{"start": e.start, "end": e.end} for e in self._log]


class LiveRunner:
    """Run a live source through a pipeline, with capture and ASR on separate threads.

    ::

        sound card callback ──> source queue          (copy only, never drops)
        capture thread      ──> recording + work queue (raw audio, in order)
        process thread      ──> pipeline.process()     (VAD + ASR + masking)

    The capture thread only moves audio, so it keeps up even while Whisper is busy.
    Every chunk is kept in :meth:`recording` (the full "Suara Awal"). If ASR falls
    behind, chunks wait in the work queue (:attr:`backlog_seconds`) instead of being
    lost. :meth:`stop` processes what is still waiting, so the censored output and
    the transcript cover the whole session.

    Args:
        pipeline: The pipeline to feed. Use ``history_seconds=None`` to keep the
            whole censored session.
        source: A live :class:`~core.audio_sources.AudioSource` (device or loopback).
        sink: Optional callback receiving censored audio (e.g. an output device
            routed to OBS). It runs on the process thread, so keep it fast.
    """

    def __init__(self, pipeline: CensorPipeline, source: AudioSource,
                 sink: Optional[Callable[[np.ndarray], None]] = None) -> None:
        self.pipeline = pipeline
        self.source = source
        self.sink = sink
        self.error: Optional[str] = None
        self._stop = threading.Event()
        self._work: "queue.Queue[Optional[np.ndarray]]" = queue.Queue()
        self._recorded: list[np.ndarray] = []
        self._recorded_samples = 0
        self._rec_lock = threading.Lock()
        self._capture: Optional[threading.Thread] = None
        self._worker: Optional[threading.Thread] = None
        self.started_at = 0.0

    @property
    def running(self) -> bool:
        """True while audio is captured or still being processed."""
        return any(t is not None and t.is_alive() for t in (self._capture, self._worker))

    @property
    def capturing(self) -> bool:
        return self._capture is not None and self._capture.is_alive()

    @property
    def backlog_seconds(self) -> float:
        """Audio waiting for ASR (0 when ASR keeps up with real time)."""
        return self._work.qsize() * self.source.chunk_seconds

    def recording(self) -> np.ndarray:
        """Every captured sample, in order, before censoring (the "Suara Awal")."""
        with self._rec_lock:
            if not self._recorded:
                return np.zeros(0, dtype=np.float32)
            if len(self._recorded) > 1:
                self._recorded = [np.concatenate(self._recorded)]
            return self._recorded[0].copy()

    def start(self) -> None:
        """Open the source and start both threads."""
        if self.running:
            return
        self.error = None
        self._stop.clear()
        self.pipeline.reset()
        with self._rec_lock:
            self._recorded = []
            self._recorded_samples = 0
        self.source.start()   # raise here so the UI can show the message
        self.started_at = time.time()
        self._capture = threading.Thread(target=self._capture_loop, name="bipin-capture",
                                         daemon=True)
        self._worker = threading.Thread(target=self._process_loop, name="bipin-asr",
                                        daemon=True)
        self._capture.start()
        self._worker.start()

    @property
    def recorded_seconds(self) -> float:
        """Length of the raw recording so far."""
        return self._recorded_samples / SAMPLE_RATE

    def _take(self, chunk: np.ndarray) -> None:
        with self._rec_lock:
            self._recorded.append(chunk)
            self._recorded_samples += chunk.size
        self._work.put(chunk)

    def _capture_loop(self) -> None:
        try:
            while not self._stop.is_set():
                chunk = self.source.read(timeout=0.2)
                if chunk is None:
                    if not self.source.running:
                        break
                    continue
                self._take(chunk)
        except Exception as err:  # noqa: BLE001 - surface to the UI instead of dying silently
            self.error = f"{err.__class__.__name__}: {err}"
        finally:
            try:
                self.source.stop()
                # Keep the audio that was already captured but not yet read.
                while True:
                    chunk = self.source.read(timeout=0.05)
                    if chunk is None:
                        break
                    self._take(chunk)
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._work.put(None)   # tells the process thread the stream ended

    def _process_loop(self) -> None:
        try:
            while True:
                chunk = self._work.get()
                if chunk is None:
                    break
                out = self.pipeline.process(chunk)
                if self.sink and out.size:
                    self.sink(out)
        except Exception as err:  # noqa: BLE001
            self.error = self.error or f"{err.__class__.__name__}: {err}"
        finally:
            out = self.pipeline.finish()
            if self.sink and out.size:
                try:
                    self.sink(out)
                except Exception:  # noqa: BLE001
                    pass

    def stop(self, timeout: float = 60.0) -> None:
        """Stop capturing, finish the waiting audio, and wait for both threads."""
        self._stop.set()
        for t in (self._capture, self._worker):
            if t is not None:
                t.join(timeout)
        self._capture = self._worker = None
