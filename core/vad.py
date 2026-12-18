"""Silero VAD wrapper: find human speech so ASR skips silence and game SFX.

Backends are tried in this order, the first that loads wins:

1. ``faster_whisper.vad`` - the Silero ONNX model bundled with faster-whisper
   (runs on onnxruntime, no PyTorch, no download).
2. ``silero_vad`` pip package (PyTorch).
3. A simple RMS energy gate, so the pipeline still runs when neither is installed.
   :attr:`SileroVAD.backend` tells the UI which one is active.

Input follows the Bipin audio contract (float32, mono, 16 kHz).
Output segments are ``[{"start": float, "end": float}]`` in seconds.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from core import SAMPLE_RATE

Segment = dict[str, float]


class SileroVAD:
    """Detect speech regions in 16 kHz mono audio.

    Args:
        threshold: Speech probability needed to open a segment (0-1).
        min_speech_ms: Shorter bursts are ignored.
        min_silence_ms: Silence needed to close a segment.
        speech_pad_ms: Padding added around each segment so word edges are kept.
        energy_threshold: RMS level used by the energy fallback backend.
    """

    def __init__(self, threshold: float = 0.5, min_speech_ms: int = 150,
                 min_silence_ms: int = 300, speech_pad_ms: int = 100,
                 energy_threshold: float = 0.015) -> None:
        self.threshold = float(threshold)
        self.min_speech_ms = int(min_speech_ms)
        self.min_silence_ms = int(min_silence_ms)
        self.speech_pad_ms = int(speech_pad_ms)
        self.energy_threshold = float(energy_threshold)
        self.backend: str = "energy"
        self.message: str = ""
        self._detect: Callable[[np.ndarray], list[tuple[int, int]]] = self._energy_segments
        self._load()

    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        """Pick the best available backend. Never raises."""
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps

            opts = VadOptions(
                threshold=self.threshold, min_speech_duration_ms=self.min_speech_ms,
                min_silence_duration_ms=self.min_silence_ms, speech_pad_ms=self.speech_pad_ms,
            )

            def _fw(audio: np.ndarray) -> list[tuple[int, int]]:
                ts = get_speech_timestamps(audio, vad_options=opts, sampling_rate=SAMPLE_RATE)
                return [(int(t["start"]), int(t["end"])) for t in ts]

            _fw(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))  # warm-up / sanity check
            self._detect, self.backend = _fw, "silero-onnx"
            self.message = "Silero VAD (ONNX, bundled with faster-whisper)."
            return
        except Exception:  # noqa: BLE001 - try next backend
            pass

        try:
            import torch
            from silero_vad import get_speech_timestamps, load_silero_vad

            model = load_silero_vad()

            def _torch(audio: np.ndarray) -> list[tuple[int, int]]:
                ts = get_speech_timestamps(
                    torch.from_numpy(audio), model, threshold=self.threshold,
                    sampling_rate=SAMPLE_RATE, min_speech_duration_ms=self.min_speech_ms,
                    min_silence_duration_ms=self.min_silence_ms, speech_pad_ms=self.speech_pad_ms,
                )
                return [(int(t["start"]), int(t["end"])) for t in ts]

            self._detect, self.backend = _torch, "silero-torch"
            self.message = "Silero VAD (PyTorch)."
            return
        except Exception:  # noqa: BLE001
            pass

        self._detect, self.backend = self._energy_segments, "energy"
        self.message = "Silero VAD not installed; using a simple energy gate."

    # ------------------------------------------------------------------ #
    def _energy_segments(self, audio: np.ndarray) -> list[tuple[int, int]]:
        """RMS gate over 30 ms frames; merges gaps shorter than ``min_silence_ms``."""
        frame = int(0.03 * SAMPLE_RATE)
        n = audio.size // frame
        if n == 0:
            return []
        rms = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1))
        active = rms > self.energy_threshold

        segs: list[tuple[int, int]] = []
        start: Optional[int] = None
        for i, on in enumerate(active):
            if on and start is None:
                start = i
            elif not on and start is not None:
                segs.append((start * frame, i * frame))
                start = None
        if start is not None:
            segs.append((start * frame, n * frame))

        gap = int(self.min_silence_ms / 1000 * SAMPLE_RATE)
        pad = int(self.speech_pad_ms / 1000 * SAMPLE_RATE)
        min_len = int(self.min_speech_ms / 1000 * SAMPLE_RATE)
        merged: list[tuple[int, int]] = []
        for s, e in segs:
            if merged and s - merged[-1][1] < gap:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))
        return [(max(0, s - pad), min(audio.size, e + pad))
                for s, e in merged if e - s >= min_len]

    # ------------------------------------------------------------------ #
    def segments(self, audio: np.ndarray, offset: float = 0.0) -> list[Segment]:
        """Return speech regions.

        Args:
            audio: float32 mono 16 kHz samples.
            offset: Stream time (s) of ``audio[0]``; added to every timestamp.

        Returns:
            ``[{"start": float, "end": float}]`` in seconds, sorted by start.
        """
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if audio.size < 512:
            return []
        try:
            spans = self._detect(audio)
        except Exception:  # noqa: BLE001 - never break the stream on a VAD hiccup
            spans = self._energy_segments(audio)
        return [{"start": offset + s / SAMPLE_RATE, "end": offset + e / SAMPLE_RATE}
                for s, e in spans]

    def has_speech(self, audio: np.ndarray) -> bool:
        """True when ``audio`` contains at least one speech segment."""
        return bool(self.segments(audio))

    def speech_ratio(self, audio: np.ndarray) -> float:
        """Fraction (0-1) of ``audio`` covered by speech."""
        if audio.size == 0:
            return 0.0
        total = sum(s["end"] - s["start"] for s in self.segments(audio))
        return min(1.0, total / (audio.size / SAMPLE_RATE))
