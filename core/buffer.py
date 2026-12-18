"""Delay ring buffer and audio masking (Beep 1000 Hz / Mute).

How the live filter uses it::

    buf = RingBuffer(delay=3.0)
    buf.push(chunk)                       # audio enters, stamped with stream time
    window, t0 = buf.latest(seconds=3.0)  # recent audio for VAD + ASR
    for hit in matcher.match(asr.transcribe(window, offset=t0)):
        buf.censor(hit["start"], hit["end"], mode="beep")
    out = buf.pop_ready()                 # audio older than `delay` leaves, already censored

All times are *stream seconds*: sample ``n`` since the stream started is at
``n / 16000``. Audio can only be censored while it is still inside the buffer;
:meth:`RingBuffer.censor` reports how much of a segment arrived too late.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from core import SAMPLE_RATE

MaskMode = Literal["beep", "mute"]

MIN_DELAY: float = 1.5
MAX_DELAY: float = 5.0
DEFAULT_DELAY: float = 3.0
DEFAULT_PADDING: float = 0.1
BEEP_HZ: float = 1000.0
BEEP_GAIN: float = 0.35          # about -9 dBFS: clearly audible, not painful
FADE_SECONDS: float = 0.005      # 5 ms ramps stop clicks at the segment edges


# --------------------------------------------------------------------------- #
# Stateless masking helpers (work on any array)
# --------------------------------------------------------------------------- #
def beep_tone(n: int, start_index: int = 0, freq: float = BEEP_HZ, gain: float = BEEP_GAIN,
              sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Sine tone of ``n`` samples. ``start_index`` keeps phase continuous across chunks."""
    idx = np.arange(start_index, start_index + n, dtype=np.float64)
    return (gain * np.sin(2.0 * np.pi * freq * idx / sample_rate)).astype(np.float32)


def _edge_ramp(n: int, sample_rate: int, ramp_in: bool = True,
               ramp_out: bool = True) -> np.ndarray:
    """Envelope that is 1 in the middle and ramps 0->1 / 1->0 over ``FADE_SECONDS``."""
    env = np.ones(n, dtype=np.float32)
    k = min(int(FADE_SECONDS * sample_rate), n // 2)
    if k > 0:
        ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)
        if ramp_in:
            env[:k] = ramp
        if ramp_out:
            env[-k:] = ramp[::-1]
    return env


def mask_range(audio: np.ndarray, i0: int, i1: int, mode: MaskMode = "beep",
               phase_index: int = 0, sample_rate: int = SAMPLE_RATE,
               ramp_in: bool = True, ramp_out: bool = True) -> None:
    """Overwrite ``audio[i0:i1]`` in place with a beep or silence.

    A short crossfade at the edges blends original and mask so no click is heard.

    Args:
        audio: float32 array, modified in place.
        i0, i1: Sample range (clamped to the array).
        mode: ``"beep"`` (1000 Hz sine) or ``"mute"`` (zeros).
        phase_index: Absolute sample index of ``audio[i0]`` for a continuous beep phase.
        sample_rate: Sample rate of ``audio``.
        ramp_in, ramp_out: Crossfade at the start / end. Turn one off when the range
            continues a segment that is already masked.
    """
    i0, i1 = max(0, int(i0)), min(audio.size, int(i1))
    n = i1 - i0
    if n <= 0:
        return
    if mode == "beep":
        fill = beep_tone(n, phase_index, sample_rate=sample_rate)
    elif mode == "mute":
        fill = np.zeros(n, dtype=np.float32)
    else:
        raise ValueError(f"Unknown mask mode: {mode!r}")
    env = _edge_ramp(n, sample_rate, ramp_in, ramp_out)
    seg = audio[i0:i1]
    audio[i0:i1] = seg * (1.0 - env) + fill * env


def apply_censor(audio: np.ndarray, segments: list[dict], mode: MaskMode = "beep",
                 padding: float = DEFAULT_PADDING, offset: float = 0.0,
                 sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Return a censored copy of a whole clip (offline / preview use).

    Args:
        audio: float32 mono audio.
        segments: Matcher output; uses each item's ``start`` / ``end`` (seconds).
        mode: ``"beep"`` or ``"mute"``.
        padding: Seconds added before ``start`` and after ``end``.
        offset: Stream time of ``audio[0]``.
    """
    out = np.array(audio, dtype=np.float32, copy=True)
    ranges = merge_ranges([
        (int(round((float(s["start"]) - padding - offset) * sample_rate)),
         int(round((float(s["end"]) + padding - offset) * sample_rate))) for s in segments])
    for i0, i1 in ranges:
        mask_range(out, i0, i1, mode, phase_index=max(0, i0), sample_rate=sample_rate)
    return out


def merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and merge overlapping or touching ``[a, b)`` ranges."""
    merged: list[tuple[int, int]] = []
    for a, b in sorted(r for r in ranges if r[1] > r[0]):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def subtract_ranges(a: int, b: int, covered: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Parts of ``[a, b)`` not inside any merged ``covered`` range."""
    pieces: list[tuple[int, int]] = []
    cur = a
    for c0, c1 in covered:
        if c1 <= cur or c0 >= b:
            continue
        if c0 > cur:
            pieces.append((cur, c0))
        cur = max(cur, c1)
        if cur >= b:
            break
    if cur < b:
        pieces.append((cur, b))
    return pieces


# --------------------------------------------------------------------------- #
# Ring buffer
# --------------------------------------------------------------------------- #
@dataclass
class CensorResult:
    """What :meth:`RingBuffer.censor` did.

    Attributes:
        start, end: Padded range requested (stream seconds).
        masked_seconds: Duration actually overwritten inside the buffer.
        late_seconds: Part that had already left the buffer (could not be censored).
    """

    start: float
    end: float
    masked_seconds: float
    late_seconds: float

    @property
    def fully_masked(self) -> bool:
        """True when nothing of the segment escaped uncensored."""
        return self.late_seconds <= 1e-6


class RingBuffer:
    """Fixed-delay audio FIFO on a circular numpy array.

    Samples are released by :meth:`pop_ready` only once they are ``delay`` seconds
    old, which gives VAD + ASR + matching that much time to censor them.

    Args:
        delay: Hold time in seconds, clamped to ``[1.5, 5.0]``.
        headroom: Extra capacity (s) beyond ``delay`` so a late ``pop_ready`` call
            does not lose audio.
        sample_rate: Always 16 000 Hz in Bipin.
    """

    def __init__(self, delay: float = DEFAULT_DELAY, headroom: float = 2.0,
                 sample_rate: int = SAMPLE_RATE) -> None:
        self.sample_rate = int(sample_rate)
        self.headroom = float(headroom)
        self._delay = DEFAULT_DELAY
        self.delay = delay
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._written = 0      # total samples ever pushed (absolute write index)
        self._released = 0     # total samples ever popped (absolute read index)
        self._overflow: list[np.ndarray] = []
        self._raw = np.zeros(self.capacity, dtype=np.float32)   # uncensored copy
        self._applied: list[tuple[int, int]] = []   # merged ranges to mask
        self._mode: MaskMode = "beep"

    # ------------------------------------------------------------------ #
    @property
    def delay(self) -> float:
        """Current hold time in seconds."""
        return self._delay

    @delay.setter
    def delay(self, value: float) -> None:
        self._delay = float(min(max(value, MIN_DELAY), MAX_DELAY))

    @property
    def capacity(self) -> int:
        """Buffer size in samples (max delay + headroom, fixed at creation)."""
        return int((MAX_DELAY + self.headroom) * self.sample_rate)

    @property
    def delay_samples(self) -> int:
        return int(round(self._delay * self.sample_rate))

    @property
    def buffered(self) -> int:
        """Samples currently held."""
        return self._written - self._released

    @property
    def buffered_seconds(self) -> float:
        return self.buffered / self.sample_rate

    @property
    def write_time(self) -> float:
        """Stream time of the newest sample + 1 (seconds)."""
        return self._written / self.sample_rate

    @property
    def read_time(self) -> float:
        """Stream time of the oldest held sample (seconds)."""
        return self._released / self.sample_rate

    def reset(self) -> None:
        """Drop everything and restart stream time at 0."""
        self._buf[:] = 0.0
        self._written = self._released = 0
        self._raw[:] = 0.0
        self._overflow.clear()
        self._applied.clear()

    # ------------------------------------------------------------------ #
    def _copy_out(self, a: int, b: int, src: np.ndarray | None = None) -> np.ndarray:
        """Absolute sample range ``[a, b)`` of ``src`` (default: censored buffer)."""
        ring = self._buf if src is None else src
        n = b - a
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        s = a % self.capacity
        first = min(n, self.capacity - s)
        out = np.empty(n, dtype=np.float32)
        out[:first] = ring[s:s + first]
        if first < n:
            out[first:] = ring[: n - first]
        return out

    def push(self, chunk: np.ndarray) -> None:
        """Append a chunk. If the buffer is full, the oldest audio is released early."""
        data = np.asarray(chunk, dtype=np.float32).ravel()
        if data.size > self.capacity:
            for i in range(0, data.size, self.capacity):
                self.push(data[i:i + self.capacity])
            return
        free = self.capacity - self.buffered
        if data.size > free:
            spill = data.size - free
            self._overflow.append(self._copy_out(self._released, self._released + spill))
            self._released += spill

        s = self._written % self.capacity
        first = min(data.size, self.capacity - s)
        self._buf[s:s + first] = data[:first]
        if first < data.size:
            self._buf[: data.size - first] = data[first:]
        self._raw[s:s + first] = data[:first]
        if first < data.size:
            self._raw[: data.size - first] = data[first:]
        new_lo = self._written
        self._written += data.size

        # Drop ranges that have fully left the buffer; finish ranges reaching new audio.
        self._applied = [r for r in self._applied if r[1] > self._released]
        for c0, c1 in self._applied:
            if c1 > new_lo:
                self._render(c0, c1)

    def latest(self, seconds: float) -> tuple[np.ndarray, float]:
        """Most recent audio for analysis.

        Returns:
            ``(audio, start_time)`` where ``start_time`` is the stream time of ``audio[0]``.
        """
        n = min(self.buffered, int(round(seconds * self.sample_rate)))
        a = self._written - n
        return self._copy_out(a, self._written), a / self.sample_rate

    def pending(self) -> tuple[np.ndarray, float]:
        """All held audio (not yet released) and its start time."""
        return self._copy_out(self._released, self._written), self.read_time

    def pop_ready(self) -> np.ndarray:
        """Release samples older than ``delay``. Censoring is already applied."""
        parts = self._overflow
        self._overflow = []
        ready_end = self._written - self.delay_samples
        if ready_end > self._released:
            parts.append(self._copy_out(self._released, ready_end))
            self._released = ready_end
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def flush(self) -> np.ndarray:
        """Release everything still held (end of stream)."""
        parts = self._overflow + [self._copy_out(self._released, self._written)]
        self._overflow = []
        self._released = self._written
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    # ------------------------------------------------------------------ #
    def censor(self, start: float, end: float, mode: MaskMode = "beep",
               padding: float = DEFAULT_PADDING) -> CensorResult:
        """Mask ``[start - padding, end + padding]`` (stream seconds) inside the buffer.

        Only the part still held can be changed; the rest is reported as late.
        Masking the same range twice is harmless.
        """
        p0, p1 = max(0.0, start - padding), max(0.0, end + padding)
        a = int(round(p0 * self.sample_rate))
        b = int(round(p1 * self.sample_rate))

        # Only the part that was never masked and already left the buffer is late.
        late = sum(max(0, min(u1, self._released) - u0)
                   for u0, u1 in subtract_ranges(a, b, self._applied))
        masked = max(0, b - max(a, self._released))
        self._mode = mode
        self._applied = merge_ranges(self._applied + [(a, b)])
        # Re-render every merged range touching [a, b) from the raw audio. Overlapping
        # windows often report the same word again with slightly different times;
        # rendering from raw keeps the result identical to masking once.
        for c0, c1 in self._applied:
            if c1 > a and c0 < b:
                self._render(c0, c1)
        return CensorResult(start=p0, end=p1, masked_seconds=masked / self.sample_rate,
                            late_seconds=late / self.sample_rate)

    def _render(self, a: int, b: int) -> None:
        """Rebuild held samples of the masked range ``[a, b)`` from raw audio.

        Samples not written yet are filled in by :meth:`push` when they arrive, so a
        word whose padded end is still in the future is finished automatically.
        """
        lo, hi = max(a, self._released), min(b, self._written)
        n = hi - lo
        if n <= 0:
            return
        full = np.zeros(b - a, dtype=np.float32)
        full[lo - a:hi - a] = self._copy_out(lo, hi, self._raw)
        mask_range(full, 0, full.size, self._mode, phase_index=a, sample_rate=self.sample_rate)
        seg = full[lo - a:hi - a]
        s = lo % self.capacity
        first = min(n, self.capacity - s)
        self._buf[s:s + first] = seg[:first]
        if first < n:
            self._buf[: n - first] = seg[first:]
