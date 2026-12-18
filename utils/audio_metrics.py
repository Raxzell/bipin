"""Latency measurement, audio export and the dual waveform comparison chart.

Plotly is imported only inside :func:`waveform_comparison`, so the CLI and the
core pipeline do not need it.
"""

from __future__ import annotations

import io
import time
from collections import deque
from contextlib import contextmanager
from typing import Iterator, Optional

import numpy as np

from core import SAMPLE_RATE

# Apple system palette used by the chart (matches .streamlit/config.toml).
COLOR_TEXT = "#F5F5F7"
COLOR_MUTED = "#86868B"
COLOR_BLUE = "#0A84FF"
COLOR_GREEN = "#30D158"
COLOR_RED = "#FF453A"
HAIRLINE = "rgba(255, 255, 255, 0.08)"


# --------------------------------------------------------------------------- #
# Latency
# --------------------------------------------------------------------------- #
class LatencyTracker:
    """Rolling processing-time statistics per chunk.

    Usage::

        lat = LatencyTracker()
        with lat.measure(audio_seconds=0.5):
            process(chunk)
        lat.last_ms, lat.mean_ms, lat.p95_ms, lat.real_time_factor

    Args:
        window: Number of recent measurements kept.
    """

    def __init__(self, window: int = 200) -> None:
        self._ms: deque[float] = deque(maxlen=window)
        self._audio_s: deque[float] = deque(maxlen=window)

    @contextmanager
    def measure(self, audio_seconds: float = 0.0) -> Iterator[None]:
        """Time the ``with`` block; ``audio_seconds`` is the audio it processed."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add((time.perf_counter() - t0) * 1000.0, audio_seconds)

    def add(self, ms: float, audio_seconds: float = 0.0) -> None:
        """Record one measurement in milliseconds."""
        self._ms.append(float(ms))
        self._audio_s.append(float(audio_seconds))

    def reset(self) -> None:
        self._ms.clear()
        self._audio_s.clear()

    @property
    def count(self) -> int:
        return len(self._ms)

    @property
    def last_ms(self) -> float:
        return self._ms[-1] if self._ms else 0.0

    @property
    def mean_ms(self) -> float:
        return float(np.mean(self._ms)) if self._ms else 0.0

    @property
    def p95_ms(self) -> float:
        return float(np.percentile(self._ms, 95)) if self._ms else 0.0

    @property
    def max_ms(self) -> float:
        return max(self._ms) if self._ms else 0.0

    @property
    def real_time_factor(self) -> float:
        """Processing time / audio time. Below 1.0 means faster than real time."""
        audio = sum(self._audio_s)
        return (sum(self._ms) / 1000.0) / audio if audio > 0 else 0.0

    def summary(self) -> dict[str, float]:
        """All statistics as a dict (for logs and the CLI)."""
        return {"count": self.count, "last_ms": round(self.last_ms, 1),
                "mean_ms": round(self.mean_ms, 1), "p95_ms": round(self.p95_ms, 1),
                "max_ms": round(self.max_ms, 1), "rtf": round(self.real_time_factor, 3)}


# --------------------------------------------------------------------------- #
# Audio export
# --------------------------------------------------------------------------- #
def to_wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode float32 audio as 16-bit PCM WAV bytes (for download / st.audio)."""
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.clip(audio, -1.0, 1.0), sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def rms_dbfs(audio: np.ndarray) -> float:
    """RMS level in dBFS (``-inf`` floor at -120 dB)."""
    if audio.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    return max(-120.0, 20.0 * np.log10(rms + 1e-12))


# --------------------------------------------------------------------------- #
# Waveform chart
# --------------------------------------------------------------------------- #
def envelope(audio: np.ndarray, max_points: int = 2000,
             sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Min/max envelope so long clips draw fast without losing peaks.

    Returns:
        ``(times, lows, highs)``, each of length ``<= max_points``.
    """
    n = audio.size
    if n == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z
    bins = max(1, min(max_points, n))
    size = int(np.ceil(n / bins))
    pad = size * bins - n
    padded = np.pad(audio, (0, pad)) if pad else audio
    frames = padded.reshape(bins, size)
    times = (np.arange(bins) * size + size / 2) / sample_rate
    return times, frames.min(axis=1), frames.max(axis=1)


def waveform_comparison(original: np.ndarray, censored: np.ndarray,
                        segments: Optional[list[dict]] = None, padding: float = 0.1,
                        sample_rate: int = SAMPLE_RATE, max_points: int = 2000,
                        height: int = 360, time_offset: float = 0.0,
                        titles: tuple[str, str] = ("Original", "Censored"),
                        x_title: str = "Time (s)", colors: Optional[dict] = None):
    """Plotly figure: original on top, censored below, censored words highlighted.

    Args:
        original: Audio before censoring.
        censored: Audio after censoring (same length or shorter).
        segments: Matcher output; each ``start``/``end`` gets a thin red band
            (``#FF453A`` at 20 % opacity) on both rows. An optional ``label`` key is
            drawn as a small tag above the band.
        padding: Seconds added to each band, matching the buffer padding.
        sample_rate: Sample rate of both arrays.
        max_points: Envelope resolution.
        height: Figure height in pixels.
        time_offset: Stream time of ``original[0]`` (live mode shows a moving window).
        titles: Row titles (top, bottom).
        x_title: Label of the time axis.
        colors: Optional overrides for keys ``original``, ``censored``, ``band``,
            ``text``, ``muted``, ``grid``, ``font`` (e.g. to match a light theme).

    Returns:
        ``plotly.graph_objects.Figure`` with a transparent background.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    c = {"original": COLOR_BLUE, "censored": COLOR_GREEN, "band": COLOR_RED,
         "text": COLOR_TEXT, "muted": COLOR_MUTED, "grid": HAIRLINE,
         "font": '-apple-system, BlinkMacSystemFont, "Inter", sans-serif', **(colors or {})}
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
                        subplot_titles=titles)
    for row, (audio, color) in enumerate(((original, c["original"]),
                                          (censored, c["censored"])), 1):
        t, lo, hi = envelope(np.asarray(audio, dtype=np.float32), max_points, sample_rate)
        t = t + time_offset
        xs = np.concatenate([t, t[::-1]])
        ys = np.concatenate([hi, lo[::-1]])
        fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", mode="lines",
                                 line={"width": 0.6, "color": color}, fillcolor=color,
                                 opacity=0.85, hoverinfo="skip", showlegend=False),
                      row=row, col=1)

    for seg in segments or []:
        for row in (1, 2):
            fig.add_vrect(x0=max(0.0, float(seg["start"]) - padding),
                          x1=float(seg["end"]) + padding, fillcolor=c["band"],
                          opacity=0.20, line_width=0, layer="above", row=row, col=1)

    duration = max(original.size, censored.size) / sample_rate
    axis = {"showgrid": True, "gridcolor": c["grid"], "zeroline": False,
            "linecolor": c["grid"], "tickfont": {"color": c["muted"], "size": 11}}
    fig.update_xaxes(**axis, range=[time_offset, time_offset + max(duration, 0.1)])
    fig.update_xaxes(title_text=x_title, title_font={"color": c["muted"], "size": 11},
                     row=2, col=1)
    fig.update_yaxes(**axis, range=[-1.0, 1.0], tickvals=[-1, 0, 1])
    fig.update_annotations(font={"color": c["muted"], "size": 12}, x=0, xanchor="left")
    # Added after the title styling above, which would otherwise move them to x=0.
    for seg in segments or []:
        if seg.get("label"):
            # Short tag above the band on the top row, e.g. "anjing" (3.05s).
            mid = (float(seg["start"]) + float(seg["end"])) / 2
            fig.add_annotation(x=mid, y=1.0, xref="x", yref="y", text=str(seg["label"]),
                               showarrow=False, xanchor="center", yanchor="bottom", yshift=2,
                               font={"size": 10.5, "color": c["band"]})
    fig.update_layout(height=height, margin={"l": 40, "r": 12, "t": 28, "b": 36},
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font={"family": c["font"], "color": c["text"]},
                      hovermode=False)
    return fig
